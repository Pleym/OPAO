//! Rotation between two frames: match the details, then solve Wahba's problem (`wahba.rs`), robustly.

use nalgebra::{Matrix3, Vector3};

use super::wahba::Solve;

const ROBUST_ITERATIONS: usize = 3;
const OUTLIER_FACTOR: f64 = 3.0; // residual above 3x the median: a mismatch...
const MIN_OUTLIER_GATE: f64 = 0.004; // ...but never reject below this (distance on the unit sphere, ~0.2°)
const MIN_MATCHES: usize = 5;

/// Mutual nearest neighbours on the unit sphere, after turning `a` by the predicted rotation.
/// Returns (index in `a`, index in `b`) for the pairs closer than `gate` (chord length).
pub fn match_mutual(
    a: &[Vector3<f64>],
    b: &[Vector3<f64>],
    r_pred: &Matrix3<f64>,
    gate: f64,
) -> Vec<(usize, usize)> {
    let turned: Vec<Vector3<f64>> = a.iter().map(|v| r_pred * v).collect();
    turned
        .iter()
        .enumerate()
        .filter_map(|(ia, p)| {
            let (ib, d) = nearest(p, b)?;
            let (back, _) = nearest(&b[ib], &turned)?;
            (back == ia && d < gate).then_some((ia, ib))
        })
        .collect()
}

fn nearest(p: &Vector3<f64>, set: &[Vector3<f64>]) -> Option<(usize, f64)> {
    set.iter().map(|q| (p - q).norm()).enumerate().min_by(|x, y| x.1.total_cmp(&y.1))
}

/// Wahba's solution, by `solve`, without the mismatches: solve, drop the pairs whose residual is far above
/// the median, solve again. Returns the rotation and the indices of the pairs kept.
pub fn robust_wahba(a: &[Vector3<f64>], b: &[Vector3<f64>], solve: Solve) -> Option<(Matrix3<f64>, Vec<usize>)> {
    let all: Vec<usize> = (0..a.len()).collect();
    let kept = (0..ROBUST_ITERATIONS).try_fold(all, |kept, _| {
        let r = solve_subset(a, b, &kept, solve)?;
        let res: Vec<f64> = a.iter().zip(b).map(|(a, b)| (b - r * a).norm()).collect();
        let gate = (OUTLIER_FACTOR * median(kept.iter().map(|&k| res[k]).collect()))
            .max(MIN_OUTLIER_GATE);
        Some((0..a.len()).filter(|&k| res[k] < gate).collect::<Vec<_>>())
    })?;
    Some((solve_subset(a, b, &kept, solve)?, kept))
}

fn solve_subset(a: &[Vector3<f64>], b: &[Vector3<f64>], kept: &[usize], solve: Solve) -> Option<Matrix3<f64>> {
    if kept.len() < MIN_MATCHES {
        return None;
    }
    let pick = |v: &[Vector3<f64>]| kept.iter().map(|&k| v[k]).collect::<Vec<_>>();
    solve(&pick(a), &pick(b))
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_cam::testutil::Rng;
    use crate::core_cam::wahba::SOLVERS;
    use nalgebra::Rotation3;

    fn angle_between(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
        Rotation3::from_matrix_unchecked(a.transpose() * b).angle()
    }

    #[test]
    fn robust_wahba_ignores_mismatches() {
        let mut rng = Rng(11);
        let r = Rotation3::from_scaled_axis(Vector3::new(0.01, 0.05, -0.02)).into_inner();
        let a: Vec<Vector3<f64>> = (0..20).map(|_| rng.unit()).collect();
        let b: Vec<Vector3<f64>> = a
            .iter()
            .enumerate()
            .map(|(k, v)| if k % 7 == 3 { rng.unit() } else { (r * v + 0.001 * rng.gauss3()).normalize() })
            .collect();
        for (name, solve) in SOLVERS.into_iter().filter(|(name, _)| *name != "triad") {
            let (est, kept) = robust_wahba(&a, &b, solve).unwrap();
            assert!(angle_between(&est, &r) < 1e-3, "{name}");
            assert!(kept.iter().all(|k| k % 7 != 3), "{name}: a mismatch was kept: {kept:?}");
            assert!(kept.len() >= 15, "{name}: {kept:?}");
        }
    }

    #[test]
    fn match_mutual_pairs_each_detail_with_its_turned_self() {
        let mut rng = Rng(5);
        let r = Rotation3::from_scaled_axis(Vector3::new(0.0, 0.04, 0.02)).into_inner();
        let a: Vec<Vector3<f64>> = (0..30).map(|_| rng.unit()).collect();
        let b: Vec<Vector3<f64>> = a.iter().rev().map(|v| r * v).collect();
        let with_prediction = match_mutual(&a, &b, &r, 0.03);
        assert_eq!(with_prediction.len(), 30);
        assert!(with_prediction.iter().all(|&(i, j)| j == 29 - i));
        // without prediction, two details close together can swap: robust_wahba drops those
        let blind = match_mutual(&a, &b, &Matrix3::identity(), 0.09);
        assert!(blind.iter().filter(|&&(i, j)| j == 29 - i).count() >= 27, "{blind:?}");
    }
}
