//! Spin from the rotations between successive frames: mean angular velocity, period, axis, error bars.

use std::f64::consts::TAU;

use nalgebra::{Matrix3, Vector3};

const MIN_PAIRS: usize = 3;

/// Rotation measured between two frames `dt` seconds apart, as a rotation vector (axis × angle, rad).
#[derive(Clone, Copy, Debug)]
pub struct PairRotation {
    pub dt: f64,
    pub rotvec: Vector3<f64>,
    pub matches: usize,
}

/// Spin of the body in the camera frame (x right, y up, z towards the camera).
#[derive(Clone, Debug)]
pub struct SpinEstimate {
    /// Mean angular velocity (rad/s) and its covariance ((rad/s)²).
    pub omega: Vector3<f64>,
    pub omega_cov: Matrix3<f64>,
    pub period_s: f64,
    pub period_sigma_s: f64,
    /// Unit spin axis, right-hand rule.
    pub axis: Vector3<f64>,
    /// RMS angle between the estimated and the true axis.
    pub axis_sigma_deg: f64,
    pub pairs_used: usize,
    pub median_matches: usize,
    /// Tracks of details in the final fit; 0 when the spin comes from the pairs alone (sphere model).
    pub tracks_used: usize,
}

/// Mean angular velocity = total rotation / total time, so the error a frame puts into the two pairs
/// it belongs to cancels. Error bars from the scatter of the pairs around that mean, taken as
/// independent: a shared frame makes two pairs err in opposite directions, so this errs on the safe
/// side. (Batch means were tried: with ten pairs, three batches gave error bars ten times too small.)
/// ponytail: steady spin about a fixed axis (no tumbling); the error bars leave out systematic errors.
pub fn estimate_spin(pairs: &[PairRotation]) -> Option<SpinEstimate> {
    let time: f64 = pairs.iter().map(|p| p.dt).sum();
    if pairs.len() < MIN_PAIRS || time <= 0.0 {
        return None;
    }
    let omega = pairs.iter().map(|p| p.rotvec).sum::<Vector3<f64>>() / time;
    let n = pairs.len() as f64;
    let scatter: Matrix3<f64> = pairs
        .iter()
        .map(|p| p.rotvec - omega * p.dt)
        .map(|r| r * r.transpose())
        .sum();
    summarize(omega, scatter * n / ((n - 1.0) * time * time), pairs)
}

/// Period, axis and their error bars from a mean angular velocity (rad/s) and its covariance, with the
/// pairs of frames it rests on. None if the angular velocity is zero or there are no pairs.
pub fn summarize(omega: Vector3<f64>, omega_cov: Matrix3<f64>, pairs: &[PairRotation]) -> Option<SpinEstimate> {
    let rate = omega.norm();
    if rate <= 0.0 || pairs.is_empty() {
        return None;
    }
    let axis = omega / rate;
    let along = axis.dot(&(omega_cov * axis)); // variance of the rate
    let across = omega_cov.trace() - along; // variance of the axis direction, times rate²
    let period_s = TAU / rate;
    Some(SpinEstimate {
        omega,
        omega_cov,
        period_s,
        period_sigma_s: period_s * along.max(0.0).sqrt() / rate,
        axis,
        axis_sigma_deg: (across.max(0.0).sqrt() / rate).to_degrees(),
        pairs_used: pairs.len(),
        median_matches: median_matches(pairs),
        tracks_used: 0,
    })
}

fn median_matches(pairs: &[PairRotation]) -> usize {
    let mut m: Vec<usize> = pairs.iter().map(|p| p.matches).collect();
    m.sort_unstable();
    m[m.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_cam::testutil::Rng;

    #[test]
    fn recovers_period_and_axis_with_error_bars_that_cover_the_truth() {
        let mut rng = Rng(3);
        let (period, dt) = (1680.0, 15.0);
        let axis = Vector3::new(0.25, 0.45, 0.86).normalize();
        let omega = axis * TAU / period;
        // each frame carries its own error, shared by the two pairs it belongs to, plus noise of each pair
        let frame_err: Vec<Vector3<f64>> = (0..120).map(|_| 2e-3 * rng.gauss3()).collect();
        let pairs: Vec<PairRotation> = frame_err
            .windows(2)
            .map(|e| PairRotation { dt, rotvec: omega * dt + e[1] - e[0] + 5e-4 * rng.gauss3(), matches: 27 })
            .collect();
        let s = estimate_spin(&pairs).unwrap();
        let axis_err = s.axis.angle(&axis).to_degrees();
        assert!((s.period_s / period - 1.0).abs() < 0.01 && axis_err < 1.0, "{s:?}");
        assert!((s.period_s - period).abs() < 3.0 * s.period_sigma_s, "{s:?}");
        assert!(axis_err < 3.0 * s.axis_sigma_deg, "{axis_err} vs {s:?}");
        assert_eq!((s.pairs_used, s.median_matches), (119, 27));
    }

    #[test]
    fn needs_a_few_pairs() {
        let pair = PairRotation { dt: 1.0, rotvec: Vector3::new(0.0, 0.0, 0.01), matches: 10 };
        assert!(estimate_spin(&[pair; 2]).is_none());
        assert!(estimate_spin(&[pair; 3]).is_some());
    }
}
