//! Wahba's problem (1965): the rotation R that best turns directions a_i into b_i, minimising
//! Σ |b_i − R a_i|². Every attitude sensor solves it (star trackers, sun sensors); here it gives the turn
//! of the body between two frames. Seven solvers, fed the same vectors by `examples/wahba_bench.rs`:
//!
//! - TRIAD (Black 1964): two vectors build a frame on each side. Not optimal.
//! - SVD (Markley 1988), with the hand-written one-sided Jacobi SVD of `lib.rs`, or with nalgebra's.
//! - q-method (Davenport 1968): eigenvector of a 4×4 symmetric matrix K.
//! - QUEST (Shuster & Oh 1981): the largest eigenvalue of K by Newton's method, the quaternion in closed form.
//! - QUEST certified in Lean 4 (`lean/`): the same quaternion, as a column of an adjugate, with conditions
//!   proven in Lean 4 that spare it the change of frame and most of Newton's steps.
//! - FOAM (Markley 1993): the same eigenvalue, then the rotation matrix in closed form.
//!
//! All but TRIAD reach the same optimum (the certified QUEST to within a factor 1 + 10⁻⁹ of the least loss,
//! when its certificate holds); they differ in speed, and in the digits they keep when the problem is
//! ill-conditioned.

use nalgebra::{Matrix3, Matrix4, Vector3, Vector4};

/// A solver: unit directions a_i, b_i (equal weights) -> R. None if the answer is not a number, as when
/// the vectors do not pin a rotation down.
pub type Solve = fn(&[Vector3<f64>], &[Vector3<f64>]) -> Option<Matrix3<f64>>;

/// Every solver, by the name the command line and the bench give it. The first is the default.
pub const SOLVERS: [(&str, Solve); 7] = [
    ("svd-jacobi", svd_jacobi),
    ("svd-nalgebra", svd_nalgebra),
    ("q-method", q_method),
    ("quest", quest),
    ("quest-lean", quest_lean),
    ("foam", foam),
    ("triad", triad),
];

const NEWTON_STEPS: usize = 50;
const QUEST_MIN_COS: f64 = 0.1; // |cos(turn / 2)| under this, within ~11° of a half turn: QUEST changes frame
/// Shuster's sequential rotations, by their diagonals: no turn, then half turns about x, y and z.
const FLIPS: [[f64; 3]; 4] = [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]];
/// The excess of loss the certified QUEST accepts: its answer's loss is at most (1 + CERTIFIED_EXCESS) times
/// the least. For n unit vectors that leaves its attitude about √(2n · CERTIFIED_EXCESS) standard deviations
/// from the optimum: a thousandth for 500 vectors.
const CERTIFIED_EXCESS: f64 = 1e-9;

/// TRIAD (Black 1964): the first vector, and its cross product with the second, build an orthonormal frame
/// on each side; R turns one frame into the other. The second vector is the one farthest in direction from
/// the first. Not optimal: it uses two vectors out of n, and trusts the first most.
pub fn triad(a: &[Vector3<f64>], b: &[Vector3<f64>]) -> Option<Matrix3<f64>> {
    let spread = |k: &usize| a[0].cross(&a[*k]).norm_squared();
    let second = (1..a.len().min(b.len())).max_by(|i, j| spread(i).total_cmp(&spread(j)))?;
    let frame = |v: &[Vector3<f64>]| {
        let (t1, t2) = (v[0].normalize(), v[0].cross(&v[second]).normalize());
        Matrix3::from_columns(&[t1, t2, t1.cross(&t2)])
    };
    finite(frame(b) * frame(a).transpose())
}

/// SVD method (Markley 1988), with the hand-written one-sided Jacobi SVD of `lib.rs`.
pub fn svd_jacobi(a: &[Vector3<f64>], b: &[Vector3<f64>]) -> Option<Matrix3<f64>> {
    let (u, sigma, v) = crate::svd(&profile(a, b));
    from_svd(&u, &sigma, &v.transpose())
}

/// SVD method, with nalgebra's SVD (Golub–Kahan bidiagonalisation, then implicit QR steps).
pub fn svd_nalgebra(a: &[Vector3<f64>], b: &[Vector3<f64>]) -> Option<Matrix3<f64>> {
    let svd = profile(a, b).svd(true, true);
    from_svd(&svd.u?, &svd.singular_values, &svd.v_t?)
}

/// Davenport's q-method (1968): the best quaternion is the eigenvector of K for its largest eigenvalue
/// (nalgebra's symmetric eigensolver).
pub fn q_method(a: &[Vector3<f64>], b: &[Vector3<f64>]) -> Option<Matrix3<f64>> {
    let eigen = davenport(&profile(a, b)).symmetric_eigen();
    let q = eigen.eigenvectors.column(eigen.eigenvalues.imax());
    finite(attitude(&Vector3::new(q[0], q[1], q[2]), q[3]))
}

/// QUEST (Shuster & Oh 1981), the flight classic: λ_max by Newton's method, then the quaternion in Shuster's
/// closed form. That form breaks down near a half turn: the reference vectors are then first turned half a
/// turn about x, y or z (Shuster's sequential rotations), and that turn is taken back out of the answer.
pub fn quest(a: &[Vector3<f64>], b: &[Vector3<f64>]) -> Option<Matrix3<f64>> {
    let m = profile(a, b);
    let (lambda, slope) = lambda_max(&m, a.len() as f64);
    // Shuster's γ is ψ'(λ_max) cos²(turn / 2): near a half turn it drowns in rounding, and so does x
    flips()
        .find_map(|flip| {
            let (v, s) = quest_quaternion(&(m * flip), lambda);
            (s > QUEST_MIN_COS.powi(2) * slope).then(|| attitude(&v, s) * flip)
        })
        .and_then(finite)
}

/// QUEST without the sequential rotations, for the bench: to show what they are for.
pub fn quest_unrotated(a: &[Vector3<f64>], b: &[Vector3<f64>]) -> Option<Matrix3<f64>> {
    let m = profile(a, b);
    let (v, s) = quest_quaternion(&m, lambda_max(&m, a.len() as f64).0);
    finite(attitude(&v, s))
}

/// QUEST rebuilt on conditions proven in Lean 4 (`lean/Wahba/Certified.lean`), to do less work:
/// - the quaternion is a column of adj(λ − K). Its four columns are the quaternions QUEST finds in Shuster's
///   four frames, already brought back to this one: no half turn to compose. Their diagonal entries add up
///   to ψ'(λ), so one reaches ψ'(λ)/4, which makes it a rotation: the column tried first, where K's diagonal
///   is largest, nearly always does, and the last one tried needs no test;
/// - Newton's method stops after one step when a certificate, checked there, proves the loss within a factor
///   1 + `CERTIFIED_EXCESS` of the least: it does for noise up to ~10⁻² rad. Otherwise Newton goes on to
///   λ_max, where the column gives the best rotation.
pub fn quest_lean(a: &[Vector3<f64>], b: &[Vector3<f64>]) -> Option<Matrix3<f64>> {
    let (m, n) = (profile(a, b), a.len() as f64);
    let psi = psi(&m);
    let (value, slope) = psi(n);
    let lambda = n - value / slope; // one Newton step, still above every root of ψ (Lean: `root_le`)
    let (value, slope) = psi(lambda);
    let (j, q) = adjugate_quaternion(&m, lambda, slope);
    let q2 = q.norm_squared();
    // the hypotheses of `certified_minimises`, with Σ (|a|² + |b|²) / 2 = n for unit vectors
    let certified = lambda * lambda >= m.norm_squared()
        && slope > 0.0
        && q[j] > 0.0
        && value * (slope * q[j] - q2) <= CERTIFIED_EXCESS * q2 * (slope * (n - lambda) + value);
    let q = if certified {
        q
    } else {
        let (lambda, slope) = lambda_max(&m, lambda);
        adjugate_quaternion(&m, lambda, slope).1
    };
    finite(attitude(&q.xyz(), q.w))
}

/// Of the columns of adj(λ − K), the first whose diagonal entry reaches ψ'(λ)/4, trying first where K's
/// diagonal is largest (for B = R, the largest component of the quaternion). The four diagonal entries add
/// up to ψ'(λ), so the last column tried needs no test (Lean: `column_last`). -> (its index, the column).
fn adjugate_quaternion(m: &Matrix3<f64>, lambda: f64, slope: f64) -> (usize, Vector4<f64>) {
    let (k, norm2, det) = (davenport(m), m.norm_squared(), m.determinant());
    let first = k.diagonal().imax();
    let order = [first, (first + 1) % 4, (first + 2) % 4, (first + 3) % 4];
    let column = |j| adjugate_column(&k, norm2, det, j, lambda);
    order[..3]
        .iter()
        .map(|&j| (j, column(j)))
        .find(|(j, c)| c[*j] >= slope / 4.0)
        .unwrap_or_else(|| (order[3], column(order[3])))
}

/// Column j of adj(λ − K), by Cayley–Hamilton (tr K = 0, ψ(λ) = λ⁴ − 2‖B‖²λ² − 8λ det B + …):
/// adj(λ − K) = λ³ + λ² K + λ (K² − 2‖B‖²) + K³ − 2‖B‖² K − 8 det B, so with kᵢ = Kⁱ e_j the column is
/// (λ² − 2‖B‖²) k₁ + λ k₂ + k₃ + (λ³ − 2‖B‖² λ − 8 det B) e_j. The products by K need no λ: they run while
/// Newton's step does.
fn adjugate_column(k: &Matrix4<f64>, norm2: f64, det: f64, j: usize, lambda: f64) -> Vector4<f64> {
    let (e, k1) = (Vector4::ith(j, 1.0), k.column(j).into_owned());
    let k2 = k * k1;
    let a = lambda * lambda - 2.0 * norm2;
    a * k1 + lambda * k2 + k * k2 + (lambda * a - 8.0 * det) * e
}

fn flips() -> impl Iterator<Item = Matrix3<f64>> {
    FLIPS.into_iter().map(|d| Matrix3::from_diagonal(&Vector3::from(d)))
}

/// FOAM (Markley 1993): λ_max by Newton's method as for QUEST, then the rotation matrix itself in closed
/// form, from B, its adjugate and B Bᵀ B. No quaternion, so nothing special happens at a half turn.
pub fn foam(a: &[Vector3<f64>], b: &[Vector3<f64>]) -> Option<Matrix3<f64>> {
    let m = profile(a, b);
    let (lambda, _) = lambda_max(&m, a.len() as f64);
    let (norm2, det) = (m.norm_squared(), m.determinant());
    let kappa = (lambda * lambda - norm2) / 2.0;
    finite(((kappa + norm2) * m + lambda * cofactors(&m) - m * m.transpose() * m) / (kappa * lambda - det))
}

/// The attitude profile matrix B = Σ b aᵀ: all that the optimal solvers need to know of the vectors.
fn profile(a: &[Vector3<f64>], b: &[Vector3<f64>]) -> Matrix3<f64> {
    a.iter().zip(b).map(|(a, b)| b * a.transpose()).sum()
}

/// R = U diag(1, 1, ±1) Vᵀ: the sign goes on the smallest singular value, wherever the SVD put it, so that
/// R is a rotation, never a mirror.
fn from_svd(u: &Matrix3<f64>, sigma: &Vector3<f64>, v_t: &Matrix3<f64>) -> Option<Matrix3<f64>> {
    let (smallest, sign) = (sigma.imin(), (u.determinant() * v_t.determinant()).signum());
    finite(u * Matrix3::from_diagonal(&Vector3::from_fn(|k, _| if k == smallest { sign } else { 1.0 })) * v_t)
}

/// Davenport's K, for q = (vector part, scalar part): qᵀ K q = tr(R(q) Bᵀ), the quantity to maximise.
fn davenport(m: &Matrix3<f64>) -> Matrix4<f64> {
    let (s, sigma, z) = (m + m.transpose(), m.trace(), axial(m));
    Matrix4::from_fn(|i, j| match (i, j) {
        (3, 3) => sigma,
        (3, _) => z[j],
        (_, 3) => z[i],
        _ if i == j => s[(i, j)] - sigma,
        _ => s[(i, j)],
    })
}

/// z = (B₂₃ − B₃₂, B₃₁ − B₁₃, B₁₂ − B₂₁) = Σ b × a.
fn axial(m: &Matrix3<f64>) -> Vector3<f64> {
    Vector3::new(m[(1, 2)] - m[(2, 1)], m[(2, 0)] - m[(0, 2)], m[(0, 1)] - m[(1, 0)])
}

/// Markley's form of the characteristic polynomial of K, ψ(λ) = (λ² − ‖B‖²)² − 8λ det B − 4‖adj B‖²:
/// λ -> (ψ(λ), ψ'(λ)).
fn psi(m: &Matrix3<f64>) -> impl Fn(f64) -> (f64, f64) {
    let (norm2, det, adj2) = (m.norm_squared(), m.determinant(), cofactors(m).norm_squared());
    move |lambda| {
        let k = lambda * lambda - norm2;
        (k * k - 8.0 * lambda * det - 4.0 * adj2, 4.0 * lambda * k - 8.0 * det)
    }
}

/// λ_max, the largest eigenvalue of K, and the slope ψ'(λ_max), by Newton's method on ψ. From λ0 = n, the
/// answer for perfect data and above it otherwise, the steps go down to it without overshooting: all roots
/// are real.
fn lambda_max(m: &Matrix3<f64>, lambda0: f64) -> (f64, f64) {
    let psi = psi(m);
    let mut lambda = lambda0;
    for _ in 0..NEWTON_STEPS {
        let (value, slope) = psi(lambda);
        let step = value / slope;
        lambda -= step;
        if step.abs() <= f64::EPSILON * lambda0 {
            break;
        }
    }
    (lambda, psi(lambda).1)
}

/// Shuster's closed form of the best quaternion (not normalised), given λ_max.
fn quest_quaternion(m: &Matrix3<f64>, lambda: f64) -> (Vector3<f64>, f64) {
    let (s, sigma) = (m + m.transpose(), m.trace());
    let alpha = lambda * lambda - sigma * sigma + cofactors(&s).trace();
    let gamma = (lambda + sigma) * alpha - s.determinant();
    ((alpha * Matrix3::identity() + (lambda - sigma) * s + s * s) * axial(m), gamma)
}

/// The rotation of quaternion (v, s) in the convention of Davenport's K, R = (s² − |v|²) I + 2 v vᵀ − 2 s [v]×,
/// divided by |q|² so that q need not be normalised.
fn attitude(v: &Vector3<f64>, s: f64) -> Matrix3<f64> {
    let v2 = v.norm_squared();
    ((s * s - v2) * Matrix3::identity() + 2.0 * v * v.transpose() - 2.0 * s * v.cross_matrix()) / (v2 + s * s)
}

/// The cofactor matrix (the adjugate, transposed): its columns are cross products of the columns of m.
fn cofactors(m: &Matrix3<f64>) -> Matrix3<f64> {
    let c = |k: usize| m.column(k).into_owned();
    Matrix3::from_columns(&[c(1).cross(&c(2)), c(2).cross(&c(0)), c(0).cross(&c(1))])
}

fn finite(r: Matrix3<f64>) -> Option<Matrix3<f64>> {
    r.iter().all(|x| x.is_finite()).then_some(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_cam::testutil::Rng;
    use nalgebra::{Rotation3, Unit};
    use std::f64::consts::PI;

    /// The identities proven in `lean/`, on the Rust formulas, for any B and any λ: column j of adj(λ − K)
    /// solves (λ − K) c = ψ(λ) e_j, the diagonal of adj(λ − K) adds up to ψ'(λ), its last column is Shuster's
    /// (x, γ), and the γ of the four sequential rotations add up to ψ'(λ) too.
    #[test]
    fn quest_keeps_the_identities_proven_in_lean() {
        let mut rng = Rng(3);
        for _ in 0..100 {
            let m = Matrix3::from_columns(&[rng.gauss3(), rng.gauss3(), rng.gauss3()]);
            let lambda = 3.0 * rng.gauss3().x;
            let (value, slope) = psi(&m)(lambda);
            let shifted = lambda * Matrix4::identity() - davenport(&m);
            let column = |j| adjugate_column(&davenport(&m), m.norm_squared(), m.determinant(), j, lambda);
            let columns: Vec<Vector4<f64>> = (0..4).map(column).collect();
            for (j, c) in columns.iter().enumerate() {
                let kernel = shifted * c - value * Vector4::ith(j, 1.0);
                assert!(kernel.norm() < 1e-9, "column {j}: {kernel}");
            }
            let trace: f64 = columns.iter().enumerate().map(|(j, c)| c[j]).sum();
            assert!((trace - slope).abs() < 1e-9, "Σ diagonal = {trace}, ψ' = {slope}");
            let (x, gamma) = quest_quaternion(&m, lambda);
            assert!((x.push(gamma) - columns[3]).norm() < 1e-9, "Shuster's (x, γ) against {}", columns[3]);
            let sum: f64 = flips().map(|flip| quest_quaternion(&(m * flip), lambda).1).sum();
            assert!((sum - slope).abs() < 1e-9, "Σγ = {sum}, ψ' = {slope}");
        }
    }

    fn is_rotation(r: &Matrix3<f64>) -> bool {
        (r.determinant() - 1.0).abs() < 1e-9 && (r.transpose() * r - Matrix3::identity()).norm() < 1e-9
    }

    /// From perfect data every solver finds the rotation, up to and including half a turn.
    #[test]
    fn every_solver_recovers_turns_up_to_half_a_turn() {
        let mut rng = Rng(1);
        let a: Vec<Vector3<f64>> = (0..12).map(|_| rng.unit()).collect();
        for (k, turn) in [0.0, 1e-3, 0.5, 2.0, 3.0, PI - 1e-6, PI, PI, PI, PI, PI].into_iter().enumerate() {
            let axis = if k == 6 { Vector3::x_axis() } else { Unit::new_normalize(rng.gauss3()) };
            let r = Rotation3::from_axis_angle(&axis, turn).into_inner();
            let b: Vec<Vector3<f64>> = a.iter().map(|v| r * v).collect();
            for (name, solve) in SOLVERS {
                let err = (solve(&a, &b).unwrap() - r).norm();
                assert!(err < 1e-9, "{name}, turn of {turn} rad: {err:e}");
            }
        }
    }

    /// Without its sequential rotations, QUEST loses a half turn.
    #[test]
    fn quest_needs_its_sequential_rotations_at_half_a_turn() {
        let mut rng = Rng(2);
        let a: Vec<Vector3<f64>> = (0..12).map(|_| rng.unit()).collect();
        let r = Rotation3::from_axis_angle(&Vector3::x_axis(), PI).into_inner();
        let b: Vec<Vector3<f64>> = a.iter().map(|v| r * v).collect();
        assert!(quest_unrotated(&a, &b).is_none_or(|est| (est - r).norm() > 0.1));
        assert!((quest(&a, &b).unwrap() - r).norm() < 1e-9);
    }

    /// With noise the optimal solvers agree to rounding and stay rotations, even for mirrored data (whose
    /// best orthogonal matrix is a reflection); the certified QUEST, which may stop Newton early, is held to
    /// the bound it certifies; TRIAD, with two vectors only, does worse.
    #[test]
    fn optimal_solvers_agree_and_beat_triad() {
        let mut rng = Rng(7);
        let r = Rotation3::from_scaled_axis(Vector3::new(0.3, -1.1, 0.4)).into_inner();
        let a: Vec<Vector3<f64>> = (0..30).map(|_| rng.unit()).collect();
        let noisy: Vec<Vec<Vector3<f64>>> =
            (0..50).map(|_| a.iter().map(|v| (r * v + 0.01 * rng.gauss3()).normalize()).collect()).collect();
        let mirrored: Vec<Vector3<f64>> = a.iter().map(|v| Vector3::new(v.x, v.y, -v.z)).collect();
        let loss = |b: &[Vector3<f64>], est: &Matrix3<f64>| -> f64 {
            a.iter().zip(b).map(|(a, b)| (b - est * a).norm_squared()).sum()
        };
        for b in noisy.iter().take(5).chain([&mirrored]) {
            let best = svd_nalgebra(&a, b).unwrap();
            for (name, solve) in SOLVERS {
                let est = solve(&a, b).unwrap();
                assert!(is_rotation(&est), "{name}: {est}");
                let (gap, excess) = ((est - best).norm(), loss(b, &est) / loss(b, &best) - 1.0);
                match name {
                    "triad" => {}
                    "quest-lean" => assert!(excess < CERTIFIED_EXCESS + 1e-12, "{name}: excess {excess:e}"),
                    _ => assert!(gap < 1e-9, "{name}: {gap:e}"),
                }
            }
        }
        let rms = |solve: Solve| {
            (noisy.iter().map(|b| (solve(&a, b).unwrap() - r).norm_squared()).sum::<f64>() / 50.0).sqrt()
        };
        assert!(rms(triad) > 1.5 * rms(svd_jacobi), "{} vs {}", rms(triad), rms(svd_jacobi));
    }
}
