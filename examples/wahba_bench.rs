//! The Wahba solvers of opao, all fed the same vectors: accuracy against noise, set against the Cramér–Rao
//! bound; the digits kept as the directions crowd into a narrow cone; turns up to half a turn; speed.
//! Prints JSON, which `simulation/bench.py` plots.
//! Run: cargo run --release --example wahba_bench

use std::f64::consts::TAU;
use std::hint::black_box;
use std::time::Instant;

use nalgebra::{Matrix3, Quaternion, Rotation3, Unit, UnitQuaternion, Vector3};
use opao::core_cam::wahba::{SOLVERS, Solve, quest_unrotated};

const TRIALS: usize = 1000;
const NOISE_RAD: [f64; 6] = [1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1];
const NOISE_VECTORS: usize = 20;
const CONE_DEG: [f64; 9] = [90.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01];
const CONE_VECTORS: usize = 20;
const TURN_DEG: [f64; 9] = [0.0, 90.0, 150.0, 170.0, 179.0, 179.9, 179.99, 179.999, 180.0];
const TURN_VECTORS: usize = 10;
const SPEED_VECTORS: [usize; 4] = [8, 32, 128, 512];
const SPEED_WORK: usize = 2_000_000; // calls × vectors, per solver and size
const SPEED_PROBLEMS: usize = 64;

/// Directions a_i and b_i of one problem.
type Problem = (Vec<Vector3<f64>>, Vec<Vector3<f64>>);

fn main() {
    let mut rng = Rng(2026);
    let with_unrotated: Vec<(&str, Solve)> =
        SOLVERS.into_iter().chain([("quest-unrotated", quest_unrotated as Solve)]).collect();
    let noise = noise(&mut rng);
    let cone = worst(&mut rng, &SOLVERS, &CONE_DEG, |rng, deg| {
        (rng.rotation(), (0..CONE_VECTORS).map(|_| rng.in_cone(deg.to_radians())).collect())
    });
    let turn = worst(&mut rng, &with_unrotated, &TURN_DEG, |rng, deg| {
        let axis = Unit::new_normalize(rng.gauss3());
        (Rotation3::from_axis_angle(&axis, deg.to_radians()).into_inner(), (0..TURN_VECTORS).map(|_| rng.unit()).collect())
    });
    let speed = speed(&mut rng);
    println!(
        "{{\n\"noise\": {noise},\n\"cone\": {},\n\"turn\": {},\n\"speed\": {}\n}}",
        table("half_angle_deg", &CONE_DEG, &names(&SOLVERS), &cone),
        table("turn_deg", &TURN_DEG, &names(&with_unrotated), &turn),
        table("vectors", &SPEED_VECTORS.map(|n| n as f64), &names(&SOLVERS), &speed),
    );
}

/// RMS error (deg) of each solver against the noise on the directions, and the Cramér–Rao bound: no unbiased
/// estimator does better than σ² tr((Σ I − b bᵀ)⁻¹).
fn noise(rng: &mut Rng) -> String {
    let rows: Vec<Vec<f64>> = NOISE_RAD
        .iter()
        .map(|&sigma| {
            let mut squares = vec![0.0; SOLVERS.len() + 1]; // the last: the bound
            for _ in 0..TRIALS {
                let r = rng.rotation();
                let a: Vec<Vector3<f64>> = (0..NOISE_VECTORS).map(|_| rng.unit()).collect();
                let b: Vec<Vector3<f64>> = a.iter().map(|v| (r * v + sigma * rng.gauss3()).normalize()).collect();
                for (square, (_, solve)) in squares.iter_mut().zip(SOLVERS) {
                    *square += gap_deg(solve(&a, &b), &r).powi(2);
                }
                let information: Matrix3<f64> = a.iter().map(|v| Matrix3::identity() - (r * v) * (r * v).transpose()).sum();
                squares[SOLVERS.len()] +=
                    sigma.to_degrees().powi(2) * information.try_inverse().map_or(f64::INFINITY, |p| p.trace());
            }
            squares.iter().map(|s| (s / TRIALS as f64).sqrt()).collect()
        })
        .collect();
    let mut columns = names(&SOLVERS);
    columns.push("cramer-rao");
    table("sigma_rad", &NOISE_RAD, &columns, &rows)
}

/// Worst error (deg) of each solver, without noise, over TRIALS / 5 problems drawn by `draw` for each x.
fn worst(
    rng: &mut Rng,
    solvers: &[(&str, Solve)],
    xs: &[f64],
    draw: impl Fn(&mut Rng, f64) -> (Matrix3<f64>, Vec<Vector3<f64>>),
) -> Vec<Vec<f64>> {
    xs.iter()
        .map(|&x| {
            let mut worst = vec![0.0_f64; solvers.len()];
            for _ in 0..TRIALS / 5 {
                let (r, a) = draw(rng, x);
                let b: Vec<Vector3<f64>> = a.iter().map(|v| r * v).collect();
                for (w, (_, solve)) in worst.iter_mut().zip(solvers) {
                    *w = w.max(gap_deg(solve(&a, &b), &r));
                }
            }
            worst
        })
        .collect()
}

/// Nanoseconds per call of each solver, for each number of vectors (noisy problems, taken in turn).
fn speed(rng: &mut Rng) -> Vec<Vec<f64>> {
    SPEED_VECTORS
        .iter()
        .map(|&n| {
            let problems: Vec<Problem> = (0..SPEED_PROBLEMS)
                .map(|_| {
                    let r = rng.rotation();
                    let a: Vec<Vector3<f64>> = (0..n).map(|_| rng.unit()).collect();
                    let b = a.iter().map(|v| (r * v + 1e-3 * rng.gauss3()).normalize()).collect();
                    (a, b)
                })
                .collect();
            let calls = SPEED_WORK / n;
            SOLVERS
                .iter()
                .map(|(_, solve)| {
                    problems.iter().for_each(|(a, b)| {
                        black_box(solve(a, b)); // warm up
                    });
                    let start = Instant::now();
                    for k in 0..calls {
                        let (a, b) = &problems[k % SPEED_PROBLEMS];
                        black_box(solve(black_box(a), black_box(b)));
                    }
                    start.elapsed().as_nanos() as f64 / calls as f64
                })
                .collect()
        })
        .collect()
}

/// Angle (deg) between the estimate and the truth, precise for tiny angles too: ‖R1 − R2‖ = 2√2 sin(θ/2).
/// No estimate counts as half a turn.
fn gap_deg(estimate: Option<Matrix3<f64>>, truth: &Matrix3<f64>) -> f64 {
    estimate.map_or(180.0, |r| (2.0 * ((r - truth).norm() / 8f64.sqrt()).min(1.0).asin()).to_degrees())
}

fn names<'a>(solvers: &[(&'a str, Solve)]) -> Vec<&'a str> {
    solvers.iter().map(|(name, _)| *name).collect()
}

/// {"<x>": [x, ...], "values": {"<column>": [one value per x], ...}}; null for what is not a number.
fn table(x_name: &str, xs: &[f64], columns: &[&str], rows: &[Vec<f64>]) -> String {
    let list = |v: &[f64]| {
        v.iter().map(|x| if x.is_finite() { format!("{x:e}") } else { "null".into() }).collect::<Vec<_>>().join(", ")
    };
    let values: Vec<String> = columns
        .iter()
        .enumerate()
        .map(|(k, name)| format!("\"{name}\": [{}]", list(&rows.iter().map(|row| row[k]).collect::<Vec<_>>())))
        .collect();
    format!("{{\"{x_name}\": [{}], \"values\": {{{}}}}}", list(xs), values.join(", "))
}

/// xorshift64*, as in the tests: the same draws on every run.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * (1.0 - u).ln()).sqrt() * (TAU * v).cos()
    }

    fn gauss3(&mut self) -> Vector3<f64> {
        Vector3::new(self.normal(), self.normal(), self.normal())
    }

    fn unit(&mut self) -> Vector3<f64> {
        self.gauss3().normalize()
    }

    /// Uniform rotation: from a uniform unit quaternion.
    fn rotation(&mut self) -> Matrix3<f64> {
        let q = Quaternion::new(self.normal(), self.normal(), self.normal(), self.normal());
        UnitQuaternion::from_quaternion(q).to_rotation_matrix().into_inner()
    }

    /// Uniform direction within `half_angle` (rad) of z.
    fn in_cone(&mut self, half_angle: f64) -> Vector3<f64> {
        let drop = self.uniform() * 2.0 * (half_angle / 2.0).sin().powi(2); // 1 − z, uniform up to 1 − cos
        let (r, phi) = ((drop * (2.0 - drop)).sqrt(), TAU * self.uniform());
        Vector3::new(r * phi.cos(), r * phi.sin(), 1.0 - drop)
    }
}
