//! Spin from the tracks of surface details over many frames, whatever the body's shape.
//!
//! Orthographic camera, steady spin ω about the centre of mass. A detail at p (px from the centre, at
//! the time t_m of its middle sighting) is seen at time t at Π R(ω (t − t_m)) p + c, where Π keeps x
//! and y and c is the image of the centre. ω, c and every p are fitted together by Gauss-Newton; the
//! points are eliminated track by track (Schur complement), so the system solved stays 5 × 5.
//!
//! Why tracks rather than pairs: between two frames a detail moves by angle × depth, so a wrong depth
//! (the sphere's) gives a wrong angle. Along a track the motion curves, and the curvature gives the angle.

use std::iter::successors;

use nalgebra::{Cholesky, Matrix3, Matrix5, Rotation3, SMatrix, U5, Vector2, Vector3, Vector5};

const MIN_SIGHTINGS: usize = 3; // two sightings cannot tell the angle turned from the depth
const MIN_TRACKS: usize = 10;
const MAX_ITERATIONS: usize = 50;
const MAX_HALVINGS: i32 = 8; // of a Gauss-Newton step that would raise the cost
const CONVERGED: f64 = 1e-10; // relative decrease of the cost
const CENTROID_SIGMA_PX: f64 = 0.2; // first guess of the centroid noise, then measured on the misfits
const OUTLIER_FACTOR: f64 = 3.0;
const MIN_OUTLIER_GATE_PX: f64 = 0.5;
const ROBUST_ROUNDS: usize = 2;
const GAUGE_ONLY: f64 = 100.0; // the prior, this many times looser, for the error bars
const SMALL_ANGLE: f64 = 1e-8; // rad, below which the series of the left Jacobian stops at first order

/// A surface detail seen at times `t` (s) and image positions `uv` (px, x right, y up), with a first
/// guess `p0` of its position from the centre of mass (px) at its middle sighting.
#[derive(Clone, Debug)]
pub struct Track {
    pub t: Vec<f64>,
    pub uv: Vec<Vector2<f64>>,
    pub p0: Vector3<f64>,
}

/// Fitted spin (rad/s, camera frame), its covariance, the image of the centre (px), the point of each
/// track given (px from the centre, at its middle sighting; None for a track that did not carry the
/// fit), and how many tracks carried it.
#[derive(Clone, Debug)]
pub struct Fit {
    pub omega: Vector3<f64>,
    pub omega_cov: Matrix3<f64>,
    pub centre: Vector2<f64>,
    pub points: Vec<Option<Vector3<f64>>>,
    pub tracks_used: usize,
}

struct State {
    omega: Vector3<f64>,
    centre: Vector2<f64>,
    points: Vec<Vector3<f64>>,
}

/// What a track's point needs to follow an update of (ω, c): V⁻¹, W and its right-hand side; and the
/// pull of the track's misfits on (ω, c) once its point has followed (for the error bars).
struct Eliminated {
    v_inv: Matrix3<f64>,
    w: SMatrix<f64, 5, 3>,
    e: Vector3<f64>,
    score: Vector5<f64>,
}

/// Normal equations at a state, the points eliminated: cost (with the prior), sum of squared misfits,
/// and the reduced system on (ω, c).
struct Normal {
    cost: f64,
    misfit: f64,
    reduced: Matrix5<f64>,
    rhs: Vector5<f64>,
    local: Vec<Eliminated>,
}

/// Fits the tracks, from first guesses of the spin and of the image of the centre. Each p0 is also a
/// weak prior (`prior_px` across): it settles what the images cannot tell, how far along the spin axis
/// the centre lies. None if there are too few tracks or the fit breaks down.
pub fn fit(given: &[Track], omega0: Vector3<f64>, centre0: Vector2<f64>, prior_px: f64) -> Option<Fit> {
    let picked: Vec<usize> = (0..given.len())
        .filter(|&i| given[i].t.len() >= MIN_SIGHTINGS && given[i].uv.len() == given[i].t.len())
        .collect();
    let tracks: Vec<&Track> = picked.iter().map(|&i| &given[i]).collect();
    let longest = tracks.iter().map(|t| t.t.len()).max()?;
    if tracks.len() < MIN_TRACKS || prior_px.is_nan() || prior_px <= 0.0 {
        return None;
    }
    // the prior weighs (noise / prior_px)²: the centroid noise is re-measured after each solve
    let fit_on = |(s, sigma): (State, f64), used: &[Vec<bool>]| {
        let s = solve(&tracks, used, s, (sigma / prior_px).powi(2))?;
        let sigma = noise(&tracks, used, &s).unwrap_or(sigma);
        Some((s, sigma))
    };
    let all: Vec<Vec<bool>> = tracks.iter().map(|t| vec![true; t.t.len()]).collect();
    let first = State { omega: omega0, centre: centre0, points: tracks.iter().map(|t| t.p0).collect() };
    // ponytail: the first guess only has to hold over a few frames: the window around each track's
    // middle doubles up to whole tracks
    let widened = successors(Some(1), |h| Some(h * 2))
        .take_while(|&h| h < longest)
        .try_fold((first, CENTROID_SIGMA_PX), |fitted, half| fit_on(fitted, &within(&tracks, &all, half)))?;
    let (keep, (state, sigma)) = (0..ROBUST_ROUNDS).try_fold((all, widened), |(keep, fitted), _| {
        let keep = inliers(&tracks, &keep, &fitted.0);
        let fitted = fit_on(fitted, &keep)?;
        Some((keep, fitted))
    })?;
    // a detail's centroid errs alike all along its track (the shading around it drifts slowly): the error
    // bars come from the scatter of the tracks' pulls (cluster-robust "sandwich" covariance). They count the
    // prior only as far as it fixes the gauge: over a short arc the images barely tell the depths, and the
    // prior's shape is no truth
    let normal = normal_equations(&tracks, &keep, &state, (sigma / (GAUGE_ONLY * prior_px)).powi(2))?;
    let bread = inverse(&normal.reduced)?;
    let pulls: Matrix5<f64> = normal.local.iter().map(|l| l.score * l.score.transpose()).sum();
    let coords = 2 * keep.iter().flatten().filter(|&&k| k).count();
    let dof = coords.checked_sub(3 * tracks.len() + 5).filter(|&d| d > 0)?;
    let cov = bread * pulls * bread * (coords as f64 / dof as f64);
    let carried = |n: &usize| keep[*n].iter().filter(|&&k| k).count() >= MIN_SIGHTINGS;
    Some(Fit {
        omega: state.omega,
        omega_cov: cov.fixed_view::<3, 3>(0, 0).into_owned(),
        centre: state.centre,
        points: (0..given.len()).map(|i| picked.binary_search(&i).ok().filter(carried).map(|n| state.points[n])).collect(),
        tracks_used: (0..tracks.len()).filter(carried).count(),
    })
}

/// Gauss-Newton from `s` on the sightings `used`, halving any step that would raise the cost, until it
/// stops decreasing.
fn solve(tracks: &[&Track], used: &[Vec<bool>], s: State, weight: f64) -> Option<State> {
    let mut state = s;
    let mut normal = normal_equations(tracks, used, &state, weight)?;
    for _ in 0..MAX_ITERATIONS {
        let (dg, dp) = step(&normal)?;
        let better = (0..MAX_HALVINGS).map(|h| 0.5f64.powi(h)).find_map(|scale| {
            let next = state.moved(&dg, &dp, scale);
            let n = normal_equations(tracks, used, &next, weight)?;
            (n.cost < normal.cost).then_some((next, n))
        });
        let Some((next, n)) = better else { break };
        let converged = normal.cost - n.cost <= CONVERGED * normal.cost;
        (state, normal) = (next, n);
        if converged {
            break;
        }
    }
    Some(state)
}

/// Gauss-Newton update: (ω, c) from the reduced system, then each point.
fn step(n: &Normal) -> Option<(Vector5<f64>, Vec<Vector3<f64>>)> {
    let (ch, d) = scaled_cholesky(&n.reduced)?;
    let dg = ch.solve(&n.rhs.component_mul(&d)).component_mul(&d);
    let dp = n.local.iter().map(|l| l.v_inv * (l.e - l.w.transpose() * dg)).collect();
    Some((dg, dp))
}

impl State {
    fn moved(&self, dg: &Vector5<f64>, dp: &[Vector3<f64>], scale: f64) -> State {
        State {
            omega: self.omega + dg.fixed_rows::<3>(0) * scale,
            centre: self.centre + dg.fixed_rows::<2>(3) * scale,
            points: self.points.iter().zip(dp).map(|(p, d)| p + d * scale).collect(),
        }
    }
}

/// Least squares at `s` on the sightings `used`. Unknowns: ω (3), c (2), then each track's point (3).
fn normal_equations(tracks: &[&Track], used: &[Vec<bool>], s: &State, weight: f64) -> Option<Normal> {
    let mut n = Normal {
        cost: 0.0,
        misfit: 0.0,
        reduced: Matrix5::zeros(),
        rhs: Vector5::zeros(),
        local: Vec::with_capacity(tracks.len()),
    };
    for ((track, used), p) in tracks.iter().zip(used).zip(&s.points) {
        let off = p - track.p0;
        let (mut v, mut w) = (Matrix3::identity() * weight, SMatrix::<f64, 5, 3>::zeros());
        let (mut ar, mut br) = (Vector5::zeros(), Vector3::zeros()); // Aᵀ r and Bᵀ r over the track
        n.cost += weight * off.norm_squared();
        for k in (0..track.t.len()).filter(|&k| used[k]) {
            let (tau, rot, q, r) = predict(track, k, s, p);
            let d_omega = q.cross_matrix() * left_jacobian(&(s.omega * tau)) * -tau;
            let a = SMatrix::<f64, 2, 5>::from_fn(|i, j| if j < 3 { d_omega[(i, j)] } else { f64::from(j - 3 == i) });
            let b = rot.fixed_rows::<2>(0).into_owned();
            n.reduced += a.transpose() * a;
            v += b.transpose() * b;
            w += a.transpose() * b;
            ar += a.transpose() * r;
            br += b.transpose() * r;
            n.misfit += r.norm_squared();
        }
        let v_inv = v.try_inverse()?;
        let e = -(off * weight) - br;
        n.reduced -= w * v_inv * w.transpose();
        n.rhs -= ar + w * v_inv * e;
        n.local.push(Eliminated { v_inv, w, e, score: ar - w * v_inv * br });
    }
    n.cost += n.misfit;
    Some(n)
}

/// Sighting k of a track whose point is p: time from the middle sighting, rotation since then, where the
/// point is now, and the misfit to the sighting (px).
fn predict(track: &Track, k: usize, s: &State, p: &Vector3<f64>) -> (f64, Matrix3<f64>, Vector3<f64>, Vector2<f64>) {
    let tau = track.t[k] - track.t[track.t.len() / 2];
    let rot = Rotation3::from_scaled_axis(s.omega * tau).into_inner();
    let q = rot * p;
    (tau, rot, q, q.xy() + s.centre - track.uv[k])
}

/// Centroid noise (px per coordinate) from the misfits of the sightings `used` and the degrees of
/// freedom left. None if no freedom is left.
fn noise(tracks: &[&Track], used: &[Vec<bool>], s: &State) -> Option<f64> {
    let misfits: Vec<f64> = tracks
        .iter()
        .zip(used)
        .zip(&s.points)
        .flat_map(|((t, used), p)| {
            (0..t.t.len()).filter(move |&k| used[k]).map(move |k| predict(t, k, s, p).3.norm_squared())
        })
        .collect();
    let dof = (2 * misfits.len()).checked_sub(3 * tracks.len() + 5).filter(|&d| d > 0)?;
    Some((misfits.iter().sum::<f64>() / dof as f64).sqrt())
}

/// The sightings kept that lie within `half` sightings of their track's middle.
fn within(tracks: &[&Track], keep: &[Vec<bool>], half: usize) -> Vec<Vec<bool>> {
    tracks
        .iter()
        .zip(keep)
        .map(|(t, keep)| keep.iter().enumerate().map(|(k, &kept)| kept && k.abs_diff(t.t.len() / 2) <= half).collect())
        .collect()
}

/// The sightings kept whose misfit stays within OUTLIER_FACTOR × the RMS misfit (at least
/// MIN_OUTLIER_GATE_PX): wrong matches, or shadows taken for details, do not follow the spin.
fn inliers(tracks: &[&Track], keep: &[Vec<bool>], s: &State) -> Vec<Vec<bool>> {
    let misfits: Vec<Vec<f64>> = tracks
        .iter()
        .zip(&s.points)
        .map(|(t, p)| (0..t.t.len()).map(|k| predict(t, k, s, p).3.norm()).collect())
        .collect();
    let kept: Vec<f64> =
        misfits.iter().flatten().zip(keep.iter().flatten()).filter(|(_, k)| **k).map(|(m, _)| *m).collect();
    let rms = (kept.iter().map(|m| m * m).sum::<f64>() / kept.len().max(1) as f64).sqrt();
    let gate = (OUTLIER_FACTOR * rms).max(MIN_OUTLIER_GATE_PX);
    misfits.iter().zip(keep).map(|(m, k)| m.iter().zip(k).map(|(&m, &k)| k && m <= gate).collect()).collect()
}

/// Cholesky factor of m scaled to a unit diagonal (ω and c differ by orders of magnitude), and the scale.
fn scaled_cholesky(m: &Matrix5<f64>) -> Option<(Cholesky<f64, U5>, Vector5<f64>)> {
    if !m.diagonal().iter().all(|&x| x > 0.0) {
        return None;
    }
    let d = m.diagonal().map(|x| 1.0 / x.sqrt());
    Some((Matrix5::from_fn(|i, j| m[(i, j)] * d[i] * d[j]).cholesky()?, d))
}

fn inverse(m: &Matrix5<f64>) -> Option<Matrix5<f64>> {
    let (ch, d) = scaled_cholesky(m)?;
    let inv = ch.inverse();
    Some(Matrix5::from_fn(|i, j| inv[(i, j)] * d[i] * d[j]))
}

/// J such that R(φ + δ) ≈ R(J δ) R(φ), hence d(R(φ) x)/dφ = −[R(φ) x]× J: the left Jacobian of the
/// rotation group (Barfoot, State Estimation for Robotics, § 7.1.3).
fn left_jacobian(phi: &Vector3<f64>) -> Matrix3<f64> {
    let (theta, k) = (phi.norm(), phi.cross_matrix());
    if theta < SMALL_ANGLE {
        return Matrix3::identity() + k * 0.5;
    }
    Matrix3::identity() + k * ((1.0 - theta.cos()) / theta.powi(2)) + k * k * ((theta - theta.sin()) / theta.powi(3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_cam::testutil::Rng;
    use std::f64::consts::TAU;

    const PERIOD: f64 = 1680.0;
    const DT: f64 = 15.0;

    /// Details on an ellipsoid of 100 × 70 × 55 px spinning about its shortest axis, sighted while they
    /// face the camera, with 0.1 px of centroid noise. First guesses on a sphere of 80 px around (0, 0).
    fn ellipsoid_tracks(rng: &mut Rng, axis: Vector3<f64>, centre: Vector2<f64>) -> Vec<Track> {
        let semi = Vector3::new(100.0, 70.0, 55.0);
        let tip = Rotation3::rotation_between(&Vector3::z(), &axis).unwrap();
        (0..300)
            .filter_map(|_| {
                let u = rng.unit();
                let (body, normal) = (u.component_mul(&semi), u.component_div(&semi));
                let seen: Vec<(f64, Vector2<f64>)> = (0..40)
                    .map(|k| k as f64 * DT)
                    .map(|t| (t, Rotation3::from_scaled_axis(axis * TAU * t / PERIOD) * tip))
                    .filter(|(_, turn)| (turn * normal).normalize().z > 0.3)
                    .map(|(t, turn)| (t, (turn * body).xy() + centre + Vector2::new(rng.normal(), rng.normal()) * 0.1))
                    .collect();
                let at = seen.get(seen.len() / 2).filter(|_| seen.len() >= MIN_SIGHTINGS)?.1;
                Some(Track {
                    t: seen.iter().map(|s| s.0).collect(),
                    uv: seen.iter().map(|s| s.1).collect(),
                    p0: Vector3::new(at.x, at.y, (6400.0 - at.norm_squared()).max(0.0).sqrt()),
                })
            })
            .collect()
    }

    /// The second sighting replaced by a wrong match, 7 px away.
    fn mismatched(t: Track) -> Track {
        let uv = t.uv.iter().enumerate().map(|(k, &uv)| if k == 1 { uv + Vector2::new(6.0, -4.0) } else { uv }).collect();
        Track { uv, ..t }
    }

    #[test]
    fn recovers_the_spin_of_an_ellipsoid_from_sphere_first_guesses() {
        let axis = Vector3::new(0.5, 0.3, 0.81).normalize();
        let omega = axis * TAU / PERIOD;
        let tracks: Vec<Track> = ellipsoid_tracks(&mut Rng(5), axis, Vector2::new(3.0, -2.0))
            .into_iter()
            .enumerate()
            .map(|(n, t)| if n < 3 { mismatched(t) } else { t })
            .collect();
        let short = Track { t: tracks[3].t[..2].to_vec(), uv: tracks[3].uv[..2].to_vec(), ..tracks[3].clone() };
        let tracks = [vec![short], tracks].concat(); // too short to be fitted
        let omega0 = Rotation3::from_scaled_axis(Vector3::x() * 0.14) * omega * 1.1; // 8° and 10 % off
        let f = fit(&tracks, omega0, Vector2::zeros(), 40.0).unwrap();
        let (rate, err_deg) = (f.omega.norm(), f.omega.angle(&omega).to_degrees());
        let along = axis.dot(&(f.omega_cov * axis));
        let axis_sigma_deg = ((f.omega_cov.trace() - along).sqrt() / rate).to_degrees();
        assert!((rate / omega.norm() - 1.0).abs() < 0.003 && err_deg < 0.3, "{rate} {err_deg}° {f:?}");
        assert!((rate - omega.norm()).abs() < 3.0 * along.sqrt(), "{rate} vs {} ± {}", omega.norm(), along.sqrt());
        assert!(err_deg < 3.0 * axis_sigma_deg, "{err_deg}° vs {axis_sigma_deg}°");
        assert!(f.tracks_used > 100, "{}", f.tracks_used);
        // each point comes back with its own track, where the track's middle sighting is
        assert!(f.points.len() == tracks.len() && f.points[0].is_none());
        let placed: Vec<(&Track, Vector3<f64>)> =
            tracks.iter().zip(&f.points).skip(4).filter_map(|(t, p)| Some((t, (*p)?))).collect();
        assert!(placed.len() > 100, "{}", placed.len());
        assert!(placed.iter().all(|(t, p)| (p.xy() + f.centre - t.uv[t.t.len() / 2]).norm() < 1.0));
    }
}
