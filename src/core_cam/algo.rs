//! The pipeline, from images to spin.

use std::collections::HashMap;

use nalgebra::{Matrix3, Rotation3, Vector2, Vector3};

use super::attitude::{match_mutual, robust_wahba};
use super::bundle::{self, Fit, Track};
use super::features::{detect, to_sphere};
use super::image::Image;
use super::limb::{Limb, fit_limb};
use super::spin::{PairRotation, SpinEstimate, estimate_spin, summarize};
use super::wahba::Solve;

const FIRST_GATE: f64 = 0.09; // no prediction yet: a detail may have moved up to ~5°
const TRACK_GATE: f64 = 0.03; // after the predicted rotation: ~1.7°
const PRIOR_RADII: f64 = 0.5; // first guess of a detail's position, give or take half a radius: steadies the fit
const REMATCH_ROUNDS: usize = 2;
const REMATCH_GATE_PX: f64 = 2.0; // the fitted model sends a detail to within a pixel or so

/// Sightings of one detail, in time order: (observation, detail).
type Chain = Vec<(usize, usize)>;

/// A tracked detail where the final fit puts it: (track, observation, position), the position x right and
/// y up in the image (px), z towards the camera (px from the plane of the centre).
pub type Placed = (usize, usize, Vector3<f64>);

/// How far `estimate` goes. The bench runs each stage, to show what each one brings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// The rotations between successive frames, averaged: right only if the body is a sphere.
    Pairs,
    /// Then the fit of the tracks of the details: any shape.
    Tracks,
    /// Then the details matched again by the fitted model, and fitted again: the default.
    Rematch,
}

/// What one frame tells: its time (s), the limb, and the directions of its surface details from the
/// centre of the limb, in the camera frame, as if the body were the limb's sphere.
#[derive(Clone, Debug)]
pub struct Observation {
    pub t: f64,
    pub limb: Limb,
    pub dirs: Vec<Vector3<f64>>,
}

/// Rotation between observations `first` and `first + 1`, and the details matched between them
/// (index in the first, index in the second): all mutual matches, even those that stray from the
/// rotation, since on a body that is no sphere they may be right. The fit of the tracks sorts them out.
#[derive(Clone, Debug)]
pub struct Pair {
    pub first: usize,
    pub rotation: PairRotation,
    pub links: Vec<(usize, usize)>,
}

/// Image -> observation: limb, dark details, back-projection onto the sphere. None if no disk is found.
pub fn observe(t: f64, img: &Image) -> Option<Observation> {
    let img = img.normalised();
    let limb = fit_limb(&img)?;
    let dirs = detect(&img, &limb).into_iter().map(|p| to_sphere(p, &limb)).collect();
    Some(Observation { t, limb, dirs })
}

/// Observations in time order -> spin, with `solve` for the pairs of frames, up to `stage`. The pairs of
/// frames give a first estimate (sphere model). The details, followed from pair to pair, give one for any
/// shape (`tracks_used` > 0); the model fitted to them then matches the details again, more closely, and is
/// fitted again. If the tracks cannot be fitted, the first estimate is returned. None if too few pairs
/// could be matched.
pub fn estimate(observations: &[Observation], solve: Solve, stage: Stage) -> Option<SpinEstimate> {
    estimate_tracked(observations, solve, stage).map(|(spin, _)| spin)
}

/// `estimate`, with where its final fit puts each tracked detail in each frame that sighted it (none when
/// the spin comes from the pairs alone).
pub fn estimate_tracked(observations: &[Observation], solve: Solve, stage: Stage) -> Option<(SpinEstimate, Vec<Placed>)> {
    let pairs = pair_rotations(observations, solve);
    let rotations: Vec<PairRotation> = pairs.iter().map(|p| p.rotation).collect();
    let first = estimate_spin(&rotations)?;
    if stage == Stage::Pairs {
        return Some((first, Vec::new()));
    }
    let (centre, radius) = mean_limb(observations);
    let prior = PRIOR_RADII * radius;
    let rounds = if stage == Stage::Rematch { REMATCH_ROUNDS } else { 0 };
    let links: Vec<(usize, Vec<(usize, usize)>)> = pairs.iter().map(|p| (p.first, p.links.clone())).collect();
    // ponytail: a fixed number of rounds; until the links settle, if ever more are needed
    fit_tracks(observations, &links, first.omega, centre, prior)
        .map(|start| (0..rounds).fold(start, |fitted, _| rematched(observations, &fitted, prior).unwrap_or(fitted)))
        .and_then(|(chained, fit)| {
            let s = summarize(fit.omega, fit.omega_cov, &rotations)?;
            let shift = fit.centre.push(0.0);
            let details = placed(observations, &chained, &fit).into_iter().map(|(id, o, p)| (id, o, p + shift));
            Some((SpinEstimate { tracks_used: fit.tracks_used, ..s }, details.collect()))
        })
        .or(Some((first, Vec::new())))
}

/// Rotation between each pair of successive observations, by `solve`, with the details it matched. Steady spin:
/// the last rotation, scaled to the next time step, predicts the next one and narrows the matching
/// gate. A pair that fails is left out and the next one starts again without prediction.
pub fn pair_rotations(observations: &[Observation], solve: Solve) -> Vec<Pair> {
    observations
        .windows(2)
        .enumerate()
        .scan(None::<Vector3<f64>>, |omega, (first, w)| {
            let dt = w[1].t - w[0].t;
            let (r_pred, gate) = match *omega {
                Some(om) => (Rotation3::from_scaled_axis(om * dt).into_inner(), TRACK_GATE),
                None => (Matrix3::identity(), FIRST_GATE),
            };
            let pair = rotation_between(&w[0], &w[1], &r_pred, gate, solve)
                .map(|(rotation, links)| Pair { first, rotation, links });
            *omega = pair.as_ref().map(|p| p.rotation.rotvec / p.rotation.dt);
            Some(pair)
        })
        .flatten()
        .collect()
}

fn rotation_between(
    a: &Observation,
    b: &Observation,
    r_pred: &Matrix3<f64>,
    gate: f64,
    solve: Solve,
) -> Option<(PairRotation, Vec<(usize, usize)>)> {
    let dt = b.t - a.t;
    if dt <= 0.0 {
        return None;
    }
    let links = match_mutual(&a.dirs, &b.dirs, r_pred, gate);
    let from: Vec<Vector3<f64>> = links.iter().map(|&(i, _)| a.dirs[i]).collect();
    let to: Vec<Vector3<f64>> = links.iter().map(|&(_, j)| b.dirs[j]).collect();
    let (r, kept) = robust_wahba(&from, &to, solve)?;
    let rotvec = Rotation3::from_matrix_unchecked(r).scaled_axis();
    Some((PairRotation { dt, rotvec, matches: kept.len() }, links))
}

/// The details chained by `links` (observation, matches with the next one) into tracks, and fitted from
/// first guesses of the spin and of the image of the centre.
fn fit_tracks(
    observations: &[Observation],
    links: &[(usize, Vec<(usize, usize)>)],
    omega0: Vector3<f64>,
    centre0: Vector2<f64>,
    prior: f64,
) -> Option<(Vec<Chain>, Fit)> {
    let chained = chains(links);
    let tracks: Vec<Track> = chained.iter().map(|c| track(observations, c, centre0)).collect();
    Some((chained, bundle::fit(&tracks, omega0, centre0, prior)?))
}

/// The details matched again, frame to frame, where the fitted model sends them; then fitted again. The
/// first guesses of the depths stay on the limb's sphere: the prior on them must not follow the fit.
fn rematched(
    observations: &[Observation],
    (chained, fit): &(Vec<Chain>, Fit),
    prior: f64,
) -> Option<(Vec<Chain>, Fit)> {
    let surface = surface(observations, chained, fit);
    let links: Vec<(usize, Vec<(usize, usize)>)> = observations
        .windows(2)
        .zip(&surface)
        .enumerate()
        .map(|(k, (w, fitted))| (k, rematch(&w[0], &w[1], fitted, fit)))
        .collect();
    fit_tracks(observations, &links, fit.omega, fit.centre, prior)
}

/// Details matched between two observations where the fitted model sends those of the first, at their
/// depth on the fitted surface `fitted`: mutual nearest neighbours in the image, within REMATCH_GATE_PX.
fn rematch(a: &Observation, b: &Observation, fitted: &[Vector3<f64>], fit: &Fit) -> Vec<(usize, usize)> {
    let turn = Rotation3::from_scaled_axis(fit.omega * (b.t - a.t));
    let sent: Vec<Vector3<f64>> = (0..a.dirs.len())
        .map(|d| {
            let at = image_point(a, d) - fit.centre;
            (turn * Vector3::new(at.x, at.y, depth(a, d, fitted, at))).xy().push(0.0)
        })
        .collect();
    let seen: Vec<Vector3<f64>> = (0..b.dirs.len()).map(|d| (image_point(b, d) - fit.centre).push(0.0)).collect();
    match_mutual(&sent, &seen, &Matrix3::identity(), REMATCH_GATE_PX)
}

/// Where the fit puts each fitted detail in each observation that sighted it (px from the image of the
/// centre, camera frame).
fn placed(observations: &[Observation], chained: &[Chain], fit: &Fit) -> Vec<Placed> {
    chained
        .iter()
        .zip(&fit.points)
        .enumerate()
        .filter_map(|(id, (chain, p))| Some((id, chain, (*p)?)))
        .flat_map(|(id, chain, p)| {
            let t_mid = observations[chain[chain.len() / 2].0].t;
            let at = move |o: usize| Rotation3::from_scaled_axis(fit.omega * (observations[o].t - t_mid)) * p;
            chain.iter().map(move |&(o, _)| (id, o, at(o)))
        })
        .collect()
}

/// The fitted details of each observation (px from the image of the centre, camera frame).
fn surface(observations: &[Observation], chained: &[Chain], fit: &Fit) -> Vec<Vec<Vector3<f64>>> {
    let all = placed(observations, chained, fit);
    (0..observations.len()).map(|k| all.iter().filter(|(_, o, _)| *o == k).map(|(_, _, p)| *p).collect()).collect()
}

/// Depth (px, towards the camera) of detail d of an observation, `at` from the centre: that of the nearest
/// detail fitted in that observation, else the limb's sphere's.
fn depth(o: &Observation, d: usize, fitted: &[Vector3<f64>], at: Vector2<f64>) -> f64 {
    let gap = |p: &Vector3<f64>| (p.xy() - at).norm_squared();
    fitted.iter().min_by(|p, q| gap(p).total_cmp(&gap(q))).map_or(o.limb.r * o.dirs[d].z, |p| p.z)
}

/// Details followed from frame to frame through the links between successive observations, in time order.
fn chains(links: &[(usize, Vec<(usize, usize)>)]) -> Vec<Chain> {
    let mut chains: Vec<Chain> = Vec::new();
    let mut open: HashMap<(usize, usize), usize> = HashMap::new(); // latest sighting -> its chain
    for (first, matched) in links {
        for &(a, b) in matched {
            let id = *open.entry((*first, a)).or_insert_with(|| {
                chains.push(vec![(*first, a)]);
                chains.len() - 1
            });
            chains[id].push((first + 1, b));
            open.insert((first + 1, b), id);
        }
    }
    chains
}

/// A chain's track. The first guess of its point, at its middle sighting, is from `centre` in the image and
/// on that frame's limb sphere.
fn track(observations: &[Observation], chain: &[(usize, usize)], centre: Vector2<f64>) -> Track {
    let (o, d) = chain[chain.len() / 2];
    let at = image_point(&observations[o], d) - centre;
    Track {
        t: chain.iter().map(|&(o, _)| observations[o].t).collect(),
        uv: chain.iter().map(|&(o, d)| image_point(&observations[o], d)).collect(),
        p0: Vector3::new(at.x, at.y, observations[o].limb.r * observations[o].dirs[d].z),
    }
}

/// Mean centre of the limb (px, x right, y up) and mean radius.
fn mean_limb(observations: &[Observation]) -> (Vector2<f64>, f64) {
    let n = observations.len().max(1) as f64;
    let centre: Vector2<f64> = observations.iter().map(|o| centre_of(&o.limb)).sum();
    (centre / n, observations.iter().map(|o| o.limb.r).sum::<f64>() / n)
}

fn centre_of(limb: &Limb) -> Vector2<f64> {
    Vector2::new(limb.cj, -limb.ci)
}

/// Image position (px, x right, y up) of detail `d` of an observation: `to_sphere` undone.
fn image_point(o: &Observation, d: usize) -> Vector2<f64> {
    centre_of(&o.limb) + o.dirs[d].xy() * o.limb.r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_cam::testutil::Rng;
    use crate::core_cam::wahba::svd_jacobi;
    use std::f64::consts::TAU;

    const PERIOD: f64 = 1680.0;
    const DT: f64 = 15.0;
    const LIMB: Limb = Limb { ci: 128.0, cj: 128.0, r: 100.0 };

    /// Details on a sphere turning about `axis`, kept within 85 % of the limb (z > 0.53),
    /// with 10 % missed detections and centroid noise.
    fn observations(rng: &mut Rng, axis: Vector3<f64>, n: usize) -> Vec<Observation> {
        let spots: Vec<Vector3<f64>> = (0..140).map(|_| rng.unit()).collect();
        (0..n)
            .map(|k| {
                let t = k as f64 * DT;
                let turn = Rotation3::from_scaled_axis(axis * TAU * t / PERIOD);
                let dirs = spots
                    .iter()
                    .map(|s| turn * s)
                    .filter(|d| d.z > 0.53)
                    .filter_map(|d| if rng.uniform() > 0.1 { Some((d + 0.002 * rng.gauss3()).normalize()) } else { None })
                    .collect();
                Observation { t, limb: LIMB, dirs }
            })
            .collect()
    }

    fn check(s: &SpinEstimate, axis: &Vector3<f64>) {
        let axis_err = s.axis.angle(axis).to_degrees();
        assert!((s.period_s / PERIOD - 1.0).abs() < 0.005 && axis_err < 1.0, "{axis_err} {s:?}");
        assert!((s.period_s - PERIOD).abs() < 3.0 * s.period_sigma_s, "{s:?}");
        assert!(axis_err < 3.0 * s.axis_sigma_deg, "{axis_err} vs {s:?}");
        assert!(s.tracks_used > 50, "{s:?}");
    }

    #[test]
    fn recovers_the_spin_from_tracked_details() {
        let axis = Vector3::new(0.25, 0.45, 0.86).normalize();
        let obs = observations(&mut Rng(42), axis, 120);
        let (s, details) = estimate_tracked(&obs, svd_jacobi, Stage::Rematch).unwrap();
        check(&s, &axis);
        assert_eq!(s.pairs_used, 119);
        // each tracked detail is put where it was seen (centroid noise: 0.002 of the radius, 0.2 px)
        let seen = |(_, o, p): &&Placed| (0..obs[*o].dirs.len()).any(|d| (image_point(&obs[*o], d) - p.xy()).norm() < 1.0);
        let close = details.iter().filter(seen).count();
        assert!(details.len() > 1000 && close * 20 > details.len() * 19, "{close} of {}", details.len());
        assert_eq!(estimate(&obs, svd_jacobi, Stage::Pairs).unwrap().tracks_used, 0);
    }

    #[test]
    fn a_frame_without_details_costs_only_its_two_pairs() {
        let axis = Vector3::new(-0.6, 0.3, 0.74).normalize();
        let obs: Vec<Observation> = observations(&mut Rng(9), axis, 120)
            .into_iter()
            .enumerate()
            .map(|(k, o)| if k == 60 { Observation { dirs: Vec::new(), ..o } } else { o })
            .collect();
        let s = estimate(&obs, svd_jacobi, Stage::Rematch).unwrap();
        check(&s, &axis);
        assert_eq!(s.pairs_used, 117);
    }

    /// Two frames, 30 s apart, of a flattened ellipsoid (100 × 60 × 35 px) turning about a well tilted
    /// axis, without noise. The fitted model (here the truth) sends each detail onto itself, where the
    /// sphere's depth would miss many by more than the gate.
    #[test]
    fn the_fitted_model_matches_the_details_again() {
        let axis = Vector3::new(0.8, 0.3, 0.52).normalize();
        let omega = axis * TAU / PERIOD;
        let semi = Vector3::new(100.0, 60.0, 35.0);
        let mut rng = Rng(3);
        let body: Vec<(Vector3<f64>, Vector3<f64>)> =
            (0..300).map(|_| rng.unit()).map(|u| (u.component_mul(&semi), u.component_div(&semi))).collect();
        let sighted = |k: usize| -> Vec<(usize, Vector3<f64>)> {
            let turn = Rotation3::from_scaled_axis(omega * k as f64 * DT);
            let facing = |n: &Vector3<f64>| (turn * n).normalize().z > 0.3;
            body.iter().enumerate().filter(|(_, (_, n))| facing(n)).map(|(s, (p, _))| (s, turn * p)).collect()
        };
        let observation = |k: usize, seen: &[(usize, Vector3<f64>)]| {
            let on_sphere = |p: &Vector3<f64>| {
                let xy = p.xy() / LIMB.r;
                xy.push((1.0 - xy.norm_squared()).max(0.0).sqrt())
            };
            Observation { t: k as f64 * DT, limb: LIMB, dirs: seen.iter().map(|(_, p)| on_sphere(p)).collect() }
        };
        let (first, next) = (sighted(0), sighted(2));
        let fit = Fit { omega, omega_cov: Matrix3::zeros(), centre: centre_of(&LIMB), points: Vec::new(), tracks_used: 0 };
        let surface: Vec<Vector3<f64>> = first.iter().map(|(_, p)| *p).collect();
        let links = rematch(&observation(0, &first), &observation(2, &next), &surface, &fit);
        let truth: Vec<(usize, usize)> =
            first.iter().enumerate().filter_map(|(a, (s, _))| Some((a, next.iter().position(|(n, _)| n == s)?))).collect();
        assert!(truth.len() > 50, "{}", truth.len());
        assert_eq!(links, truth);
    }
}
