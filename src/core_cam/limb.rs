//! Limb: the circle that outlines the disk of the body.

use nalgebra::{Matrix3, Vector3};

use super::image::{Image, box_mean};

const DISK_LEVEL: f32 = 0.08; // brighter than this (fraction of the brightest): the pixel is on the disk
const BRIGHT_EDGE_LEVEL: f32 = 0.2; // dimmer edge points sit on the soft terminator: left out of the fit
const EDGE_PIXEL_OFFSET_PX: f64 = 0.4; // the first lit pixel sits ~0.4 px inside the true limb
const MIN_EDGE_POINTS: usize = 12;

/// Disk of the body in the image: centre (row `ci`, column `cj`) and radius `r`, in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limb {
    pub ci: f64,
    pub cj: f64,
    pub r: f64,
}

/// Circle through the outer, bright edge of the disk. `img` must be normalised (brightest ≈ 1).
/// None if there is no disk.
pub fn fit_limb(img: &Image) -> Option<Limb> {
    let points = bright_edge_points(img);
    if points.len() < MIN_EDGE_POINTS {
        return None;
    }
    let (ci, cj, r) = fit_circle(&points)?;
    Some(Limb { ci, cj, r: r + EDGE_PIXEL_OFFSET_PX })
}

/// First and last lit pixel of every row and every column, kept where the disk is bright
/// and away from the frame border (a disk cut by the frame gives false edges there).
fn bright_edge_points(img: &Image) -> Vec<(f64, f64)> {
    let (w, h) = (img.width, img.height);
    let lit = |i: usize, j: usize| img.at(i, j) > DISK_LEVEL;
    let rows = (0..h).filter_map(|i| first_last(w, |j| lit(i, j)).map(|(a, b)| [(i, a), (i, b)]));
    let cols = (0..w).filter_map(|j| first_last(h, |i| lit(i, j)).map(|(a, b)| [(a, j), (b, j)]));
    let smooth = box_mean(img, 1);
    rows.chain(cols)
        .flatten()
        .filter(|&(i, j)| i > 0 && j > 0 && i + 1 < h && j + 1 < w)
        .filter(|&(i, j)| smooth.at(i, j) > BRIGHT_EDGE_LEVEL)
        .map(|(i, j)| (i as f64, j as f64))
        .collect()
}

fn first_last(n: usize, lit: impl Fn(usize) -> bool) -> Option<(usize, usize)> {
    Some(((0..n).find(|&k| lit(k))?, (0..n).rev().find(|&k| lit(k))?))
}

/// Least-squares circle (Kåsa): minimises Σ (x² + y² + D x + E y + F)², on centred coordinates.
/// Returns centre (row, column) and radius.
fn fit_circle(points: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    let n = points.len() as f64;
    let (mi, mj) = points.iter().fold((0.0, 0.0), |(a, b), &(i, j)| (a + i / n, b + j / n));
    let (m, q) = points.iter().fold((Matrix3::zeros(), Vector3::zeros()), |(m, q), &(i, j)| {
        let row = Vector3::new(j - mj, i - mi, 1.0);
        (m + row * row.transpose(), q + row * (row.x * row.x + row.y * row.y))
    });
    let p = m.lu().solve(&(-q))?;
    let (xc, yc) = (-p.x / 2.0, -p.y / 2.0);
    let r2 = xc * xc + yc * yc - p.z;
    (r2 > 0.0).then(|| (mi + yc, mj + xc, r2.sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disk(width: usize, height: usize, ci: f64, cj: f64, r: f64) -> Image {
        let data = (0..height)
            .flat_map(|i| (0..width).map(move |j| (i as f64, j as f64)))
            .map(|(i, j)| if (i - ci).hypot(j - cj) < r { 1.0 } else { 0.0 })
            .collect();
        Image::new(width, height, data).unwrap()
    }

    #[test]
    fn finds_centre_and_radius_of_a_disk() {
        let limb = fit_limb(&disk(170, 160, 70.3, 81.7, 50.2)).unwrap();
        assert!((limb.ci - 70.3).abs() < 0.2 && (limb.cj - 81.7).abs() < 0.2, "{limb:?}");
        assert!((limb.r - 50.2).abs() < 0.3, "{limb:?}");
    }

    #[test]
    fn no_disk_in_a_dark_image() {
        assert_eq!(fit_limb(&Image::new(50, 50, vec![0.0; 2500]).unwrap()), None);
    }
}
