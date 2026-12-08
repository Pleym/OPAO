//! Surface details: dark spots on the disk, and where they sit on the body.

use nalgebra::Vector3;

use super::image::{Image, box_mean, is_local_min};
use super::limb::Limb;

const SHADING_BOX_R: usize = 8; // slow shading = mean over a 17x17 window
const MIN_SEPARATION_R: usize = 3; // at most one detail per 7x7 window
const MIN_CONTRAST: f32 = 0.15; // a detail is at least 15 % darker than its surroundings
const MAX_LIMB_FRACTION: f64 = 0.85; // details near the limb are foreshortened: left out
const MIN_SHADING: f32 = 0.15; // and so are those on the dim side, near the terminator
const CENTROID_R: usize = 2; // sub-pixel centroid over a 5x5 window

/// Dark surface details: sub-pixel (row, column) of the local minima of the shading-normalised image.
/// `img` must be normalised (brightest ≈ 1).
pub fn detect(img: &Image, limb: &Limb) -> Vec<(f64, f64)> {
    let shading = box_mean(img, SHADING_BOX_R);
    let contrast = Image {
        width: img.width,
        height: img.height,
        data: img.data.iter().zip(&shading.data).map(|(v, s)| v / (s + 1e-3) - 1.0).collect(),
    };
    let r_max = MAX_LIMB_FRACTION * limb.r;
    let (rows, cols) = (img.height.saturating_sub(CENTROID_R), img.width.saturating_sub(CENTROID_R));
    (CENTROID_R..rows)
        .flat_map(|i| (CENTROID_R..cols).map(move |j| (i, j)))
        .filter(|&(i, j)| {
            contrast.at(i, j) < -MIN_CONTRAST
                && shading.at(i, j) > MIN_SHADING
                && (i as f64 - limb.ci).hypot(j as f64 - limb.cj) < r_max
                && is_local_min(&contrast, i, j, MIN_SEPARATION_R)
        })
        .map(|(i, j)| centroid(&contrast, i, j))
        .collect()
}

/// Darkness-weighted centre of the 5x5 window around (i, j).
fn centroid(contrast: &Image, i: usize, j: usize) -> (f64, f64) {
    let r = CENTROID_R as isize;
    let (sw, si, sj) = (-r..=r)
        .flat_map(|di| (-r..=r).map(move |dj| (di, dj)))
        .fold((0.0, 0.0, 0.0), |(sw, si, sj), (di, dj)| {
            let v = contrast.at(i.wrapping_add_signed(di), j.wrapping_add_signed(dj));
            let w = f64::from((-v).max(0.0));
            (sw + w, si + w * di as f64, sj + w * dj as f64)
        });
    (i as f64 + si / sw, j as f64 + sj / sw)
}

/// Pixel (row, column) -> unit vector from the centre of the body, in the camera frame
/// (x right, y up, z towards the camera), for an orthographic view of a sphere.
pub fn to_sphere((i, j): (f64, f64), limb: &Limb) -> Vector3<f64> {
    let (x, y) = ((j - limb.cj) / limb.r, (limb.ci - i) / limb.r);
    Vector3::new(x, y, (1.0 - x * x - y * y).max(0.0).sqrt()).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMB: Limb = Limb { ci: 64.0, cj: 64.0, r: 55.0 };

    #[test]
    fn finds_dark_spots_to_a_fraction_of_a_pixel() {
        let spots = [(50.3, 47.6), (52.8, 80.1), (79.4, 58.2), (75.7, 83.9)];
        let data = (0..128)
            .flat_map(|i| (0..128).map(move |j| (f64::from(i), f64::from(j))))
            .map(|(i, j)| {
                let dark: f64 = spots
                    .iter()
                    .map(|&(si, sj)| 0.5 * (-((i - si).powi(2) + (j - sj).powi(2)) / 4.5).exp())
                    .sum();
                let on_disk = (i - LIMB.ci).hypot(j - LIMB.cj) < LIMB.r;
                if on_disk { (0.8 * (1.0 - dark)) as f32 } else { 0.0 }
            })
            .collect();
        let found = detect(&Image::new(128, 128, data).unwrap(), &LIMB);
        assert_eq!(found.len(), spots.len(), "{found:?}");
        for (si, sj) in spots {
            let best = found.iter().map(|&(i, j)| (i - si).hypot(j - sj)).fold(f64::MAX, f64::min);
            assert!(best < 0.25, "spot ({si}, {sj}) found {best:.2} px away");
        }
    }

    #[test]
    fn to_sphere_maps_the_disk_onto_the_visible_hemisphere() {
        assert!((to_sphere((64.0, 64.0), &LIMB) - Vector3::z()).norm() < 1e-12);
        assert!((to_sphere((64.0, 119.0), &LIMB) - Vector3::x()).norm() < 1e-12);
        assert!((to_sphere((31.0, 64.0), &LIMB) - Vector3::new(0.0, 0.6, 0.8)).norm() < 1e-12);
    }
}
