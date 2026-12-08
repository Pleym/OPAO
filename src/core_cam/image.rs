//! Grayscale image and the two filters the pipeline needs.

/// Grayscale image, row-major: pixel (row `i`, column `j`) is `data[i * width + j]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl Image {
    /// Checks that `data` holds exactly `width * height` pixels.
    pub fn new(width: usize, height: usize, data: Vec<f32>) -> Result<Self, String> {
        if width == 0 || height == 0 || data.len() != width * height {
            return Err(format!(
                "a {width}x{height} image needs {} pixels, got {}",
                width * height,
                data.len()
            ));
        }
        Ok(Self { width, height, data })
    }

    pub fn at(&self, i: usize, j: usize) -> f32 {
        self.data[i * self.width + j]
    }

    /// Copy scaled so that the brightest smoothed pixel is 1: the pipeline's thresholds are fractions of it.
    pub fn normalised(&self) -> Self {
        let level = box_mean(self, 1).data.iter().fold(0.0_f32, |m, &v| m.max(v));
        if level <= 0.0 {
            return self.clone();
        }
        Self {
            width: self.width,
            height: self.height,
            data: self.data.iter().map(|v| v / level).collect(),
        }
    }
}

/// Mean over the (2r+1)² window around each pixel, from an integral image.
/// The window shrinks at the borders.
pub fn box_mean(img: &Image, r: usize) -> Image {
    let (w, h) = (img.width, img.height);
    let stride = w + 1;
    let mut sum = vec![0.0_f64; stride * (h + 1)];
    for i in 0..h {
        for j in 0..w {
            sum[(i + 1) * stride + j + 1] = f64::from(img.at(i, j)) + sum[i * stride + j + 1]
                + sum[(i + 1) * stride + j]
                - sum[i * stride + j];
        }
    }
    let s = |i: usize, j: usize| sum[i * stride + j];
    let data = (0..h)
        .flat_map(|i| (0..w).map(move |j| (i, j)))
        .map(|(i, j)| {
            let (i0, i1) = (i.saturating_sub(r), (i + r + 1).min(h));
            let (j0, j1) = (j.saturating_sub(r), (j + r + 1).min(w));
            let total = s(i1, j1) - s(i0, j1) - s(i1, j0) + s(i0, j0);
            (total / ((i1 - i0) * (j1 - j0)) as f64) as f32
        })
        .collect();
    Image { width: w, height: h, data }
}

/// True if no pixel in the (2r+1)² window around (i, j) is darker.
pub fn is_local_min(img: &Image, i: usize, j: usize, r: usize) -> bool {
    let v = img.at(i, j);
    (i.saturating_sub(r)..(i + r + 1).min(img.height))
        .all(|a| (j.saturating_sub(r)..(j + r + 1).min(img.width)).all(|b| img.at(a, b) >= v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_mean_spreads_an_impulse_over_its_window() {
        let data = (0..25).map(|k| if k == 12 { 9.0 } else { 0.0 }).collect();
        let m = box_mean(&Image::new(5, 5, data).unwrap(), 1);
        assert_eq!(m.at(2, 2), 1.0);
        assert_eq!(m.at(1, 1), 1.0);
        assert_eq!(m.at(0, 0), 0.0);
    }

    #[test]
    fn local_min_is_the_darkest_pixel_of_its_window() {
        let img = Image::new(3, 1, vec![2.0, 1.0, 3.0]).unwrap();
        assert!(is_local_min(&img, 0, 1, 1));
        assert!(!is_local_min(&img, 0, 0, 1));
    }

    #[test]
    fn new_rejects_a_wrong_pixel_count() {
        assert!(Image::new(2, 2, vec![0.0; 3]).is_err());
    }

    #[test]
    fn normalised_puts_the_brightest_area_at_one() {
        let img = Image::new(3, 3, vec![2.0; 9]).unwrap().normalised();
        assert!(img.data.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    }
}
