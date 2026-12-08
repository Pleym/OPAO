//! Spin of a small body seen by an onboard camera:
//! limb -> dark surface details -> matching between frames -> Wahba (first estimate, sphere model; six
//! solvers in `wahba`) -> tracks of the details over many frames -> bundle fit (any shape) -> details
//! matched again with the fitted model, fitted again -> period, axis, error bars.
//! Pure computation, no file access: `main.rs` reads the images.

pub mod algo;
pub mod attitude;
pub mod bundle;
pub mod features;
pub mod image;
pub mod limb;
pub mod spin;
#[cfg(test)]
mod testutil;
pub mod wahba;

pub use algo::{Observation, Placed, Stage, estimate, estimate_tracked, observe, pair_rotations};
pub use image::Image;
pub use spin::SpinEstimate;
