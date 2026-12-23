//! Turns point clouds into an occupancy voxel map by ray casting.
//!
//! You give a voxelizer the position of a sensor and the points it measured.
//! For every point it casts a ray from the sensor: the voxel the ray ends in
//! gets more occupied, every voxel the ray passes through gets less occupied.
//! Over time real obstacles build up and things that moved away disappear.
//! Every call reports which voxels changed, so a consumer only has to update
//! what is new.
//!
//! # Example
//!
#![cfg_attr(feature = "single_threaded", doc = "```")]
#![cfg_attr(not(feature = "single_threaded"), doc = "```ignore")]
//! use r3v_voxelizer::geometry::{PointF, PointI};
//! use r3v_voxelizer::{Multipliers, SingleThreaded, Voxelizer, VoxelizerParams};
//!
//! let mut voxelizer = SingleThreaded::new(VoxelizerParams {
//!     resolution: 0.5,
//!     multipliers: Multipliers { intensity: 1.0, hit: 1, target: 2 },
//!     destroy_threshold: 0,
//!     construct_threshold: 2,
//!     max_value: 10,
//!     compress: true,
//! });
//!
//! let sensor = PointF { x: 0.0, y: 0.0, z: 0.0, i: 1.0 };
//! let points = [PointF { x: 2.6, y: 0.0, z: 0.0, i: 1.0 }];
//! let changed = voxelizer.add_points(sensor, &points);
//!
//! // The point is in voxel (5, 0, 0): bit 1 of the block at (4, 0, 0)
//! assert_eq!(changed, [PointI { x: 4, y: 0, z: 0, i: 0b10 }]);
//! ```
//!
//! # Implementations
//!
//! All of them implement [`Voxelizer`] and take the same [`VoxelizerParams`].
//! Each one is behind a cargo feature.
//!
//! | Type | Feature | Notes |
//! |---|---|---|
//! | [`SingleThreaded`] | `single_threaded` (default) | No extra threads |
//! | [`MultiThreaded`] | `multi_threaded` | Uses its own rayon thread pool |
//! | [`WgpuAccelerated`] | `wgpu` | Compute shader on the GPU (Vulkan, Metal, DX12, WebGPU) |
//!
//! # Output formats
//!
//! Without [`compress`](VoxelizerParams::compress) changes are reported per
//! voxel, with the new value of the voxel.
//!
//! With `compress` a voxel is either constructed or not, and changes are
//! reported per **block** of 4x4x2 voxels. `x`, `y` and `z` of a
//! [`PointI`] are then the first voxel of the block (`x` and `y` are
//! multiples of 4, `z` of 2) and `i` is the occupancy of the whole block: bit
//! `(x & 3) + 4 * (y & 3) + 16 * (z & 1)` is set when voxel `(x, y, z)` is
//! constructed. `i` is 0 for a block that got empty.
//!
//! The whole map can be read at once as **groups** of 64x64x64 voxels, see
//! [`CompressedVoxelGroup`].
//!
//! [r3v-renderer](https://docs.rs/r3v-renderer) takes both formats as they
//! are.
//!
//! # Other languages
//!
//! The features `c`, `cpp`, `python` and `js` build the bindings for C, C++,
//! Python and JavaScript. They add nothing to the Rust API. `c` and `cpp` can
//! be used together, other combinations of them do not compile, and neither
//! does `js` with `multi_threaded`. See the
//! [repository](https://github.com/igorosky/r3v-voxelizer) for how to use
//! them.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]
// The docs link to every implementation, also to the ones that are off
#![cfg_attr(
    not(all(
        feature = "single_threaded",
        feature = "multi_threaded",
        feature = "wgpu"
    )),
    allow(rustdoc::broken_intra_doc_links)
)]

use crate::geometry::{PointF, PointI};

// The methods the bindings add to public types show up as public items
#[allow(missing_docs)]
mod bindings;
#[cfg(any(
    feature = "single_threaded",
    feature = "multi_threaded",
    feature = "wgpu"
))]
mod downsampling;
pub mod geometry;
#[cfg(feature = "single_threaded")]
mod map_downsampler;
#[cfg(feature = "multi_threaded")]
mod multi_threaded;
#[cfg(feature = "single_threaded")]
mod single_threaded;
#[cfg(test)]
mod test;
#[cfg(feature = "wgpu")]
mod wgpu;

#[cfg(feature = "single_threaded")]
pub use map_downsampler::MapDownsampler;
#[cfg(feature = "multi_threaded")]
pub use multi_threaded::MultiThreaded;
#[cfg(feature = "single_threaded")]
pub use single_threaded::SingleThreaded;
#[cfg(feature = "wgpu")]
pub use wgpu::WgpuAccelerated;

// Compiles and runs the example in the README
#[cfg(all(doctest, feature = "single_threaded"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// Bits of one page coordinate inside a `CompressedVoxelGroup`, which is
/// 16x16x16 pages of 4x4x4 voxels.
pub const ALL_POINTS_GROUP_EDGE_BITS: u32 = 4;
/// Words in a `CompressedVoxelGroup`, one per page of 4x4x4 voxels.
pub const POINTS_IN_VOXEL_GROUP: usize = 1 << (3 * ALL_POINTS_GROUP_EDGE_BITS);

/// An occupancy voxel map built from point clouds.
///
/// Voxel `(x, y, z)` is the cube between `(x, y, z) * resolution` and
/// `(x + 1, y + 1, z + 1) * resolution`. Every voxel has a value, 0 at the
/// start. Lists of voxels, blocks and groups come in no particular order.
pub trait Voxelizer {
    /// Casts a ray from `sensor_pos` to each of `points` and returns what
    /// changed.
    ///
    /// Voxels the rays pass through lose value, the ones they end in gain it,
    /// see [`Multipliers`] for how much. All the losses of a call are applied
    /// before its gains. Values stay between 0 and
    /// [`max_value`](VoxelizerParams::max_value).
    ///
    /// `sensor_pos` and `points` are in the same frame and unit as
    /// [`resolution`](VoxelizerParams::resolution). The intensity of
    /// `sensor_pos` is ignored.
    ///
    /// Without [`compress`](VoxelizerParams::compress) the result holds every
    /// voxel whose value changed, with its new value in `i` (0 included). With
    /// `compress` it holds every 4x4x2 block in which a voxel got constructed
    /// or destroyed, with the occupancy mask of the block in `i`. The
    /// [crate docs](crate#output-formats) describe the mask.
    fn add_points(&mut self, sensor_pos: PointF, points: &[PointF]) -> Vec<PointI>;
    /// Every voxel that is not 0 with its value in `i`, with or without
    /// [`compress`](VoxelizerParams::compress).
    fn get_all_points(&self) -> Vec<PointI>;
    /// Every constructed voxel, in groups of 64x64x64 voxels holding at least
    /// one.
    ///
    /// Without [`compress`](VoxelizerParams::compress) a voxel counts as
    /// constructed while its value is at least
    /// [`construct_threshold`](VoxelizerParams::construct_threshold).
    fn get_all_points_compressed(&self) -> Vec<CompressedVoxelGroup>;
    /// Turns downsampling on: one downsampled voxel stands for a cube of
    /// `downsampled_voxel_size^3` voxels (`voxel >> log2(size)`) and is
    /// present while at least `downsampled_threshold` voxels of the cube are
    /// constructed.
    ///
    /// Needs `compress`, a size that is a power of two in `2..=128` and a
    /// threshold in `1..=size^3`. On error nothing changes. The previous
    /// downsampled state is dropped, the next downsampling call builds it
    /// again from the current voxels.
    ///
    /// # Errors
    ///
    /// [`DownsamplingError`] says which of the conditions above is not met.
    fn set_downsampling_params(
        &mut self,
        downsampled_voxel_size: u8,
        downsampled_threshold: u32,
    ) -> Result<(), DownsamplingError>;
    /// Turns downsampling off and drops its state. Until it is turned on
    /// again `add_points` does no downsampling work.
    fn disable_downsampling(&mut self);
    /// Downsampled voxels that changed since the previous call, as 4x4x2
    /// blocks of downsampled voxels in the format of compress mode
    /// [`Voxelizer::add_points`]. After the state got dropped (params set,
    /// [`Voxelizer::clear_downsampled`], [`Voxelizer::clear`]) it returns every
    /// present block. Empty while downsampling is off.
    fn get_downsampled(&mut self) -> Vec<PointI>;
    /// Every present downsampled voxel, grouped like
    /// [`Voxelizer::get_all_points_compressed`] (in downsampled voxels).
    /// Empty while downsampling is off.
    fn get_all_downsampled(&self) -> Vec<CompressedVoxelGroup>;
    /// Removes every voxel. Downsampling keeps its params, its state is
    /// dropped.
    fn clear(&mut self);
    /// Drops the downsampled state, keeping the params. The next
    /// [`Voxelizer::get_downsampled`] returns every present block.
    fn clear_downsampled(&mut self);
    /// Multipliers used by the following [`Voxelizer::add_points`] calls.
    /// Voxels keep the values they got so far.
    fn set_multipliers(&mut self, multipliers: Multipliers);
    /// Multipliers used by [`Voxelizer::add_points`].
    fn multipliers(&self) -> Multipliers;
}

/// Scale the intensities points add to and subtract from voxels. A point of
/// intensity `i` adds `trunc(i * intensity) * target` to the voxel it ends in
/// and subtracts `trunc(i * intensity) * hit` from every voxel its ray passes
/// through.
#[cfg_attr(feature = "js", wasm_bindgen::prelude::wasm_bindgen)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(from_py_object, module = "r3v_voxelizer")
)]
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Multipliers {
    /// Scales the intensity of every point before it is truncated to an
    /// integer and multiplied by `hit` or `target`. `1.0` leaves intensities
    /// as they are.
    pub intensity: f32,
    /// Scales the intensity subtracted from voxels a ray passes through.
    pub hit: u32,
    /// Scales the intensity added to the voxel a ray ends in.
    pub target: u32,
}

/// Why [`Voxelizer::set_downsampling_params`] refused the params.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownsamplingError {
    /// The voxelizer was created without `compress`
    NotCompressed,
    /// Not a power of two in `2..=128`
    InvalidSize(u8),
    /// Not in `1..=size^3`
    InvalidThreshold(u32),
}

impl std::fmt::Display for DownsamplingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotCompressed => write!(f, "downsampling needs compress"),
            Self::InvalidSize(size) => write!(
                f,
                "downsampled voxel size {size} is not a power of two in 2..=128"
            ),
            Self::InvalidThreshold(threshold) => {
                write!(f, "downsampled threshold {threshold} is not in 1..=size^3")
            }
        }
    }
}

impl std::error::Error for DownsamplingError {}

/// Parameters shared by every [`Voxelizer`] implementation.
#[derive(Debug, Clone, PartialEq)]
pub struct VoxelizerParams {
    /// Edge length of a voxel, point coordinates are divided by it. Has to be
    /// positive, this is not checked.
    pub resolution: f32,
    /// Multipliers the voxelizer starts with, see
    /// [`Voxelizer::set_multipliers`].
    pub multipliers: Multipliers,
    /// With `compress`, a constructed voxel dropping to it or below gets
    /// destroyed.
    pub destroy_threshold: u32,
    /// With `compress`, a voxel that is not constructed gets constructed when
    /// it reaches it. A voxel between the thresholds keeps its state.
    pub construct_threshold: u32,
    /// Voxel values saturate at it, so a voxel seen many times can still be
    /// cleared by later hits. `u32::MAX` for no cap.
    pub max_value: u32,
    /// Reports constructed and destroyed voxels as bitmasks of 4x4x2 blocks
    /// instead of voxel values.
    pub compress: bool,
}

/// Constructed voxels of a cube of 64x64x64 voxels.
#[cfg_attr(feature = "js", wasm_bindgen::prelude::wasm_bindgen)]
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(from_py_object, module = "r3v_voxelizer")
)]
#[repr(C)]
#[derive(Debug, Clone, PartialEq)]
pub struct CompressedVoxelGroup {
    /// Key of the group: coordinates of its voxels shifted right by 6. `i` is
    /// unused and always 0.
    #[cfg_attr(feature = "js", wasm_bindgen(getter_with_clone, readonly))]
    pub point: PointI,
    #[cfg_attr(feature = "js", wasm_bindgen(skip))]
    /// Occupancy of the 4x4x4 pages of the group. The page whose offset in the
    /// group is `(x, y, z)`, each below 16, has the word at the index made of
    /// the interleaved bits of `x`, `y` and `z` (z-order, bit 0 of `x` is the
    /// lowest). Bit `x + 4 * y + 16 * z` of a word is set when voxel
    /// `(x, y, z)` of its page is constructed.
    pub values: Box<[u64; POINTS_IN_VOXEL_GROUP]>,
}
