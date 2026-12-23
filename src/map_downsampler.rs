//! Downsampling of a map the caller holds, instead of one a voxelizer builds
//! by casting rays. It keeps the occupancy word of every non empty fine page
//! (4x4x4 voxels, bit `x + 4y + 16z`) and reports their changes to the
//! [`Downsampling`] the voxelizers use, so the coarse map is exactly the one
//! [`crate::Voxelizer::get_all_downsampled`] returns for the same voxels.

use hashbrown::hash_map::Entry;
use rustc_hash::FxBuildHasher;

use crate::{
    ALL_POINTS_GROUP_EDGE_BITS, CompressedVoxelGroup, DownsamplingError, POINTS_IN_VOXEL_GROUP,
    downsampling::Downsampling,
    geometry::{PointI, ZOrder},
};

type HashMap<K, V> = hashbrown::HashMap<K, V, FxBuildHasher>;
type ThreeDim = (i32, i32, i32);

/// Bits of a block coordinate that select the fine page it lies in.
const PAGE_BITS: u32 = 2;
const GROUP_MASK: i32 = (1 << ALL_POINTS_GROUP_EDGE_BITS) - 1;

/// A coarser copy of a voxel map: one downsampled voxel stands for a cube of
/// `size^3` voxels and is present while at least `threshold` voxels of the
/// cube are constructed, exactly as with
/// [`crate::Voxelizer::set_downsampling_params`].
///
/// The map is given as 4x4x2 blocks of voxels (the `PointI` of compress mode
/// [`crate::Voxelizer::add_points`]) or as groups
/// ([`crate::Voxelizer::get_all_points_compressed`]). Results are in
/// downsampled voxel coordinates, in the same formats.
///
/// Memory is one word per non empty fine page of the map plus the downsampling
/// state, which is built by the first [`MapDownsampler::take_changes`] after
/// [`MapDownsampler::replace_groups`] (and not before, so loading a big map
/// does no per voxel work).
#[derive(Debug, Clone)]
pub struct MapDownsampler {
    /// Occupancy word of every non empty fine page
    pages: HashMap<ThreeDim, u64>,
    downsampling: Downsampling,
    zorder: ZOrder,
}

impl MapDownsampler {
    /// An empty map. Needs the params
    /// [`crate::Voxelizer::set_downsampling_params`] needs: a size that is a
    /// power of two in `2..=128` and a threshold in `1..=size^3`.
    pub fn new(size: u8, threshold: u32) -> Result<Self, DownsamplingError> {
        Ok(Self {
            pages: HashMap::default(),
            downsampling: Downsampling::new(size, threshold, true)?,
            zorder: ZOrder::default(),
        })
    }

    /// Forgets the whole map and loads `groups` (in voxels) instead, the
    /// answer to a full map. The next [`MapDownsampler::take_changes`]
    /// returns every present downsampled block, so its consumer should drop
    /// what it had. A group listed twice is overwritten word by word.
    pub fn replace_groups(&mut self, groups: &[CompressedVoxelGroup]) {
        self.pages.clear();
        self.downsampling.reset();
        for group in groups {
            let values: &[u64; POINTS_IN_VOXEL_GROUP] = &group.values;
            for (inner, &word) in values.iter().enumerate() {
                let [px, py, pz] = self.zorder.coord_of(inner as u64);
                let page = (
                    (group.point.x << ALL_POINTS_GROUP_EDGE_BITS) | i32::from(px),
                    (group.point.y << ALL_POINTS_GROUP_EDGE_BITS) | i32::from(py),
                    (group.point.z << ALL_POINTS_GROUP_EDGE_BITS) | i32::from(pz),
                );
                debug_assert_eq!(px as i32 & !GROUP_MASK, 0);
                if word == 0 {
                    self.pages.remove(&page);
                } else {
                    self.pages.insert(page, word);
                }
            }
        }
    }

    /// Applies a delta: every block replaces the mask of its 4x4x2 voxels, so
    /// `i = 0` clears them. A block is the `PointI` of compress mode
    /// [`crate::Voxelizer::add_points`], with `x`, `y` a multiple of 4 and
    /// `z` a multiple of 2.
    pub fn apply_blocks(&mut self, blocks: &[PointI]) {
        for block in blocks {
            let page = (
                block.x >> PAGE_BITS,
                block.y >> PAGE_BITS,
                block.z >> PAGE_BITS,
            );
            // Layers z = 0, 1 of the page are the low half of the word,
            // 2, 3 the high one
            let shift = 32 * ((block.z >> 1) & 1);
            let mask = u64::from(u32::MAX) << shift;
            match self.pages.entry(page) {
                Entry::Occupied(mut entry) => {
                    let old = *entry.get();
                    let new = (old & !mask) | (u64::from(block.i) << shift);
                    if new == old {
                        continue;
                    }
                    if new == 0 {
                        entry.remove();
                    } else {
                        *entry.get_mut() = new;
                    }
                    self.downsampling.word_changed(page, old, new);
                }
                Entry::Vacant(entry) => {
                    let new = u64::from(block.i) << shift;
                    if new != 0 {
                        entry.insert(new);
                        self.downsampling.word_changed(page, 0, new);
                    }
                }
            }
        }
    }

    /// Downsampled voxels that changed since the previous call, as 4x4x2
    /// blocks with their whole mask (`i = 0` for an emptied block) in
    /// downsampled voxel coordinates, like
    /// [`crate::Voxelizer::get_downsampled`]. A voxel that disappears and comes
    /// back between two calls is not reported. After
    /// [`MapDownsampler::replace_groups`] it returns every present block.
    pub fn take_changes(&mut self) -> Vec<PointI> {
        let pages = &self.pages;
        self.downsampling
            .take_changes(|| pages.iter().map(|(&page, &word)| (page, word)))
    }

    /// Every present downsampled voxel, grouped like
    /// [`crate::Voxelizer::get_all_points_compressed`] (in downsampled
    /// voxels).
    pub fn all(&self) -> Vec<CompressedVoxelGroup> {
        self.downsampling.all(&self.zorder, || {
            self.pages.iter().map(|(&page, &word)| (page, word))
        })
    }
}
