//! `MapDownsampler` builds the same coarse map as the voxelizer's own
//! downsampling, from blocks or groups of a map it did not construct.

use std::collections::BTreeMap;

use r3v_voxelizer::{
    CompressedVoxelGroup, DownsamplingError, MapDownsampler, Multipliers, POINTS_IN_VOXEL_GROUP,
    SingleThreaded, Voxelizer, VoxelizerParams,
    geometry::{PointF, PointI},
};

fn voxelizer() -> SingleThreaded {
    SingleThreaded::new(VoxelizerParams {
        resolution: 0.1,
        multipliers: Multipliers {
            intensity: 1.0,
            hit: 2,
            target: 2,
        },
        destroy_threshold: 0,
        construct_threshold: 2,
        max_value: 10,
        compress: true,
    })
}

fn sensor(x: f32, y: f32, z: f32) -> PointF {
    PointF { x, y, z, i: 1.0 }
}

/// Points of a `size` x `size` square wall, 0.05 apart (two per voxel), at
/// `offset` along `axis` (0 = x, 1 = y, 2 = z) from `origin`, so that they fall
/// in many voxels and in several fine pages and groups.
fn wall(origin: (f32, f32, f32), axis: usize, offset: f32, size: f32) -> Vec<PointF> {
    let steps = (size / 0.05) as usize;
    let mut points = Vec::with_capacity(steps * steps);
    for a in 0..steps {
        for b in 0..steps {
            let (a, b) = (a as f32 * 0.05, b as f32 * 0.05);
            let (x, y, z) = match axis {
                0 => (offset, a, b),
                1 => (a, offset, b),
                _ => (a, b, offset),
            };
            points.push(PointF {
                x: origin.0 + x,
                y: origin.1 + y,
                z: origin.2 + z,
                i: 1.0,
            });
        }
    }
    points
}

/// Every non empty word of `groups` by group and index in it, so that the
/// order of the groups does not matter.
fn words(groups: &[CompressedVoxelGroup]) -> BTreeMap<(i32, i32, i32, usize), u64> {
    let mut map = BTreeMap::new();
    for group in groups {
        assert_eq!(group.values.len(), POINTS_IN_VOXEL_GROUP);
        for (inner, &word) in group.values.iter().enumerate() {
            if word != 0 {
                let key = (group.point.x, group.point.y, group.point.z, inner);
                assert!(map.insert(key, word).is_none(), "group {key:?} twice");
            }
        }
    }
    map
}

fn group_with(point: (i32, i32, i32), inner: usize, word: u64) -> CompressedVoxelGroup {
    let mut values = Box::new([0; POINTS_IN_VOXEL_GROUP]);
    values[inner] = word;
    CompressedVoxelGroup {
        point: PointI {
            x: point.0,
            y: point.1,
            z: point.2,
            i: 0,
        },
        values,
    }
}

#[test]
fn matches_the_voxelizers_own_downsampling() {
    for (size, threshold) in [(2, 1), (4, 1), (4, 5), (8, 3), (32, 1)] {
        let mut v = voxelizer();
        v.set_downsampling_params(size, threshold).unwrap();
        v.add_points(sensor(0.0, 1.0, 1.0), &wall((0.0, 0.0, 0.0), 0, 3.0, 2.0));
        v.add_points(sensor(0.0, 4.0, 0.0), &wall((-2.0, 6.0, -1.0), 1, 0.0, 3.0));

        let mut map = MapDownsampler::new(size, threshold).unwrap();
        map.replace_groups(&v.get_all_points_compressed());

        let expected = words(&v.get_all_downsampled());
        assert!(!expected.is_empty(), "size {size}, threshold {threshold}");
        assert_eq!(
            words(&map.all()),
            expected,
            "size {size}, threshold {threshold}"
        );
    }
}

#[test]
fn incremental_blocks_match_a_replace() {
    let mut v = voxelizer();
    let mut incremental = MapDownsampler::new(4, 1).unwrap();
    let calls = [
        (sensor(0.0, 1.0, 1.0), wall((0.0, 0.0, 0.0), 0, 3.0, 2.0)),
        (sensor(0.0, 4.0, 0.0), wall((-2.0, 6.0, -1.0), 1, 0.0, 3.0)),
        // From the other side: the rays pass through the first wall and
        // destroy part of it
        (sensor(6.0, 1.0, 1.0), wall((-1.0, 0.0, 0.0), 0, 0.0, 2.0)),
    ];
    let mut destroyed = false;
    for (origin, points) in &calls {
        let blocks = v.add_points(origin.clone(), points);
        destroyed |= blocks.iter().any(|block| block.i == 0);
        incremental.apply_blocks(&blocks);
    }
    assert!(destroyed, "the last call should destroy voxels");

    let mut replaced = MapDownsampler::new(4, 1).unwrap();
    replaced.replace_groups(&v.get_all_points_compressed());
    let expected = words(&replaced.all());
    assert!(!expected.is_empty());
    assert_eq!(words(&incremental.all()), expected);
}

fn bit(x: i32, y: i32, z: i32) -> u32 {
    1 << (x + 4 * y + 16 * z)
}

#[test]
fn threshold_two_needs_two_voxels() {
    let mut map = MapDownsampler::new(2, 2).unwrap();
    map.apply_blocks(&[PointI {
        x: 0,
        y: 0,
        z: 0,
        i: bit(1, 1, 1),
    }]);
    assert!(map.all().is_empty());
    assert!(map.take_changes().is_empty());

    // A second voxel of the same 2x2x2 cube
    map.apply_blocks(&[PointI {
        x: 0,
        y: 0,
        z: 0,
        i: bit(1, 1, 1) | bit(0, 1, 1),
    }]);
    let all = map.all();
    assert_eq!(all.len(), 1);
    assert_eq!(
        all[0].point,
        PointI {
            x: 0,
            y: 0,
            z: 0,
            i: 0
        }
    );
    assert_eq!(words(&all), BTreeMap::from([((0, 0, 0, 0), 1)]));

    // The same two voxels set from a group
    let mut from_group = MapDownsampler::new(2, 2).unwrap();
    from_group.replace_groups(&[group_with(
        (0, 0, 0),
        0,
        (bit(1, 1, 1) | bit(0, 1, 1)) as u64,
    )]);
    assert_eq!(words(&from_group.all()), words(&all));

    // Two voxels in different cubes are not enough
    let mut apart = MapDownsampler::new(2, 2).unwrap();
    apart.apply_blocks(&[PointI {
        x: 0,
        y: 0,
        z: 0,
        i: bit(1, 1, 1) | bit(2, 1, 1),
    }]);
    assert!(apart.all().is_empty());
}

#[test]
fn take_changes_reports_only_changed_blocks() {
    let mut map = MapDownsampler::new(4, 1).unwrap();
    assert!(map.take_changes().is_empty());

    // Voxel (9, 5, 3) lies in downsampled voxel (2, 1, 0)
    let block = PointI {
        x: 8,
        y: 4,
        z: 2,
        i: bit(1, 1, 1),
    };
    map.apply_blocks(std::slice::from_ref(&block));
    assert_eq!(
        map.take_changes(),
        vec![PointI {
            x: 0,
            y: 0,
            z: 0,
            i: bit(2, 1, 0)
        }]
    );
    assert!(map.take_changes().is_empty());

    // The same block again changes nothing
    map.apply_blocks(std::slice::from_ref(&block));
    assert!(map.take_changes().is_empty());

    // A block far away reports only the blocks around it, not the first one
    map.apply_blocks(&[PointI {
        x: -64,
        y: 0,
        z: 130,
        i: bit(0, 0, 0),
    }]);
    assert_eq!(
        map.take_changes(),
        vec![PointI {
            x: -16,
            y: 0,
            z: 32,
            i: bit(0, 0, 0)
        }]
    );
    assert!(map.take_changes().is_empty());
}

#[test]
fn zero_mask_block_clears_voxels() {
    let mut map = MapDownsampler::new(4, 1).unwrap();
    let block = |i| PointI {
        x: 0,
        y: 0,
        z: 0,
        i,
    };
    map.apply_blocks(&[block(1)]);
    assert_eq!(map.all().len(), 1);
    map.apply_blocks(&[block(0)]);
    assert!(map.all().is_empty());
}

#[test]
fn rejects_invalid_parameters() {
    assert_eq!(
        MapDownsampler::new(3, 1).err(),
        Some(DownsamplingError::InvalidSize(3))
    );
    assert_eq!(
        MapDownsampler::new(4, 0).err(),
        Some(DownsamplingError::InvalidThreshold(0))
    );
}
