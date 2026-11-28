/*
 * Test cases for the C bindings, ported from the shared Rust tests in
 * src/test.rs. Only what the C API exposes is checked: the updates returned
 * by add_points and the dumps. Where the Rust tests read the voxel grid
 * directly, a follow-up probe ray or a dump is used instead.
 *
 * Per implementation cases run against every entry of IMPLS (harness.c).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "harness.h"

static const PointF SENSOR = {0.5f, 0.5f, 0.5f, 1.0f};

/* Seeds voxel (x, y, z) with `value` at resolution 1 (target multiplier 1). */
static void seed_at(void *v, int32_t x, int32_t y, int32_t z, uint32_t value) {
    seed(v, 1.0f, x, y, z, (float)value);
}

static bool same_point(PointI a, PointI b) {
    return a.x == b.x && a.y == b.y && a.z == b.z && a.i == b.i;
}

/* ------------------------------------------------------- lifecycle */

static void create_returns_non_null(const Impl *impl) {
    drop_voxelizer(plain(impl));
    drop_voxelizer(compressed(impl));
    drop_voxelizer(make(impl, 0.05f, 2, 3, 4, 5, true));
}

static void create_drop_cycles(const Impl *impl) {
    for (int k = 0; k < 50; ++k) {
        void *v = make(impl, 1.0f, 1, 1, 0, 1, k % 2 == 0);
        VoxelsUpdate update = add_point(v, SENSOR, pf(3.5f, 0.5f, 0.5f, 1.0f));
        if (k % 2 == 0) {
            EXPECT_VOXELS(update, pi(0, 0, 0, 1u << 3));
        } else {
            EXPECT_VOXELS(update, pi(3, 0, 0, 1));
        }
        drop_voxelizer(v);
    }
}

/* ------------------------------------------------ add_points basics */

static void basic_1d(const Impl *impl) {
    void *v = plain(impl);
    EXPECT_VOXELS(add_point(v, pf(0.0f, 0.0f, 0.0f, 1.0f), pf(5.0f, 0.0f, 0.0f, 1.0f)),
                  pi(5, 0, 0, 1));
    drop_voxelizer(v);
}

static void empty_points_no_change(const Impl *impl) {
    void *v = plain(impl);
    PointF unused = pf(3.5f, 0.5f, 0.5f, 1.0f);
    EXPECT_NO_VOXELS(add_points(v, SENSOR, &unused, 0));
    /* Nothing was stored, so the target still starts from zero. */
    EXPECT_VOXELS(add_point(v, SENSOR, unused), pi(3, 0, 0, 1));
    drop_voxelizer(v);
}

static void returns_absolute_value_not_delta(const Impl *impl) {
    void *v = plain(impl);
    for (int32_t x = 0; x < 5; ++x) {
        seed_at(v, x, 0, 0, SEED);
    }
    seed_at(v, 5, 0, 0, 3);
    EXPECT_VOXELS(add_point(v, SENSOR, pf(5.5f, 0.5f, 0.5f, 2.0f)), pi(0, 0, 0, SEED - 2),
                  pi(1, 0, 0, SEED - 2), pi(2, 0, 0, SEED - 2), pi(3, 0, 0, SEED - 2),
                  pi(4, 0, 0, SEED - 2), pi(5, 0, 0, 5));
    drop_voxelizer(v);
}

static void sensor_intensity_ignored(const Impl *impl) {
    void *v = plain(impl);
    seed_at(v, 0, 0, 0, SEED);
    /* Hits use the point's intensity, not the sensor's. */
    EXPECT_VOXELS(add_point(v, pf(0.5f, 0.5f, 0.5f, 99.0f), pf(3.5f, 0.5f, 0.5f, 1.0f)),
                  pi(0, 0, 0, SEED - 1), pi(3, 0, 0, 1));
    drop_voxelizer(v);
}

static void intensity_truncated_toward_zero(const Impl *impl) {
    void *v = plain(impl);
    EXPECT_VOXELS(add_point(v, SENSOR, pf(3.5f, 0.5f, 0.5f, 2.9f)), pi(3, 0, 0, 2));
    drop_voxelizer(v);
}

static void zero_intensity_reports_nothing(const Impl *impl) {
    void *v = plain(impl);
    seed_at(v, 0, 0, 0, SEED);
    EXPECT_NO_VOXELS(add_point(v, SENSOR, pf(3.5f, 0.5f, 0.5f, 0.0f)));
    /* Probe: both voxels kept their values. */
    EXPECT_VOXELS(add_point(v, SENSOR, pf(3.5f, 0.5f, 0.5f, 1.0f)), pi(0, 0, 0, SEED - 1),
                  pi(3, 0, 0, 1));
    drop_voxelizer(v);
}

static void resolution_scales_coords_not_intensity(const Impl *impl) {
    void *v = make(impl, 0.25f, 1, 1, 0, 1, false);
    for (int32_t x = 0; x < 4; ++x) {
        seed(v, 0.25f, x, 0, 0, (float)SEED);
    }
    EXPECT_VOXELS(add_point(v, pf(0.1f, 0.1f, 0.1f, 1.0f), pf(1.0f, 0.1f, 0.1f, 7.0f)),
                  pi(0, 0, 0, SEED - 7), pi(1, 0, 0, SEED - 7), pi(2, 0, 0, SEED - 7),
                  pi(3, 0, 0, SEED - 7), pi(4, 0, 0, 7));
    drop_voxelizer(v);

    v = make(impl, 2.0f, 1, 1, 0, 1, false);
    EXPECT_VOXELS(add_point(v, pf(0.0f, 0.0f, 0.0f, 1.0f), pf(5.0f, 0.0f, 0.0f, 7.0f)),
                  pi(2, 0, 0, 7));
    drop_voxelizer(v);
}

static void resolution_scales_sensor_too(const Impl *impl) {
    void *v = make(impl, 2.0f, 1, 1, 0, 1, false);
    seed(v, 2.0f, 1, 0, 0, (float)SEED);
    seed(v, 2.0f, 2, 0, 0, (float)SEED);
    /* sensor 2.0 -> 1.0 -> voxel 1, point 7.0 -> 3.5 -> voxel 3 */
    EXPECT_VOXELS(add_point(v, pf(2.0f, 0.0f, 0.0f, 1.0f), pf(7.0f, 0.0f, 0.0f, 1.0f)),
                  pi(1, 0, 0, SEED - 1), pi(2, 0, 0, SEED - 1), pi(3, 0, 0, 1));
    drop_voxelizer(v);
}

static void large_coords(const Impl *impl) {
    void *v = plain(impl);
    PointF sensor = pf(1000.5f, -2000.5f, 29999.5f, 1.0f);
    PointF point = pf(1000.5f, -2000.5f, 30000.5f, 4.0f);
    EXPECT_VOXELS(add_point(v, sensor, point), pi(1000, -2001, 30000, 4));
    /* Probe: the value was stored where it was reported. */
    EXPECT_VOXELS(add_point(v, sensor, point), pi(1000, -2001, 30000, 8));
    drop_voxelizer(v);
}

static void negative_coords_use_floor(const Impl *impl) {
    static const struct {
        float x;
        int32_t voxel;
    } cases[] = {{-0.5f, -1}, {-1.0f, -1}, {-1.5f, -2}};
    for (size_t k = 0; k < ARRAY_LEN(cases); ++k) {
        void *v = plain(impl);
        EXPECT_VOXELS(add_point(v, pf(-3.5f, 0.5f, 0.5f, 1.0f), pf(cases[k].x, 0.5f, 0.5f, 1.0f)),
                      pi(cases[k].voxel, 0, 0, 1));
        drop_voxelizer(v);
    }
}

/* ---------------------------------------- multipliers / saturation */

static void hit_multiplier_scales_hits(const Impl *impl) {
    void *v = make(impl, 1.0f, 3, 1, 0, 1, false);
    seed_at(v, 0, 0, 0, SEED);
    EXPECT_VOXELS(add_point(v, SENSOR, pf(3.5f, 0.5f, 0.5f, 2.0f)), pi(0, 0, 0, SEED - 2 * 3),
                  pi(3, 0, 0, 2));
    drop_voxelizer(v);
}

static void target_multiplier_scales_target(const Impl *impl) {
    void *v = make(impl, 1.0f, 1, 5, 0, 1, false);
    /* Seeding goes through the target path too: 2 * 5 = SEED. */
    seed(v, 1.0f, 0, 0, 0, (float)(SEED / 5));
    EXPECT_VOXELS(add_point(v, SENSOR, pf(3.5f, 0.5f, 0.5f, 2.0f)), pi(0, 0, 0, SEED - 2),
                  pi(3, 0, 0, 2 * 5));
    drop_voxelizer(v);
}

static void both_multipliers(const Impl *impl) {
    void *v = make(impl, 1.0f, 2, 3, 0, 1, false);
    /* Seeds (0,0,0) with 4 * 3 = 12. */
    seed(v, 1.0f, 0, 0, 0, 4.0f);
    PointF point = pf(3.5f, 0.5f, 0.5f, 2.0f);
    EXPECT_VOXELS(add_point(v, SENSOR, point), pi(0, 0, 0, 12 - 2 * 2), pi(3, 0, 0, 2 * 3));
    /* Probe: values were stored. */
    EXPECT_VOXELS(add_point(v, SENSOR, point), pi(0, 0, 0, 12 - 2 * 2 * 2), pi(3, 0, 0, 2 * 3 * 2));
    drop_voxelizer(v);
}

static void hit_saturates_at_zero(const Impl *impl) {
    void *v = plain(impl);
    seed_at(v, 0, 0, 0, 1);
    /* (1,0,0) and (2,0,0) exist (same page) and hold 0. 1 -> 0 is a change
     * and gets reported as 0; 0 -> 0 is not. */
    EXPECT_VOXELS(add_point(v, SENSOR, pf(3.5f, 0.5f, 0.5f, 5.0f)), pi(0, 0, 0, 0),
                  pi(3, 0, 0, 5));
    /* Probe: nothing wrapped around below zero. */
    EXPECT_VOXELS(add_point(v, SENSOR, pf(3.5f, 0.5f, 0.5f, 1.0f)), pi(3, 0, 0, 6));
    drop_voxelizer(v);

    /* The multiplier saturates too. */
    v = make(impl, 1.0f, 100, 1, 0, 1, false);
    seed_at(v, 0, 0, 0, SEED);
    EXPECT_VOXELS(add_point(v, SENSOR, pf(3.5f, 0.5f, 0.5f, 1.0f)), pi(0, 0, 0, 0),
                  pi(3, 0, 0, 1));
    drop_voxelizer(v);
}

static void hit_on_zero_voxel_not_reported(const Impl *impl) {
    void *v = plain(impl);
    /* Creates page (0,0,0) without touching the ray below. */
    seed_at(v, 1, 1, 1, SEED);
    EXPECT_VOXELS(add_point(v, SENSOR, pf(3.5f, 0.5f, 0.5f, 1.0f)), pi(3, 0, 0, 1));
    drop_voxelizer(v);
}

static void thresholds_ignored_without_compress(const Impl *impl) {
    void *v = make(impl, 1.0f, 1, 1, 100, 200, false);
    for (int32_t x = 0; x < 5; ++x) {
        seed_at(v, x, 0, 0, SEED);
    }
    seed_at(v, 5, 0, 0, 3);
    EXPECT_VOXELS(add_point(v, SENSOR, pf(5.5f, 0.5f, 0.5f, 2.0f)), pi(0, 0, 0, SEED - 2),
                  pi(1, 0, 0, SEED - 2), pi(2, 0, 0, SEED - 2), pi(3, 0, 0, SEED - 2),
                  pi(4, 0, 0, SEED - 2), pi(5, 0, 0, 5));
    drop_voxelizer(v);
}

/* ---------------------------------- accumulation / change detection */

static void accumulates_across_calls(const Impl *impl) {
    void *v = plain(impl);
    for (int32_t x = 0; x < 3; ++x) {
        seed_at(v, x, 0, 0, SEED);
    }
    PointF point = pf(3.5f, 0.5f, 0.5f, 1.0f);
    EXPECT_VOXELS(add_point(v, SENSOR, point), pi(0, 0, 0, SEED - 1), pi(1, 0, 0, SEED - 1),
                  pi(2, 0, 0, SEED - 1), pi(3, 0, 0, 1));
    EXPECT_VOXELS(add_point(v, SENSOR, point), pi(0, 0, 0, SEED - 2), pi(1, 0, 0, SEED - 2),
                  pi(2, 0, 0, SEED - 2), pi(3, 0, 0, 2));
    drop_voxelizer(v);
}

static void unchanged_voxel_not_reported(const Impl *impl) {
    void *v = plain(impl);
    seed_at(v, 0, 0, 0, 5);
    seed_at(v, 1, 0, 0, 1);
    /* First ray hits (1,0,0): 1 -> 0, second ray ends there: 0 -> 1.
     * (The other order gives 1 -> 2 -> 1: same outcome.) */
    PointF points[] = {pf(2.5f, 0.5f, 0.5f, 1.0f), pf(1.5f, 0.5f, 0.5f, 1.0f)};
    EXPECT_VOXELS(add_points(v, SENSOR, points, ARRAY_LEN(points)), pi(0, 0, 0, 3),
                  pi(2, 0, 0, 1));
    /* Probe: (1,0,0) holds 1, so one more hit takes it to 0. */
    EXPECT_VOXELS(add_point(v, pf(1.5f, 0.5f, 0.5f, 1.0f), pf(1.5f, 1.5f, 0.5f, 1.0f)),
                  pi(1, 0, 0, 0), pi(1, 1, 0, 1));
    drop_voxelizer(v);
}

static void second_call_reports_only_its_changes(const Impl *impl) {
    void *v = plain(impl);
    for (int32_t x = 0; x < 3; ++x) {
        seed_at(v, x, 0, 0, SEED);
    }
    /* Straight up along z: hits (0,0,0), (0,0,1), (0,0,2). */
    EXPECT_VOXELS(add_point(v, SENSOR, pf(0.5f, 0.5f, 3.5f, 1.0f)), pi(0, 0, 0, SEED - 1),
                  pi(0, 0, 3, 1));
    EXPECT_VOXELS(add_point(v, SENSOR, pf(3.5f, 0.5f, 0.5f, 1.0f)), pi(0, 0, 0, SEED - 2),
                  pi(1, 0, 0, SEED - 1), pi(2, 0, 0, SEED - 1), pi(3, 0, 0, 1));
    drop_voxelizer(v);
}

static void multiple_points_one_call(const Impl *impl) {
    void *v = plain(impl);
    seed_at(v, 0, 0, 0, SEED);
    seed_at(v, 1, 0, 0, SEED);
    seed_at(v, 2, 0, 0, SEED);
    seed_at(v, 0, 1, 0, SEED);
    seed_at(v, 0, 2, 0, SEED);
    PointF points[] = {pf(3.5f, 0.5f, 0.5f, 1.0f), pf(0.5f, 3.5f, 0.5f, 2.0f)};
    EXPECT_VOXELS(add_points(v, SENSOR, points, ARRAY_LEN(points)), pi(0, 0, 0, SEED - 1 - 2),
                  pi(1, 0, 0, SEED - 1), pi(2, 0, 0, SEED - 1), pi(3, 0, 0, 1),
                  pi(0, 1, 0, SEED - 2), pi(0, 2, 0, SEED - 2), pi(0, 3, 0, 2));
    drop_voxelizer(v);
}

/* ---------------------------------------------------------- paging */

static void hits_skip_missing_pages(const Impl *impl) {
    void *v = plain(impl);
    seed_at(v, 0, 0, 0, SEED);
    PointF point = pf(20.5f, 0.5f, 0.5f, 1.0f);
    /* The ray crosses fine pages 0..=5 along x but only page 0 exists. */
    EXPECT_VOXELS(add_point(v, SENSOR, point), pi(0, 0, 0, SEED - 1), pi(20, 0, 0, 1));
    EXPECT_VOXELS(add_point(v, SENSOR, point), pi(0, 0, 0, SEED - 2), pi(20, 0, 0, 2));
    /* Once a page exists on the way its voxels do get hit. */
    seed_at(v, 8, 0, 0, SEED);
    EXPECT_VOXELS(add_point(v, SENSOR, point), pi(0, 0, 0, SEED - 3), pi(8, 0, 0, SEED - 1),
                  pi(20, 0, 0, 3));
    drop_voxelizer(v);
}

static void negative_page(const Impl *impl) {
    void *v = plain(impl);
    PointF sensor = pf(-0.5f, -0.5f, -0.5f, 1.0f);
    PointF point = pf(-3.5f, -0.5f, -0.5f, 3.0f);
    EXPECT_VOXELS(add_point(v, sensor, point), pi(-4, -1, -1, 3));
    /* Probe: the page now exists, the voxels on the way hold 0. */
    EXPECT_VOXELS(add_point(v, sensor, point), pi(-4, -1, -1, 6));
    drop_voxelizer(v);
}

/* -------------------------------------------------- ray march arms */

static void axis_x_negative(const Impl *impl) {
    CHECK_RAY(impl, pf(5.5f, 0.5f, 0.5f, 1.0f), pf(0.5f, 0.5f, 0.5f, 1.0f), ((Coord){0, 0, 0}),
              {5, 0, 0}, {4, 0, 0}, {3, 0, 0}, {2, 0, 0}, {1, 0, 0});
}

static void axis_y_positive(const Impl *impl) {
    CHECK_RAY(impl, pf(0.5f, 0.5f, 0.5f, 1.0f), pf(0.5f, 4.5f, 0.5f, 1.0f), ((Coord){0, 4, 0}),
              {0, 0, 0}, {0, 1, 0}, {0, 2, 0}, {0, 3, 0});
}

static void axis_y_negative(const Impl *impl) {
    CHECK_RAY(impl, pf(0.5f, 4.5f, 0.5f, 1.0f), pf(0.5f, 0.5f, 0.5f, 1.0f), ((Coord){0, 0, 0}),
              {0, 4, 0}, {0, 3, 0}, {0, 2, 0}, {0, 1, 0});
}

static void axis_z_positive(const Impl *impl) {
    CHECK_RAY(impl, pf(0.5f, 0.5f, 0.5f, 1.0f), pf(0.5f, 0.5f, 4.5f, 1.0f), ((Coord){0, 0, 4}),
              {0, 0, 0}, {0, 0, 1}, {0, 0, 2}, {0, 0, 3});
}

static void axis_z_negative(const Impl *impl) {
    CHECK_RAY(impl, pf(0.5f, 0.5f, 4.5f, 1.0f), pf(0.5f, 0.5f, 0.5f, 1.0f), ((Coord){0, 0, 0}),
              {0, 0, 4}, {0, 0, 3}, {0, 0, 2}, {0, 0, 1});
}

static void plane_xy_forward(const Impl *impl) {
    CHECK_RAY(impl, pf(0.5f, 0.5f, 0.5f, 1.0f), pf(3.5f, 1.7f, 0.5f, 1.0f), ((Coord){3, 1, 0}),
              {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {2, 1, 0});
}

static void plane_xy_reverse(const Impl *impl) {
    CHECK_RAY(impl, pf(3.5f, 1.7f, 0.5f, 1.0f), pf(0.5f, 0.5f, 0.5f, 1.0f), ((Coord){0, 0, 0}),
              {3, 1, 0}, {2, 1, 0}, {1, 1, 0}, {1, 0, 0});
}

static void plane_xz(const Impl *impl) {
    CHECK_RAY(impl, pf(0.5f, 0.5f, 0.5f, 1.0f), pf(3.5f, 0.5f, 1.7f, 1.0f), ((Coord){3, 0, 1}),
              {0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {2, 0, 1});
}

static void plane_yz(const Impl *impl) {
    CHECK_RAY(impl, pf(0.5f, 0.5f, 0.5f, 1.0f), pf(0.5f, 3.5f, 1.7f, 1.0f), ((Coord){0, 3, 1}),
              {0, 0, 0}, {0, 1, 0}, {0, 1, 1}, {0, 2, 1});
}

static void full_3d_forward(const Impl *impl) {
    CHECK_RAY(impl, pf(0.5f, 0.5f, 0.5f, 1.0f), pf(2.5f, 1.6f, 3.5f, 1.0f), ((Coord){2, 1, 3}),
              {0, 0, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {1, 1, 2}, {2, 1, 2});
}

static void full_3d_reverse(const Impl *impl) {
    CHECK_RAY(impl, pf(2.5f, 1.6f, 3.5f, 1.0f), pf(0.5f, 0.5f, 0.5f, 1.0f), ((Coord){0, 0, 0}),
              {2, 1, 3}, {2, 1, 2}, {1, 1, 2}, {1, 1, 1}, {1, 0, 1}, {0, 0, 1});
}

static void sensor_on_grid_line_2d(const Impl *impl) {
    /* Line y = 0.6x from the origin: crosses x=1 at t=0.4 (y=0.6), y=1 at
     * t=0.667 (x=1.67), x=2 at t=0.8. */
    CHECK_RAY(impl, pf(0.0f, 0.0f, 0.0f, 1.0f), pf(2.5f, 1.5f, 0.5f, 1.0f), ((Coord){2, 1, 0}),
              {0, 0, 0}, {1, 0, 0}, {1, 1, 0});
}

static void ray_across_page_boundary(const Impl *impl) {
    /* Hits span fine pages (0,0,0) and (1,0,0) along x. */
    CHECK_RAY(impl, pf(2.5f, 0.5f, 0.5f, 1.0f), pf(6.5f, 1.7f, 0.5f, 1.0f), ((Coord){6, 1, 0}),
              {2, 0, 0}, {3, 0, 0}, {4, 0, 0}, {4, 1, 0}, {5, 1, 0});
}

/* ----------------------------------- point inside the sensor voxel */

static void point_in_sensor_voxel_fresh(const Impl *impl) {
    void *v = plain(impl);
    EXPECT_VOXELS(add_point(v, SENSOR, pf(0.7f, 0.5f, 0.5f, 3.0f)), pi(0, 0, 0, 3));
    drop_voxelizer(v);
}

static void point_in_sensor_voxel_accumulates(const Impl *impl) {
    /* The target voxel only ever receives +i in every other arm, so the
     * degenerate arm must add as well instead of cancelling itself out. */
    void *v = plain(impl);
    EXPECT_VOXELS(add_point(v, SENSOR, pf(0.7f, 0.5f, 0.5f, 5.0f)), pi(0, 0, 0, 5));
    EXPECT_VOXELS(add_point(v, SENSOR, pf(0.7f, 0.5f, 0.5f, 3.0f)), pi(0, 0, 0, 8));
    drop_voxelizer(v);
}

/* ---------------------------------------------------- compress mode */

static void compress_construct_sets_bit(const Impl *impl) {
    void *v = compressed(impl);
    EXPECT_VOXELS(along_x(v, 0, 3, 0, 0, 1.0f), pi(0, 0, 0, 1u << 3));
    drop_voxelizer(v);
}

static void compress_no_recross_no_report(const Impl *impl) {
    void *v = compressed(impl);
    EXPECT_VOXELS(along_x(v, 0, 3, 0, 0, 1.0f), block(3, 0, 0, block_bit(3, 0, 0)));
    /* 1 -> 2 stays above the construct threshold: nothing to report, even
     * though the voxel itself changed. */
    EXPECT_NO_VOXELS(along_x(v, 0, 3, 0, 0, 1.0f));
    /* Probe: (3,0,0) holds 2, so one more hit does not destroy it. */
    EXPECT_VOXELS(along_x(v, 0, 7, 0, 0, 1.0f), block(7, 0, 0, block_bit(7, 0, 0)));
    drop_voxelizer(v);
}

static void compress_plain_changes_not_returned(const Impl *impl) {
    /* Below the construct threshold a voxel change is invisible in compress
     * mode, while plain mode reports it. */
    void *c = make(impl, 1.0f, 1, 1, 0, 5, true);
    EXPECT_NO_VOXELS(along_x(c, 0, 3, 0, 0, 1.0f));
    drop_voxelizer(c);
    void *p = make(impl, 1.0f, 1, 1, 0, 5, false);
    EXPECT_VOXELS(along_x(p, 0, 3, 0, 0, 1.0f), pi(3, 0, 0, 1));
    drop_voxelizer(p);
}

static void compress_destroy_clears_bit(const Impl *impl) {
    void *v = compressed(impl);
    EXPECT_VOXELS(along_x(v, 0, 3, 0, 0, 1.0f), block(3, 0, 0, block_bit(3, 0, 0)));
    /* Passes through (3,0,0): 1 -> 0, destroyed. Ends in (7,0,0): constructed. */
    EXPECT_VOXELS(along_x(v, 0, 7, 0, 0, 1.0f), block(3, 0, 0, 0),
                  block(7, 0, 0, block_bit(7, 0, 0)));
    drop_voxelizer(v);
}

static void compress_construct_threshold(const Impl *impl) {
    void *v = make(impl, 1.0f, 1, 1, 0, 3, true);
    EXPECT_NO_VOXELS(along_x(v, 0, 3, 0, 0, 1.0f));
    EXPECT_NO_VOXELS(along_x(v, 0, 3, 0, 0, 1.0f));
    EXPECT_VOXELS(along_x(v, 0, 3, 0, 0, 1.0f), block(3, 0, 0, block_bit(3, 0, 0)));
    drop_voxelizer(v);

    /* Jumping over the threshold in one call constructs as well. */
    v = make(impl, 1.0f, 1, 1, 0, 3, true);
    EXPECT_VOXELS(along_x(v, 0, 3, 0, 0, 7.0f), block(3, 0, 0, block_bit(3, 0, 0)));
    drop_voxelizer(v);
}

static void compress_destroy_threshold(const Impl *impl) {
    void *v = make(impl, 1.0f, 1, 1, 2, 5, true);
    EXPECT_VOXELS(along_x(v, 0, 3, 0, 0, 5.0f), block(3, 0, 0, block_bit(3, 0, 0)));
    /* 5 -> 4 stays above the destroy threshold; (7,0,0) -> 1 stays below
     * the construct threshold. */
    EXPECT_NO_VOXELS(along_x(v, 0, 7, 0, 0, 1.0f));
    /* 4 -> 2 reaches the destroy threshold. */
    EXPECT_VOXELS(along_x(v, 0, 7, 0, 0, 2.0f), block(3, 0, 0, 0));
    /* 2 -> 1 is already below: no second destroy. */
    EXPECT_NO_VOXELS(along_x(v, 0, 7, 0, 0, 1.0f));
    drop_voxelizer(v);
}

static void compress_bit_positions(const Impl *impl) {
    for (int32_t x = 0; x < 4; ++x) {
        for (int32_t y = 0; y < 4; ++y) {
            for (int32_t z = 0; z < 4; ++z) {
                void *v = compressed(impl);
                VoxelsUpdate update = from_above(v, x, y, z, 1.0f);
                PointI expected = pi(0, 0, z & ~1, 1u << (x + 4 * y + 16 * (z & 1)));
                if (update.len != 1 || !same_point(update.data[0], expected)) {
                    fprintf(stderr, "voxel (%d, %d, %d):\n", x, y, z);
                }
                check_update(update, &expected, 1, __FILE__, __LINE__);
                drop_voxelizer(v);
            }
        }
    }
}

static void compress_both_halves_same_page(const Impl *impl) {
    void *v = compressed(impl);
    /* Sensor in (0,0,1); one ray down into (0,0,0), one up into (0,0,2). */
    PointF points[] = {pf(0.5f, 0.5f, 0.5f, 1.0f), pf(0.5f, 0.5f, 2.5f, 1.0f)};
    EXPECT_VOXELS(add_points(v, pf(0.5f, 0.5f, 1.5f, 1.0f), points, ARRAY_LEN(points)),
                  block(0, 0, 0, block_bit(0, 0, 0)), block(0, 0, 2, block_bit(0, 0, 2)));
    drop_voxelizer(v);
}

static void compress_two_voxels_same_block(const Impl *impl) {
    void *v = compressed(impl);
    PointF points[] = {pf(0.5f, 0.5f, 0.5f, 1.0f), pf(1.5f, 1.5f, 1.5f, 1.0f)};
    /* One block, both bits, reported once. */
    EXPECT_VOXELS(add_points(v, pf(0.5f, 0.5f, 1.5f, 1.0f), points, ARRAY_LEN(points)),
                  pi(0, 0, 0, 1u | 1u << 21));
    drop_voxelizer(v);
}

static void compress_low_half_change_with_high_bits_present(const Impl *impl) {
    void *v = compressed(impl);
    EXPECT_VOXELS(from_above(v, 0, 0, 3, 1.0f), pi(0, 0, 2, 1u << 16));
    /* A low half change must report the low half, not the (non-zero) high one. */
    EXPECT_VOXELS(from_above(v, 1, 0, 0, 1.0f), pi(0, 0, 0, 1u << 1));
    drop_voxelizer(v);
}

static void compress_page_keys(const Impl *impl) {
    void *v = compressed(impl);
    /* Fine page (1,0,0) of compressed page (0,0,0). */
    EXPECT_VOXELS(along_x(v, 3, 4, 0, 0, 1.0f), pi(4, 0, 0, 1));
    /* Fine page (16,0,0): first slot of compressed page (1,0,0). */
    EXPECT_VOXELS(along_x(v, 63, 64, 0, 0, 1.0f), pi(64, 0, 0, 1));
    /* Fine page (-1,-1,-1): last slot of compressed page (-1,-1,-1). */
    EXPECT_VOXELS(from_above(v, -1, -1, -1, 1.0f), pi(-4, -4, -2, 1u << 31));
    drop_voxelizer(v);
}

static void compress_block_coords_far(const Impl *impl) {
    void *v = compressed(impl);
    EXPECT_VOXELS(from_above(v, 5, 9, 7, 1.0f), pi(4, 8, 6, 1u << 21));
    EXPECT_VOXELS(from_above(v, -5, -9, -6, 1.0f), pi(-8, -12, -6, 1u << 15));
    drop_voxelizer(v);
}

static void compress_mask_accumulates_across_calls(const Impl *impl) {
    void *v = compressed(impl);
    EXPECT_VOXELS(from_above(v, 0, 0, 0, 1.0f), pi(0, 0, 0, 1));
    /* The pack is the block's full current state, not a delta. */
    EXPECT_VOXELS(from_above(v, 1, 0, 0, 1.0f), pi(0, 0, 0, 0x3));
    EXPECT_VOXELS(from_above(v, 2, 0, 1, 1.0f), pi(0, 0, 0, 0x3 | 1u << 18));
    drop_voxelizer(v);
}

/* -------------------------------------------------------- max value */

static void max_value_caps_target(const Impl *impl) {
    void *v = make_capped(impl, 1.0f, 1, 1, 0, 1, 5, false);
    EXPECT_VOXELS(from_above(v, 3, 0, 0, 3.0f), pi(3, 0, 0, 3));
    EXPECT_VOXELS(from_above(v, 3, 0, 0, 3.0f), pi(3, 0, 0, 5));
    /* Already at the cap: nothing changes, nothing is reported. */
    EXPECT_NO_VOXELS(from_above(v, 3, 0, 0, 3.0f));
    drop_voxelizer(v);
}

/* --------------------------------------------- intensity multiplier */

static void intensity_multiplier_scales_hit_and_target(const Impl *impl) {
    void *v = make_full(impl, 1.0f, 2.5f, 2, 3, 0, 1, UINT32_MAX, false);
    /* Seeds (0,0,0) with (4 * 2.5) * 3 = 30. */
    seed(v, 1.0f, 0, 0, 0, 4.0f);
    /* (3 * 2.5) as u32 = 7, times 2 subtracted and times 3 added. */
    EXPECT_VOXELS(add_point(v, SENSOR, pf(3.5f, 0.5f, 0.5f, 3.0f)), pi(0, 0, 0, 30 - 7 * 2),
                  pi(3, 0, 0, 7 * 3));
    /* Scaled before truncation: (0.5 * 2.5) as u32 = 1. */
    EXPECT_VOXELS(from_above(v, 5, 0, 0, 0.5f), pi(5, 0, 0, 1 * 3));
    drop_voxelizer(v);
}

/* -------------------------------------------------- set multipliers */

static bool same_multipliers(Multipliers a, Multipliers b) {
    return a.intensity == b.intensity && a.hit == b.hit && a.target == b.target;
}

static void get_multipliers_returns_constructor_values(const Impl *impl) {
    void *v = plain(impl);
    CHECK(same_multipliers(get_multipliers(v), mult(1.0f, 1, 1)));
    drop_voxelizer(v);
    v = make_full(impl, 1.0f, 2.5f, 2, 3, 0, 1, UINT32_MAX, false);
    CHECK(same_multipliers(get_multipliers(v), mult(2.5f, 2, 3)));
    drop_voxelizer(v);
}

static void get_multipliers_returns_set_values(const Impl *impl) {
    const Multipliers values[] = {mult(2.5f, 2, 3), mult(0.0f, 0, 0),
                                  mult(-1.5f, UINT32_MAX, UINT32_MAX), mult(1.0f, 1, 1)};
    void *v = plain(impl);
    for (size_t k = 0; k < ARRAY_LEN(values); ++k) {
        set_multipliers(v, values[k]);
        CHECK(same_multipliers(get_multipliers(v), values[k]));
    }
    /* The last of several sets wins, adding points leaves it as it is. */
    set_multipliers(v, mult(2.5f, 2, 3));
    set_multipliers(v, mult(1.5f, 2, 3));
    drop_update(add_point(v, SENSOR, pf(3.5f, 0.5f, 0.5f, 1.0f)));
    CHECK(same_multipliers(get_multipliers(v), mult(1.5f, 2, 3)));
    drop_voxelizer(v);
}

static void set_multipliers_applies_to_next_call(const Impl *impl) {
    void *v = plain(impl);
    seed_at(v, 0, 0, 0, 20);
    PointF point = pf(3.5f, 0.5f, 0.5f, 3.0f);
    EXPECT_VOXELS(add_point(v, SENSOR, point), pi(0, 0, 0, 17), pi(3, 0, 0, 3));
    set_multipliers(v, mult(2.5f, 2, 3));
    /* (3 * 2.5) as u32 = 7, times 2 subtracted from and times 3 added to what
     * the voxels hold already. */
    EXPECT_VOXELS(add_point(v, SENSOR, point), pi(0, 0, 0, 17 - 7 * 2),
                  pi(3, 0, 0, 3 + 7 * 3));
    /* Setting the old ones back restores the old behaviour. */
    set_multipliers(v, mult(1.0f, 1, 1));
    EXPECT_VOXELS(add_point(v, SENSOR, point), pi(0, 0, 0, 0), pi(3, 0, 0, 24 + 3));
    drop_voxelizer(v);
}

static void set_multipliers_same_as_constructed(const Impl *impl) {
    const Multipliers values[] = {mult(1.5f, 2, 3), mult(0.5f, 1, 4)};
    for (size_t k = 0; k < ARRAY_LEN(SCENARIO_PARAMS); ++k) {
        const ScenarioParams *p = &SCENARIO_PARAMS[k];
        for (size_t n = 0; n < ARRAY_LEN(values); ++n) {
            const Multipliers m = values[n];
            void *set = make(impl, 1.0f, 1, 1, p->destroy_threshold, p->construct_threshold,
                             p->compress);
            set_multipliers(set, m);
            Snapshot a = scenario(set);
            Snapshot b = scenario(make_full(impl, 1.0f, m.intensity, m.hit, m.target,
                                            p->destroy_threshold, p->construct_threshold,
                                            UINT32_MAX, p->compress));
            char ctx[96];
            snprintf(ctx, sizeof ctx, "compress = %s, set to (%g, %u, %u)",
                     p->compress ? "true" : "false", (double)m.intensity, m.hit, m.target);
            check_snapshot_eq(&a, &b, ctx, __FILE__, __LINE__);
            snapshot_free(&a);
            snapshot_free(&b);
        }
    }
}

/* ------------------------------------------------------------ dumps */

static void get_all_points_empty(const Impl *impl) {
    void *v = plain(impl);
    EXPECT_NO_VOXELS(get_all_points(v));
    drop_voxelizer(v);
    v = compressed(impl);
    EXPECT_NO_VOXELS(get_all_points(v));
    drop_voxelizer(v);
}

static void get_all_points_single_target(const Impl *impl) {
    void *v = plain(impl);
    drop_update(from_above(v, 5, 6, 7, 3.0f));
    EXPECT_VOXELS(get_all_points(v), pi(5, 6, 7, 3));
    drop_voxelizer(v);
}

static void get_all_points_zero_intensity_target(const Impl *impl) {
    void *v = plain(impl);
    EXPECT_NO_VOXELS(from_above(v, 5, 6, 7, 0.0f));
    EXPECT_NO_VOXELS(get_all_points(v));
    drop_voxelizer(v);
}

static void get_all_points_emptied_page_gone(const Impl *impl) {
    void *v = plain(impl);
    drop_update(from_above(v, 0, 0, 0, 2.0f));
    /* Drops (0, 0, 0) to 0, which empties its page. */
    drop_update(along_x(v, 0, 5, 0, 0, 2.0f));
    EXPECT_VOXELS(get_all_points(v), pi(5, 0, 0, 2));
    drop_voxelizer(v);
}

static void get_all_points_negative_and_large_coords(const Impl *impl) {
    const PointI voxels[] = {pi(-1, -1, -1, 1),       pi(-4, 3, -5, 2),
                             pi(3, 4, -4, 3),         pi(63, -64, 64, 4),
                             pi(-70000, 70000, 0, 5), pi(1000000, -1000000, -1, 6)};
    void *v = plain(impl);
    for (size_t k = 0; k < ARRAY_LEN(voxels); ++k) {
        seed_at(v, voxels[k].x, voxels[k].y, voxels[k].z, voxels[k].i);
    }
    check_update(get_all_points(v), voxels, ARRAY_LEN(voxels), __FILE__, __LINE__);
    drop_voxelizer(v);
}

static void get_all_points_with_compress_returns_values(const Impl *impl) {
    void *v = make(impl, 1.0f, 1, 1, 2, 3, true);
    /* 2 stays between the thresholds, so only (-5, 6, 7) is constructed. */
    seed_at(v, 5, 6, 7, 2);
    seed_at(v, -5, 6, 7, 4);
    EXPECT_VOXELS(get_all_points(v), pi(5, 6, 7, 2), pi(-5, 6, 7, 4));
    EXPECT_CONSTRUCTED(v, pi(-5, 6, 7, 1));
    drop_voxelizer(v);
}

static void get_all_points_does_not_change_state(const Impl *impl) {
    for (size_t k = 0; k < ARRAY_LEN(SCENARIO_PARAMS); ++k) {
        const ScenarioParams *p = &SCENARIO_PARAMS[k];
        const char *ctx = p->compress ? "compress = true" : "compress = false";
        void *v = make(impl, 1.0f, 1, 1, p->destroy_threshold, p->construct_threshold,
                       p->compress);
        void *untouched = make(impl, 1.0f, 1, 1, p->destroy_threshold, p->construct_threshold,
                               p->compress);
        Snapshot first = run_scenario(v, true);
        Snapshot other = run_scenario(untouched, false);
        CHECK(first.dump.points_len > 0 && first.dump.constructed_len > 0);
        Dump again = dump(v);
        check_dump_eq(&again, &first.dump, ctx, __FILE__, __LINE__);
        /* The following calls change the same as without the dumps. */
        Snapshot a = run_scenario(v, false);
        Snapshot b = run_scenario(untouched, false);
        check_snapshot_eq(&a, &b, ctx, __FILE__, __LINE__);
        dump_free(&again);
        snapshot_free(&first);
        snapshot_free(&other);
        snapshot_free(&a);
        snapshot_free(&b);
        drop_voxelizer(v);
        drop_voxelizer(untouched);
    }
}

static void get_all_points_compressed_empty(const Impl *impl) {
    void *v = plain(impl);
    VoxelGroups groups = get_all_points_compressed(v);
    CHECK(groups.len == 0);
    drop_voxel_groups(groups);
    drop_voxelizer(v);
    v = compressed(impl);
    groups = get_all_points_compressed(v);
    CHECK(groups.len == 0);
    drop_voxel_groups(groups);
    drop_voxelizer(v);
}

static void get_all_points_compressed_single_voxel(const Impl *impl) {
    void *v = compressed(impl);
    drop_update(from_above(v, 5, 6, 7, 1.0f));
    VoxelGroups groups = get_all_points_compressed(v);
    CHECK(groups.len == 1);
    CHECK(same_point(groups.data[0].point, pi(0, 0, 0, 0)));
    /* Page (1, 1, 1) is word 0b111 of the group, voxel (1, 2, 3) of it is
     * bit 1 + 4 * 2 + 16 * 3. */
    for (size_t k = 0; k < POINTS_IN_VOXEL_GROUP; ++k) {
        CHECK(groups.data[0].values[k] == (k == 7 ? 1ull << 57 : 0));
    }
    drop_voxel_groups(groups);
    drop_voxelizer(v);
}

static void get_all_points_compressed_group_keys(const Impl *impl) {
    /* A group spans 16 fine pages, 64 voxels, along every axis. */
    static const struct {
        Coord voxel, key;
    } cases[] = {
        {{-1, -1, -1}, {-1, -1, -1}}, {{64, 0, 0}, {1, 0, 0}},     {{63, 63, 63}, {0, 0, 0}},
        {{-65, 0, 0}, {-2, 0, 0}},    {{0, -64, 128}, {0, -1, 2}},
    };
    for (size_t k = 0; k < ARRAY_LEN(cases); ++k) {
        const Coord voxel = cases[k].voxel, key = cases[k].key;
        void *v = compressed(impl);
        drop_update(from_above(v, voxel.x, voxel.y, voxel.z, 1.0f));
        VoxelGroups groups = get_all_points_compressed(v);
        if (groups.len != 1 || !same_point(groups.data[0].point, pi(key.x, key.y, key.z, 0))) {
            fail(__FILE__, __LINE__, "voxel (%d, %d, %d): %zu groups, expected one keyed "
                 "(%d, %d, %d)", voxel.x, voxel.y, voxel.z, (size_t)groups.len, key.x, key.y,
                 key.z);
        }
        drop_voxel_groups(groups);
        EXPECT_CONSTRUCTED(v, pi(voxel.x, voxel.y, voxel.z, 1));
        drop_voxelizer(v);
    }
}

static void get_all_points_compressed_destroyed_group_removed(const Impl *impl) {
    void *v = compressed(impl);
    drop_update(from_above(v, 5, 6, 7, 1.0f));
    /* Destroys (5, 6, 7) and constructs (70, 6, 7) in the next group. */
    drop_update(along_x(v, 5, 70, 6, 7, 1.0f));
    VoxelGroups groups = get_all_points_compressed(v);
    CHECK(groups.len == 1);
    CHECK(same_point(groups.data[0].point, pi(1, 0, 0, 0)));
    drop_voxel_groups(groups);
    EXPECT_CONSTRUCTED(v, pi(70, 6, 7, 1));
    drop_voxelizer(v);
}

static void get_all_points_compressed_plain_threshold(const Impl *impl) {
    /* Without compress a voxel counts as constructed once it reaches
     * construct_threshold. */
    void *v = make(impl, 1.0f, 1, 1, 0, 3, false);
    seed_at(v, 1, 2, 3, 2);
    seed_at(v, 5, 6, 7, 3);
    seed_at(v, 70, 0, 0, 4);
    EXPECT_CONSTRUCTED(v, pi(5, 6, 7, 1), pi(70, 0, 0, 1));
    drop_voxelizer(v);
    /* A threshold of 0 still leaves out voxels that are 0. */
    v = make(impl, 1.0f, 1, 1, 0, 0, false);
    seed_at(v, 1, 2, 3, 2);
    seed_at(v, 5, 6, 7, 3);
    seed_at(v, 70, 0, 0, 4);
    EXPECT_CONSTRUCTED(v, pi(1, 2, 3, 1), pi(5, 6, 7, 1), pi(70, 0, 0, 1));
    drop_voxelizer(v);
}

static int cmp_group(const void *lhs, const void *rhs) {
    return cmp_point_i(&((const VoxelGroup *)lhs)->point, &((const VoxelGroup *)rhs)->point);
}

static void get_all_points_compressed_plain_matches_compress_mode(const Impl *impl) {
    /* With thresholds 0 and 1 no voxel is between them, so both modes agree
     * on what is constructed. */
    VoxelGroups groups[2];
    for (int compress = 0; compress < 2; ++compress) {
        void *v = make(impl, 1.0f, 1, 1, 0, 1, compress);
        Snapshot ignored = run_scenario(v, false);
        snapshot_free(&ignored);
        groups[compress] = get_all_points_compressed(v);
        qsort(groups[compress].data, groups[compress].len, sizeof(VoxelGroup), cmp_group);
        drop_voxelizer(v);
    }
    CHECK(groups[0].len > 1);
    CHECK(groups[0].len == groups[1].len);
    for (size_t k = 0; k < groups[0].len; ++k) {
        CHECK(same_point(groups[0].data[k].point, groups[1].data[k].point));
        CHECK(memcmp(groups[0].data[k].values, groups[1].data[k].values,
                     sizeof groups[0].data[k].values) == 0);
    }
    drop_voxel_groups(groups[0]);
    drop_voxel_groups(groups[1]);
}

static void dump_matches_replayed_results(const Impl *impl) {
    for (size_t k = 0; k < ARRAY_LEN(SCENARIO_PARAMS); ++k) {
        const ScenarioParams *p = &SCENARIO_PARAMS[k];
        Snapshot s = scenario(
            make(impl, 1.0f, 1, 1, p->destroy_threshold, p->construct_threshold, p->compress));
        size_t len;
        PointI *replayed = replay(&s, &len);
        CHECK(len > 0);
        if (p->compress) {
            /* The results are blocks, the dump has every constructed voxel
             * of them. */
            size_t voxels_len;
            PointI *voxels = expand_blocks(replayed, len, &voxels_len);
            check_points(s.dump.constructed, s.dump.constructed_len, voxels, voxels_len,
                         __FILE__, __LINE__);
            free(voxels);
        } else {
            check_points(s.dump.points, s.dump.points_len, replayed, len, __FILE__, __LINE__);
            /* Construct threshold 1: every voxel that is not 0 is constructed. */
            for (size_t n = 0; n < len; ++n) {
                replayed[n].i = 1;
            }
            check_points(s.dump.constructed, s.dump.constructed_len, replayed, len, __FILE__,
                         __LINE__);
        }
        free(replayed);
        snapshot_free(&s);
    }
}

/* --------------------------------------------------------- scenario */

static void scenario_repeatable(const Impl *impl) {
    for (size_t k = 0; k < ARRAY_LEN(SCENARIO_PARAMS); ++k) {
        const ScenarioParams *p = &SCENARIO_PARAMS[k];
        Snapshot a = scenario(
            make(impl, 1.0f, 1, 1, p->destroy_threshold, p->construct_threshold, p->compress));
        for (size_t call = 0; call < SCENARIO_CALLS; ++call) {
            CHECK(a.lens[call] > 0);
        }
        Snapshot b = scenario(
            make(impl, 1.0f, 1, 1, p->destroy_threshold, p->construct_threshold, p->compress));
        check_snapshot_eq(&b, &a, p->compress ? "compress = true" : "compress = false",
                          __FILE__, __LINE__);
        snapshot_free(&a);
        snapshot_free(&b);
    }
}

/* ------------------------------------------------------ NULL inputs */

/* ------------------------------------------------------ downsampling */

/* Decodes get_all_downsampled and compares it with expected downsampled
 * voxels (i = 1), ignoring order. */
static void check_downsampled(const void *voxelizer, const PointI *expected,
                              size_t expected_len, const char *file, int line) {
    VoxelGroups groups = get_all_downsampled(voxelizer);
    size_t len;
    PointI *got = decode_groups(groups, &len);
    drop_voxel_groups(groups);
    check_points(got, len, expected, expected_len, file, line);
    free(got);
}
#define EXPECT_DOWNSAMPLED(voxelizer, ...)                                               \
    check_downsampled((voxelizer), VOXELS(__VA_ARGS__), ARRAY_LEN(VOXELS(__VA_ARGS__)), \
                      __FILE__, __LINE__)
#define EXPECT_NONE_DOWNSAMPLED(voxelizer) \
    check_downsampled((voxelizer), NULL, 0, __FILE__, __LINE__)

static void downsampling_params_validated(const Impl *impl) {
    void *v = plain(impl);
    CHECK(!set_downsampling_params(v, 4, 1));
    drop_voxelizer(v);
    v = compressed(impl);
    const uint8_t bad_sizes[] = {0, 1, 3, 6, 255};
    for (size_t k = 0; k < ARRAY_LEN(bad_sizes); ++k) {
        CHECK(!set_downsampling_params(v, bad_sizes[k], 1));
    }
    CHECK(!set_downsampling_params(v, 4, 0));
    CHECK(!set_downsampling_params(v, 4, 65));
    CHECK(set_downsampling_params(v, 4, 64));
    CHECK(set_downsampling_params(v, 2, 1));
    CHECK(set_downsampling_params(v, 128, 128u * 128u * 128u));
    CHECK(set_downsampling_params(v, 128, 1));
    /* A refused call keeps edge 128: voxel 100 is in D = 0 */
    CHECK(!set_downsampling_params(v, 3, 1));
    drop_update(from_above(v, 100, 0, 0, 1.0f));
    EXPECT_VOXELS(get_downsampled(v), pi(0, 0, 0, 1));
    drop_voxelizer(v);
}

static void downsampling_off_by_default(const Impl *impl) {
    void *v = compressed(impl);
    drop_update(from_above(v, 5, 6, 7, 1.0f));
    EXPECT_NO_VOXELS(get_downsampled(v));
    EXPECT_NONE_DOWNSAMPLED(v);
    drop_voxelizer(v);
}

static void downsampling_reports_changes(const Impl *impl) {
    void *v = compressed(impl);
    CHECK(set_downsampling_params(v, 4, 1));
    EXPECT_NO_VOXELS(get_downsampled(v));
    drop_update(from_above(v, 5, 6, 7, 1.0f));
    /* D = (1, 1, 1): block (0, 0, 0), bit 1 + 4 + 16 */
    EXPECT_VOXELS(get_downsampled(v), pi(0, 0, 0, 1u << 21));
    EXPECT_NO_VOXELS(get_downsampled(v));
    EXPECT_DOWNSAMPLED(v, pi(1, 1, 1, 1));
    /* Destroys (5, 6, 7), constructs (70, 6, 7): D = (17, 1, 1) */
    drop_update(along_x(v, 5, 70, 6, 7, 1.0f));
    EXPECT_VOXELS(get_downsampled(v), pi(0, 0, 0, 0), block(17, 1, 1, block_bit(17, 1, 1)));
    EXPECT_DOWNSAMPLED(v, pi(17, 1, 1, 1));
    drop_voxelizer(v);
}

static void downsampling_threshold(const Impl *impl) {
    /* Edge 2: voxels (2, 0, 0) and (3, 1, 1) are both in D = (1, 0, 0) */
    void *v = compressed(impl);
    CHECK(set_downsampling_params(v, 2, 2));
    drop_update(from_above(v, 2, 0, 0, 1.0f));
    EXPECT_NO_VOXELS(get_downsampled(v));
    drop_update(from_above(v, 3, 1, 1, 1.0f));
    EXPECT_VOXELS(get_downsampled(v), block(1, 0, 0, block_bit(1, 0, 0)));
    /* Destroys (2, 0, 0), constructs (9, 0, 0) alone in D = (4, 0, 0) */
    drop_update(along_x(v, 2, 9, 0, 0, 1.0f));
    EXPECT_VOXELS(get_downsampled(v), block(1, 0, 0, 0));
    EXPECT_NONE_DOWNSAMPLED(v);
    drop_voxelizer(v);
}

static void downsampling_clear_and_disable(const Impl *impl) {
    void *v = compressed(impl);
    CHECK(set_downsampling_params(v, 4, 1));
    drop_update(from_above(v, 0, 0, 0, 1.0f));
    EXPECT_VOXELS(get_downsampled(v), pi(0, 0, 0, 1));
    /* Everything again after the state got dropped */
    clear_downsampled(v);
    EXPECT_VOXELS(get_downsampled(v), pi(0, 0, 0, 1));
    disable_downsampling(v);
    drop_update(from_above(v, 4, 0, 0, 1.0f));
    EXPECT_NO_VOXELS(get_downsampled(v));
    EXPECT_NONE_DOWNSAMPLED(v);
    CHECK(set_downsampling_params(v, 4, 1));
    EXPECT_VOXELS(get_downsampled(v), pi(0, 0, 0, 1 | 1u << 1));
    drop_voxelizer(v);
}

static void clear_voxelizer_removes_everything(const Impl *impl) {
    void *v = plain(impl);
    seed_at(v, 5, 6, 7, 3);
    clear_voxelizer(v);
    EXPECT_NO_VOXELS(get_all_points(v));
    EXPECT_VOXELS(from_above(v, 5, 6, 7, 1.0f), pi(5, 6, 7, 1));
    drop_voxelizer(v);

    v = compressed(impl);
    CHECK(set_downsampling_params(v, 4, 1));
    drop_update(from_above(v, 5, 6, 7, 1.0f));
    EXPECT_VOXELS(get_downsampled(v), pi(0, 0, 0, 1u << 21));
    clear_voxelizer(v);
    EXPECT_NO_VOXELS(get_all_points(v));
    EXPECT_NONE_CONSTRUCTED(v);
    EXPECT_NO_VOXELS(get_downsampled(v));
    /* Like a new voxelizer, downsampling still on */
    EXPECT_VOXELS(from_above(v, 5, 6, 7, 1.0f), pi(4, 4, 6, block_bit(5, 6, 7)));
    EXPECT_VOXELS(get_downsampled(v), pi(0, 0, 0, 1u << 21));
    drop_voxelizer(v);
}

static void null_points_zero_count(const Impl *impl) {
    void *v = plain(impl);
    VoxelsUpdate update = add_points(v, SENSOR, NULL, 0);
    CHECK(update.len == 0);
    drop_update(update);
    drop_voxelizer(v);
}

static void null_points_nonzero_count(const Impl *impl) {
    void *v = plain(impl);
    VoxelsUpdate update = add_points(v, SENSOR, NULL, 3);
    CHECK(update.len == 0);
    drop_update(update);
    drop_voxelizer(v);
}

/* ------------------------------------------------- global (run once) */

static void single_and_multi_agree(const Impl *unused) {
    (void)unused;
    static const Impl single = {"single", IMPL_SINGLE, 0};
    static const uintptr_t thread_counts[] = {1, 2, 4, 8};
    for (size_t k = 0; k < ARRAY_LEN(SCENARIO_PARAMS); ++k) {
        const ScenarioParams *p = &SCENARIO_PARAMS[k];
        Snapshot expected = scenario(make(&single, 1.0f, 1, 1, p->destroy_threshold,
                                          p->construct_threshold, p->compress));
        for (size_t call = 0; call < SCENARIO_CALLS; ++call) {
            CHECK(expected.lens[call] > 0);
        }
        for (size_t t = 0; t < ARRAY_LEN(thread_counts); ++t) {
            Impl multi = {"multi", IMPL_MULTI, thread_counts[t]};
            Snapshot got = scenario(make(&multi, 1.0f, 1, 1, p->destroy_threshold,
                                         p->construct_threshold, p->compress));
            char ctx[64];
            snprintf(ctx, sizeof ctx, "compress = %s, threads = %zu",
                     p->compress ? "true" : "false", (size_t)thread_counts[t]);
            check_snapshot_eq(&got, &expected, ctx, __FILE__, __LINE__);
            snapshot_free(&got);
        }
        snapshot_free(&expected);
    }
}

static void multi_thread_count_zero(const Impl *unused) {
    (void)unused;
    /* 0 means the default thread count. */
    static const Impl multi_default = {"multi_0", IMPL_MULTI, 0};
    basic_1d(&multi_default);
}

#ifdef R3V_TEST_WGPU
static void single_and_wgpu_agree(const Impl *unused) {
    (void)unused;
    static const Impl single = {"single", IMPL_SINGLE, 0};
    static const Impl wgpu = {"wgpu", IMPL_WGPU, 0};
    for (size_t k = 0; k < ARRAY_LEN(SCENARIO_PARAMS); ++k) {
        const ScenarioParams *p = &SCENARIO_PARAMS[k];
        Snapshot expected = scenario(make(&single, 1.0f, 1, 1, p->destroy_threshold,
                                          p->construct_threshold, p->compress));
        for (size_t call = 0; call < SCENARIO_CALLS; ++call) {
            CHECK(expected.lens[call] > 0);
        }
        Snapshot got = scenario(make(&wgpu, 1.0f, 1, 1, p->destroy_threshold,
                                     p->construct_threshold, p->compress));
        check_snapshot_eq(&got, &expected, p->compress ? "compress = true" : "compress = false",
                          __FILE__, __LINE__);
        snapshot_free(&got);
        snapshot_free(&expected);
    }
}

static void wgpu_zero_entries_null(const Impl *unused) {
    (void)unused;
    CHECK(create_wgpu_voxelizer(1.0f, 1.0f, 1, 1, 0, 1, UINT32_MAX, false, 0, 1) == NULL);
}

static void wgpu_rejects_bad_max_probe(const Impl *unused) {
    (void)unused;
    CHECK(create_wgpu_voxelizer(1.0f, 1.0f, 1, 1, 0, 1, UINT32_MAX, false, 16, 0) == NULL);
    CHECK(create_wgpu_voxelizer(1.0f, 1.0f, 1, 1, 0, 1, UINT32_MAX, false, 16, 17) == NULL);
    /* Probing the whole table is fine */
    void *v = create_wgpu_voxelizer(1.0f, 1.0f, 1, 1, 0, 1, UINT32_MAX, false, 16, 16);
    CHECK(v != NULL);
    drop_voxelizer(v);
}

static void wgpu_memory_size_grows(const Impl *unused) {
    (void)unused;
    CHECK(wgpu_memory_size(1) > 0);
    CHECK(wgpu_memory_size(2) > wgpu_memory_size(1));
    CHECK(wgpu_memory_size(WGPU_TEST_ENTRIES) > wgpu_memory_size(2));
}
#else
static void wgpu_null_without_feature(const Impl *unused) {
    (void)unused;
    CHECK(create_wgpu_voxelizer(1.0f, 1.0f, 1, 1, 0, 1, UINT32_MAX, false, WGPU_TEST_ENTRIES,
                                WGPU_TEST_MAX_PROBE) == NULL);
    CHECK(wgpu_memory_size(WGPU_TEST_ENTRIES) == 0);
}
#endif

static void drop_voxelizer_null(const Impl *unused) {
    (void)unused;
    drop_voxelizer(NULL);
}

static void drop_update_empty(const Impl *unused) {
    (void)unused;
    VoxelsUpdate empty = {NULL, 0};
    drop_update(empty);
}

static void null_voxelizer(const Impl *unused) {
    (void)unused;
    PointF point = pf(3.5f, 0.5f, 0.5f, 1.0f);
    VoxelsUpdate update = add_points(NULL, SENSOR, &point, 1);
    CHECK(update.len == 0);
    drop_update(update);
}

static void multipliers_null_voxelizer(const Impl *unused) {
    (void)unused;
    set_multipliers(NULL, mult(2.5f, 2, 3));
    CHECK(same_multipliers(get_multipliers(NULL), mult(0.0f, 0, 0)));
}

static void dump_null_voxelizer(const Impl *unused) {
    (void)unused;
    VoxelsUpdate points = get_all_points(NULL);
    CHECK(points.data == NULL && points.len == 0);
    drop_update(points);
    VoxelGroups groups = get_all_points_compressed(NULL);
    CHECK(groups.data == NULL && groups.len == 0);
    drop_voxel_groups(groups);
}

static void downsampling_null_voxelizer(const Impl *unused) {
    (void)unused;
    CHECK(!set_downsampling_params(NULL, 4, 1));
    disable_downsampling(NULL);
    clear_voxelizer(NULL);
    clear_downsampled(NULL);
    VoxelsUpdate update = get_downsampled(NULL);
    CHECK(update.data == NULL && update.len == 0);
    drop_update(update);
    VoxelGroups groups = get_all_downsampled(NULL);
    CHECK(groups.data == NULL && groups.len == 0);
    drop_voxel_groups(groups);
}

static void drop_voxel_groups_empty(const Impl *unused) {
    (void)unused;
    VoxelGroups empty = {NULL, 0};
    drop_voxel_groups(empty);
}

static void dump_helpers_self_check(const Impl *unused) {
    (void)unused;
    static VoxelGroup group;
    /* Word 7 = 0b111 is page (1, 1, 1), 41 = 0b101001 is page (3, 0, 2). */
    group.point = pi(-1, 0, 2, 0);
    group.values[7] = 1ull << 57;
    group.values[41] = 1ull | 1ull << 63;
    VoxelGroups groups = {&group, 1};
    size_t len;
    PointI *voxels = decode_groups(groups, &len);
    const PointI expected[] = {pi(-64 + 5, 6, 128 + 7, 1), pi(-64 + 12, 0, 128 + 8, 1),
                               pi(-64 + 15, 3, 128 + 11, 1)};
    check_points(voxels, len, expected, ARRAY_LEN(expected), __FILE__, __LINE__);
    free(voxels);
    const PointI blocks[] = {block(-1, -1, -1, block_bit(-1, -1, -1)),
                             block(5, 6, 7, block_bit(5, 6, 7) | block_bit(4, 4, 6))};
    voxels = expand_blocks(blocks, ARRAY_LEN(blocks), &len);
    const PointI expanded[] = {pi(-1, -1, -1, 1), pi(5, 6, 7, 1), pi(4, 4, 6, 1)};
    check_points(voxels, len, expanded, ARRAY_LEN(expanded), __FILE__, __LINE__);
    free(voxels);
}

static void compress_helpers_self_check(const Impl *unused) {
    (void)unused;
    CHECK(block_bit(3, 3, 1) == 1u << 31);
    CHECK(block_bit(3, 3, 3) == 1u << 31);
    CHECK(same_point(block(3, 0, 0, block_bit(3, 0, 0)), pi(0, 0, 0, 1u << 3)));
    CHECK(same_point(block(5, 9, 7, 0), pi(4, 8, 6, 0)));
    CHECK(same_point(block(-1, -1, -1, block_bit(-1, -1, -1)), pi(-4, -4, -2, 1u << 31)));
    CHECK(same_point(block(-5, -9, -6, 0), pi(-8, -12, -6, 0)));
}

/* ------------------------------------------------------------ table */

#define PER_IMPL(fn) {#fn, fn, true}
#define GLOBAL(fn) {#fn, fn, false}

const TestCase TEST_CASES[] = {
    PER_IMPL(create_returns_non_null),
    PER_IMPL(create_drop_cycles),
    PER_IMPL(basic_1d),
    PER_IMPL(empty_points_no_change),
    PER_IMPL(returns_absolute_value_not_delta),
    PER_IMPL(sensor_intensity_ignored),
    PER_IMPL(intensity_truncated_toward_zero),
    PER_IMPL(zero_intensity_reports_nothing),
    PER_IMPL(resolution_scales_coords_not_intensity),
    PER_IMPL(resolution_scales_sensor_too),
    PER_IMPL(large_coords),
    PER_IMPL(negative_coords_use_floor),
    PER_IMPL(hit_multiplier_scales_hits),
    PER_IMPL(target_multiplier_scales_target),
    PER_IMPL(both_multipliers),
    PER_IMPL(hit_saturates_at_zero),
    PER_IMPL(hit_on_zero_voxel_not_reported),
    PER_IMPL(thresholds_ignored_without_compress),
    PER_IMPL(accumulates_across_calls),
    PER_IMPL(unchanged_voxel_not_reported),
    PER_IMPL(second_call_reports_only_its_changes),
    PER_IMPL(multiple_points_one_call),
    PER_IMPL(hits_skip_missing_pages),
    PER_IMPL(negative_page),
    PER_IMPL(axis_x_negative),
    PER_IMPL(axis_y_positive),
    PER_IMPL(axis_y_negative),
    PER_IMPL(axis_z_positive),
    PER_IMPL(axis_z_negative),
    PER_IMPL(plane_xy_forward),
    PER_IMPL(plane_xy_reverse),
    PER_IMPL(plane_xz),
    PER_IMPL(plane_yz),
    PER_IMPL(full_3d_forward),
    PER_IMPL(full_3d_reverse),
    PER_IMPL(sensor_on_grid_line_2d),
    PER_IMPL(ray_across_page_boundary),
    PER_IMPL(point_in_sensor_voxel_fresh),
    PER_IMPL(point_in_sensor_voxel_accumulates),
    PER_IMPL(compress_construct_sets_bit),
    PER_IMPL(compress_no_recross_no_report),
    PER_IMPL(compress_plain_changes_not_returned),
    PER_IMPL(compress_destroy_clears_bit),
    PER_IMPL(compress_construct_threshold),
    PER_IMPL(compress_destroy_threshold),
    PER_IMPL(compress_bit_positions),
    PER_IMPL(compress_both_halves_same_page),
    PER_IMPL(compress_two_voxels_same_block),
    PER_IMPL(compress_low_half_change_with_high_bits_present),
    PER_IMPL(compress_page_keys),
    PER_IMPL(compress_block_coords_far),
    PER_IMPL(compress_mask_accumulates_across_calls),
    PER_IMPL(max_value_caps_target),
    PER_IMPL(intensity_multiplier_scales_hit_and_target),
    PER_IMPL(get_multipliers_returns_constructor_values),
    PER_IMPL(get_multipliers_returns_set_values),
    PER_IMPL(set_multipliers_applies_to_next_call),
    PER_IMPL(set_multipliers_same_as_constructed),
    PER_IMPL(get_all_points_empty),
    PER_IMPL(get_all_points_single_target),
    PER_IMPL(get_all_points_zero_intensity_target),
    PER_IMPL(get_all_points_emptied_page_gone),
    PER_IMPL(get_all_points_negative_and_large_coords),
    PER_IMPL(get_all_points_with_compress_returns_values),
    PER_IMPL(get_all_points_does_not_change_state),
    PER_IMPL(get_all_points_compressed_empty),
    PER_IMPL(get_all_points_compressed_single_voxel),
    PER_IMPL(get_all_points_compressed_group_keys),
    PER_IMPL(get_all_points_compressed_destroyed_group_removed),
    PER_IMPL(get_all_points_compressed_plain_threshold),
    PER_IMPL(get_all_points_compressed_plain_matches_compress_mode),
    PER_IMPL(dump_matches_replayed_results),
    PER_IMPL(scenario_repeatable),
    PER_IMPL(downsampling_params_validated),
    PER_IMPL(downsampling_off_by_default),
    PER_IMPL(downsampling_reports_changes),
    PER_IMPL(downsampling_threshold),
    PER_IMPL(downsampling_clear_and_disable),
    PER_IMPL(clear_voxelizer_removes_everything),
    PER_IMPL(null_points_zero_count),
    PER_IMPL(null_points_nonzero_count),
    GLOBAL(single_and_multi_agree),
    GLOBAL(multi_thread_count_zero),
#ifdef R3V_TEST_WGPU
    GLOBAL(single_and_wgpu_agree),
    GLOBAL(wgpu_zero_entries_null),
    GLOBAL(wgpu_rejects_bad_max_probe),
    GLOBAL(wgpu_memory_size_grows),
#else
    GLOBAL(wgpu_null_without_feature),
#endif
    GLOBAL(drop_voxelizer_null),
    GLOBAL(drop_update_empty),
    GLOBAL(null_voxelizer),
    GLOBAL(multipliers_null_voxelizer),
    GLOBAL(dump_null_voxelizer),
    GLOBAL(downsampling_null_voxelizer),
    GLOBAL(drop_voxel_groups_empty),
    GLOBAL(dump_helpers_self_check),
    GLOBAL(compress_helpers_self_check),
};
const size_t TEST_CASE_COUNT = ARRAY_LEN(TEST_CASES);
