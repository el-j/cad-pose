//! Exact-geometry tests for the fiducial quad detector.
//!
//! Dark convex polygons are rasterized on a bright background, so the true corner positions are
//! known and the detector's sub-pixel accuracy, corner order and every rejection rule can be
//! checked against numbers rather than "something was found".
#![allow(clippy::unwrap_used, clippy::float_cmp)]

use cad_pose::{
    PinholeIntrinsics, Pose6D, QuadDetectorConfig, detect_and_solve_quads, detect_quads,
};
use nalgebra::{UnitQuaternion, Vector3};

const W: usize = 240;
const H: usize = 180;

fn canvas() -> Vec<u8> {
    vec![200; W * H]
}

/// Fills a convex polygon (corners in any winding) with `value`, sampling pixel centers.
fn fill(image: &mut [u8], corners: &[[f32; 2]], value: u8) {
    for y in 0..H {
        for x in 0..W {
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            let mut pos = false;
            let mut neg = false;
            for i in 0..corners.len() {
                let a = corners[i];
                let b = corners[(i + 1) % corners.len()];
                let side = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
                pos |= side > 0.0;
                neg |= side < 0.0;
            }
            if !(pos && neg) {
                image[y * W + x] = value;
            }
        }
    }
}

fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> [[f32; 2]; 4] {
    [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
}

fn rotated_rect(center: [f32; 2], half: [f32; 2], angle: f32) -> [[f32; 2]; 4] {
    let (s, c) = angle.sin_cos();
    [
        [-half[0], -half[1]],
        [half[0], -half[1]],
        [half[0], half[1]],
        [-half[0], half[1]],
    ]
    .map(|p| {
        [
            center[0] + c * p[0] - s * p[1],
            center[1] + s * p[0] + c * p[1],
        ]
    })
}

fn max_corner_error(found: &[[f32; 2]; 4], expected: &[[f32; 2]; 4]) -> f32 {
    found
        .iter()
        .zip(expected)
        .map(|(f, e)| (f[0] - e[0]).hypot(f[1] - e[1]))
        .fold(0.0, f32::max)
}

fn detect(image: &[u8]) -> Vec<[[f32; 2]; 4]> {
    detect_quads(image, W, H, &QuadDetectorConfig::default())
}

#[test]
fn axis_aligned_rectangle_corners_are_found_in_tl_tr_br_bl_order_to_a_fraction_of_a_pixel() {
    let truth = rect(60.0, 50.0, 140.0, 110.0);
    let mut image = canvas();
    fill(&mut image, &truth, 40);
    let quads = detect(&image);
    assert_eq!(quads.len(), 1);
    assert!(max_corner_error(&quads[0], &truth) < 0.35, "{:?}", quads[0]);
}

#[test]
fn rotated_and_skewed_quads_keep_clockwise_order_starting_at_the_top_left() {
    for degrees in [
        0.0_f32, 12.0, 30.0, 45.0, 75.0, 100.0, 170.0, 200.0, 290.0, 350.0,
    ] {
        let truth_unordered = rotated_rect([120.0, 90.0], [45.0, 28.0], degrees.to_radians());
        let mut image = canvas();
        fill(&mut image, &truth_unordered, 40);
        let found = detect(&image);
        assert_eq!(found.len(), 1, "{degrees} degrees");
        let q = found[0];
        // Clockwise in image space (y down) means positive shoelace sum.
        let signed: f32 = (0..4)
            .map(|i| q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1])
            .sum();
        assert!(signed > 0.0, "{degrees}: not clockwise");
        // Index 0 is the corner with the smallest x + y.
        let sums: Vec<f32> = q.iter().map(|p| p[0] + p[1]).collect();
        assert!(
            sums.iter().all(|s| *s >= sums[0] - 1e-3),
            "{degrees}: {sums:?}"
        );
        // Every true corner is matched by exactly one detected corner within a pixel.
        for t in truth_unordered {
            let best = q
                .iter()
                .map(|p| (p[0] - t[0]).hypot(p[1] - t[1]))
                .fold(f32::MAX, f32::min);
            assert!(best < 1.3, "{degrees}: corner {t:?} off by {best}");
        }
    }
    let skewed = [[50.0, 40.0], [150.0, 55.0], [135.0, 120.0], [40.0, 100.0]];
    let mut image = canvas();
    fill(&mut image, &skewed, 40);
    let found = detect(&image);
    assert_eq!(found.len(), 1);
    assert!(max_corner_error(&found[0], &skewed) < 1.3, "{:?}", found[0]);
}

#[test]
fn several_quads_are_all_reported_and_contrast_is_judged_locally() {
    let a = rect(20.0, 20.0, 80.0, 70.0);
    let b = rotated_rect([170.0, 60.0], [25.0, 20.0], 0.4);
    let c = rect(30.0, 110.0, 100.0, 160.0);
    let mut image = canvas();
    for quad in [&a[..], &b[..], &c[..]] {
        fill(&mut image, quad, 40);
    }
    // A brightness ramp across the frame must not hide the darker-than-neighbours quads.
    for y in 0..H {
        for x in 0..W {
            let v = &mut image[y * W + x];
            *v = (u16::from(*v) * 3 / 4 + (x as u16) / 5).min(255) as u8;
        }
    }
    assert_eq!(detect(&image).len(), 3);
}

#[test]
fn rejection_rules_apply_on_the_documented_side_of_each_threshold() {
    let big = rect(60.0, 40.0, 160.0, 120.0);
    let mut image = canvas();
    fill(&mut image, &big, 40);
    let with = |config: QuadDetectorConfig| detect_quads(&image, W, H, &config).len();
    let base = QuadDetectorConfig::default();
    assert_eq!(with(base), 1);

    // A large solid target is seen as a ring (interior pixels equal their local mean), so its
    // component area is well below the 8000 px quad area but far above these limits.
    assert_eq!(
        with(QuadDetectorConfig {
            min_area_px: 1_000.0,
            ..base
        }),
        1
    );
    assert_eq!(
        with(QuadDetectorConfig {
            min_area_px: 8_100.0,
            ..base
        }),
        0
    );
    assert_eq!(
        with(QuadDetectorConfig {
            min_area_px: -5.0,
            ..base
        }),
        1,
        "negative means zero"
    );
    assert_eq!(
        with(QuadDetectorConfig {
            max_area_fraction: 0.3,
            ..base
        }),
        1
    );
    assert_eq!(
        with(QuadDetectorConfig {
            max_area_fraction: 0.01,
            ..base
        }),
        0
    );
    assert_eq!(
        with(QuadDetectorConfig {
            max_area_fraction: 9.0,
            ..base
        }),
        1,
        "clamped to one"
    );
    assert_eq!(
        with(QuadDetectorConfig {
            max_area_fraction: -1.0,
            ..base
        }),
        0,
        "clamped to zero"
    );

    let mut small = canvas();
    fill(&mut small, &rect(100.0, 80.0, 114.0, 94.0), 40);
    assert_eq!(
        detect(&small).len(),
        0,
        "196 px is below the default 250 px"
    );
    let lenient = QuadDetectorConfig {
        min_area_px: 100.0,
        ..base
    };
    assert_eq!(detect_quads(&small, W, H, &lenient).len(), 1);
    let mut tiny = canvas();
    fill(&mut tiny, &rect(100.0, 80.0, 108.0, 88.0), 40);
    assert_eq!(
        detect_quads(
            &tiny,
            W,
            H,
            &QuadDetectorConfig {
                min_area_px: 0.0,
                ..base
            }
        )
        .len(),
        0,
        "a 64 px square is below the 100 px fit floor"
    );

    // Anything touching the frame border is cut off and cannot be a whole marker.
    for touching in [
        rect(0.0, 40.0, 80.0, 100.0),
        rect(160.0, 40.0, 240.0, 100.0),
        rect(60.0, 0.0, 140.0, 60.0),
        rect(60.0, 120.0, 140.0, 180.0),
        rect(1.0, 40.0, 80.0, 100.0),
        rect(60.0, 1.0, 140.0, 60.0),
        rect(160.0, 40.0, 239.0, 100.0),
        rect(60.0, 120.0, 140.0, 179.0),
    ] {
        let mut border = canvas();
        fill(&mut border, &touching, 40);
        assert_eq!(detect(&border).len(), 0, "{touching:?}");
    }
    // Just clear of the border it is accepted.
    let mut clear = canvas();
    fill(&mut clear, &rect(5.0, 40.0, 80.0, 100.0), 40);
    assert_eq!(detect(&clear).len(), 1);
    for inside in [
        rect(2.0, 40.0, 80.0, 100.0),
        rect(60.0, 2.0, 140.0, 60.0),
        rect(160.0, 40.0, 238.0, 100.0),
        rect(60.0, 120.0, 140.0, 178.0),
    ] {
        let mut image = canvas();
        fill(&mut image, &inside, 40);
        assert_eq!(detect(&image).len(), 1, "{inside:?}");
    }

    // A disc fills only ~64 % of its hull-quad: rejected at the default 0.85, accepted at 0.5.
    let mut disc = canvas();
    let disc_points: Vec<[f32; 2]> = (0..96)
        .map(|i| {
            let a = i as f32 / 96.0 * std::f32::consts::TAU;
            [120.0 + 38.0 * a.cos(), 90.0 + 38.0 * a.sin()]
        })
        .collect();
    fill(&mut disc, &disc_points, 40);
    assert_eq!(detect(&disc).len(), 0);
    let loose = QuadDetectorConfig {
        min_fill_ratio: 0.5,
        ..base
    };
    assert_eq!(detect_quads(&disc, W, H, &loose).len(), 1);
    let impossible = QuadDetectorConfig {
        min_fill_ratio: 7.0,
        ..base
    };
    assert_eq!(
        detect_quads(&image, W, H, &impossible).len(),
        0,
        "ratio clamps to 1.0 > any quad"
    );

    // A triangle has no fourth corner.
    let mut triangle = canvas();
    fill(
        &mut triangle,
        &[[60.0, 130.0], [180.0, 130.0], [120.0, 30.0]],
        40,
    );
    assert_eq!(detect(&triangle).len(), 0);
}

#[test]
fn contrast_threshold_and_window_radius_behave_as_documented() {
    let truth = rect(60.0, 50.0, 140.0, 110.0);
    // A faint quad: 20 grey levels darker than the background.
    let mut faint = canvas();
    fill(&mut faint, &truth, 180);
    let base = QuadDetectorConfig::default();
    let find = |config: QuadDetectorConfig| detect_quads(&faint, W, H, &config).len();
    assert_eq!(
        find(QuadDetectorConfig {
            threshold_offset: 5,
            ..base
        }),
        1
    );
    assert_eq!(
        find(QuadDetectorConfig {
            threshold_offset: 60,
            ..base
        }),
        0
    );
    // Smaller radius sees only the local contrast; radii below 3 are raised to 3.
    assert_eq!(
        detect_quads(
            &faint,
            W,
            H,
            &QuadDetectorConfig {
                window_radius: 0,
                threshold_offset: 5,
                ..base
            }
        ),
        detect_quads(
            &faint,
            W,
            H,
            &QuadDetectorConfig {
                window_radius: 3,
                threshold_offset: 5,
                ..base
            }
        )
    );
    // A huge radius still works (windows are clipped to the frame).
    let mut dark = canvas();
    fill(&mut dark, &truth, 40);
    assert_eq!(
        detect_quads(
            &dark,
            W,
            H,
            &QuadDetectorConfig {
                window_radius: 500,
                ..base
            }
        )
        .len(),
        1
    );
    // A light quad on a dark background is not a dark target.
    let mut inverted = vec![40_u8; W * H];
    fill(&mut inverted, &truth, 200);
    assert!(
        detect(&inverted)
            .iter()
            .all(|q| max_corner_error(q, &truth) > 3.0)
    );
}

#[test]
fn degenerate_frames_return_nothing_instead_of_panicking() {
    let config = QuadDetectorConfig::default();
    assert!(detect_quads(&[], 0, 0, &config).is_empty());
    assert!(detect_quads(&[0; 15 * 100], 15, 100, &config).is_empty());
    assert!(detect_quads(&[0; 100 * 15], 100, 15, &config).is_empty());
    assert!(
        detect_quads(&[0; 10], W, H, &config).is_empty(),
        "buffer too short"
    );
    assert!(
        detect_quads(&vec![128; W * H], W, H, &config).is_empty(),
        "flat frame"
    );
    assert!(detect_quads(&[0; 16 * 16], 16, 16, &config).is_empty());
    assert!(
        detect_quads(&[], usize::MAX, usize::MAX, &config).is_empty(),
        "overflowing size"
    );
}

fn project_square(camera: &PinholeIntrinsics, pose: &Pose6D, size: [f32; 2]) -> [[f32; 2]; 4] {
    let (hx, hy) = (size[0] * 0.5, size[1] * 0.5);
    [
        [-hx, -hy, 0.0],
        [hx, -hy, 0.0],
        [hx, hy, 0.0],
        [-hx, hy, 0.0],
    ]
    .map(|p| camera.project(pose.transform_point(p)).unwrap())
}

#[test]
fn detect_and_solve_returns_poses_sorted_by_area_with_consistent_numbers() {
    let camera = PinholeIntrinsics::new(260.0, 260.0, 120.0, 90.0, W as u32, H as u32);
    let near = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.15, -0.25, 0.2),
        Vector3::new(-0.06, -0.02, 0.55),
    );
    let far = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(-0.1, 0.2, -0.3),
        Vector3::new(0.1, 0.05, 0.9),
    );
    let size = [0.12, 0.09];
    let near_corners = project_square(&camera, &near, size);
    let far_corners = project_square(&camera, &far, size);
    let mut image = canvas();
    // Paint the far one first so the ordering below cannot come from scan order.
    fill(&mut image, &far_corners, 40);
    fill(&mut image, &near_corners, 40);

    let config = QuadDetectorConfig {
        min_area_px: 150.0,
        ..QuadDetectorConfig::default()
    };
    let found = detect_and_solve_quads(&image, W, H, size, &camera, &config);
    assert_eq!(found.len(), 2);
    assert!(found[0].area_px > found[1].area_px, "largest first");
    let shoelace = |q: &[[f32; 2]; 4]| {
        (0..4)
            .map(|i| q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1])
            .sum::<f32>()
            .abs()
            * 0.5
    };
    for quad in &found {
        assert!((quad.area_px - shoelace(&quad.corners)).abs() < 1e-2);
        assert!(quad.rmse_px < 1.5, "{}", quad.rmse_px);
        let center = [
            quad.corners.iter().map(|c| c[0]).sum::<f32>() / 4.0,
            quad.corners.iter().map(|c| c[1]).sum::<f32>() / 4.0,
        ];
        assert_eq!(quad.center_px(), [center[0], center[1]].map(|v| v));
    }
    let near_found = &found[0];
    assert!(
        near_found.pose.translation_error(&near) < 0.02,
        "{}",
        near_found.pose.translation_error(&near)
    );
    assert!(near_found.pose.rotation_error_rad(&near) < 0.12);
    assert!(found[1].pose.translation_error(&far) < 0.05);
    // Degenerate marker sizes produce no poses rather than garbage.
    assert!(detect_and_solve_quads(&image, W, H, [0.0, 0.09], &camera, &config).is_empty());
}

/// `width x height` canvas of 200 with the axis-aligned pixel block `x0..x1` x `y0..y1` set to 40.
fn block_image(width: usize, height: usize, x: (usize, usize), y: (usize, usize)) -> Vec<u8> {
    let mut image = vec![200_u8; width * height];
    for row in y.0..y.1 {
        image[row * width + x.0..row * width + x.1].fill(40);
    }
    image
}

#[test]
fn frames_narrower_or_shorter_than_16_pixels_are_refused() {
    let config = QuadDetectorConfig::default();
    // A 10 x 30 block fits (and is found) in a 16-pixel-wide or 16-pixel-high frame...
    let tall = block_image(16, 40, (3, 13), (5, 35));
    assert_eq!(detect_quads(&tall, 16, 40, &config).len(), 1);
    let wide = block_image(40, 16, (5, 35), (3, 13));
    assert_eq!(detect_quads(&wide, 40, 16, &config).len(), 1);
    // ...but one pixel less in either direction refuses the frame, even though a 9 x 30 block
    // would be found by the detector itself.
    let narrow = block_image(15, 40, (3, 12), (5, 35));
    assert!(detect_quads(&narrow, 15, 40, &config).is_empty());
    let short = block_image(40, 15, (5, 35), (3, 12));
    assert!(detect_quads(&short, 40, 15, &config).is_empty());
}

#[test]
fn component_area_limits_are_exact_pixel_counts() {
    // A solid 20 x 20 block in a 64 x 64 frame: with the default 31 x 31 window every block pixel
    // is darker than its local mean, so the component is exactly 400 pixels. 400 / 4096 is the
    // exact f32 0.09765625, so both limits can be put exactly on the count.
    let image = block_image(64, 64, (22, 42), (22, 42));
    let count = |min_area_px: f32, max_area_fraction: f32| {
        detect_quads(
            &image,
            64,
            64,
            &QuadDetectorConfig {
                min_area_px,
                max_area_fraction,
                ..QuadDetectorConfig::default()
            },
        )
        .len()
    };
    assert_eq!(count(400.0, 1.0), 1, "area == min is accepted");
    assert_eq!(count(400.5, 1.0), 0, "a single extra pixel would be needed");
    assert_eq!(count(0.0, 400.0 / 4096.0), 1, "area == max is accepted");
    assert_eq!(count(0.0, 399.0 / 4096.0), 0);
    let found = detect_quads(&image, 64, 64, &QuadDetectorConfig::default());
    assert!(
        max_corner_error(
            &found[0],
            &[[22.0, 22.0], [42.0, 22.0], [42.0, 42.0], [22.0, 42.0]]
        ) < 0.05,
        "{found:?}"
    );
}
