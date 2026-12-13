//! Public PnP, RANSAC, planar marker, and radial-distortion tests.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{
    PinholeIntrinsics, Pose6D, PoseError, RansacConfig, solve_planar_quad, solve_pnp,
    solve_pnp_ransac,
};
use nalgebra::{UnitQuaternion, Vector3};

fn correspondences(camera: &PinholeIntrinsics) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Pose6D) {
    let pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.15, -0.2, 0.1),
        Vector3::new(0.03, -0.01, 0.9),
    );
    let points = vec![
        [-0.15, -0.10, -0.05],
        [0.15, -0.10, 0.02],
        [0.14, 0.12, -0.04],
        [-0.12, 0.11, 0.06],
        [0.0, -0.02, 0.12],
        [0.08, 0.05, -0.10],
        [-0.07, -0.06, 0.09],
    ];
    let pixels = points
        .iter()
        .map(|point| camera.project(pose.transform_point(*point)).unwrap())
        .collect();
    (points, pixels, pose)
}

#[test]
fn pnp_validates_lengths_and_minimum_correspondence_count() {
    let camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    assert!(matches!(
        solve_pnp(&[[0.0; 3]; 4], &[[0.0; 2]; 3], &camera),
        Err(PoseError::LengthMismatch { .. })
    ));
    assert!(matches!(
        solve_pnp(&[[0.0; 3]; 3], &[[0.0; 2]; 3], &camera),
        Err(PoseError::InsufficientCorrespondences { .. })
    ));
    assert!(matches!(
        solve_pnp_ransac(
            &[[0.0; 3]; 3],
            &[[0.0; 2]; 3],
            &camera,
            RansacConfig::default()
        ),
        Err(PoseError::InsufficientCorrespondences { .. })
    ));
}

#[test]
fn ransac_special_cases_and_no_iterations_are_explicit() {
    let camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let (points, pixels, expected) = correspondences(&camera);
    let four =
        solve_pnp_ransac(&points[..4], &pixels[..4], &camera, RansacConfig::default()).unwrap();
    assert_eq!(four.inliers, 4);
    assert!(four.pose.translation_error(&expected) < 0.002);

    let none = solve_pnp_ransac(
        &points,
        &pixels,
        &camera,
        RansacConfig {
            max_iterations: 0,
            ..RansacConfig::default()
        },
    );
    assert!(matches!(
        none,
        Err(PoseError::InsufficientInliers { needed: 5, got: 0 })
    ));
}

#[test]
fn ransac_rejects_noise_without_a_consensus() {
    let camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let (points, _, _) = correspondences(&camera);
    let noise = [
        [32.0, 44.0],
        [570.0, 76.0],
        [122.0, 421.0],
        [488.0, 390.0],
        [310.0, 28.0],
        [76.0, 214.0],
        [611.0, 276.0],
    ];
    let result = solve_pnp_ransac(&points, &noise, &camera, RansacConfig::default());
    assert!(
        matches!(result, Err(PoseError::InsufficientInliers { needed, got } ) if needed == 5 && got < 5),
        "{result:?}"
    );
}

#[test]
fn distorted_correspondences_are_used_by_nonlinear_refinement() {
    let mut camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    camera.k1 = 0.04;
    camera.k2 = 0.005;
    let (points, pixels, expected) = correspondences(&camera);
    let result = solve_pnp(&points, &pixels, &camera).unwrap();
    assert!(result.pose.translation_error(&expected) < 0.003);
    assert!(result.pose.rotation_error_rad(&expected).to_degrees() < 0.5);
    assert!(result.rmse_px < 0.1);
}

#[test]
fn planar_quad_rejects_non_positive_size_or_degenerate_pixels() {
    let camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let same_pixels = [[200.0, 200.0]; 4];
    assert!(solve_planar_quad([0.0, 0.08], &same_pixels, &camera).is_err());
}

/// 20 well-spread correspondences on a known pose, with controlled pixel errors.
fn ransac_scene(camera: &PinholeIntrinsics) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Pose6D) {
    let pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.2, -0.1, 0.15),
        Vector3::new(0.02, -0.03, 1.0),
    );
    let points: Vec<[f32; 3]> = (0..20)
        .map(|i| {
            let t = i as f32;
            [
                0.2 * (t * 0.9).sin(),
                0.15 * (t * 1.7).cos(),
                0.12 * (t * 0.5).sin() * (t * 2.3).cos(),
            ]
        })
        .collect();
    let pixels = points
        .iter()
        .map(|point| camera.project(pose.transform_point(*point)).unwrap())
        .collect();
    (points, pixels, pose)
}

#[test]
fn ransac_counts_exactly_the_correspondences_within_the_threshold() {
    let camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let (points, mut pixels, expected) = ransac_scene(&camera);
    // Three gross outliers, one 6 px error and one 3 px error; the other 15 are exact.
    for index in [2, 9, 15] {
        pixels[index][0] += 55.0;
        pixels[index][1] -= 40.0;
    }
    pixels[5][0] += 6.0;
    pixels[11][1] += 3.0;

    let run = |threshold: f32, min_inliers: usize| {
        solve_pnp_ransac(
            &points,
            &pixels,
            &camera,
            RansacConfig {
                reprojection_threshold_px: threshold,
                min_inliers,
                ..RansacConfig::default()
            },
        )
    };

    let tight = run(1.5, 5).unwrap();
    assert_eq!(tight.inliers, 15, "only the exact correspondences");
    assert!(tight.pose.translation_error(&expected) < 1e-3);
    assert!(tight.pose.rotation_error_rad(&expected) < 1e-3);
    assert!(tight.rmse_px < 0.05, "{}", tight.rmse_px);

    let medium = run(4.0, 5).unwrap();
    assert_eq!(medium.inliers, 16, "adds the 3 px error, not the 6 px one");
    assert!(medium.pose.translation_error(&expected) < 5e-3);
    assert!(medium.rmse_px > tight.rmse_px && medium.rmse_px < 2.0);

    let loose = run(8.0, 5).unwrap();
    assert_eq!(
        loose.inliers, 17,
        "adds the 6 px error, not the gross outliers"
    );
    assert!(loose.rmse_px > medium.rmse_px && loose.rmse_px < 4.0);

    // The consensus size is a hard floor: exactly enough passes, one more fails.
    assert!(run(4.0, 16).is_ok());
    assert!(matches!(
        run(4.0, 17),
        Err(PoseError::InsufficientInliers {
            needed: 17,
            got: 16
        })
    ));
    // Floors below four are raised to four, never lowered.
    assert_eq!(run(4.0, 0).unwrap().inliers, 16);
}

#[test]
fn ransac_is_deterministic_per_seed_and_never_worse_with_more_iterations() {
    let camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let (points, mut pixels, expected) = ransac_scene(&camera);
    for index in [1, 4, 6, 8, 13, 17] {
        pixels[index] = [pixels[index][1] * 0.5, pixels[index][0] * 1.4];
    }
    let config = RansacConfig {
        seed: 99,
        ..RansacConfig::default()
    };
    let first = solve_pnp_ransac(&points, &pixels, &camera, config).unwrap();
    let again = solve_pnp_ransac(&points, &pixels, &camera, config).unwrap();
    assert_eq!(first, again);
    assert_eq!(first.inliers, 14);
    assert!(first.pose.translation_error(&expected) < 1e-3);

    // A single iteration may only ever find a smaller (or equal) consensus.
    let one = solve_pnp_ransac(
        &points,
        &pixels,
        &camera,
        RansacConfig {
            max_iterations: 1,
            min_inliers: 4,
            ..config
        },
    );
    if let Ok(one) = one {
        assert!(one.inliers <= first.inliers);
    }
}

#[test]
fn few_points_seen_obliquely_still_reproject_exactly() {
    // Regression: with four points at roll -0.5 / yaw -1.2 every analytic initializer landed in a
    // poor local minimum and `solve_pnp` returned a 23 px fit of perfectly clean data.
    let camera = PinholeIntrinsics::new(600.0, 500.0, 320.0, 240.0, 640, 480);
    let points = [
        [-0.15, -0.10, -0.05],
        [0.15, -0.10, 0.02],
        [0.14, 0.12, -0.04],
        [-0.12, 0.11, 0.06],
    ];
    let pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(-0.5, 0.3, -1.2),
        Vector3::new(-0.1, 0.02, 0.6),
    );
    let pixels = points.map(|point| camera.project(pose.transform_point(point)).unwrap());
    let solved = solve_pnp(&points, &pixels, &camera).unwrap();
    assert!(solved.rmse_px < 0.05, "{}", solved.rmse_px);
    assert_eq!(solved.inliers, 4);
}
