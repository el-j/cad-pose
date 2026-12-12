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
