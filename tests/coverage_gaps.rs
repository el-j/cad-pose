//! Public-API tests for branches that the scenario tests did not reach: robust-cost helpers,
//! direct shape/marker-model solving and its error paths, and an exact Sobel/blur regression.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{
    DistanceFieldWorkspace, IdentifiedMarkerObservation, IdentifiedShapeDefinition,
    IdentifiedShapeObservation, MarkerDefinition, MarkerModelDefinition, PinholeIntrinsics, Pose6D,
    PoseError, RansacConfig, RefinedPose, solve_identified_marker, solve_identified_marker_model,
    solve_identified_shape,
};
use nalgebra::{UnitQuaternion, Vector3};

fn camera() -> PinholeIntrinsics {
    PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480)
}

fn refined(initial: f32, last: f32) -> RefinedPose {
    RefinedPose {
        pose: Pose6D::identity(),
        mean_residual_px: 0.0,
        inlier_ratio: 1.0,
        inliers: 10,
        converged: true,
        initial_robust_cost: initial,
        final_robust_cost: last,
    }
}

#[test]
fn refined_pose_improvement_handles_every_cost_case() {
    assert!(refined(10.0, 4.0).improved());
    assert!(!refined(4.0, 4.0).improved());
    assert!(!refined(4.0, 10.0).improved());
    assert!((refined(10.0, 4.0).relative_improvement() - 0.6).abs() < 1.0e-6);
    // Worse than the start is clamped to zero; a perfect fit is clamped to one.
    assert_eq!(refined(4.0, 10.0).relative_improvement(), 0.0);
    assert_eq!(refined(4.0, -1.0).relative_improvement(), 1.0);
    // A non-positive or non-finite starting cost cannot define a relative improvement.
    assert_eq!(refined(0.0, 0.0).relative_improvement(), 0.0);
    assert_eq!(refined(-1.0, 0.0).relative_improvement(), 0.0);
    assert_eq!(refined(f32::NAN, 0.0).relative_improvement(), 0.0);
    assert_eq!(refined(f32::INFINITY, 0.0).relative_improvement(), 0.0);
}

fn skewed_corners() -> [[f32; 3]; 4] {
    [
        [-0.08, -0.04, 0.0],
        [0.10, -0.05, 0.0],
        [0.07, 0.06, 0.0],
        [-0.09, 0.04, 0.0],
    ]
}

#[test]
fn marker_model_solves_directly_and_reports_id_mismatch() {
    let camera = camera();
    let pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.1, -0.1, 0.2),
        Vector3::new(0.0, 0.0, 0.9),
    );
    let corners = skewed_corners().map(|p| camera.project(pose.transform_point(p)).unwrap());
    let definition = MarkerModelDefinition {
        id: 3,
        corners_3d: skewed_corners(),
    };
    let solved = solve_identified_marker_model(
        IdentifiedMarkerObservation { id: 3, corners },
        definition,
        &camera,
    )
    .unwrap();
    assert_eq!(solved.id, 3);
    assert!(solved.pnp.pose.translation_error(&pose) < 2.0e-3);
    assert!(solved.area_px > 0.0);
    assert_eq!(solved.corners, corners);

    let mismatch = solve_identified_marker_model(
        IdentifiedMarkerObservation { id: 4, corners },
        definition,
        &camera,
    );
    assert!(matches!(
        mismatch,
        Err(PoseError::MarkerIdMismatch {
            expected: 3,
            got: 4
        })
    ));
}

#[test]
fn rectangular_marker_rejects_degenerate_size_and_id_mismatch() {
    let camera = camera();
    let pose = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 0.8));
    let half = 0.04_f32;
    let model = [
        [-half, -half, 0.0],
        [half, -half, 0.0],
        [half, half, 0.0],
        [-half, half, 0.0],
    ];
    let corners = model.map(|p| camera.project(pose.transform_point(p)).unwrap());
    let observation = IdentifiedMarkerObservation { id: 1, corners };
    for size_xy in [[0.0, 0.08], [0.08, 0.0], [-0.08, 0.08], [0.08, -0.08]] {
        assert_eq!(
            solve_identified_marker(observation, MarkerDefinition { id: 1, size_xy }, &camera)
                .unwrap_err(),
            PoseError::DegenerateGeometry
        );
    }
    assert!(matches!(
        solve_identified_marker(
            observation,
            MarkerDefinition {
                id: 2,
                size_xy: [0.08, 0.08]
            },
            &camera
        ),
        Err(PoseError::MarkerIdMismatch {
            expected: 2,
            got: 1
        })
    ));
    let ok = solve_identified_marker(
        observation,
        MarkerDefinition {
            id: 1,
            size_xy: [0.08, 0.08],
        },
        &camera,
    )
    .unwrap();
    assert!(ok.rmse_px < 0.5);
}

#[test]
fn shape_solver_checks_ids_lengths_and_uses_the_four_point_path() {
    let camera = camera();
    let pose = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 0.9));
    let model = skewed_corners();
    let pixels: Vec<[f32; 2]> = model
        .iter()
        .map(|p| camera.project(pose.transform_point(*p)).unwrap())
        .collect();
    let definition = IdentifiedShapeDefinition {
        id: 5,
        points_3d: &model,
    };
    let solved = solve_identified_shape(
        IdentifiedShapeObservation {
            id: 5,
            points_2d: &pixels,
        },
        definition,
        &camera,
        RansacConfig::default(),
    )
    .unwrap();
    assert_eq!(solved.id, 5);
    assert_eq!(solved.correspondences, 4);

    assert!(matches!(
        solve_identified_shape(
            IdentifiedShapeObservation {
                id: 6,
                points_2d: &pixels
            },
            definition,
            &camera,
            RansacConfig::default()
        ),
        Err(PoseError::MarkerIdMismatch {
            expected: 5,
            got: 6
        })
    ));
    assert!(matches!(
        solve_identified_shape(
            IdentifiedShapeObservation {
                id: 5,
                points_2d: &pixels[..3]
            },
            definition,
            &camera,
            RansacConfig::default()
        ),
        Err(PoseError::LengthMismatch {
            len_3d: 4,
            len_2d: 3
        })
    ));
}

/// Deterministic noise image; the exact edge count pins the 3x3 blur weights and Sobel kernels.
#[test]
fn sobel_and_blur_are_pinned_by_an_exact_edge_count() {
    let (width, height) = (48_usize, 40_usize);
    let mut state = 0x1234_5678_u32;
    let mut image = vec![0_u8; width * height];
    for pixel in &mut image {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *pixel = (state >> 24) as u8;
    }
    // A bright block gives strong, regular edges on top of the noise.
    for y in 10..30 {
        for x in 12..36 {
            image[y * width + x] = 250;
        }
    }
    let mut workspace = DistanceFieldWorkspace::new(width, height);
    let edges = workspace.compute_from_gray(&image, width, height, 60);
    assert_eq!(edges, EXPECTED_EDGES);
}

const EXPECTED_EDGES: usize = 449;
