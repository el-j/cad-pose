//! Public quadrilateral detector and detector-to-pose integration tests.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{
    PinholeIntrinsics, Pose6D, QuadDetectorConfig, detect_and_solve_quads, detect_quads,
};
use nalgebra::{UnitQuaternion, Vector3};

fn square_image(width: usize, height: usize) -> Vec<u8> {
    let mut image = vec![220_u8; width * height];
    for y in 60..180 {
        for x in 90..230 {
            image[y * width + x] = 20;
        }
    }
    image
}

#[test]
fn detector_returns_empty_for_invalid_inputs_and_rejects_circles() {
    let config = QuadDetectorConfig::default();
    assert!(detect_quads(&[0_u8; 8], 4, 2, &config).is_empty());
    assert!(detect_quads(&[0_u8; 8], 16, 16, &config).is_empty());

    let mut circle = vec![220_u8; 320 * 240];
    for y in 40..200 {
        for x in 80..240 {
            let dx = x as f32 - 160.0;
            let dy = y as f32 - 120.0;
            if dx * dx + dy * dy < 60.0_f32.powi(2) {
                circle[y * 320 + x] = 20;
            }
        }
    }
    assert!(
        detect_quads(
            &circle,
            320,
            240,
            &QuadDetectorConfig {
                min_fill_ratio: 0.9,
                ..config
            },
        )
        .is_empty()
    );
}

#[test]
fn square_detection_and_pose_solution_are_end_to_end() {
    let width = 320;
    let height = 240;
    let image = square_image(width, height);
    let corners = detect_quads(&image, width, height, &QuadDetectorConfig::default());
    assert_eq!(corners.len(), 1);
    assert!(corners[0].iter().all(|p| p[0] >= 0.0 && p[1] >= 0.0));

    let camera = PinholeIntrinsics::new(360.0, 360.0, 160.0, 120.0, 320, 240);
    let found = detect_and_solve_quads(
        &image,
        width,
        height,
        [0.08, 0.06857143],
        &camera,
        &QuadDetectorConfig::default(),
    );
    assert_eq!(found.len(), 1);
    assert!(found[0].rmse_px < 4.0);
    assert!(found[0].pose.translation.z > 0.0);
    assert!(found[0].area_px > 0.0);
}

#[test]
fn identified_marker_batches_support_multiple_different_shapes() {
    use cad_pose::{IdentifiedMarkerObservation, MarkerModelDefinition, solve_identified_markers};
    let camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let definitions = [
        MarkerModelDefinition {
            id: 10,
            corners_3d: [
                [-0.08, -0.04, 0.0],
                [0.10, -0.05, 0.0],
                [0.07, 0.06, 0.0],
                [-0.09, 0.04, 0.0],
            ],
        },
        MarkerModelDefinition {
            id: 20,
            corners_3d: [
                [-0.03, -0.03, 0.0],
                [0.05, -0.02, 0.0],
                [0.04, 0.04, 0.0],
                [-0.02, 0.05, 0.0],
            ],
        },
    ];
    let poses = [
        Pose6D::from_parts(
            nalgebra::UnitQuaternion::identity(),
            nalgebra::Vector3::new(-0.15, 0.0, 0.9),
        ),
        Pose6D::from_parts(
            nalgebra::UnitQuaternion::from_euler_angles(0.1, -0.15, 0.2),
            nalgebra::Vector3::new(0.15, 0.0, 1.0),
        ),
    ];
    let observations = std::array::from_fn::<_, 2, _>(|index| IdentifiedMarkerObservation {
        id: definitions[index].id,
        corners: definitions[index]
            .corners_3d
            .map(|point| camera.project(poses[index].transform_point(point)).unwrap()),
    });
    let solved = solve_identified_markers(&observations, &definitions, &camera).unwrap();
    assert_eq!(solved.len(), 2);
    for (index, solution) in solved.iter().enumerate() {
        assert_eq!(solution.id, definitions[index].id);
        let translation_error = solution.pnp.pose.translation_error(&poses[index]);
        assert!(
            translation_error < 2.0e-3,
            "marker {} translation error {translation_error}",
            solution.id
        );
        assert!(solution.pnp.rmse_px < 0.5);
    }

    assert!(matches!(
        solve_identified_markers(&[observations[0], observations[0]], &definitions, &camera,),
        Err(cad_pose::PoseError::DuplicateMarkerId { id: 10 })
    ));
    assert!(matches!(
        solve_identified_markers(
            &[IdentifiedMarkerObservation {
                id: 99,
                ..observations[0]
            }],
            &definitions,
            &camera,
        ),
        Err(cad_pose::PoseError::UnknownMarkerDefinition { id: 99 })
    ));
}

#[test]
fn rectangular_marker_wrapper_rejects_non_positive_dimensions() {
    use cad_pose::{IdentifiedMarkerObservation, MarkerDefinition, solve_identified_marker};
    let camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let observation = IdentifiedMarkerObservation {
        id: 1,
        corners: [
            [100.0, 100.0],
            [200.0, 100.0],
            [200.0, 200.0],
            [100.0, 200.0],
        ],
    };

    for size_xy in [[0.0, 0.1], [-0.1, 0.1], [0.1, 0.0], [0.1, -0.1]] {
        assert!(matches!(
            solve_identified_marker(observation, MarkerDefinition { id: 1, size_xy }, &camera),
            Err(cad_pose::PoseError::DegenerateGeometry)
        ));
    }
}

#[test]
fn variable_length_shapes_solve_many_keypoints_and_reject_outliers() {
    use cad_pose::{
        IdentifiedShapeDefinition, IdentifiedShapeObservation, RansacConfig,
        solve_identified_shapes,
    };
    let camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.2, -0.1, 0.15),
        Vector3::new(0.02, -0.01, 0.9),
    );
    let model = [
        [-0.12, -0.08, -0.02],
        [0.12, -0.08, 0.01],
        [0.10, 0.09, -0.01],
        [-0.11, 0.08, 0.02],
        [0.00, 0.00, 0.13],
        [0.06, -0.03, 0.08],
        [-0.05, 0.04, 0.09],
        [0.02, 0.07, -0.03],
    ];
    let mut pixels: Vec<[f32; 2]> = model
        .iter()
        .map(|point| camera.project(pose.transform_point(*point)).unwrap())
        .collect();
    pixels[6] = [20.0, 450.0];
    let definition = IdentifiedShapeDefinition {
        id: 7,
        points_3d: &model,
    };
    let observation = IdentifiedShapeObservation {
        id: 7,
        points_2d: &pixels,
    };
    let solutions = solve_identified_shapes(
        &[observation],
        &[definition],
        &camera,
        RansacConfig::default(),
    )
    .unwrap();
    assert_eq!(solutions.len(), 1);
    assert_eq!(solutions[0].correspondences, 8);
    assert!(solutions[0].pnp.inliers >= 7);
    assert!(solutions[0].pnp.pose.translation_error(&pose) < 2.0e-3);
    assert!(solutions[0].pnp.pose.rotation_error_rad(&pose).to_degrees() < 0.3);
}

#[test]
fn impossible_pose_filter_does_not_create_detected_quad() {
    let width = 320;
    let height = 240;
    let found = detect_and_solve_quads(
        &square_image(width, height),
        width,
        height,
        [0.0, 0.0],
        &PinholeIntrinsics::new(1.0, 1.0, 160.0, 120.0, 320, 240),
        &QuadDetectorConfig::default(),
    );
    assert!(found.is_empty());
    let _ = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::zeros());
}

#[test]
fn detector_clamps_extreme_area_and_fill_configuration() {
    let image = square_image(320, 240);
    let config = QuadDetectorConfig {
        min_area_px: -100.0,
        max_area_fraction: 2.0,
        min_fill_ratio: -1.0,
        ..QuadDetectorConfig::default()
    };
    assert!(!detect_quads(&image, 320, 240, &config).is_empty());
}
