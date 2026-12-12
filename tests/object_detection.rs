//! Public markerless detector-to-CAD pose tests.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{
    DetectedKeypoint, MarkerlessConfig, ModelKeypoint, ObjectDetection, PinholeIntrinsics, Pose6D,
    PoseError, solve_markerless_pose,
};
use nalgebra::{UnitQuaternion, Vector3};

#[test]
fn markerless_solver_rejects_bbox_only_detection() {
    let camera = PinholeIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
    let detection = ObjectDetection {
        label: "part".into(),
        confidence: 1.0,
        bbox: [100.0, 100.0, 500.0, 400.0],
        track_id: None,
        keypoints: Vec::new(),
    };
    assert!(matches!(
        solve_markerless_pose(&detection, &[], &camera, MarkerlessConfig::default()),
        Err(PoseError::InsufficientMarkerlessCorrespondences { got: 0, .. })
    ));
}

#[test]
fn markerless_solver_recovers_pose_from_named_keypoints() {
    let camera = PinholeIntrinsics::new(600.0, 500.0, 320.0, 240.0, 640, 480);
    let expected = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1),
        Vector3::new(0.03, -0.02, 0.9),
    );
    let model = [
        ModelKeypoint {
            id: 1,
            point: [-0.1, -0.1, 0.0],
        },
        ModelKeypoint {
            id: 2,
            point: [0.1, -0.1, 0.0],
        },
        ModelKeypoint {
            id: 3,
            point: [0.1, 0.1, 0.0],
        },
        ModelKeypoint {
            id: 4,
            point: [-0.1, 0.1, 0.0],
        },
        ModelKeypoint {
            id: 5,
            point: [0.0, 0.0, 0.1],
        },
    ];
    let detection = ObjectDetection {
        label: "part".into(),
        confidence: 0.95,
        bbox: [100.0, 80.0, 500.0, 420.0],
        track_id: Some(7),
        keypoints: model
            .iter()
            .map(|keypoint| DetectedKeypoint {
                id: keypoint.id,
                pixel: camera
                    .project(expected.transform_point(keypoint.point))
                    .unwrap(),
                confidence: 0.9,
            })
            .collect(),
    };
    let solved =
        solve_markerless_pose(&detection, &model, &camera, MarkerlessConfig::default()).unwrap();
    assert!(solved.pose.translation_error(&expected) < 1e-3);
    assert!(solved.pose.rotation_error_rad(&expected).to_degrees() < 0.1);
}
