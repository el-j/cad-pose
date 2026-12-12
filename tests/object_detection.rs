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

/// Identical inputs must give an identical solution; correspondences used to be gathered in
/// `HashMap` order, which changed RANSAC sampling and float summation between calls.
#[test]
fn markerless_solution_is_identical_across_repeated_calls() {
    use cad_pose::{
        DetectedKeypoint, MarkerlessConfig, ModelKeypoint, ObjectDetection, PinholeIntrinsics,
        Pose6D, solve_markerless_pose,
    };
    let camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1),
        Vector3::new(0.03, -0.02, 1.2),
    );
    let model: Vec<ModelKeypoint> = (0..9u32)
        .map(|i| ModelKeypoint {
            id: i * 7 + 1,
            point: [
                (i % 3) as f32 * 0.1 - 0.1,
                (i / 3) as f32 * 0.1 - 0.1,
                (i % 2) as f32 * 0.08,
            ],
        })
        .collect();
    let keypoints: Vec<DetectedKeypoint> = model
        .iter()
        .enumerate()
        .map(|(n, k)| {
            let p = camera.project(pose.transform_point(k.point)).unwrap();
            // Deterministic jitter plus one gross outlier so RANSAC is exercised.
            let j = ((n * 37 % 11) as f32 - 5.0) * 0.15;
            let out = if n == 4 { 40.0 } else { 0.0 };
            DetectedKeypoint {
                id: k.id,
                pixel: [p[0] + j + out, p[1] - j],
                confidence: 0.9,
            }
        })
        .collect();
    let det = ObjectDetection {
        label: "x".into(),
        confidence: 0.9,
        bbox: [0.0, 0.0, 640.0, 480.0],
        track_id: None,
        keypoints,
    };
    let first = solve_markerless_pose(&det, &model, &camera, MarkerlessConfig::default()).unwrap();
    for _ in 0..25 {
        let again =
            solve_markerless_pose(&det, &model, &camera, MarkerlessConfig::default()).unwrap();
        assert_eq!(again.rmse_px.to_bits(), first.rmse_px.to_bits());
        assert_eq!(again.inliers, first.inliers);
        assert_eq!(again.pose.translation, first.pose.translation);
        assert_eq!(again.pose.rotation.coords, first.pose.rotation.coords);
    }
}
