//! Public-API error paths and tie-breaking rules of the lock and solver entry points.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{
    ArSession, DetectedKeypoint, IdentifiedMarkerObservation, IdentifiedShapeDefinition,
    IdentifiedShapeObservation, ImuSample, MarkerDefinition, MarkerlessConfig, ModelKeypoint,
    ObjectDetection, PinholeIntrinsics, Pose6D, PoseError, RansacConfig, SessionConfig,
    TrackingFailureReason, solve_identified_shapes, solve_markerless_pose, solve_pnp_ransac,
};
use nalgebra::{UnitQuaternion, Vector3};

fn camera() -> PinholeIntrinsics {
    PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480)
}

fn truth() -> Pose6D {
    Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.15, -0.1, 0.05),
        Vector3::new(0.01, -0.02, 0.8),
    )
}

const MODEL: [[f32; 3]; 6] = [
    [-0.10, -0.06, 0.00],
    [0.10, -0.06, 0.02],
    [0.09, 0.07, -0.01],
    [-0.08, 0.06, 0.03],
    [0.00, 0.00, 0.10],
    [0.05, -0.02, 0.07],
];

fn project(point: [f32; 3]) -> [f32; 2] {
    camera().project(truth().transform_point(point)).unwrap()
}

fn keypoints() -> Vec<ModelKeypoint> {
    MODEL
        .iter()
        .enumerate()
        .map(|(index, point)| ModelKeypoint {
            id: 100 + index as u32,
            point: *point,
        })
        .collect()
}

fn detection(extra: Vec<DetectedKeypoint>) -> ObjectDetection {
    let mut points: Vec<DetectedKeypoint> = MODEL
        .iter()
        .enumerate()
        .map(|(index, point)| DetectedKeypoint {
            id: 100 + index as u32,
            pixel: project(*point),
            confidence: 0.9,
        })
        .collect();
    points.extend(extra);
    ObjectDetection {
        label: "part".into(),
        confidence: 0.9,
        bbox: [0.0; 4],
        track_id: None,
        keypoints: points,
    }
}

#[test]
fn duplicate_detected_keypoints_keep_the_most_confident_one() {
    // A wrong, less confident duplicate of keypoint 100 must lose against the good one...
    let low_confidence_wrong = DetectedKeypoint {
        id: 100,
        pixel: [10.0, 10.0],
        confidence: 0.5,
    };
    let solved = solve_markerless_pose(
        &detection(vec![low_confidence_wrong]),
        &keypoints(),
        &camera(),
        MarkerlessConfig::default(),
    )
    .unwrap();
    assert!(solved.pose.translation_error(&truth()) < 2.0e-3);

    // ...and a more confident duplicate replaces the earlier one (the earlier one is made wrong).
    let mut detection = detection(vec![DetectedKeypoint {
        id: 100,
        pixel: project(MODEL[0]),
        confidence: 0.95,
    }]);
    detection.keypoints[0].pixel = [600.0, 20.0];
    let solved = solve_markerless_pose(
        &detection,
        &keypoints(),
        &camera(),
        MarkerlessConfig::default(),
    )
    .unwrap();
    assert!(solved.pose.translation_error(&truth()) < 2.0e-3);
}

#[test]
fn ransac_validates_lengths_and_consensus() {
    let pixels: Vec<[f32; 2]> = MODEL.iter().map(|p| project(*p)).collect();
    assert!(matches!(
        solve_pnp_ransac(&MODEL, &pixels[..5], &camera(), RansacConfig::default()),
        Err(PoseError::LengthMismatch {
            len_3d: 6,
            len_2d: 5
        })
    ));
    // Random pixels: no pose explains most of them, so the consensus is too small.
    let garbage = [
        [10.0, 400.0],
        [600.0, 30.0],
        [320.0, 240.0],
        [50.0, 50.0],
        [500.0, 450.0],
        [200.0, 100.0],
    ];
    let result = solve_pnp_ransac(
        &MODEL,
        &garbage,
        &camera(),
        RansacConfig {
            min_inliers: 6,
            ..RansacConfig::default()
        },
    );
    assert!(
        matches!(
            result,
            Err(PoseError::InsufficientInliers { .. } | PoseError::DegenerateGeometry)
        ),
        "{result:?}"
    );
}

#[test]
fn identified_shape_batches_reject_duplicate_and_unknown_ids() {
    let pixels: Vec<[f32; 2]> = MODEL.iter().map(|p| project(*p)).collect();
    let definition = |id| IdentifiedShapeDefinition {
        id,
        points_3d: &MODEL,
    };
    let observation = |id| IdentifiedShapeObservation {
        id,
        points_2d: &pixels,
    };
    let ransac = RansacConfig::default();
    assert_eq!(
        solve_identified_shapes(
            &[observation(1)],
            &[definition(1), definition(1)],
            &camera(),
            ransac
        )
        .unwrap_err(),
        PoseError::DuplicateMarkerId { id: 1 }
    );
    assert_eq!(
        solve_identified_shapes(
            &[observation(1), observation(1)],
            &[definition(1)],
            &camera(),
            ransac
        )
        .unwrap_err(),
        PoseError::DuplicateMarkerId { id: 1 }
    );
    assert_eq!(
        solve_identified_shapes(&[observation(2)], &[definition(1)], &camera(), ransac)
            .unwrap_err(),
        PoseError::UnknownMarkerDefinition { id: 2 }
    );
}

#[test]
fn session_lock_entry_points_propagate_errors_and_stay_unlocked() {
    let mut session = ArSession::new(SessionConfig::default());
    session.resume();
    let bad_camera = PinholeIntrinsics::new(0.0, 600.0, 320.0, 240.0, 640, 480);
    assert_eq!(
        session.lock_from_solution(truth(), &bad_camera),
        Err(PoseError::InvalidIntrinsics)
    );
    let mut non_finite = truth();
    non_finite.translation.x = f32::NAN;
    assert_eq!(
        session.lock_from_solution(non_finite, &camera()),
        Err(PoseError::NonFiniteInput)
    );
    assert!(
        session
            .lock_from_pnp(&MODEL[..3], &[[0.0, 0.0]; 3], &camera())
            .is_err()
    );
    assert!(
        session
            .lock_from_object_detection(
                &detection(Vec::new()),
                &keypoints()[..2],
                &camera(),
                MarkerlessConfig::default()
            )
            .is_err()
    );
    assert!(
        session
            .lock_from_identified_marker(
                IdentifiedMarkerObservation {
                    id: 1,
                    corners: [[0.0, 0.0]; 4]
                },
                MarkerDefinition {
                    id: 2,
                    size_xy: [0.08, 0.08]
                },
                &camera()
            )
            .is_err()
    );
    // None of the failed locks may have locked the session.
    let frame = session.update(&[100_u8; 640 * 480], 640, 480, 1_000, &camera());
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::BadState
    );
}

#[test]
fn session_accepts_imu_samples_with_and_without_vio() {
    let sample = ImuSample {
        timestamp_ns: 1_000_000,
        gyro_rad_s: [0.0, 0.0, 0.0],
        accel_m_s2: [0.0, -9.81, 0.0],
    };
    for enable_vio in [true, false] {
        let mut session = ArSession::new(SessionConfig {
            enable_vio,
            ..SessionConfig::default()
        });
        session.resume();
        session.push_imu(sample);
        session
            .lock_from_solution(truth(), &camera())
            .expect("a finite pose and valid camera lock");
        let frame = session.update(&[120_u8; 640 * 480], 640, 480, 2_000_000, &camera());
        assert!(frame.camera().object_to_camera().translation.z.is_finite());
    }
}
