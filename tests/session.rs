//! End-to-end tests for the ARCore-style `ArSession` / `ArFrame` / `ArCamera` / `Anchor` API.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use cad_pose::{
    ArSession, EdgeConfig, EdgeModel, PinholeIntrinsics, Pose6D, SessionConfig, TrackableKind,
    TrackingFailureReason, TrackingState, VioConfig,
};
use nalgebra::{UnitQuaternion, Vector3};

#[test]
fn ar_session_lifecycle_quad_autolock_anchors_and_hit_test() {
    let w = 320usize;
    let h = 240usize;
    let k = PinholeIntrinsics::new(360.0, 360.0, 160.0, 120.0, w as u32, h as u32);
    let gt = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.12, -0.18, 0.08),
        Vector3::new(0.01, -0.01, 0.45),
    );
    let quad_size = [0.08_f32, 0.08_f32];

    let mut session = ArSession::new(SessionConfig {
        enable_quad_detection: true,
        quad_size_xy: quad_size,
        enable_edge_icp: false,
        ..SessionConfig::default()
    });
    session.resume();

    // 1. Pitch-black frame -> Paused / InsufficientLight.
    let black = vec![2u8; w * h];
    let f_dark = session.update(&black, w, h, 1_000, &k);
    assert_eq!(f_dark.camera().tracking_state(), TrackingState::Paused);
    assert_eq!(
        f_dark.camera().tracking_failure_reason(),
        TrackingFailureReason::InsufficientLight
    );

    // 2. Render a tilted dark fiducial quad -> Session auto-locks and enters Tracking!
    let hx = quad_size[0] * 0.5;
    let hy = quad_size[1] * 0.5;
    let corners_3d = [
        [-hx, -hy, 0.0],
        [hx, -hy, 0.0],
        [hx, hy, 0.0],
        [-hx, hy, 0.0],
    ];
    let c2d: [[f32; 2]; 4] =
        std::array::from_fn(|i| k.project(gt.transform_point(corners_3d[i])).unwrap());
    let mut img = vec![210u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let inside = (0..4).all(|i| {
                let a = c2d[i];
                let b = c2d[(i + 1) % 4];
                (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]) >= 0.0
            });
            if inside {
                img[y * w + x] = 20;
            }
        }
    }

    let frame = session.update(&img, w, h, 34_000_000, &k);
    assert_eq!(frame.camera().tracking_state(), TrackingState::Tracking);
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::None
    );
    assert_eq!(frame.detected_quads().len(), 1);
    assert!(frame.camera().object_to_camera().translation_error(&gt) < 0.004);

    // 3. View & projection matrices are finite and valid.
    let view = frame.camera().view_matrix();
    let proj = frame.camera().projection_matrix(0.05, 50.0);
    assert!(view[3][3].abs() > 0.5);
    assert!(proj[0][0] < -0.5 && proj[1][1] > 0.5);

    // 4. Hit-test through the center of the quad returns a FiducialQuad hit.
    let hits = frame.hit_test(160.0, 120.0);
    assert!(!hits.is_empty());
    assert_eq!(hits[0].trackable, TrackableKind::FiducialQuad);
    assert!((hits[0].distance - 0.45).abs() < 0.05);
    assert!(
        frame
            .hit_test(4.0, 4.0)
            .iter()
            .all(|hit| hit.trackable != TrackableKind::FiducialQuad)
    );

    // 5. Verify LightEstimate, PointCloud, and DetectedPlane (full ARCore parity).
    let light = frame.light_estimate();
    assert_eq!(light.state, cad_pose::LightEstimateState::Valid);
    assert!(light.pixel_intensity > 0.5 && light.ambient_scale >= 1.0);
    assert!(!frame.point_cloud().points.is_empty());

    // 6. Create & remove an Anchor.
    let aid = session
        .create_anchor(hits[0].hit_pose)
        .expect("hit pose should be finite");
    let f2 = session.update(&img, w, h, 68_000_000, &k);
    assert_eq!(f2.anchors().len(), 1);
    assert_eq!(f2.anchors()[0].id, aid);
    assert_eq!(f2.anchors()[0].tracking_state, TrackingState::Tracking);
    assert!(!f2.detected_planes().is_empty());
    assert!(session.remove_anchor(aid));
}

#[test]
fn session_pause_configure_predict_lock_and_anchor_lifecycle_work_without_quad_detection() {
    let camera = PinholeIntrinsics::new(300.0, 300.0, 160.0, 120.0, 320, 240);
    let pose = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 0.5));
    let mut session = ArSession::new(SessionConfig {
        enable_vio: false,
        enable_edge_icp: false,
        enable_plane_detection: false,
        ..SessionConfig::default()
    });

    let paused_id = session
        .create_anchor(pose)
        .expect("anchor pose should be finite");
    assert_eq!(
        session.predict_camera().tracking_state(),
        TrackingState::Paused
    );
    assert!(!session.remove_anchor(cad_pose::AnchorId(999)));

    session.resume();
    session.lock_pose(pose);
    let predicted = session.predict_camera();
    assert_eq!(predicted.tracking_state(), TrackingState::Tracking);
    assert!(predicted.object_to_camera().translation_error(&pose) < 1e-6);

    let gray = vec![128_u8; 320 * 240];
    let frame = session.update(&gray, 320, 240, 1, &camera);
    assert_eq!(frame.camera().tracking_state(), TrackingState::Tracking);
    assert_eq!(frame.timestamp_ns(), 1);
    assert_eq!(frame.anchors()[0].tracking_state, TrackingState::Tracking);
    assert_eq!(frame.anchors()[0].id, paused_id);
    assert!(frame.icp_result().is_none());
    assert!(frame.vio_update().is_none());
    let hits = frame.hit_test(160.0, 120.0);
    assert_eq!(hits[0].trackable, TrackableKind::EstimatedSurface);
    assert!((hits[0].distance - 0.5).abs() < 1e-4);

    session.configure(SessionConfig {
        vio: VioConfig {
            max_features: 16,
            ..VioConfig::default()
        },
        enable_vio: true,
        enable_edge_icp: false,
        enable_plane_detection: false,
        ..SessionConfig::default()
    });
    let _ = session.update(&gray, 320, 240, 2, &camera);
    session.pause();
    let paused = session.update(&gray, 320, 240, 3, &camera);
    assert_eq!(paused.camera().tracking_state(), TrackingState::Paused);
    assert_eq!(
        paused.camera().tracking_failure_reason(),
        TrackingFailureReason::None
    );
    assert!(session.remove_anchor(paused_id));
}

#[test]
fn invalid_intrinsics_and_anchor_poses_are_rejected() {
    let mut session = ArSession::new(SessionConfig::default());
    session.resume();
    let invalid_pose =
        Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(f32::NAN, 0.0, 1.0));
    assert_eq!(
        session.create_anchor(invalid_pose),
        Err(cad_pose::PoseError::NonFiniteInput)
    );

    let invalid_camera = PinholeIntrinsics::new(0.0, 300.0, 160.0, 120.0, 320, 240);
    let image = vec![128_u8; 320 * 240];
    let frame = session.update(&image, 320, 240, 1, &invalid_camera);
    assert_eq!(frame.camera().tracking_state(), TrackingState::Paused);
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::BadState
    );
    assert!(frame.hit_test(160.0, 120.0).is_empty());
}

#[test]
fn vio_only_session_reports_feature_loss_on_blank_frames() {
    let camera = PinholeIntrinsics::new(300.0, 300.0, 160.0, 120.0, 320, 240);
    let mut session = ArSession::new(SessionConfig {
        enable_edge_icp: false,
        enable_plane_detection: false,
        ..SessionConfig::default()
    });
    session.resume();
    session.lock_pose(Pose6D::from_parts(
        UnitQuaternion::identity(),
        Vector3::new(0.0, 0.0, 0.8),
    ));
    let image = vec![128_u8; 320 * 240];
    let frame = session.update(&image, 320, 240, 1, &camera);
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::InsufficientFeatures
    );
    assert_eq!(frame.camera().tracking_state(), TrackingState::Paused);
}

#[test]
fn projection_matrix_maps_pinhole_pixels_without_horizontal_mirroring() {
    let camera = PinholeIntrinsics::new(500.0, 450.0, 310.0, 250.0, 640, 480);
    let mut session = ArSession::new(SessionConfig {
        enable_vio: false,
        enable_edge_icp: false,
        enable_plane_detection: false,
        ..SessionConfig::default()
    });
    session.resume();
    session.lock_pose(Pose6D::identity());
    let frame = session.update(&vec![128_u8; 640 * 480], 640, 480, 1, &camera);
    let matrix = frame.camera().projection_matrix(0.05, 50.0);
    let point = [0.2, -0.1, 1.0];
    let projected = camera.project(point).unwrap();
    let homogeneous = [point[0], point[1], point[2], 1.0];
    let clip: [f32; 4] = std::array::from_fn(|row| {
        matrix
            .iter()
            .enumerate()
            .map(|(column, values)| values[row] * homogeneous[column])
            .sum::<f32>()
    });
    let ndc = [clip[0] / clip[3], clip[1] / clip[3]];
    assert!(((ndc[0] + 1.0) * 320.0 - projected[0]).abs() < 1e-3);
    assert!(((1.0 - ndc[1]) * 240.0 - projected[1]).abs() < 1e-3);
}

#[test]
fn attached_cad_model_supplies_model_hits_and_pnp_can_lock_session() {
    let camera = PinholeIntrinsics::new(500.0, 500.0, 160.0, 120.0, 320, 240);
    let points = [
        [-0.1, -0.1, 0.0],
        [0.1, -0.1, 0.0],
        [0.1, 0.1, 0.0],
        [-0.1, 0.1, 0.0],
    ];
    let expected = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 0.5));
    let pixels = points.map(|point| camera.project(expected.transform_point(point)).unwrap());
    let mut session = ArSession::new(SessionConfig {
        enable_vio: false,
        enable_edge_icp: false,
        enable_plane_detection: false,
        ..SessionConfig::default()
    });
    session.resume();
    let solution = session.lock_from_pnp(&points, &pixels, &camera).unwrap();
    assert!(solution.rmse_px < 0.05);
    session.set_cad_model(EdgeModel::from_triangles(
        &points,
        &[[0, 1, 2], [0, 2, 3]],
        EdgeConfig::default(),
    ));
    let frame = session.update(&vec![128_u8; 320 * 240], 320, 240, 1, &camera);
    let hits = frame.hit_test(160.0, 120.0);
    assert!(
        hits.iter()
            .any(|hit| hit.trackable == TrackableKind::CadModel)
    );
}

#[test]
fn public_frame_accessors_and_failed_pnp_preserve_session_state() {
    let camera = PinholeIntrinsics::new(500.0, 450.0, 160.0, 120.0, 320, 240);
    let mut session = ArSession::new(SessionConfig {
        enable_vio: false,
        enable_quad_detection: false,
        enable_edge_icp: false,
        enable_plane_detection: false,
        ..SessionConfig::default()
    });
    session.push_imu(cad_pose::ImuSample {
        timestamp_ns: 1,
        gyro_rad_s: [1.0, 1.0, 1.0],
        accel_m_s2: [0.0, -9.81, 0.0],
    });
    let before = session.predict_camera();
    let pnp_error = session
        .lock_from_pnp(&[[0.0; 3]; 3], &[[0.0; 2]; 3], &camera)
        .unwrap_err();
    assert!(matches!(
        pnp_error,
        cad_pose::PoseError::InsufficientCorrespondences { needed: 4, got: 3 }
    ));
    assert_eq!(
        session.predict_camera().tracking_state(),
        before.tracking_state()
    );

    session.resume();
    let unlocked = session.update(&vec![128_u8; 320 * 240], 320, 240, 7, &camera);
    assert_eq!(
        unlocked.camera().tracking_failure_reason(),
        TrackingFailureReason::BadState
    );
    assert!(unlocked.hit_test(160.0, 120.0).is_empty());
    assert_eq!(
        unlocked.light_estimate().state,
        cad_pose::LightEstimateState::Valid
    );
    assert!(unlocked.point_cloud().points.is_empty());
    assert!(unlocked.detected_planes().is_empty());
    assert!(unlocked.anchors().is_empty());
    assert!(unlocked.detected_quads().is_empty());
    assert!(unlocked.icp_result().is_none());
    assert!(unlocked.vio_update().is_none());
    assert_eq!(unlocked.camera().intrinsics(), camera);
    assert_eq!(
        unlocked.camera().object_to_camera(),
        unlocked.camera().pose().inverse()
    );

    session.set_cad_model(EdgeModel::default());
    session.lock_pose(Pose6D::from_parts(
        UnitQuaternion::identity(),
        Vector3::new(0.0, 0.0, 0.5),
    ));
    let tracked = session.update(&vec![128_u8; 320 * 240], 320, 240, 8, &camera);
    assert_eq!(tracked.camera().tracking_state(), TrackingState::Tracking);
    assert_eq!(tracked.timestamp_ns(), 8);
}

#[test]
fn session_can_lock_from_external_markerless_detector() {
    use cad_pose::{DetectedKeypoint, MarkerlessConfig, ModelKeypoint, ObjectDetection};

    let camera = PinholeIntrinsics::new(600.0, 500.0, 320.0, 240.0, 640, 480);
    let expected = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.15, -0.2, 0.1),
        Vector3::new(0.03, -0.02, 0.9),
    );
    let model = [
        ModelKeypoint {
            id: 0,
            point: [-0.1, -0.1, 0.0],
        },
        ModelKeypoint {
            id: 1,
            point: [0.1, -0.1, 0.0],
        },
        ModelKeypoint {
            id: 2,
            point: [0.1, 0.1, 0.0],
        },
        ModelKeypoint {
            id: 3,
            point: [-0.1, 0.1, 0.0],
        },
        ModelKeypoint {
            id: 4,
            point: [0.0, 0.0, 0.1],
        },
    ];
    let detection = ObjectDetection {
        label: "cad-part".into(),
        confidence: 0.95,
        bbox: [100.0, 80.0, 500.0, 420.0],
        track_id: Some(12),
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
    let mut session = ArSession::new(SessionConfig {
        enable_vio: false,
        enable_edge_icp: false,
        enable_plane_detection: false,
        ..SessionConfig::default()
    });
    session.resume();
    let solved = session
        .lock_from_object_detection(&detection, &model, &camera, MarkerlessConfig::default())
        .unwrap();
    assert!(solved.pnp.pose.translation_error(&expected) < 1e-3);
    assert!(solved.correspondences >= 5);
    assert_eq!(
        session.predict_camera().tracking_state(),
        TrackingState::Tracking
    );
}

#[test]
fn gated_markerless_solution_can_be_locked_without_resolving() {
    use cad_pose::{
        DetectedKeypoint, MarkerlessAcceptance, MarkerlessConfig, ModelKeypoint, ObjectDetection,
        PoseGate, solve_markerless_pose_detailed,
    };

    let camera = PinholeIntrinsics::new(600.0, 500.0, 320.0, 240.0, 640, 480);
    let expected = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.15, -0.2, 0.1),
        Vector3::new(0.03, -0.02, 0.9),
    );
    let model = [
        ModelKeypoint {
            id: 0,
            point: [-0.1, -0.1, 0.0],
        },
        ModelKeypoint {
            id: 1,
            point: [0.1, -0.1, 0.0],
        },
        ModelKeypoint {
            id: 2,
            point: [0.1, 0.1, 0.0],
        },
        ModelKeypoint {
            id: 3,
            point: [-0.1, 0.1, 0.0],
        },
        ModelKeypoint {
            id: 4,
            point: [0.0, 0.0, 0.1],
        },
        ModelKeypoint {
            id: 5,
            point: [0.04, -0.02, 0.08],
        },
    ];
    let detection = ObjectDetection {
        label: "cad-part".into(),
        confidence: 0.95,
        bbox: [100.0, 80.0, 500.0, 420.0],
        track_id: Some(12),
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
    let solution =
        solve_markerless_pose_detailed(&detection, &model, &camera, MarkerlessConfig::default())
            .unwrap();
    assert!(MarkerlessAcceptance::default().accepts(&solution.quality()));
    let mut gate = PoseGate::default();
    assert!(!gate.update(solution.pnp.pose));
    assert!(!gate.update(solution.pnp.pose));
    assert!(gate.update(solution.pnp.pose));

    let mut session = ArSession::new(SessionConfig {
        enable_vio: false,
        enable_edge_icp: false,
        enable_plane_detection: false,
        ..SessionConfig::default()
    });
    session
        .lock_from_solution(solution.pnp.pose, &camera)
        .unwrap();
    let predicted = session.predict_camera();
    assert_eq!(predicted.intrinsics(), camera);
    assert_eq!(predicted.object_to_camera(), solution.pnp.pose);
}

fn two_quad_frame(
    width: usize,
    height: usize,
    left_center: [usize; 2],
    right_center: [usize; 2],
    size: usize,
) -> Vec<u8> {
    let mut image = vec![220_u8; width * height];
    for center in [left_center, right_center] {
        let x0 = center[0].saturating_sub(size / 2);
        let y0 = center[1].saturating_sub(size / 2);
        for y in y0..(y0 + size).min(height) {
            for x in x0..(x0 + size).min(width) {
                image[y * width + x] = 20;
            }
        }
    }
    image
}

#[test]
fn ambiguous_quads_do_not_cold_lock_and_existing_target_keeps_continuity() {
    let width = 320usize;
    let height = 240usize;
    let camera = PinholeIntrinsics::new(360.0, 360.0, 160.0, 120.0, 320, 240);
    let image = two_quad_frame(width, height, [100, 120], [220, 120], 60);
    let mut session = ArSession::new(SessionConfig {
        enable_quad_detection: true,
        enable_edge_icp: false,
        enable_plane_detection: false,
        marker_switch_area_gain: 1.35,
        ..SessionConfig::default()
    });
    session.resume();

    let ambiguous = session.update(&image, width, height, 1_000, &camera);
    assert!(ambiguous.marker_ambiguous());
    assert_eq!(ambiguous.quad_candidate_count(), 2);
    assert_eq!(ambiguous.selected_quad(), None);
    assert_eq!(
        ambiguous.camera().tracking_failure_reason(),
        TrackingFailureReason::AmbiguousMarkers
    );

    let image = two_quad_frame(width, height, [95, 120], [220, 120], 60);
    let one = session.update(&image, width, height, 2_000, &camera);
    assert!(
        one.marker_ambiguous(),
        "equal-area unencoded markers must not choose arbitrary target"
    );
    session.configure(SessionConfig {
        marker_switch_area_gain: 1.0,
        ..session_config_for_quad_continuity()
    });
    let locked = session.update(&image, width, height, 3_000, &camera);
    assert!(locked.selected_quad().is_some());
    let initial_center = locked.selected_quad().unwrap().center_px();

    // Move the other marker significantly larger. Continuity keeps the initially selected target.
    let mut moved = vec![220_u8; width * height];
    for y in 75..165 {
        for x in 55..145 {
            moved[y * width + x] = 20;
        }
    }
    for y in 45..195 {
        for x in 170..320 {
            moved[y * width + x] = 20;
        }
    }
    let tracked = session.update(&moved, width, height, 4_000, &camera);
    let selected = tracked
        .selected_quad()
        .expect("previous target should remain selected");
    assert!(
        selected.center_px()[0] < 160.0,
        "session switched from left target to larger right target"
    );
    assert!(
        (selected.center_px()[0] - initial_center[0]).abs()
            < SessionConfig::default().marker_match_max_px
    );
}

fn session_config_for_quad_continuity() -> SessionConfig {
    SessionConfig {
        enable_quad_detection: true,
        enable_edge_icp: false,
        enable_plane_detection: false,
        ..SessionConfig::default()
    }
}

#[test]
fn visual_fallback_timeout_pauses_tracking_after_last_marker() {
    let width = 320usize;
    let height = 240usize;
    let camera = PinholeIntrinsics::new(360.0, 360.0, 160.0, 120.0, 320, 240);
    let mut session = ArSession::new(SessionConfig {
        enable_quad_detection: true,
        enable_edge_icp: false,
        enable_plane_detection: false,
        enable_vio: false,
        visual_fallback_timeout_ns: 10,
        marker_switch_area_gain: 1.0,
        ..SessionConfig::default()
    });
    session.resume();
    let marker = two_quad_frame(width, height, [100, 120], [220, 120], 40);
    let mut single = vec![220_u8; width * height];
    for y in 90..150 {
        for x in 70..130 {
            single[y * width + x] = marker[y * width + x];
        }
    }
    let locked = session.update(&single, width, height, 10_000, &camera);
    assert_eq!(locked.camera().tracking_state(), TrackingState::Tracking);
    let blank = vec![180_u8; width * height];
    let expired = session.update(&blank, width, height, 10_100, &camera);
    assert_eq!(
        expired.camera().tracking_failure_reason(),
        TrackingFailureReason::MarkerTimeout
    );
    assert_eq!(expired.camera().tracking_state(), TrackingState::Paused);
    assert_eq!(expired.marker_age_ns(), Some(100));
}

#[test]
fn marker_timeout_applies_to_low_light_frames_after_lock() {
    let width = 320usize;
    let height = 240usize;
    let camera = PinholeIntrinsics::new(360.0, 360.0, 160.0, 120.0, 320, 240);
    let mut session = ArSession::new(SessionConfig {
        enable_quad_detection: true,
        enable_edge_icp: false,
        enable_plane_detection: false,
        enable_vio: false,
        visual_fallback_timeout_ns: 10,
        marker_switch_area_gain: 1.0,
        ..SessionConfig::default()
    });
    session.resume();
    let mut single = vec![220_u8; width * height];
    for y in 90..150 {
        for x in 130..190 {
            single[y * width + x] = 20;
        }
    }
    assert_eq!(
        session
            .update(&single, width, height, 10_000, &camera)
            .camera()
            .tracking_state(),
        TrackingState::Tracking
    );
    let covered = vec![0_u8; width * height];
    let frame = session.update(&covered, width, height, 10_100, &camera);
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::MarkerTimeout
    );
}

#[test]
fn sole_distant_quad_does_not_steal_active_target_before_timeout() {
    let width = 320usize;
    let height = 240usize;
    let camera = PinholeIntrinsics::new(360.0, 360.0, 160.0, 120.0, 320, 240);
    let mut session = ArSession::new(SessionConfig {
        enable_quad_detection: true,
        enable_edge_icp: false,
        enable_plane_detection: false,
        visual_fallback_timeout_ns: 10_000,
        marker_match_max_px: 30.0,
        marker_switch_area_gain: 1.0,
        enable_vio: false,
        ..SessionConfig::default()
    });
    session.resume();
    let initial = two_quad_frame(width, height, [70, 120], [250, 120], 60);
    let mut one = vec![220_u8; width * height];
    for y in 90..150 {
        for x in 40..100 {
            one[y * width + x] = initial[y * width + x];
        }
    }
    session.update(&one, width, height, 1_000, &camera);

    let mut distant = vec![220_u8; width * height];
    for y in 90..150 {
        for x in 230..290 {
            distant[y * width + x] = 20;
        }
    }
    let frame = session.update(&distant, width, height, 2_000, &camera);
    assert!(frame.selected_quad().is_none());
    assert!(!frame.marker_ambiguous());
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::InsufficientFeatures
    );
}

#[test]
fn identified_marker_uses_its_own_physical_size_and_id() {
    use cad_pose::{IdentifiedMarkerObservation, MarkerDefinition};
    let camera = PinholeIntrinsics::new(600.0, 500.0, 320.0, 240.0, 640, 480);
    let expected = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 0.8));
    let definition = MarkerDefinition {
        id: 42,
        size_xy: [0.12, 0.06],
    };
    let points = [
        [-0.06, -0.03, 0.0],
        [0.06, -0.03, 0.0],
        [0.06, 0.03, 0.0],
        [-0.06, 0.03, 0.0],
    ];
    let observation = IdentifiedMarkerObservation {
        id: 42,
        corners: points.map(|point| camera.project(expected.transform_point(point)).unwrap()),
    };
    let mut session = ArSession::default();
    session.resume();
    let solved = session
        .lock_from_identified_marker(observation, definition, &camera)
        .unwrap();
    assert!(solved.pose.translation_error(&expected) < 1e-3);
    assert!(
        session
            .lock_from_identified_marker(
                IdentifiedMarkerObservation {
                    id: 99,
                    ..observation
                },
                definition,
                &camera,
            )
            .is_err()
    );
}
