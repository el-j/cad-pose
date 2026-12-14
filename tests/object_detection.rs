//! Public markerless detector-to-CAD pose tests.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{
    DetectedKeypoint, MarkerlessAcceptance, MarkerlessConfig, ModelKeypoint, ObjectDetection,
    PinholeIntrinsics, Pose6D, PoseError, PoseGate, PoseGateConfig, solve_markerless_pose,
    solve_markerless_pose_detailed,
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
fn low_object_confidence_is_its_own_error() {
    let camera = PinholeIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
    let detection = ObjectDetection {
        label: "part".into(),
        confidence: 0.1,
        bbox: [0.0; 4],
        track_id: None,
        keypoints: Vec::new(),
    };
    let err =
        solve_markerless_pose(&detection, &[], &camera, MarkerlessConfig::default()).unwrap_err();
    assert!(
        matches!(err, PoseError::LowObjectConfidence { got, min } if got == 0.1 && min == 0.25),
        "{err:?}"
    );
    assert!(err.to_string().contains("confidence"));
}

#[test]
fn duplicate_model_keypoint_ids_are_rejected_before_pose_fitting() {
    let camera = PinholeIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
    let model = [
        ModelKeypoint {
            id: 7,
            point: [0.0, 0.0, 0.0],
        },
        ModelKeypoint {
            id: 7,
            point: [0.1, 0.0, 0.0],
        },
    ];
    let detection = ObjectDetection {
        label: "part".into(),
        confidence: 1.0,
        bbox: [0.0; 4],
        track_id: None,
        keypoints: Vec::new(),
    };
    assert_eq!(
        solve_markerless_pose(&detection, &model, &camera, MarkerlessConfig::default()),
        Err(PoseError::DuplicateModelKeypoint { id: 7 })
    );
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

/// Four arbitrary pixels fit exactly (RMSE ~ 0); the correspondence count is what exposes it.
#[test]
fn detailed_solution_reports_correspondences_so_garbage_fits_are_detectable() {
    use cad_pose::{DetectedKeypoint, solve_markerless_pose_detailed};
    let camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1),
        Vector3::new(0.03, -0.02, 1.2),
    );
    let model: Vec<ModelKeypoint> = (0..6u32)
        .map(|i| ModelKeypoint {
            id: i,
            point: [
                (i % 3) as f32 * 0.1 - 0.1,
                (i / 3) as f32 * 0.1 - 0.05,
                (i % 2) as f32 * 0.08,
            ],
        })
        .collect();
    let det = |pixels: Vec<[f32; 2]>| ObjectDetection {
        label: "x".into(),
        confidence: 0.9,
        bbox: [0.0, 0.0, 640.0, 480.0],
        track_id: None,
        keypoints: pixels
            .into_iter()
            .enumerate()
            .map(|(i, pixel)| DetectedKeypoint {
                id: i as u32,
                pixel,
                confidence: 0.9,
            })
            .collect(),
    };
    // Random-looking pixels, exactly four of them.
    let garbage = det(vec![
        [100.0, 400.0],
        [500.0, 90.0],
        [330.0, 260.0],
        [40.0, 30.0],
    ]);
    let s = solve_markerless_pose_detailed(&garbage, &model, &camera, MarkerlessConfig::default());
    let s = s.expect("four non-collinear pixels always produce some fit");
    {
        assert_eq!(s.correspondences, 4);
        assert_eq!(s.pnp.inliers, 4);
    }
    // Six real points, two of them gross outliers.
    let mut px: Vec<[f32; 2]> = model
        .iter()
        .map(|k| camera.project(pose.transform_point(k.point)).unwrap())
        .collect();
    px[1] = [px[1][0] + 90.0, px[1][1] - 70.0];
    px[4] = [px[4][0] - 80.0, px[4][1] + 95.0];
    let s = solve_markerless_pose_detailed(
        &det(px.clone()),
        &model,
        &camera,
        MarkerlessConfig::default(),
    )
    .unwrap();
    assert_eq!(s.correspondences, 6);
    assert_eq!(s.pnp.inliers, 4);
    assert!((s.inlier_fraction() - 4.0 / 6.0).abs() < 1e-6);
    let quality = s.quality();
    assert_eq!(quality.correspondences, s.correspondences);
    assert_eq!(quality.inliers, s.pnp.inliers);
    assert!(quality.inlier_fraction >= 0.6);
    assert!(quality.max_reprojection_px <= 1.0);
    assert!(quality.min_depth_m > 0.0);
    assert!(quality.score(MarkerlessAcceptance::default()) > 0.0);

    let mut five: Vec<[f32; 2]> = model[..5]
        .iter()
        .map(|keypoint| {
            camera
                .project(pose.transform_point(keypoint.point))
                .unwrap()
        })
        .collect();
    five[1] = [five[1][0] + 90.0, five[1][1] - 70.0];
    let config = MarkerlessConfig {
        min_correspondences: 5,
        ..MarkerlessConfig::default()
    };
    let model_five = &model[..5];
    let detection = det(five);
    let five_solution =
        solve_markerless_pose_detailed(&detection, model_five, &camera, config).unwrap();
    assert_eq!(
        five_solution.pnp.inliers, 4,
        "a custom five-point minimum must not bypass RANSAC"
    );
    assert_eq!(five_solution.quality().inliers, five_solution.pnp.inliers);
    assert!(
        (five_solution.quality().rmse_px - five_solution.pnp.rmse_px).abs() < 1e-4,
        "quality and PnP must describe the same final inliers"
    );
}

#[test]
fn pose_gate_rejects_jumps_and_accepts_consecutive_stability() {
    let base = Pose6D::identity();
    let nearby = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.01, 0.0, 0.0));
    let jump = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(1.0, 0.0, 0.0));
    let mut gate = PoseGate::new(PoseGateConfig {
        required_stable_frames: 2,
        max_translation_step_m: 0.05,
        max_rotation_step_rad: 5.0_f32.to_radians(),
    });
    assert!(!gate.update(base));
    assert!(gate.update(nearby));
    assert!(!gate.update(jump));
    assert_eq!(gate.stable_frames(), 1);
    assert!(gate.update(Pose6D::from_parts(
        UnitQuaternion::identity(),
        Vector3::new(1.01, 0.0, 0.0),
    )));
    gate.reset();
    assert_eq!(gate.stable_frames(), 0);
}

#[test]
fn a_repeated_keypoint_id_keeps_its_most_confident_detection() {
    let camera = PinholeIntrinsics::new(600.0, 500.0, 320.0, 240.0, 640, 480);
    let pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1),
        Vector3::new(0.03, -0.02, 0.9),
    );
    let model: Vec<ModelKeypoint> = [
        [-0.1, -0.1, 0.0],
        [0.1, -0.1, 0.0],
        [0.1, 0.1, 0.0],
        [-0.1, 0.1, 0.0],
        [0.0, 0.0, 0.1],
        [0.05, -0.08, 0.04],
    ]
    .iter()
    .enumerate()
    .map(|(i, &point)| ModelKeypoint {
        id: i as u32 + 1,
        point,
    })
    .collect();
    let clean: Vec<DetectedKeypoint> = model
        .iter()
        .map(|keypoint| DetectedKeypoint {
            id: keypoint.id,
            pixel: camera
                .project(pose.transform_point(keypoint.point))
                .unwrap(),
            confidence: 0.9,
        })
        .collect();
    let detection = |keypoints: Vec<DetectedKeypoint>| ObjectDetection {
        label: "part".into(),
        confidence: 0.95,
        bbox: [0.0; 4],
        track_id: None,
        keypoints,
    };
    let solve = |keypoints: Vec<DetectedKeypoint>| {
        solve_markerless_pose_detailed(
            &detection(keypoints),
            &model,
            &camera,
            MarkerlessConfig::default(),
        )
        .unwrap()
    };
    let reference = solve(clean.clone());
    // A second, less confident detection of keypoint 3, 40 px off, before or after the good one.
    let mut stray = clean[2];
    stray.pixel[0] += 40.0;
    stray.confidence = 0.5;
    let mut stray_first = vec![stray];
    stray_first.extend(clean.iter().copied());
    let mut stray_last = clean.clone();
    stray_last.push(stray);
    assert_eq!(solve(stray_first), reference);
    assert_eq!(solve(stray_last), reference);
    // With the stray as the more confident one, it is the one used, so the fit changes.
    stray.confidence = 0.95;
    let mut confident_stray = clean.clone();
    confident_stray.push(stray);
    assert_ne!(solve(confident_stray), reference);
}
