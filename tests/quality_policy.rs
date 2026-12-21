//! Exact-value tests for the markerless acceptance policy, quality score and temporal gate.
//!
//! These functions decide whether a pose is trusted, so every threshold is checked on both sides
//! of its boundary and every score dimension is isolated.
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::float_cmp)]

use cad_pose::{
    DetectedKeypoint, FitQuality, MarkerlessAcceptance, MarkerlessConfig, ModelKeypoint,
    ObjectDetection, PinholeIntrinsics, Pose6D, PoseError, PoseGate, PoseGateConfig,
    solve_markerless_pose_detailed,
};
use nalgebra::{UnitQuaternion, Vector3};

fn perfect() -> FitQuality {
    FitQuality {
        inliers: 10,
        correspondences: 10,
        inlier_fraction: 1.0,
        rmse_px: 0.0,
        max_reprojection_px: 0.0,
        min_depth_m: 1.0,
    }
}

fn near(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

#[test]
fn score_stays_in_the_unit_interval_for_a_nan_inlier_fraction_floor() {
    // `accepts` rejects every fit when the fraction floor is NaN (the comparison is false), so the
    // score must agree and be 0.0, never NaN: a NaN score silently fails every `>=` threshold a
    // caller writes, but also every `<` one.
    let policy = MarkerlessAcceptance {
        min_inlier_fraction: f32::NAN,
        ..MarkerlessAcceptance::default()
    };
    for quality in [
        perfect(),
        FitQuality {
            inliers: 0,
            ..perfect()
        },
    ] {
        assert!(!policy.accepts(&quality));
        assert_eq!(quality.score(policy), 0.0, "{quality:?}");
    }
}

#[test]
fn score_is_one_for_a_saturated_fit_and_zero_for_unusable_ones() {
    let policy = MarkerlessAcceptance::default();
    assert!(near(perfect().score(policy), 1.0));
    for broken in [
        FitQuality {
            inliers: 0,
            ..perfect()
        },
        FitQuality {
            correspondences: 0,
            ..perfect()
        },
        FitQuality {
            inlier_fraction: f32::NAN,
            ..perfect()
        },
        FitQuality {
            rmse_px: f32::NAN,
            ..perfect()
        },
        FitQuality {
            rmse_px: f32::INFINITY,
            ..perfect()
        },
        FitQuality {
            max_reprojection_px: f32::NAN,
            ..perfect()
        },
        FitQuality {
            min_depth_m: f32::NAN,
            ..perfect()
        },
        FitQuality {
            min_depth_m: f32::INFINITY,
            ..perfect()
        },
    ] {
        assert_eq!(broken.score(policy), 0.0, "{broken:?}");
    }
    // A failed dimension drags the score to zero however good the others are.
    for failed in [
        FitQuality {
            rmse_px: 4.0,
            ..perfect()
        },
        FitQuality {
            rmse_px: 9.0,
            ..perfect()
        },
        FitQuality {
            max_reprojection_px: 6.0,
            ..perfect()
        },
        FitQuality {
            min_depth_m: 0.0,
            ..perfect()
        },
        FitQuality {
            inlier_fraction: 0.0,
            ..perfect()
        },
        FitQuality {
            inlier_fraction: -1.0,
            ..perfect()
        },
    ] {
        assert_eq!(failed.score(policy), 0.0, "{failed:?}");
    }
}

#[test]
fn each_score_dimension_contributes_its_own_exact_factor() {
    let policy = MarkerlessAcceptance {
        min_inliers: 10,
        min_inlier_fraction: 0.6,
        max_rmse_px: 4.0,
        max_reprojection_px: 6.0,
        min_depth_m: 0.05,
    };
    let half = 0.5_f32.powf(0.2);
    // Each of these halves exactly one factor of the geometric mean.
    for (name, quality) in [
        (
            "count",
            FitQuality {
                inliers: 5,
                ..perfect()
            },
        ),
        (
            "fraction",
            FitQuality {
                inlier_fraction: 0.3,
                ..perfect()
            },
        ),
        (
            "rmse",
            FitQuality {
                rmse_px: 2.0,
                ..perfect()
            },
        ),
        (
            "reprojection",
            FitQuality {
                max_reprojection_px: 3.0,
                ..perfect()
            },
        ),
        (
            "depth",
            FitQuality {
                min_depth_m: 0.025,
                ..perfect()
            },
        ),
    ] {
        assert!(
            near(quality.score(policy), half),
            "{name}: {}",
            quality.score(policy)
        );
    }
    // All five halved: the geometric mean is exactly one half.
    let all = FitQuality {
        inliers: 5,
        correspondences: 10,
        inlier_fraction: 0.3,
        rmse_px: 2.0,
        max_reprojection_px: 3.0,
        min_depth_m: 0.025,
    };
    assert!(near(all.score(policy), 0.5), "{}", all.score(policy));
    // Surplus is capped at one, never rewarded beyond the policy.
    let lavish = FitQuality {
        inliers: 1000,
        min_depth_m: 50.0,
        inlier_fraction: 1.0,
        ..perfect()
    };
    assert!(near(lavish.score(policy), 1.0));
    // A zero min_inliers policy is treated as one, so one inlier saturates the count factor.
    let lenient = MarkerlessAcceptance {
        min_inliers: 0,
        ..policy
    };
    assert!(near(
        FitQuality {
            inliers: 1,
            ..perfect()
        }
        .score(lenient),
        1.0
    ));
    // A policy fraction above one is clamped to one: a 0.5 inlier fraction halves that factor.
    let strict = MarkerlessAcceptance {
        min_inlier_fraction: 7.0,
        ..policy
    };
    assert!(near(
        FitQuality {
            inlier_fraction: 0.5,
            ..perfect()
        }
        .score(strict),
        half
    ));
    // Degenerate (zero) maxima never divide by zero and simply fail the dimension.
    let zero = MarkerlessAcceptance {
        max_rmse_px: 0.0,
        max_reprojection_px: 0.0,
        ..policy
    };
    assert!(zero.score_is_finite_for(&perfect()));
}

trait ScoreFinite {
    fn score_is_finite_for(&self, quality: &FitQuality) -> bool;
}
impl ScoreFinite for MarkerlessAcceptance {
    fn score_is_finite_for(&self, quality: &FitQuality) -> bool {
        let score = quality.score(*self);
        score.is_finite() && (0.0..=1.0).contains(&score)
    }
}

#[test]
fn acceptance_checks_every_threshold_inclusively_and_independently() {
    let policy = MarkerlessAcceptance {
        min_inliers: 6,
        min_inlier_fraction: 0.5,
        max_rmse_px: 2.0,
        max_reprojection_px: 5.0,
        min_depth_m: 0.2,
    };
    let edge = FitQuality {
        inliers: 6,
        correspondences: 12,
        inlier_fraction: 0.5,
        rmse_px: 2.0,
        max_reprojection_px: 5.0,
        min_depth_m: 0.2,
    };
    assert!(policy.accepts(&edge), "all thresholds are inclusive");
    for (name, worse) in [
        ("inliers", FitQuality { inliers: 5, ..edge }),
        (
            "fraction",
            FitQuality {
                inlier_fraction: 0.49,
                ..edge
            },
        ),
        (
            "fraction nan",
            FitQuality {
                inlier_fraction: f32::NAN,
                ..edge
            },
        ),
        (
            "rmse",
            FitQuality {
                rmse_px: 2.01,
                ..edge
            },
        ),
        (
            "rmse nan",
            FitQuality {
                rmse_px: f32::NAN,
                ..edge
            },
        ),
        (
            "reprojection",
            FitQuality {
                max_reprojection_px: 5.01,
                ..edge
            },
        ),
        (
            "reprojection nan",
            FitQuality {
                max_reprojection_px: f32::NAN,
                ..edge
            },
        ),
        (
            "depth",
            FitQuality {
                min_depth_m: 0.19,
                ..edge
            },
        ),
        (
            "depth nan",
            FitQuality {
                min_depth_m: f32::NAN,
                ..edge
            },
        ),
    ] {
        assert!(!policy.accepts(&worse), "{name} must reject");
    }
    // Out-of-range policy values are sanitized: min_inliers 0 means 1, a fraction above one means
    // one, negative maxima mean zero.
    let sloppy = MarkerlessAcceptance {
        min_inliers: 0,
        min_inlier_fraction: 3.0,
        max_rmse_px: -1.0,
        max_reprojection_px: -1.0,
        min_depth_m: -1.0,
    };
    let exact = FitQuality {
        inliers: 1,
        correspondences: 1,
        inlier_fraction: 1.0,
        rmse_px: 0.0,
        max_reprojection_px: 0.0,
        min_depth_m: 0.0,
    };
    assert!(sloppy.accepts(&exact));
    assert!(!sloppy.accepts(&FitQuality {
        inliers: 0,
        ..exact
    }));
    assert!(!sloppy.accepts(&FitQuality {
        inlier_fraction: 0.99,
        ..exact
    }));
    assert!(!sloppy.accepts(&FitQuality {
        rmse_px: 0.001,
        ..exact
    }));
    assert!(!sloppy.accepts(&FitQuality {
        max_reprojection_px: 0.001,
        ..exact
    }));
    // The default policy rejects the all-zero default fit.
    assert!(!MarkerlessAcceptance::default().accepts(&FitQuality {
        inliers: 0,
        ..exact
    }));
    assert!(MarkerlessAcceptance::default().accepts(&perfect()));
}

fn pose(x: f32, yaw: f32) -> Pose6D {
    Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.0, 0.0, yaw),
        Vector3::new(x, 0.0, 1.0),
    )
}

#[test]
fn pose_gate_boundaries_are_inclusive_and_each_axis_resets_independently() {
    let config = PoseGateConfig {
        required_stable_frames: 3,
        max_translation_step_m: 0.05,
        max_rotation_step_rad: 0.1,
    };
    let mut gate = PoseGate::new(config);
    assert!(!gate.update(pose(0.0, 0.0)));
    assert_eq!(gate.stable_frames(), 1);
    assert!(!gate.update(pose(0.05, 0.0)), "exactly the limit is stable");
    assert_eq!(gate.stable_frames(), 2);
    assert!(
        gate.update(pose(0.05, 0.1)),
        "exactly the rotation limit is stable"
    );
    assert_eq!(gate.stable_frames(), 3);
    assert!(gate.update(pose(0.05, 0.1)), "stays accepted while stable");
    assert_eq!(gate.stable_frames(), 4);

    // A translation jump alone restarts the count at one.
    assert!(!gate.update(pose(0.2, 0.1)));
    assert_eq!(gate.stable_frames(), 1);
    // A rotation jump alone restarts it too.
    gate.update(pose(0.2, 0.1));
    assert_eq!(gate.stable_frames(), 2);
    assert!(!gate.update(pose(0.2, 0.5)));
    assert_eq!(gate.stable_frames(), 1);

    // A non-finite pose resets everything, including the remembered pose.
    let mut nan_rotation = pose(0.2, 0.5);
    nan_rotation.rotation =
        UnitQuaternion::new_unchecked(nalgebra::Quaternion::new(f32::NAN, 0.0, 0.0, 1.0));
    assert!(!gate.update(nan_rotation));
    assert_eq!(gate.stable_frames(), 0);
    let mut nan_translation = pose(0.2, 0.5);
    nan_translation.translation.y = f32::INFINITY;
    assert!(!gate.update(nan_translation));
    assert_eq!(gate.stable_frames(), 0);
    // After the reset the next pose is a fresh first observation, however far from the old one.
    assert!(!gate.update(pose(9.0, 2.0)));
    assert_eq!(gate.stable_frames(), 1);

    // `reset` forgets the remembered pose.
    gate.update(pose(9.0, 2.0));
    gate.reset();
    assert_eq!(gate.stable_frames(), 0);
    gate.update(pose(-5.0, 0.0));
    assert_eq!(gate.stable_frames(), 1);
}

#[test]
fn pose_gate_sanitizes_its_configuration() {
    // Zero required frames means one; negative step limits mean zero (only identical poses pass).
    let mut gate = PoseGate::new(PoseGateConfig {
        required_stable_frames: 0,
        max_translation_step_m: -1.0,
        max_rotation_step_rad: -1.0,
    });
    assert!(gate.update(pose(0.0, 0.0)));
    assert!(gate.update(pose(0.0, 0.0)));
    assert_eq!(gate.stable_frames(), 2);
    assert!(
        gate.update(pose(0.001, 0.0)),
        "a restart still counts as one required frame"
    );
    assert_eq!(gate.stable_frames(), 1);
    let default = PoseGate::default();
    assert_eq!(default.stable_frames(), 0);
}

fn scene() -> (PinholeIntrinsics, Vec<ModelKeypoint>, Vec<[f32; 2]>, Pose6D) {
    let camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let truth = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1),
        Vector3::new(0.03, -0.02, 1.2),
    );
    let model: Vec<ModelKeypoint> = (0..8u32)
        .map(|i| ModelKeypoint {
            id: i,
            point: [
                (i % 4) as f32 * 0.1 - 0.15,
                (i / 4) as f32 * 0.12 - 0.06,
                (i % 3) as f32 * 0.07,
            ],
        })
        .collect();
    let pixels = model
        .iter()
        .map(|k| camera.project(truth.transform_point(k.point)).unwrap())
        .collect();
    (camera, model, pixels, truth)
}

fn detection(pixels: &[[f32; 2]], confidence: f32, keypoint_confidence: f32) -> ObjectDetection {
    ObjectDetection {
        label: "car".into(),
        confidence,
        bbox: [0.0, 0.0, 640.0, 480.0],
        track_id: None,
        keypoints: pixels
            .iter()
            .enumerate()
            .map(|(i, pixel)| DetectedKeypoint {
                id: i as u32,
                pixel: *pixel,
                confidence: keypoint_confidence,
            })
            .collect(),
    }
}

#[test]
fn markerless_quality_numbers_match_the_geometry_exactly() {
    let (camera, model, mut pixels, truth) = scene();
    let clean = solve_markerless_pose_detailed(
        &detection(&pixels, 0.9, 0.9),
        &model,
        &camera,
        MarkerlessConfig::default(),
    )
    .unwrap();
    let q = clean.fit_quality;
    assert_eq!(clean.correspondences, 8);
    assert_eq!((q.inliers, q.correspondences), (8, 8));
    assert_eq!(q.inlier_fraction, 1.0);
    assert!(q.rmse_px < 0.05 && q.max_reprojection_px < 0.1 && q.rmse_px <= q.max_reprojection_px);
    let nearest = model
        .iter()
        .map(|k| truth.transform_point(k.point)[2])
        .fold(f32::INFINITY, f32::min);
    assert!(near(q.min_depth_m, nearest) || (q.min_depth_m - nearest).abs() < 1e-3);
    assert_eq!(clean.quality(), q);
    assert_eq!(clean.inlier_fraction(), 1.0);
    assert!(MarkerlessAcceptance::default().accepts(&q));
    assert!(q.score(MarkerlessAcceptance::default()) > 0.95);

    // One gross outlier: it is excluded from the quality numbers, which then stay tight.
    pixels[3] = [pixels[3][0] + 120.0, pixels[3][1] - 90.0];
    let outlier = solve_markerless_pose_detailed(
        &detection(&pixels, 0.9, 0.9),
        &model,
        &camera,
        MarkerlessConfig::default(),
    )
    .unwrap();
    let q = outlier.fit_quality;
    assert_eq!((q.inliers, q.correspondences), (7, 8));
    assert_eq!(q.inlier_fraction, 7.0 / 8.0);
    assert_eq!(outlier.inlier_fraction(), 7.0 / 8.0);
    assert!(q.max_reprojection_px <= 4.0, "{}", q.max_reprojection_px);
    assert!(q.rmse_px < 0.1);
    assert!(outlier.pnp.pose.translation_error(&truth) < 2e-3);
    assert!(
        q.score(MarkerlessAcceptance::default())
            < clean.fit_quality.score(MarkerlessAcceptance::default()) + 1e-6
    );

    // Exactly four correspondences take the exact solver and report no inlier filtering.
    let four = solve_markerless_pose_detailed(
        &detection(&pixels[..4], 0.9, 0.9),
        &model,
        &camera,
        MarkerlessConfig::default(),
    )
    .unwrap();
    assert_eq!(four.fit_quality.inliers, 4);
    assert_eq!(four.fit_quality.inlier_fraction, 1.0);
    assert!(four.fit_quality.rmse_px.is_finite());
}

#[test]
fn markerless_confidence_and_count_gates_are_inclusive_and_sanitized() {
    let (camera, model, pixels, _) = scene();
    let solve = |obj_conf: f32, kp_conf: f32, cfg: MarkerlessConfig| {
        solve_markerless_pose_detailed(&detection(&pixels, obj_conf, kp_conf), &model, &camera, cfg)
    };
    let cfg = MarkerlessConfig {
        min_object_confidence: 0.4,
        min_keypoint_confidence: 0.5,
        ..MarkerlessConfig::default()
    };
    assert!(solve(0.4, 0.5, cfg).is_ok(), "equal confidence is accepted");
    assert!(matches!(
        solve(0.399, 0.5, cfg),
        Err(PoseError::LowObjectConfidence { .. })
    ));
    assert!(matches!(
        solve(f32::NAN, 0.5, cfg),
        Err(PoseError::LowObjectConfidence { .. })
    ));
    // Keypoints below the keypoint confidence (or NaN) are dropped before counting.
    assert!(matches!(
        solve(0.9, 0.499, cfg),
        Err(PoseError::InsufficientMarkerlessCorrespondences { needed: 4, got: 0 })
    ));
    assert!(matches!(
        solve(0.9, f32::NAN, cfg),
        Err(PoseError::InsufficientMarkerlessCorrespondences { needed: 4, got: 0 })
    ));
    // Thresholds above one are clamped to one, so a confidence of exactly one still passes.
    let clamped = MarkerlessConfig {
        min_object_confidence: 5.0,
        min_keypoint_confidence: 5.0,
        ..MarkerlessConfig::default()
    };
    assert!(solve(1.0, 1.0, clamped).is_ok());
    assert!(solve(0.99, 1.0, clamped).is_err());

    // The correspondence floor: eight available, nine required fails with exact numbers; eight
    // required passes; values below four are raised to four.
    let nine = MarkerlessConfig {
        min_correspondences: 9,
        ..MarkerlessConfig::default()
    };
    assert!(matches!(
        solve(0.9, 0.9, nine),
        Err(PoseError::InsufficientMarkerlessCorrespondences { needed: 9, got: 8 })
    ));
    let eight = MarkerlessConfig {
        min_correspondences: 8,
        ..MarkerlessConfig::default()
    };
    assert_eq!(solve(0.9, 0.9, eight).unwrap().correspondences, 8);
    let zero = MarkerlessConfig {
        min_correspondences: 0,
        ..MarkerlessConfig::default()
    };
    let three = detection(&pixels[..3], 0.9, 0.9);
    assert!(matches!(
        solve_markerless_pose_detailed(&three, &model, &camera, zero),
        Err(PoseError::InsufficientMarkerlessCorrespondences { needed: 4, got: 3 })
    ));
    // Non-finite pixels are discarded, not propagated.
    let mut bad = detection(&pixels, 0.9, 0.9);
    bad.keypoints[0].pixel = [f32::NAN, 1.0];
    bad.keypoints[1].pixel = [1.0, f32::INFINITY];
    assert_eq!(
        solve_markerless_pose_detailed(&bad, &model, &camera, MarkerlessConfig::default())
            .unwrap()
            .correspondences,
        6
    );
}

#[test]
fn duplicate_detections_keep_the_most_confident_and_ties_keep_the_first() {
    let (camera, model, pixels, truth) = scene();
    let mut det = detection(&pixels, 0.9, 0.9);
    // A wrong, lower-confidence duplicate must lose; a wrong, higher-confidence one must win.
    det.keypoints.push(DetectedKeypoint {
        id: 0,
        pixel: [10.0, 10.0],
        confidence: 0.8,
    });
    let low =
        solve_markerless_pose_detailed(&det, &model, &camera, MarkerlessConfig::default()).unwrap();
    assert_eq!(low.correspondences, 8);
    assert_eq!(
        low.fit_quality.inliers, 8,
        "the lower-confidence duplicate must lose"
    );
    assert!(low.pnp.pose.translation_error(&truth) < 2e-3);
    // Equal confidence: the first occurrence is kept.
    det.keypoints.push(DetectedKeypoint {
        id: 1,
        pixel: [600.0, 400.0],
        confidence: 0.9,
    });
    let tie =
        solve_markerless_pose_detailed(&det, &model, &camera, MarkerlessConfig::default()).unwrap();
    assert_eq!(
        tie.fit_quality.inliers, 8,
        "on a tie the first occurrence stays"
    );
    assert!(tie.pnp.pose.translation_error(&truth) < 2e-3);
    // Strictly higher confidence replaces it, so the (wrong) pixel is now used: one outlier.
    det.keypoints.push(DetectedKeypoint {
        id: 2,
        pixel: [20.0, 450.0],
        confidence: 0.95,
    });
    let high =
        solve_markerless_pose_detailed(&det, &model, &camera, MarkerlessConfig::default()).unwrap();
    assert_eq!(high.correspondences, 8);
    assert_eq!(high.fit_quality.inliers, 7);
}
