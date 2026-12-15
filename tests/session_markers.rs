//! Exact-value tests for marker-driven AR sessions: marker selection and ambiguity, marker
//! continuity and timeouts, darkness handling, fiducial hit testing and marker point clouds.
//! Scenes are built so every expected number follows from simple geometry. The other session
//! exact-value tests are in `session_exact.rs`.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::float_cmp)]

use cad_pose::{
    ArSession, PinholeIntrinsics, Pose6D, SessionConfig, TrackableKind, TrackingFailureReason,
    TrackingState,
};
use nalgebra::{UnitQuaternion, Vector3};

const W: usize = 320;
const H: usize = 240;

fn near(a: f32, b: f32, tolerance: f32) -> bool {
    (a - b).abs() <= tolerance
}

fn camera() -> PinholeIntrinsics {
    PinholeIntrinsics::new(400.0, 400.0, 160.0, 120.0, W as u32, H as u32)
}

fn plain_config() -> SessionConfig {
    SessionConfig {
        enable_vio: false,
        enable_edge_icp: false,
        enable_plane_detection: false,
        ..SessionConfig::default()
    }
}

const SEC: u64 = 1_000_000_000;

fn marker_config() -> SessionConfig {
    SessionConfig {
        enable_quad_detection: true,
        quad_size_xy: [0.08, 0.08],
        ..plain_config()
    }
}

/// Dark axis-aligned squares `(centre_x, centre_y, half_size)` on a bright background.
fn squares(list: &[(f32, f32, f32)]) -> Vec<u8> {
    let mut image = vec![210_u8; W * H];
    for &(cx, cy, half) in list {
        for y in 0..H {
            for x in 0..W {
                if (x as f32 + 0.5 - cx).abs() <= half && (y as f32 + 0.5 - cy).abs() <= half {
                    image[y * W + x] = 20;
                }
            }
        }
    }
    image
}

#[test]
fn similar_sized_markers_are_ambiguous_and_clearly_larger_ones_are_selected() {
    // 30 px and 27.5 px half-sizes: area ratio ~1.19 is below the 1.35 switching gain.
    let two_similar = squares(&[(80.0, 120.0, 30.0), (230.0, 120.0, 27.5)]);
    let mut session = ArSession::new(marker_config());
    session.resume();
    let frame = session.update(&two_similar, W, H, SEC, &camera());
    assert_eq!(frame.detected_quads().len(), 2);
    assert_eq!(frame.quad_candidate_count(), 2);
    assert!(frame.marker_ambiguous());
    assert!(frame.selected_quad().is_none());
    assert_eq!(frame.camera().tracking_state(), TrackingState::Paused);
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::AmbiguousMarkers
    );
    assert_eq!(frame.marker_age_ns(), None);

    // The same scene is accepted when the gain requirement is disabled (<= 1.0): largest wins.
    let mut lenient = ArSession::new(SessionConfig {
        marker_switch_area_gain: 1.0,
        ..marker_config()
    });
    lenient.resume();
    let frame = lenient.update(&two_similar, W, H, SEC, &camera());
    assert!(!frame.marker_ambiguous());
    let chosen = frame.selected_quad().expect("largest marker is chosen");
    assert!(
        near(chosen.center_px()[0], 80.0, 1.0),
        "{:?}",
        chosen.center_px()
    );
    assert_eq!(frame.camera().tracking_state(), TrackingState::Tracking);

    // And a gain just above the actual ratio keeps rejecting, just below accepts.
    let ratio = (60.0_f32 / 55.0).powi(2);
    let mut above = ArSession::new(SessionConfig {
        marker_switch_area_gain: ratio + 0.05,
        ..marker_config()
    });
    above.resume();
    assert!(
        above
            .update(&two_similar, W, H, SEC, &camera())
            .marker_ambiguous()
    );
    let mut below = ArSession::new(SessionConfig {
        marker_switch_area_gain: ratio - 0.05,
        ..marker_config()
    });
    below.resume();
    assert!(
        !below
            .update(&two_similar, W, H, SEC, &camera())
            .marker_ambiguous()
    );

    // A clearly larger marker (area ratio 2.25) is selected right away and validates the lock.
    let clear = squares(&[(80.0, 120.0, 30.0), (230.0, 120.0, 20.0)]);
    let mut session = ArSession::new(marker_config());
    session.resume();
    let frame = session.update(&clear, W, H, 5 * SEC, &camera());
    assert!(!frame.marker_ambiguous());
    assert_eq!(frame.quad_candidate_count(), 2);
    let selected = frame.selected_quad().unwrap();
    assert!(near(selected.center_px()[0], 80.0, 1.0));
    assert_eq!(frame.camera().tracking_state(), TrackingState::Tracking);
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::None
    );
    assert_eq!(frame.marker_age_ns(), Some(0));
    // The locked pose is the quad's pose: 0.08 m marker seen as 60 px at f = 400 -> z = 0.533 m.
    assert!(near(
        frame.camera().object_to_camera().translation.z,
        0.08 * 400.0 / 60.0,
        0.02
    ));
}

#[test]
fn marker_continuity_follows_the_matching_radius_and_the_fallback_timeout() {
    let mut session = ArSession::new(marker_config());
    session.resume();
    let at = |cx: f32| squares(&[(cx, 120.0, 30.0)]);
    let first = session.update(&at(100.0), W, H, SEC, &camera());
    assert!(first.selected_quad().is_some());

    // Moving 100 px (within the 120 px match radius) keeps the marker, and the age resets.
    let moved = session.update(&at(200.0), W, H, 2 * SEC, &camera());
    assert!(moved.selected_quad().is_some());
    assert_eq!(moved.marker_age_ns(), Some(0));
    assert_eq!(moved.camera().tracking_state(), TrackingState::Tracking);

    // A jump of 100 px with a tighter radius of 50 px is not the same marker: it is not selected
    // and (with no VIO consensus) tracking pauses, while the age keeps growing from the last match.
    session.configure(SessionConfig {
        marker_match_max_px: 50.0,
        ..marker_config()
    });
    let lost = session.update(&at(100.0), W, H, 3 * SEC, &camera());
    assert!(lost.selected_quad().is_none());
    assert!(
        !lost.marker_ambiguous(),
        "a single candidate is never ambiguous"
    );
    assert_eq!(lost.marker_age_ns(), Some(SEC));
    assert_eq!(lost.camera().tracking_state(), TrackingState::Paused);
    assert_eq!(
        lost.camera().tracking_failure_reason(),
        TrackingFailureReason::InsufficientFeatures
    );

    // Beyond the 2 s fallback window the reason becomes MarkerTimeout; exactly 2 s is still fine.
    let edge = session.update(&at(100.0), W, H, 4 * SEC, &camera());
    assert_eq!(edge.marker_age_ns(), Some(2 * SEC));
    assert_eq!(
        edge.camera().tracking_failure_reason(),
        TrackingFailureReason::InsufficientFeatures
    );
    let late = session.update(&at(100.0), W, H, 4 * SEC + 1, &camera());
    assert_eq!(
        late.camera().tracking_failure_reason(),
        TrackingFailureReason::MarkerTimeout
    );

    // Re-acquiring a marker within the radius recovers tracking.
    let back = session.update(&at(200.0), W, H, 5 * SEC, &camera());
    assert!(
        back.selected_quad().is_some(),
        "the last accepted marker position still matches"
    );
    assert_eq!(back.camera().tracking_state(), TrackingState::Tracking);

    // A zero timeout disables the fallback window entirely.
    let mut forever = ArSession::new(SessionConfig {
        visual_fallback_timeout_ns: 0,
        ..marker_config()
    });
    forever.resume();
    forever.update(&at(100.0), W, H, SEC, &camera());
    let frame = forever.update(&squares(&[]), W, H, 100 * SEC, &camera());
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::InsufficientFeatures
    );

    // Two candidates when none matches the previous marker are ambiguous, not silently switched.
    let mut session = ArSession::new(SessionConfig {
        marker_match_max_px: 20.0,
        ..marker_config()
    });
    session.resume();
    session.update(&at(100.0), W, H, SEC, &camera());
    let both = squares(&[(40.0, 60.0, 25.0), (260.0, 190.0, 25.0)]);
    let frame = session.update(&both, W, H, 2 * SEC, &camera());
    assert!(frame.marker_ambiguous());
    assert!(frame.selected_quad().is_none());
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::AmbiguousMarkers
    );
}

#[test]
fn darkness_is_reported_and_expires_the_marker_lock_after_the_timeout() {
    let mut session = ArSession::new(marker_config());
    session.resume();
    let lit = squares(&[(100.0, 120.0, 30.0)]);
    session.update(&lit, W, H, SEC, &camera());
    let black = vec![5_u8; W * H];
    let dark = session.update(&black, W, H, 2 * SEC, &camera());
    assert_eq!(
        dark.camera().tracking_failure_reason(),
        TrackingFailureReason::InsufficientLight
    );
    assert_eq!(dark.camera().tracking_state(), TrackingState::Paused);
    let dark_late = session.update(&black, W, H, 3 * SEC + 1, &camera());
    assert_eq!(
        dark_late.camera().tracking_failure_reason(),
        TrackingFailureReason::MarkerTimeout
    );
    // The brightness threshold is 4 % mean luma: 10/255 = 3.9 % is dark, 11/255 = 4.3 % is not.
    let mut dim = ArSession::new(plain_config());
    dim.resume();
    dim.lock_pose(Pose6D::from_parts(
        UnitQuaternion::identity(),
        Vector3::new(0.0, 0.0, 1.0),
    ));
    let frame = dim.update(&vec![10_u8; W * H], W, H, SEC, &camera());
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::InsufficientLight
    );
    let frame = dim.update(&vec![11_u8; W * H], W, H, 2 * SEC, &camera());
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::None
    );
    assert_eq!(frame.camera().tracking_state(), TrackingState::Tracking);
    assert!(near(
        frame.light_estimate().pixel_intensity,
        11.0 / 255.0,
        1e-5
    ));
    // Buffers that are too short count as "no light estimate" rather than panicking.
    let short = dim.update(&[0_u8; 4], W, H, 3 * SEC, &camera());
    assert_eq!(
        short.camera().tracking_failure_reason(),
        TrackingFailureReason::InsufficientLight
    );
}

#[test]
fn a_tilted_fiducial_quad_is_hit_at_the_exact_ray_plane_intersection() {
    // A marker tilted 50 degrees away from the camera: the ray meets its plane at an angle, so
    // the hit distance is (plane offset) / cos(angle) and not either factor alone.
    let truth = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(50.0_f32.to_radians(), 0.0, 0.0),
        Vector3::new(0.0, 0.0, 0.4),
    );
    let half = 0.04_f32;
    let corners: Vec<[f32; 2]> = [[-half, -half], [half, -half], [half, half], [-half, half]]
        .iter()
        .map(|c| {
            camera()
                .project(truth.transform_point([c[0], c[1], 0.0]))
                .unwrap()
        })
        .collect();
    let mut image = vec![210_u8; W * H];
    for y in 0..H {
        for x in 0..W {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let inside = (0..4).all(|i| {
                let (a, b) = (corners[i], corners[(i + 1) % 4]);
                (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]) >= 0.0
            }) || (0..4).all(|i| {
                let (a, b) = (corners[i], corners[(i + 1) % 4]);
                (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]) <= 0.0
            });
            if inside {
                image[y * W + x] = 20;
            }
        }
    }
    let mut session = ArSession::new(marker_config());
    session.resume();
    let frame = session.update(&image, W, H, 1, &camera());
    assert_eq!(frame.camera().tracking_state(), TrackingState::Tracking);
    let quad = frame.detected_quads()[0];
    let centre = quad.center_px();
    let hits = frame.hit_test(centre[0], centre[1]);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].trackable, TrackableKind::FiducialQuad);

    // Independent intersection with the detected marker plane, in camera coordinates.
    let ray = Vector3::from(camera().unproject(centre)).normalize();
    let normal = quad.pose.rotation * Vector3::z();
    let distance = normal.dot(&quad.pose.translation) / normal.dot(&ray);
    assert!(normal.dot(&ray).abs() < 0.8, "the view is really oblique");
    assert!(
        near(hits[0].distance, distance, 1e-4),
        "{} vs {distance}",
        hits[0].distance
    );
    let expected = frame.camera().pose().transform_point([
        ray.x * distance,
        ray.y * distance,
        ray.z * distance,
    ]);
    let got = hits[0].hit_pose.translation;
    assert!(
        (got - Vector3::from(expected)).norm() < 1e-4,
        "{got:?} vs {expected:?}"
    );
}

#[test]
fn the_point_cloud_samples_a_detected_marker_on_its_exact_3_by_3_grid() {
    // A non-square nominal size: x and y half-extents differ, so each axis is checked.
    let config = SessionConfig {
        quad_size_xy: [0.08, 0.06],
        ..marker_config()
    };
    let mut session = ArSession::new(config);
    session.resume();
    let frame = session.update(&squares(&[(160.0, 120.0, 40.0)]), W, H, 1, &camera());
    assert_eq!(frame.camera().tracking_state(), TrackingState::Tracking);
    let cloud = frame.point_cloud();
    assert_eq!(cloud.points.len(), 9);
    assert!(cloud.confidences.iter().all(|&c| c == 0.95));
    // The session pose is the marker pose, so the samples land back on the marker grid.
    let mut k = 0;
    for sy in [-1.0_f32, 0.0, 1.0] {
        for sx in [-1.0_f32, 0.0, 1.0] {
            let p = cloud.points[k];
            assert!(
                near(p[0], sx * 0.04, 1e-5) && near(p[1], sy * 0.03, 1e-5) && near(p[2], 0.0, 1e-5),
                "{k}: {p:?}"
            );
            k += 1;
        }
    }
}

#[test]
fn unlocked_frames_never_report_a_selected_quad() {
    // Every way to get an unlocked frame while markers may be visible: never locked and no
    // marker, two similar (ambiguous) markers, a dark frame, a paused session.
    let mut session = ArSession::new(marker_config());
    session.resume();
    let empty = session.update(&squares(&[]), W, H, 1, &camera());
    assert_eq!(empty.camera().tracking_state(), TrackingState::Paused);
    assert_eq!(empty.selected_quad(), None);
    let two = squares(&[(80.0, 120.0, 30.0), (230.0, 120.0, 27.5)]);
    let ambiguous = session.update(&two, W, H, 2, &camera());
    assert!(ambiguous.marker_ambiguous());
    assert_eq!(ambiguous.camera().tracking_state(), TrackingState::Paused);
    assert_eq!(ambiguous.selected_quad(), None);
    let dark = session.update(&vec![2_u8; W * H], W, H, 3, &camera());
    assert_eq!(dark.selected_quad(), None);
    session.pause();
    let one = squares(&[(160.0, 120.0, 40.0)]);
    assert_eq!(
        session.update(&one, W, H, 4, &camera()).selected_quad(),
        None
    );
    // The same marker on a running session is selected, and that frame is locked.
    session.resume();
    let locked = session.update(&one, W, H, 5, &camera());
    assert!(locked.selected_quad().is_some());
    assert_eq!(locked.camera().tracking_state(), TrackingState::Tracking);
}

#[test]
fn a_dark_frame_expires_the_marker_only_strictly_after_a_nonzero_timeout() {
    let dark_reason = |timeout_ns: u64, dark_at: u64| {
        let mut session = ArSession::new(SessionConfig {
            visual_fallback_timeout_ns: timeout_ns,
            ..marker_config()
        });
        session.resume();
        let lit = squares(&[(100.0, 120.0, 30.0)]);
        let locked = session.update(&lit, W, H, SEC, &camera());
        assert_eq!(locked.camera().tracking_state(), TrackingState::Tracking);
        session
            .update(&vec![5_u8; W * H], W, H, dark_at, &camera())
            .camera()
            .tracking_failure_reason()
    };
    // Exactly `timeout` after the last marker is not yet expired; one nanosecond later it is.
    assert_eq!(
        dark_reason(2 * SEC, 3 * SEC),
        TrackingFailureReason::InsufficientLight
    );
    assert_eq!(
        dark_reason(2 * SEC, 3 * SEC + 1),
        TrackingFailureReason::MarkerTimeout
    );
    // A zero timeout disables expiry altogether.
    assert_eq!(
        dark_reason(0, 100 * SEC),
        TrackingFailureReason::InsufficientLight
    );
}

#[test]
fn a_mean_luma_of_exactly_4_percent_is_not_dark() {
    // 15 x 17 = 255 pixels, all sampled: a luma sum of 2601 gives 2601 / (255 * 255) = 0.04
    // exactly, which is not below the 4 % threshold; 2600 is.
    let frame_with_sum = |sum: usize| {
        let mut image = vec![10_u8; 255];
        for pixel in image.iter_mut().take(sum - 2550) {
            *pixel = 11;
        }
        let mut session = ArSession::new(plain_config());
        session.resume();
        session.lock_pose(Pose6D::from_parts(
            UnitQuaternion::identity(),
            Vector3::new(0.0, 0.0, 1.0),
        ));
        let camera = PinholeIntrinsics::new(20.0, 20.0, 7.5, 8.5, 15, 17);
        let frame = session.update(&image, 15, 17, 1, &camera);
        (
            frame.light_estimate().pixel_intensity,
            frame.camera().tracking_failure_reason(),
        )
    };
    assert_eq!(frame_with_sum(2601), (0.04, TrackingFailureReason::None));
    assert_eq!(
        frame_with_sum(2600).1,
        TrackingFailureReason::InsufficientLight
    );
}

#[test]
fn marker_matching_measures_vertical_jumps_too() {
    let config = SessionConfig {
        marker_match_max_px: 50.0,
        ..marker_config()
    };
    let at = |cy: f32| squares(&[(160.0, cy, 30.0)]);
    let mut session = ArSession::new(config);
    session.resume();
    assert!(
        session
            .update(&at(100.0), W, H, SEC, &camera())
            .selected_quad()
            .is_some()
    );
    // 40 px down is within the 50 px radius; a further 60 px is not.
    assert!(
        session
            .update(&at(140.0), W, H, 2 * SEC, &camera())
            .selected_quad()
            .is_some()
    );
    assert!(
        session
            .update(&at(200.0), W, H, 3 * SEC, &camera())
            .selected_quad()
            .is_none()
    );
}
