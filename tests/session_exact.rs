//! Exact-value tests for the AR session: hit testing, camera matrices, tracking states and
//! marker selection. Scenes are built so every expected number follows from simple geometry.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::float_cmp)]

use cad_pose::{
    ArSession, EdgeModel, EdgePoint, PinholeIntrinsics, Pose6D, SessionConfig, TrackableKind,
    TrackingFailureReason, TrackingState,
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

fn point(x: f32, y: f32, z: f32) -> EdgePoint {
    EdgePoint {
        pos: [x, y, z],
        dir: [1.0, 0.0, 0.0],
        normal_a: [0.0, 0.0, -1.0],
        normal_b: None,
        tag: 0,
    }
}

/// Eight coplanar points (z = 0) centred on the origin: a 0.2 x 0.1 m grid.
fn flat_model() -> EdgeModel {
    let mut points = Vec::new();
    for ix in 0..4 {
        for iy in 0..2 {
            points.push(point(
                -0.1 + ix as f32 * 0.2 / 3.0,
                -0.05 + iy as f32 * 0.1,
                0.0,
            ));
        }
    }
    EdgeModel { points }
}

fn plain_config() -> SessionConfig {
    SessionConfig {
        enable_vio: false,
        enable_edge_icp: false,
        enable_plane_detection: false,
        ..SessionConfig::default()
    }
}

fn locked(config: SessionConfig, model: Option<EdgeModel>, z: f32) -> ArSession {
    let mut session = ArSession::new(config);
    if let Some(model) = model {
        session.set_cad_model(model);
    }
    session.resume();
    session
        .lock_from_solution(
            Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, z)),
            &camera(),
        )
        .unwrap();
    session
}

fn bright() -> Vec<u8> {
    vec![128; W * H]
}

/// Pixel whose ray hits the object-frame plane z = 0 at lateral offset `x` (camera 0.5 m away).
fn pixel_for_x(x: f32) -> (f32, f32) {
    (160.0 + 400.0 * (x / 0.5), 120.0)
}

#[test]
fn cad_plane_hits_have_the_exact_distance_and_position() {
    let mut session = locked(plain_config(), Some(flat_model()), 0.5);
    let frame = session.update(&bright(), W, H, 1, &camera());
    assert_eq!(frame.camera().tracking_state(), TrackingState::Tracking);

    // Through the principal point: straight ahead, 0.5 m away, landing on the model centre.
    let hits = frame.hit_test(160.0, 120.0);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].trackable, TrackableKind::CadModel);
    assert!(near(hits[0].distance, 0.5, 1e-5), "{}", hits[0].distance);
    assert!(hits[0].hit_pose.translation.norm() < 1e-5);
    assert_eq!(hits[0].hit_pose.rotation, UnitQuaternion::identity());

    // 0.1 right-of-axis ray: lateral 0.1 * 0.5 m = 0.05 m, path length 0.5 * sqrt(1.01).
    let (u, v) = pixel_for_x(0.05);
    let hit = frame.hit_test(u, v)[0];
    assert!(
        near(hit.distance, 0.5 * 1.01_f32.sqrt(), 1e-4),
        "{}",
        hit.distance
    );
    assert!(near(hit.hit_pose.translation.x, 0.05, 1e-4));
    assert!(near(hit.hit_pose.translation.y, 0.0, 1e-5));
    assert!(near(hit.hit_pose.translation.z, 0.0, 1e-4));
    // Vertical offsets work the same way.
    let hit = frame.hit_test(160.0, 120.0 + 40.0)[0];
    assert!(
        near(hit.hit_pose.translation.y, 0.05, 1e-4),
        "{:?}",
        hit.hit_pose.translation
    );
    assert!(near(hit.distance, 0.5 * 1.01_f32.sqrt(), 1e-4));
    // Pixels outside the image still define valid rays.
    let hit = frame.hit_test(-100.0, 500.0)[0];
    assert!(hit.distance > 0.5 && hit.distance.is_finite());
}

#[test]
fn hit_test_refuses_unusable_queries_and_states() {
    let mut session = locked(plain_config(), Some(flat_model()), 0.5);
    let frame = session.update(&bright(), W, H, 1, &camera());
    assert!(frame.hit_test(f32::NAN, 120.0).is_empty());
    assert!(frame.hit_test(160.0, f32::NAN).is_empty());
    assert!(frame.hit_test(f32::INFINITY, 120.0).is_empty());
    assert!(frame.hit_test(160.0, f32::NEG_INFINITY).is_empty());

    // Not tracking (paused) means no hits at all.
    session.pause();
    let paused = session.update(&bright(), W, H, 2, &camera());
    assert_eq!(paused.camera().tracking_state(), TrackingState::Paused);
    assert!(paused.hit_test(160.0, 120.0).is_empty());

    // Never locked: nothing to intersect either.
    let mut fresh = ArSession::new(plain_config());
    fresh.resume();
    let unlocked = fresh.update(&bright(), W, H, 1, &camera());
    assert!(unlocked.hit_test(160.0, 120.0).is_empty());

    // Invalid intrinsics are reported as such and block hits.
    let mut session = locked(plain_config(), None, 0.5);
    let bad = PinholeIntrinsics::new(0.0, 400.0, 160.0, 120.0, W as u32, H as u32);
    let frame = session.update(&bright(), W, H, 1, &bad);
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::BadState
    );
    assert!(frame.hit_test(160.0, 120.0).is_empty());
}

#[test]
fn without_a_cad_model_the_estimated_surface_at_the_object_origin_is_used() {
    let mut session = locked(plain_config(), None, 0.5);
    let frame = session.update(&bright(), W, H, 1, &camera());
    let hits = frame.hit_test(160.0, 120.0);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].trackable, TrackableKind::EstimatedSurface);
    assert!(near(hits[0].distance, 0.5, 1e-5));
    let (u, v) = pixel_for_x(-0.1);
    let hit = frame.hit_test(u, v)[0];
    assert!(near(hit.hit_pose.translation.x, -0.1, 1e-4));
    assert!(near(hit.distance, 0.5 * 1.04_f32.sqrt(), 1e-4));
    // An object behind the camera cannot be hit (distance must exceed 2 cm).
    let mut behind = locked(plain_config(), None, -0.5);
    let frame = behind.update(&bright(), W, H, 1, &camera());
    assert!(frame.hit_test(160.0, 120.0).is_empty());
    let mut touching = locked(plain_config(), None, 0.02);
    let frame = touching.update(&bright(), W, H, 1, &camera());
    assert!(
        frame.hit_test(160.0, 120.0).is_empty(),
        "2 cm is not beyond the 2 cm minimum"
    );
    let mut just_beyond = locked(plain_config(), None, 0.03);
    let frame = just_beyond.update(&bright(), W, H, 1, &camera());
    assert_eq!(frame.hit_test(160.0, 120.0).len(), 1);
}

#[test]
fn detected_planes_are_hit_inside_their_radius_and_not_beyond_it() {
    let config = SessionConfig {
        enable_plane_detection: true,
        ..plain_config()
    };
    let mut session = locked(config, Some(flat_model()), 0.5);
    let frame = session.update(&bright(), W, H, 1, &camera());
    assert_eq!(frame.detected_planes().len(), 1);
    let plane = frame.detected_planes()[0];
    assert_eq!(plane.id, 1);
    // The plane is the z = 0 grid, with its normal turned towards the camera at z = -0.5.
    assert!(near(plane.normal[2], -1.0, 1e-4), "{:?}", plane.normal);
    assert!(plane.center_pose.translation.norm() < 1e-4);
    let (long, short) = (
        plane.extent_x.max(plane.extent_z),
        plane.extent_x.min(plane.extent_z),
    );
    assert!(
        near(long, 0.2, 5e-3) && near(short, 0.1, 5e-3),
        "{long} {short}"
    );

    let hits = frame.hit_test(160.0, 120.0);
    let kinds: Vec<_> = hits.iter().map(|h| h.trackable).collect();
    assert_eq!(
        kinds,
        [TrackableKind::Plane, TrackableKind::CadModel],
        "{hits:?}"
    );
    assert!(hits.iter().all(|h| near(h.distance, 0.5, 1e-4)));
    assert!(hits[0].hit_pose.translation.norm() < 1e-4);
    // Radius = hypot(extents) * 0.6 + 0.05 = ~0.184 m: 0.15 m off-centre is inside, 0.3 m is not.
    let (u, v) = pixel_for_x(0.15);
    assert!(
        frame
            .hit_test(u, v)
            .iter()
            .any(|h| h.trackable == TrackableKind::Plane)
    );
    let (u, v) = pixel_for_x(0.3);
    let far = frame.hit_test(u, v);
    assert!(
        far.iter().all(|h| h.trackable != TrackableKind::Plane),
        "{far:?}"
    );
    assert!(!far.is_empty(), "the CAD plane has no radius limit");
    // Results come back nearest first.
    let distances: Vec<f32> = hits.iter().map(|h| h.distance).collect();
    assert!(distances.windows(2).all(|pair| pair[0] <= pair[1]));
}

#[test]
fn projection_and_view_matrices_follow_the_intrinsics_and_pose() {
    let intrinsics = PinholeIntrinsics::new(500.0, 400.0, 300.0, 260.0, 640, 480);
    let pose = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(1.0, 2.0, 3.0));
    let mut session = ArSession::new(plain_config());
    session.resume();
    session.lock_from_solution(pose, &intrinsics).unwrap();
    let camera = session.predict_camera();
    assert_eq!(camera.intrinsics(), intrinsics);

    let p = camera.projection_matrix(0.1, 100.0);
    let a = 100.0 / (0.1 - 100.0);
    let b = 100.0 * 0.1 / (0.1 - 100.0);
    let expected = [
        [-(2.0 * 500.0 / 640.0), 0.0, 0.0, 0.0],
        [0.0, 2.0 * 400.0 / 480.0, 0.0, 0.0],
        [
            1.0 - 2.0 * 300.0 / 640.0,
            2.0 * 260.0 / 480.0 - 1.0,
            a,
            -1.0,
        ],
        [0.0, 0.0, b, 0.0],
    ];
    for col in 0..4 {
        for row in 0..4 {
            assert!(
                near(p[col][row], expected[col][row], 1e-5),
                "[{col}][{row}] {} vs {}",
                p[col][row],
                expected[col][row]
            );
        }
    }
    // Degenerate planes are repaired: near is at least 1e-4 and far at least near + 0.01.
    let tiny = camera.projection_matrix(-1.0, -1.0);
    assert!(near(
        tiny[2][2],
        (1e-4 + 1e-2) / (1e-4 - (1e-4 + 1e-2)),
        1e-3
    ));
    assert!(near(
        tiny[3][2],
        ((1e-4 + 1e-2) * 1e-4) / (1e-4 - (1e-4 + 1e-2)),
        1e-6
    ));
    let crossed = camera.projection_matrix(5.0, 1.0);
    assert!(near(crossed[2][2], 5.01 / (5.0 - 5.01), 1e-1));
    assert!(near(crossed[3][2], 5.01 * 5.0 / (5.0 - 5.01), 1e1));
    // A zero-sized image never divides by zero.
    let empty = PinholeIntrinsics::new(500.0, 500.0, 0.0, 0.0, 0, 0);
    let mut flat = ArSession::new(plain_config());
    flat.resume();
    flat.lock_pose(pose);
    let _ = flat.update(&bright(), W, H, 1, &empty);
    assert!(
        flat.predict_camera()
            .projection_matrix(0.1, 10.0)
            .iter()
            .flatten()
            .all(|v| v.is_finite())
    );

    // View matrix: x kept, y and z flipped (optical -> OpenGL), translation in the last column.
    let view = camera.view_matrix();
    assert_eq!(view[0], [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(view[1], [0.0, -1.0, 0.0, 0.0]);
    assert_eq!(view[2], [0.0, 0.0, -1.0, 0.0]);
    assert_eq!(view[3], [1.0, -2.0, -3.0, 1.0]);
    // A real rotation lands in the right slots: iso(1,0) = 1 becomes view[0][1] = -1 (y flipped) and iso(0,1) = -1 stays view[1][0].
    let rotated = Pose6D::from_parts(
        UnitQuaternion::from_axis_angle(&Vector3::z_axis(), std::f32::consts::FRAC_PI_2),
        Vector3::zeros(),
    );
    session.lock_pose(rotated);
    let view = session.predict_camera().view_matrix();
    assert!(
        near(view[0][1], -1.0, 1e-6) && near(view[1][0], -1.0, 1e-6),
        "{view:?}"
    );
    assert!(near(view[0][0], 0.0, 1e-6) && near(view[1][1], 0.0, 1e-6));
    assert_eq!(session.predict_camera().pose(), rotated.inverse());
}

#[test]
fn predicted_camera_reports_tracking_only_when_running_locked_and_healthy() {
    let pose = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 1.0));
    let mut session = ArSession::new(plain_config());
    let initial = session.predict_camera();
    assert_eq!(initial.tracking_state(), TrackingState::Paused);
    assert_eq!(
        initial.tracking_failure_reason(),
        TrackingFailureReason::BadState
    );
    session.resume();
    assert_eq!(
        session.predict_camera().tracking_state(),
        TrackingState::Paused,
        "not locked"
    );
    session.lock_pose(pose);
    let tracking = session.predict_camera();
    assert_eq!(tracking.tracking_state(), TrackingState::Tracking);
    assert_eq!(
        tracking.tracking_failure_reason(),
        TrackingFailureReason::None
    );
    assert_eq!(tracking.object_to_camera(), pose);
    session.pause();
    let paused = session.predict_camera();
    assert_eq!(paused.tracking_state(), TrackingState::Paused);
    assert_eq!(
        paused.tracking_failure_reason(),
        TrackingFailureReason::None
    );
    // Non-finite poses never lock.
    let mut other = ArSession::new(plain_config());
    other.resume();
    other.lock_pose(Pose6D::from_parts(
        UnitQuaternion::identity(),
        Vector3::new(f32::NAN, 0.0, 1.0),
    ));
    assert_eq!(
        other.predict_camera().tracking_state(),
        TrackingState::Paused
    );
    assert!(
        other
            .lock_from_solution(pose, &PinholeIntrinsics::new(0.0, 1.0, 0.0, 0.0, 1, 1))
            .is_err()
    );
    assert!(
        other
            .lock_from_solution(
                Pose6D::from_parts(
                    UnitQuaternion::identity(),
                    Vector3::new(0.0, f32::INFINITY, 1.0)
                ),
                &camera()
            )
            .is_err()
    );
    assert_eq!(
        other.predict_camera().tracking_state(),
        TrackingState::Paused
    );
}

#[test]
fn anchors_get_sequential_ids_and_follow_the_session_state() {
    let pose = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 1.0));
    let mut session = ArSession::new(plain_config());
    let early = session.create_anchor(pose).unwrap();
    session.resume();
    session.lock_pose(pose);
    let second = session.create_anchor(pose).unwrap();
    assert_eq!((early.0, second.0), (1, 2));
    let frame = session.update(&bright(), W, H, 1, &camera());
    assert_eq!(frame.anchors().len(), 2);
    assert!(
        frame
            .anchors()
            .iter()
            .all(|a| a.tracking_state == TrackingState::Tracking)
    );
    assert!(session.remove_anchor(early));
    assert!(!session.remove_anchor(early));
    let frame = session.update(&bright(), W, H, 2, &camera());
    assert_eq!(frame.anchors().len(), 1);
    assert_eq!(frame.anchors()[0].id, second);
    assert!(
        session
            .create_anchor(Pose6D::from_parts(
                UnitQuaternion::identity(),
                Vector3::new(f32::NAN, 0.0, 0.0)
            ))
            .is_err()
    );
    assert_eq!(
        session.create_anchor(pose).unwrap().0,
        3,
        "ids are never reused"
    );
    session.pause();
    let frame = session.update(&bright(), W, H, 3, &camera());
    assert!(
        frame
            .anchors()
            .iter()
            .all(|a| a.tracking_state == TrackingState::Paused)
    );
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
fn the_cad_reference_plane_passes_through_the_model_centroid() {
    // The flat model moved by (0.1, 0, 0.1): its centroid is (0.1, 0, 0.1). Seen from the camera
    // origin (0, 0, -0.5) along the optical axis, the plane through the centroid facing the camera
    // is hit after |c - o|^2 / (c - o).z = (0.01 + 0.36) / 0.6 m.
    let shifted = EdgeModel {
        points: flat_model()
            .points
            .iter()
            .map(|p| point(p.pos[0] + 0.1, p.pos[1], p.pos[2] + 0.1))
            .collect(),
    };
    let mut session = locked(plain_config(), Some(shifted), 0.5);
    let frame = session.update(&bright(), W, H, 1, &camera());
    let hits = frame.hit_test(160.0, 120.0);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].trackable, TrackableKind::CadModel);
    assert!(
        near(hits[0].distance, 0.37 / 0.6, 1e-5),
        "{}",
        hits[0].distance
    );
    let hit = hits[0].hit_pose.translation;
    assert!(near(hit.z, 0.37 / 0.6 - 0.5, 1e-5), "{hit:?}");
}

#[test]
fn imu_samples_reach_the_predicted_camera_and_frames_report_vio() {
    let config = SessionConfig {
        enable_vio: true,
        ..plain_config()
    };
    let mut session = locked(config, None, 0.5);
    // 50 ms at 1 rad/s about the optical axis (no accelerometer reading, so no gravity
    // correction): the predicted object-to-camera rotation turns by -0.05 rad about z.
    for (t, gyro) in [(0, [0.0, 0.0, 1.0]), (50_000_000, [0.0, 0.0, 1.0])] {
        session.push_imu(cad_pose::ImuSample {
            timestamp_ns: t,
            gyro_rad_s: gyro,
            accel_m_s2: [0.0; 3],
        });
    }
    let predicted = session.predict_camera().object_to_camera();
    let expected = UnitQuaternion::from_scaled_axis(Vector3::new(0.0, 0.0, -0.05));
    assert!(
        predicted.rotation.angle_to(&expected) < 1e-6,
        "{:?}",
        predicted.rotation
    );
    // A tracked frame with VIO enabled carries the VIO telemetry.
    let frame = session.update(&bright(), W, H, 60_000_000, &camera());
    assert!(frame.vio_update().is_some());
    let disabled = locked(plain_config(), None, 0.5).update(&bright(), W, H, 1, &camera());
    assert!(disabled.vio_update().is_none());
}

#[test]
fn the_point_cloud_samples_the_cad_model_with_a_step_of_len_over_64() {
    let grid = |n: usize| EdgeModel {
        points: (0..n).map(|i| point(i as f32 * 0.001, 0.0, 0.0)).collect(),
    };
    for (n, expected) in [(128, 64), (127, 127), (200, 67), (40, 40)] {
        let mut session = locked(plain_config(), Some(grid(n)), 0.5);
        let frame = session.update(&bright(), W, H, 7, &camera());
        let cloud = frame.point_cloud();
        assert_eq!(cloud.points.len(), expected, "{n} model points");
        assert!(cloud.confidences.iter().all(|&c| c == 1.0));
        assert_eq!(cloud.timestamp_ns, 7);
        // Model points are used as they are, in the object frame.
        let step = (n / 64).max(1);
        assert_eq!(cloud.points[1], [step as f32 * 0.001, 0.0, 0.0]);
    }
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
fn tracked_features_enter_the_point_cloud_at_the_object_depth() {
    // Object 0.5 m straight ahead: every feature ray is scaled to z = 0.5 in the camera, which
    // is z = 0 in the object frame, and x, y = ray * 0.5 stay inside the image frustum.
    let config = SessionConfig {
        enable_vio: true,
        vio: cad_pose::VioConfig {
            min_corner_score: 20.0,
            ..cad_pose::VioConfig::default()
        },
        ..plain_config()
    };
    let mut session = locked(config, None, 0.5);
    let mut image = vec![0_u8; W * H];
    for y in 0..H {
        for x in 0..W {
            image[y * W + x] = if ((x / 10) + (y / 10)) % 2 == 0 {
                200
            } else {
                40
            };
        }
    }
    let frame = session.update(&image, W, H, 1, &camera());
    assert_eq!(frame.camera().tracking_state(), TrackingState::Tracking);
    let cloud = frame.point_cloud();
    assert!(cloud.points.len() >= 8, "{}", cloud.points.len());
    assert!(cloud.confidences.iter().all(|&c| c == 0.8));
    let (half_w, half_h) = (0.5 * 160.0 / 400.0, 0.5 * 120.0 / 400.0);
    for p in &cloud.points {
        assert!(near(p[2], 0.0, 1e-6), "{p:?}");
        assert!(p[0].abs() <= half_w && p[1].abs() <= half_h, "{p:?}");
    }
    assert!(
        cloud.points.iter().any(|p| p[0].abs() > 0.5 * half_w),
        "features reach the outer half of the image"
    );
}

#[test]
fn dark_and_paused_frames_keep_their_timestamp() {
    let mut session = locked(plain_config(), None, 0.5);
    let dark = session.update(&vec![2_u8; W * H], W, H, 42, &camera());
    assert_eq!(
        dark.camera().tracking_failure_reason(),
        TrackingFailureReason::InsufficientLight
    );
    assert_eq!(dark.timestamp_ns(), 42);
    assert_eq!(dark.point_cloud().timestamp_ns, 42);
    session.pause();
    assert_eq!(
        session
            .update(&bright(), W, H, 43, &camera())
            .timestamp_ns(),
        43
    );
    let bad = PinholeIntrinsics::new(0.0, 400.0, 160.0, 120.0, W as u32, H as u32);
    assert_eq!(session.update(&bright(), W, H, 44, &bad).timestamp_ns(), 44);
    // Running but never locked.
    let mut unlocked = ArSession::new(plain_config());
    unlocked.resume();
    let frame = unlocked.update(&bright(), W, H, 45, &camera());
    assert_eq!(
        frame.camera().tracking_failure_reason(),
        TrackingFailureReason::BadState
    );
    assert_eq!(frame.timestamp_ns(), 45);
}

#[test]
fn reconfiguring_restarts_vio_only_when_its_settings_change() {
    let config = SessionConfig {
        enable_vio: true,
        ..plain_config()
    };
    let turned = |session: &mut ArSession| {
        for t in [0, 50_000_000] {
            session.push_imu(cad_pose::ImuSample {
                timestamp_ns: t,
                gyro_rad_s: [0.0, 0.0, 1.0],
                accel_m_s2: [0.0; 3],
            });
        }
    };
    let rotation =
        |session: &ArSession| session.predict_camera().object_to_camera().rotation.angle();
    // Same VIO settings (only an unrelated flag changes): the IMU state is kept.
    let mut session = locked(config, None, 0.5);
    turned(&mut session);
    assert!(near(rotation(&session), 0.05, 1e-6));
    session.configure(SessionConfig {
        enable_quad_detection: true,
        ..config
    });
    assert!(near(rotation(&session), 0.05, 1e-6), "IMU state kept");
    // Different VIO settings: a fresh tracker anchored at the locked pose (no rotation yet).
    session.configure(SessionConfig {
        vio: cad_pose::VioConfig {
            max_features: 32,
            ..config.vio
        },
        ..config
    });
    assert_eq!(rotation(&session), 0.0, "VIO restarted at the locked pose");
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
fn the_plane_radius_is_measured_from_the_plane_centre() {
    // The same grid moved 0.2 m along x: the plane centre is (0.2, 0, 0), so a hit 0.15 m from
    // it (x = 0.35) is inside the ~0.184 m radius even though it is 0.35 m from the origin, and a
    // hit at the origin (0.2 m from the centre) is outside.
    let config = SessionConfig {
        enable_plane_detection: true,
        ..plain_config()
    };
    let shifted = EdgeModel {
        points: flat_model()
            .points
            .iter()
            .map(|p| point(p.pos[0] + 0.2, p.pos[1], p.pos[2]))
            .collect(),
    };
    let mut session = locked(config, Some(shifted), 0.5);
    let frame = session.update(&bright(), W, H, 1, &camera());
    assert_eq!(frame.detected_planes().len(), 1);
    let centre = frame.detected_planes()[0].center_pose.translation;
    assert!(
        near(centre.x, 0.2, 1e-4) && centre.y.abs() < 1e-4,
        "{centre:?}"
    );
    let plane_hit = |x: f32| {
        let (u, v) = pixel_for_x(x);
        frame
            .hit_test(u, v)
            .iter()
            .any(|h| h.trackable == TrackableKind::Plane)
    };
    assert!(plane_hit(0.35));
    assert!(plane_hit(0.05));
    assert!(!plane_hit(0.0));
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
