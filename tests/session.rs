//! End-to-end tests for the ARCore-style `ArSession` / `ArFrame` / `ArCamera` / `Anchor` API.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use cad_pose::{
    ArSession, PinholeIntrinsics, Pose6D, SessionConfig, TrackableKind, TrackingFailureReason,
    TrackingState,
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
    assert!(proj[0][0] > 0.5 && proj[1][1] > 0.5);

    // 4. Hit-test through the center of the quad returns a FiducialQuad hit.
    let hits = frame.hit_test(160.0, 120.0);
    assert!(!hits.is_empty());
    assert_eq!(hits[0].trackable, TrackableKind::FiducialQuad);
    assert!((hits[0].distance - 0.45).abs() < 0.05);

    // 5. Verify LightEstimate, PointCloud, and DetectedPlane (full ARCore parity).
    let light = frame.light_estimate();
    assert_eq!(light.state, cad_pose::LightEstimateState::Valid);
    assert!(light.pixel_intensity > 0.5 && light.ambient_scale >= 1.0);
    assert!(!frame.point_cloud().points.is_empty());

    // 6. Create & remove an Anchor.
    let aid = session.create_anchor(hits[0].hit_pose);
    let f2 = session.update(&img, w, h, 68_000_000, &k);
    assert_eq!(f2.anchors().len(), 1);
    assert_eq!(f2.anchors()[0].id, aid);
    assert_eq!(f2.anchors()[0].tracking_state, TrackingState::Tracking);
    assert!(!f2.detected_planes().is_empty());
    assert!(session.remove_anchor(aid));
}
