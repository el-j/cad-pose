//! `ArSession` with a CAD model: the Edge-ICP refinement branch of `update`.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{
    ArSession, EdgeConfig, EdgeModel, PinholeIntrinsics, Pose6D, SessionConfig,
    TrackingFailureReason, TrackingState,
};
use nalgebra::Vector3;

const W: usize = 128;
const H: usize = 96;
const CORNERS: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];

fn camera() -> PinholeIntrinsics {
    PinholeIntrinsics::new(500.0, 500.0, 64.0, 48.0, W as u32, H as u32)
}

fn model() -> EdgeModel {
    EdgeModel::from_triangles(
        &CORNERS,
        &[[0, 1, 2]],
        EdgeConfig {
            sample_spacing: 0.002,
            ..EdgeConfig::default()
        },
    )
}

fn pose_at(x: f32, y: f32) -> Pose6D {
    Pose6D {
        translation: Vector3::new(x, y, 0.5),
        ..Pose6D::identity()
    }
}

fn triangle_image(pose: &Pose6D) -> Vec<u8> {
    let camera = camera();
    let c: Vec<[f32; 2]> = CORNERS
        .iter()
        .map(|p| camera.project(pose.transform_point(*p)).unwrap())
        .collect();
    let mut image = vec![30_u8; W * H];
    for y in 0..H {
        for x in 0..W {
            let p = [x as f32, y as f32];
            let side = |a: [f32; 2], b: [f32; 2]| {
                (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
            };
            let d = [side(c[0], c[1]), side(c[1], c[2]), side(c[2], c[0])];
            let inside = d.iter().all(|v| *v >= 0.0) || d.iter().all(|v| *v <= 0.0);
            if inside {
                image[y * W + x] = 220;
            }
        }
    }
    image
}

fn session(smooth_pose: bool) -> ArSession {
    let mut session = ArSession::new(SessionConfig {
        enable_vio: false,
        enable_quad_detection: false,
        enable_edge_icp: true,
        smooth_pose,
        ..SessionConfig::default()
    });
    session.set_cad_model(model());
    session.resume();
    session
}

#[test]
fn session_refines_a_slightly_wrong_lock_with_edge_icp() {
    for smooth_pose in [false, true] {
        let truth = pose_at(-0.04, -0.03);
        let image = triangle_image(&truth);
        let mut session = session(smooth_pose);
        session.lock_pose(pose_at(-0.037, -0.027));
        let mut refined = false;
        let mut last_error = f32::MAX;
        for frame in 0..6_u64 {
            let out = session.update(&image, W, H, 33_000_000 * (frame + 1), &camera());
            if let Some(icp) = out.icp_result() {
                refined |= icp.converged;
                assert!(icp.final_robust_cost <= icp.initial_robust_cost);
            }
            last_error = out.camera().object_to_camera().translation_error(&truth);
        }
        assert!(refined, "ICP never converged (smooth_pose={smooth_pose})");
        assert!(last_error < 0.01, "pose error {last_error} m");
    }
}

#[test]
fn session_reports_missing_features_when_icp_has_nothing_to_match() {
    let mut session = session(false);
    session.lock_pose(pose_at(-0.04, -0.03));
    let blank = vec![120_u8; W * H];
    let out = session.update(&blank, W, H, 33_000_000, &camera());
    assert!(out.icp_result().is_none());
    assert_eq!(
        out.camera().tracking_failure_reason(),
        TrackingFailureReason::InsufficientFeatures
    );
    assert_ne!(out.camera().tracking_state(), TrackingState::Tracking);
}
