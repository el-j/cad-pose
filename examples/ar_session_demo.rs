//! End-to-end runnable demo of `cad-pose`'s ARCore-style `ArSession` API:
//! - Automatic cold-start lock via a tilted fiducial quad (`enable_quad_detection: true`)
//! - 200 Hz IMU + 6DoF KLT Visual-Inertial Odometry across a moving 10-frame camera sequence
//! - Live `LightEstimate`, `PointCloud`, RANSAC `DetectedPlane`, `HitResult`, and `Anchor` creation.
//!
//! Run with: `cargo run --release --example ar_session_demo`

use cad_pose::{
    ArSession, EdgeConfig, EdgeModel, ImuSample, PinholeIntrinsics, Pose6D, SessionConfig,
    TrackingState,
};
use nalgebra::{UnitQuaternion, Vector3};
use std::time::Instant;

fn render_textured_quad_scene(
    pose: &Pose6D,
    intrinsics: &PinholeIntrinsics,
    quad_size: [f32; 2],
) -> Vec<u8> {
    let w = intrinsics.width as usize;
    let h = intrinsics.height as usize;
    let mut img = vec![200u8; w * h];
    let inv = pose.inverse();
    let hx = quad_size[0] * 0.5;
    let hy = quad_size[1] * 0.5;

    // Render a textured plane at Z = 0 with a crisp dark 80 mm fiducial quad centered at (0, 0).
    for y in 0..h {
        for x in 0..w {
            let ray_c = Vector3::from(intrinsics.unproject([x as f32 + 0.5, y as f32 + 0.5]));
            let o = inv.translation;
            let d = inv.rotation * ray_c;
            if d.z.abs() < 1e-5 {
                continue;
            }
            let t = -o.z / d.z;
            if t <= 0.05 {
                continue;
            }
            let p = o + d * t;
            if p.x.abs() <= hx && p.y.abs() <= hy {
                img[y * w + x] = 22;
            } else {
                // Subtle checkerboard texture around the marker for KLT optical flow.
                let gx = (p.x * 22.0).floor() as i32;
                let gy = (p.y * 22.0).floor() as i32;
                img[y * w + x] = if (gx + gy).rem_euclid(2) == 0 {
                    225
                } else {
                    155
                };
            }
        }
    }
    img
}

fn main() {
    let w = 320usize;
    let h = 240usize;
    let intrinsics = PinholeIntrinsics::new(360.0, 360.0, 160.0, 120.0, w as u32, h as u32);
    let quad_size = [0.08_f32, 0.08_f32];

    // Attach a simple 3D CAD box sitting on the Z = 0 plane.
    let verts = [
        [-0.04, -0.04, 0.0],
        [0.04, -0.04, 0.0],
        [0.04, 0.04, 0.0],
        [-0.04, 0.04, 0.0],
        [-0.04, -0.04, -0.04],
        [0.04, -0.04, -0.04],
        [0.04, 0.04, -0.04],
        [-0.04, 0.04, -0.04],
    ];
    let tris = [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [1, 2, 6],
        [1, 6, 5],
        [3, 0, 4],
        [3, 4, 7],
    ];
    let cad_model = EdgeModel::from_triangles(&verts, &tris, EdgeConfig::default());

    let mut session = ArSession::new(SessionConfig {
        enable_vio: true,
        enable_edge_icp: false,
        enable_quad_detection: true,
        quad_size_xy: quad_size,
        enable_plane_detection: true,
        ..SessionConfig::default()
    });
    session.set_cad_model(cad_model);
    session.resume();

    let mut gt_pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.10, -0.14, 0.05),
        Vector3::new(0.0, 0.0, 0.48),
    );
    let dt_ns = 33_333_333_u64;
    let dt_s = (dt_ns as f64 * 1e-9) as f32;
    let gyro_y = 0.25_f32;
    let mut anchor_created = false;

    println!("=== cad-pose ARCore-Style ArSession Demo ===");
    for i in 0..10_u64 {
        if i > 0 {
            let r_delta = UnitQuaternion::from_scaled_axis(Vector3::new(0.0, -gyro_y * dt_s, 0.0));
            gt_pose = Pose6D::from_parts(
                r_delta * gt_pose.rotation,
                r_delta * gt_pose.translation + Vector3::new(0.005, -0.002, 0.002),
            );
            session.push_imu(ImuSample {
                timestamp_ns: i * dt_ns,
                gyro_rad_s: [0.0, gyro_y, 0.0],
                accel_m_s2: [0.0, -9.81, 0.0],
            });
        } else {
            session.push_imu(ImuSample {
                timestamp_ns: 0,
                gyro_rad_s: [0.0; 3],
                accel_m_s2: [0.0, -9.81, 0.0],
            });
        }

        let gray = render_textured_quad_scene(&gt_pose, &intrinsics, quad_size);
        let t0 = Instant::now();
        let frame = session.update(&gray, w, h, i * dt_ns, &intrinsics);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;

        let cam = frame.camera();
        let err_mm = cam.object_to_camera().translation_error(&gt_pose) * 1000.0;
        let err_deg = cam
            .object_to_camera()
            .rotation_error_rad(&gt_pose)
            .to_degrees();

        if !anchor_created && cam.tracking_state() == TrackingState::Tracking {
            let hits = frame.hit_test(160.0, 120.0);
            if let Some(hit) = hits.first() {
                match session.create_anchor(hit.hit_pose) {
                    Ok(id) => {
                        println!(
                            "  -> HitTest {:?} at {:.3} m -> created Anchor({:?})",
                            hit.trackable, hit.distance, id
                        );
                        anchor_created = true;
                    }
                    Err(error) => eprintln!("  -> could not create anchor: {error}"),
                }
            }
        }

        println!(
            "Frame {i:02} | {:8?} | {ms:5.2} ms | err: {err_mm:4.2} mm, {err_deg:4.2} deg | light: {:.2} | pts: {:3} | planes: {} | anchors: {}",
            cam.tracking_state(),
            frame.light_estimate().pixel_intensity,
            frame.point_cloud().points.len(),
            frame.detected_planes().len(),
            frame.anchors().len(),
        );
    }
}
