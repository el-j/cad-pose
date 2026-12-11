//! Stress tests for `cad-pose`: 4-point non-coplanar EPnP, noisy & occluded Edge-ICP,
//! pure-Rust fiducial quad detection under uneven lighting, and 6DoF KLT+IMU VIO.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use cad_pose::{
    AlignerWorkspace, EdgeConfig, EdgeModel, IcpConfig, ImuSample, PinholeIntrinsics, Pose6D,
    QuadDetectorConfig, VioConfig, VisualInertialTracker, detect_and_solve_quads,
    refine_edge_icp_with_config, solve_pnp,
};
use nalgebra::{UnitQuaternion, Vector3};

fn make_box(center: [f32; 3], half: [f32; 3], verts: &mut Vec<[f32; 3]>, tris: &mut Vec<[u32; 3]>) {
    let [cx, cy, cz] = center;
    let [hx, hy, hz] = half;
    let base = verts.len() as u32;
    verts.extend_from_slice(&[
        [cx - hx, cy - hy, cz - hz],
        [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz],
        [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz],
        [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz],
        [cx - hx, cy + hy, cz + hz],
    ]);
    let faces = [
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
    for f in faces {
        tris.push([base + f[0], base + f[1], base + f[2]]);
    }
}

fn render_shaded_mesh(
    verts: &[[f32; 3]],
    tris: &[[u32; 3]],
    pose: &Pose6D,
    intrinsics: &PinholeIntrinsics,
) -> Vec<u8> {
    let w = intrinsics.width as usize;
    let h = intrinsics.height as usize;
    let mut img = vec![24u8; w * h];
    let mut zbuf = vec![f32::INFINITY; w * h];
    let light = Vector3::new(-0.4, -0.7, -0.6).normalize();

    for tri in tris {
        let p0 = Vector3::from(pose.transform_point(verts[tri[0] as usize]));
        let p1 = Vector3::from(pose.transform_point(verts[tri[1] as usize]));
        let p2 = Vector3::from(pose.transform_point(verts[tri[2] as usize]));
        if p0.z <= 0.05 || p1.z <= 0.05 || p2.z <= 0.05 {
            continue;
        }
        let n = (p1 - p0).cross(&(p2 - p0)).normalize();
        let shade =
            (95.0 + 135.0 * n.dot(&light).abs() + 20.0 * n.x.abs()).clamp(40.0, 245.0) as u8;
        let (Some(u0), Some(u1), Some(u2)) = (
            intrinsics.project([p0.x, p0.y, p0.z]),
            intrinsics.project([p1.x, p1.y, p1.z]),
            intrinsics.project([p2.x, p2.y, p2.z]),
        ) else {
            continue;
        };
        let min_x = u0[0].min(u1[0]).min(u2[0]).floor().max(0.0) as usize;
        let max_x = u0[0].max(u1[0]).max(u2[0]).ceil().min((w - 1) as f32) as usize;
        let min_y = u0[1].min(u1[1]).min(u2[1]).floor().max(0.0) as usize;
        let max_y = u0[1].max(u1[1]).max(u2[1]).ceil().min((h - 1) as f32) as usize;
        let area = (u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0]);
        if area.abs() < 1e-4 {
            continue;
        }
        let inv_area = 1.0 / area;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let w0 = ((u1[0] - px) * (u2[1] - py) - (u1[1] - py) * (u2[0] - px)) * inv_area;
                let w1 = ((u2[0] - px) * (u0[1] - py) - (u2[1] - py) * (u0[0] - px)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                    let z = w0 * p0.z + w1 * p1.z + w2 * p2.z;
                    let idx = y * w + x;
                    if z < zbuf[idx] {
                        zbuf[idx] = z;
                        img[idx] = shade;
                    }
                }
            }
        }
    }
    img
}

#[test]
fn epnp_recovers_four_non_coplanar_points() {
    let k = PinholeIntrinsics::new(580.0, 580.0, 320.0, 240.0, 640, 480);
    let gt = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.28, -0.32, 0.14),
        Vector3::new(-0.04, 0.03, 0.88),
    );
    // Strictly 4 non-coplanar 3D points (tetrahedron).
    let pts_3d = [
        [-0.14, -0.10, -0.04],
        [0.15, -0.09, 0.03],
        [0.02, 0.14, -0.05],
        [-0.03, 0.01, 0.14],
    ];
    let pts_2d: Vec<[f32; 2]> = pts_3d
        .iter()
        .map(|&p| k.project(gt.transform_point(p)).unwrap())
        .collect();

    let sol = solve_pnp(&pts_3d, &pts_2d, &k).unwrap();
    assert!(sol.rmse_px < 0.05, "rmse_px = {}", sol.rmse_px);
    assert!(sol.pose.translation_error(&gt) < 0.001);
    assert!(sol.pose.rotation_error_rad(&gt).to_degrees() < 0.15);
}

#[test]
fn edge_icp_survives_noise_clutter_and_30pct_occlusion() {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    make_box([0.0, 0.0, 0.0], [0.18, 0.10, 0.06], &mut verts, &mut tris);
    make_box(
        [-0.07, 0.02, -0.09],
        [0.07, 0.05, 0.03],
        &mut verts,
        &mut tris,
    );
    make_box(
        [0.09, -0.03, -0.08],
        [0.05, 0.04, 0.02],
        &mut verts,
        &mut tris,
    );

    let model = EdgeModel::from_triangles(
        &verts,
        &tris,
        EdgeConfig {
            crease_angle_deg: 35.0,
            sample_spacing: 0.004,
            max_points: 1000,
            include_boundaries: true,
        },
    );

    let k = PinholeIntrinsics::new(520.0, 520.0, 240.0, 135.0, 480, 270);
    let gt = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.22, -0.30, 0.12),
        Vector3::new(0.01, -0.01, 0.72),
    );
    let mut gray = render_shaded_mesh(&verts, &tris, &gt, &k);

    // Add deterministic pseudo-random camera noise (~±10 luma) + occluding wrench rectangle (~30% of object).
    let mut state: u64 = 0x1234_5678_9ABC_DEF0;
    for px in &mut gray {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let noise = ((state >> 56) as i32 % 21) - 10;
        *px = (i32::from(*px) + noise).clamp(0, 255) as u8;
    }
    for y in 95..185 {
        for x in 190..265 {
            gray[y * 480 + x] = 18;
        }
    }

    let pert_rot = UnitQuaternion::from_scaled_axis(
        Vector3::new(0.3, -0.7, 0.4).normalize() * 6.0_f32.to_radians(),
    );
    let init = Pose6D::from_parts(
        pert_rot * gt.rotation,
        gt.translation + Vector3::new(0.012, -0.010, 0.010),
    );

    let mut ws = AlignerWorkspace::new(480, 270);
    // Use adaptive Sobel threshold (`0`) to test automatic lighting adaptation.
    let cfg = IcpConfig {
        sobel_threshold: 0,
        ..IcpConfig::default()
    };
    let res =
        refine_edge_icp_with_config(&model, &gray, 480, 270, &k, init, &cfg, &mut ws).unwrap();
    let err_mm = res.pose.translation_error(&gt) * 1000.0;
    let err_deg = res.pose.rotation_error_rad(&gt).to_degrees();
    assert!(err_mm < 3.0, "noisy/occluded trans err = {err_mm:.2} mm");
    assert!(err_deg < 1.0, "noisy/occluded rot err = {err_deg:.2} deg");
}

#[test]
fn quad_detector_recovers_tilted_fiducial_under_lighting_gradient() {
    let w = 320usize;
    let h = 240usize;
    let k = PinholeIntrinsics::new(360.0, 360.0, 160.0, 120.0, w as u32, h as u32);
    let gt = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.18, -0.24, 0.15),
        Vector3::new(0.02, -0.01, 0.48),
    );
    let quad_size = [0.08_f32, 0.08_f32];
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

    // Render bright paper background with strong lighting gradient + dark fiducial square.
    let mut img = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let bg = (155 + (x * 75) / w) as u8;
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let inside = (0..4).all(|i| {
                let a = c2d[i];
                let b = c2d[(i + 1) % 4];
                (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]) >= 0.0
            });
            img[y * w + x] = if inside { 24 } else { bg };
        }
    }

    let found = detect_and_solve_quads(&img, w, h, quad_size, &k, &QuadDetectorConfig::default());
    assert_eq!(found.len(), 1, "expected 1 quad, found {}", found.len());
    let err_mm = found[0].pose.translation_error(&gt) * 1000.0;
    let err_deg = found[0].pose.rotation_error_rad(&gt).to_degrees();
    assert!(err_mm < 3.0, "quad trans err = {err_mm:.2} mm");
    assert!(err_deg < 1.5, "quad rot err = {err_deg:.2} deg");
}

#[test]
fn vio_tracks_simultaneous_rotation_and_translation() {
    // Render a textured planar wall at Z = 0.8 m with crisp checkerboard corners for KLT.
    let w = 240usize;
    let h = 180usize;
    let k = PinholeIntrinsics::new(260.0, 260.0, 120.0, 90.0, w as u32, h as u32);

    let render_wall = |pose: &Pose6D| -> Vec<u8> {
        let mut img = vec![30u8; w * h];
        let inv = pose.inverse();
        for y in 0..h {
            for x in 0..w {
                let ray_c = Vector3::from(k.unproject([x as f32 + 0.5, y as f32 + 0.5]));
                let o_obj = Vector3::from(inv.translation);
                let d_obj = inv.rotation * ray_c;
                if d_obj.z.abs() < 1e-5 {
                    continue;
                }
                let t = -o_obj.z / d_obj.z;
                if t <= 0.05 {
                    continue;
                }
                let p = o_obj + d_obj * t;
                let gx = (p.x * 18.0).floor() as i32;
                let gy = (p.y * 18.0).floor() as i32;
                img[y * w + x] = if (gx + gy).rem_euclid(2) == 0 {
                    220
                } else {
                    40
                };
            }
        }
        img
    };

    let mut vio = VisualInertialTracker::new(VioConfig::default());
    let mut gt_pose = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 0.80));
    vio.set_pose(gt_pose);

    // Frame 0: initialize KLT corners.
    let f0 = render_wall(&gt_pose);
    vio.push_imu(ImuSample {
        timestamp_ns: 0,
        gyro_rad_s: [0.0; 3],
        accel_m_s2: [0.0, -9.81, 0.0],
    });
    let u0 = vio.process_frame(&f0, w, h, &k);
    assert!(
        u0.tracked_features >= 20,
        "too few initial corners: {}",
        u0.tracked_features
    );

    // Simulate 8 frames of simultaneous camera yaw rotation (0.3 rad/s) + sideways translation (+8 mm/frame).
    let dt_ns = 33_333_333_u64;
    let dt_s = (dt_ns as f64 * 1e-9) as f32;
    let gyro_y = 0.3_f32;
    let step_t = Vector3::new(0.008, -0.004, 0.003);

    for step in 1..=8_u64 {
        // Camera rotates by `+gyro_y * dt` around Y, so object rotates by `-gyro_y * dt` in camera frame.
        let r_delta = UnitQuaternion::from_scaled_axis(Vector3::new(0.0, -gyro_y * dt_s, 0.0));
        gt_pose = Pose6D::from_parts(
            r_delta * gt_pose.rotation,
            r_delta * gt_pose.translation + step_t,
        );

        vio.push_imu(ImuSample {
            timestamp_ns: step * dt_ns,
            gyro_rad_s: [0.0, gyro_y, 0.0],
            accel_m_s2: [0.0, -9.81, 0.0],
        });
        let frame = render_wall(&gt_pose);
        let upd = vio.process_frame(&frame, w, h, &k);
        assert!(
            upd.tracked_features >= 12,
            "step {step}: lost too many features ({})",
            upd.tracked_features
        );
    }

    let final_pose = vio.predict_current_pose();
    let err_mm = final_pose.translation_error(&gt_pose) * 1000.0;
    let err_deg = final_pose.rotation_error_rad(&gt_pose).to_degrees();
    assert!(err_mm < 12.0, "6DoF VIO drift too high: {err_mm:.2} mm");
    assert!(
        err_deg < 1.0,
        "6DoF VIO rot error too high: {err_deg:.2} deg"
    );
}
