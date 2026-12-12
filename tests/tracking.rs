//! Integration tests for `cad-pose`.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use cad_pose::{
    AlignerWorkspace, EdgeConfig, EdgeModel, PinholeIntrinsics, Pose6D, PoseSmoother, RansacConfig,
    refine_edge_icp, solve_planar_quad, solve_pnp, solve_pnp_ransac,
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
fn pnp_recovers_non_coplanar_pose() {
    let k = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let gt = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.3, -0.4, 0.2),
        Vector3::new(0.05, -0.03, 0.95),
    );
    let pts_3d = [
        [-0.15, -0.10, -0.05],
        [0.15, -0.10, 0.02],
        [0.14, 0.12, -0.04],
        [-0.12, 0.11, 0.06],
        [0.0, -0.02, 0.12],
        [0.08, 0.05, -0.10],
        [-0.07, -0.06, 0.09],
    ];
    let pts_2d: Vec<[f32; 2]> = pts_3d
        .iter()
        .map(|&p| k.project(gt.transform_point(p)).unwrap())
        .collect();

    let sol = solve_pnp(&pts_3d, &pts_2d, &k).unwrap();
    assert!(sol.rmse_px < 0.05, "rmse_px = {}", sol.rmse_px);
    assert!(
        sol.pose.translation_error(&gt) < 0.001,
        "trans err = {}",
        sol.pose.translation_error(&gt)
    );
    assert!(
        sol.pose.rotation_error_rad(&gt).to_degrees() < 0.1,
        "rot err deg = {}",
        sol.pose.rotation_error_rad(&gt).to_degrees()
    );
}

#[test]
fn planar_quad_recovers_fiducial_pose() {
    let k = PinholeIntrinsics::new(550.0, 550.0, 320.0, 240.0, 640, 480);
    let gt = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(-0.22, 0.31, -0.18),
        Vector3::new(-0.04, 0.06, 0.65),
    );
    let size = [0.08, 0.08];
    let corners_3d = [
        [-0.04, -0.04, 0.0],
        [0.04, -0.04, 0.0],
        [0.04, 0.04, 0.0],
        [-0.04, 0.04, 0.0],
    ];
    let corners_2d: [[f32; 2]; 4] =
        std::array::from_fn(|i| k.project(gt.transform_point(corners_3d[i])).unwrap());

    let sol = solve_planar_quad(size, &corners_2d, &k).unwrap();
    assert!(sol.rmse_px < 0.05, "rmse = {}", sol.rmse_px);
    assert!(sol.pose.translation_error(&gt) < 0.001);
    assert!(sol.pose.rotation_error_rad(&gt).to_degrees() < 0.1);
}

#[test]
fn ransac_rejects_outliers() {
    let k = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let gt = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.2, 0.25, -0.15),
        Vector3::new(0.03, 0.02, 0.85),
    );
    let pts_3d = [
        [-0.15, -0.10, -0.05],
        [0.15, -0.10, 0.02],
        [0.14, 0.12, -0.04],
        [-0.12, 0.11, 0.06],
        [0.0, -0.02, 0.12],
        [0.08, 0.05, -0.10],
        [-0.07, -0.06, 0.09],
        [0.11, -0.09, 0.08],
    ];
    let mut pts_2d: Vec<[f32; 2]> = pts_3d
        .iter()
        .map(|&p| k.project(gt.transform_point(p)).unwrap())
        .collect();
    // Inject two gross outliers.
    pts_2d[1] = [10.0, 470.0];
    pts_2d[5] = [620.0, 12.0];

    let sol = solve_pnp_ransac(&pts_3d, &pts_2d, &k, RansacConfig::default()).unwrap();
    assert_eq!(sol.inliers, 6);
    assert!(sol.pose.translation_error(&gt) < 0.002);
    assert!(sol.pose.rotation_error_rad(&gt).to_degrees() < 0.2);
}

#[test]
fn edge_icp_converges_from_25mm_8deg_perturbation() {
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
    assert!(!model.is_empty());

    let intrinsics = PinholeIntrinsics::new(520.0, 520.0, 240.0, 135.0, 480, 270);
    let gt = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.25, -0.35, 0.15),
        Vector3::new(0.02, -0.01, 0.72),
    );
    let gray = render_shaded_mesh(&verts, &tris, &gt, &intrinsics);

    // A markerless PnP lock can already be accurate. ICP must not use coarse-to-fine refinement
    // to make that pose worse while still reporting convergence.
    let near_rot = UnitQuaternion::from_scaled_axis(
        Vector3::new(0.4, 0.7, -0.5).normalize() * 0.12_f32.to_radians(),
    );
    let near = Pose6D::from_parts(
        near_rot * gt.rotation,
        gt.translation + Vector3::new(0.002, -0.0015, 0.0014),
    );
    let mut near_workspace = AlignerWorkspace::new(480, 270);
    let near_refined = refine_edge_icp(
        &model,
        &gray,
        480,
        270,
        &intrinsics,
        near,
        &mut near_workspace,
    )
    .unwrap();
    assert!(
        near_refined.final_robust_cost <= near_refined.initial_robust_cost,
        "ICP increased robust cost: {near_refined:?}"
    );
    assert!(
        near_refined.pose.translation_error(&gt) <= near.translation_error(&gt) + 5.0e-4,
        "near pose degraded from {:.2} mm to {:.2} mm",
        near.translation_error(&gt) * 1000.0,
        near_refined.pose.translation_error(&gt) * 1000.0
    );

    // Perturb by exactly 25 mm translation and 8 degrees rotation.
    let trans_dir = Vector3::new(1.0, -1.0, 0.8).normalize();
    let pert_rot = UnitQuaternion::from_scaled_axis(
        Vector3::new(0.4, 0.7, -0.5).normalize() * 8.0_f32.to_radians(),
    );
    let init = Pose6D::from_parts(pert_rot * gt.rotation, gt.translation + trans_dir * 0.025);

    let mut ws = AlignerWorkspace::new(480, 270);
    let refined = refine_edge_icp(&model, &gray, 480, 270, &intrinsics, init, &mut ws).unwrap();

    let err_mm = refined.pose.translation_error(&gt) * 1000.0;
    let err_deg = refined.pose.rotation_error_rad(&gt).to_degrees();
    assert!(refined.converged, "did not converge: {refined:?}");
    assert!(err_mm < 1.5, "translation error too large: {err_mm:.2} mm");
    assert!(err_deg < 0.5, "rotation error too large: {err_deg:.2} deg");
}

#[test]
fn pose_smoother_dampens_jitter() {
    let mut smoother = PoseSmoother::default();
    let base = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 1.0));
    let p0 = smoother.update(base);
    assert_eq!(p0, base);

    let jitter = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.01, 0.0, 0.0),
        Vector3::new(0.002, 0.0, 1.0),
    );
    let p1 = smoother.update(jitter);
    // Smoothed pose must move less than 50% of the tiny jitter step.
    assert!(p1.translation_error(&base) < 0.001);
}
