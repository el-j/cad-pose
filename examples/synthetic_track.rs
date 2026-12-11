//! Synthetic end-to-end demonstration of `cad-pose`: builds a procedural 3D valve-cover-like
//! stepped block, renders it at a ground-truth pose, perturbs the pose by +25 mm and +8 deg,
//! and refines it back using pure-Rust Edge-ICP.

use cad_pose::{
    AlignerWorkspace, EdgeConfig, EdgeModel, PinholeIntrinsics, Pose6D, refine_edge_icp,
};
use nalgebra::{UnitQuaternion, Vector3};
use std::time::Instant;

fn make_box(center: [f32; 3], half: [f32; 3], verts: &mut Vec<[f32; 3]>, tris: &mut Vec<[u32; 3]>) {
    let [cx, cy, cz] = center;
    let [hx, hy, hz] = half;
    let base = verts.len() as u32;
    let corners = [
        [cx - hx, cy - hy, cz - hz],
        [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz],
        [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz],
        [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz],
        [cx - hx, cy + hy, cz + hz],
    ];
    verts.extend_from_slice(&corners);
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
        // Distinct face shading so every dihedral crease produces a crisp step edge.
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

fn main() {
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    // Stepped mechanical assembly (~360 mm x 200 mm x 160 mm) in meters.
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

    let intrinsics = PinholeIntrinsics::new(520.0, 520.0, 240.0, 135.0, 480, 270);
    let gt_pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.25, -0.35, 0.15),
        Vector3::new(0.02, -0.01, 0.72),
    );
    let gray = render_shaded_mesh(&verts, &tris, &gt_pose, &intrinsics);

    // Perturb by +25 mm translation and +8 deg rotation.
    let pert_rot = UnitQuaternion::from_scaled_axis(
        Vector3::new(0.4, 0.7, -0.5).normalize() * 8.0_f32.to_radians(),
    );
    let init_pose = Pose6D::from_parts(
        pert_rot * gt_pose.rotation,
        gt_pose.translation + Vector3::new(0.015, -0.014, 0.014),
    );

    let mut ws = AlignerWorkspace::new(480, 270);
    let t0 = Instant::now();
    let res = refine_edge_icp(&model, &gray, 480, 270, &intrinsics, init_pose, &mut ws);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    match res {
        Ok(r) => {
            println!(
                "Refined in {elapsed_ms:.2} ms | err_t = {:.2} mm | err_r = {:.2} deg | mean_res = {:.2} px | inliers = {} ({:.0}%)",
                r.pose.translation_error(&gt_pose) * 1000.0,
                r.pose.rotation_error_rad(&gt_pose).to_degrees(),
                r.mean_residual_px,
                r.inliers,
                r.inlier_ratio * 100.0,
            );
        }
        Err(e) => eprintln!("ICP failed: {e}"),
    }
}
