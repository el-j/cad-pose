//! Minimal example showing 4-point EPnP, RANSAC-PnP with outliers, and planar fiducial pose.
//!
//! Run with: `cargo run --release --example pnp_and_quad`

use cad_pose::{
    PinholeIntrinsics, Pose6D, RansacConfig, solve_planar_quad, solve_pnp, solve_pnp_ransac,
};
use nalgebra::{UnitQuaternion, Vector3};

fn main() {
    let k = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let gt = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.25, -0.30, 0.15),
        Vector3::new(0.04, -0.02, 0.90),
    );

    // 1. Strictly 4 non-coplanar 3D points (EPnP + LM).
    let pts_3d = [
        [-0.14, -0.10, -0.04],
        [0.15, -0.09, 0.03],
        [0.02, 0.14, -0.05],
        [-0.03, 0.01, 0.14],
    ];
    let pts_2d: Vec<[f32; 2]> = pts_3d
        .iter()
        .filter_map(|&p| k.project(gt.transform_point(p)))
        .collect();

    if let Ok(sol) = solve_pnp(&pts_3d, &pts_2d, &k) {
        println!(
            "4-pt EPnP  : err_t = {:.3} mm | err_r = {:.3} deg | rmse = {:.4} px",
            sol.pose.translation_error(&gt) * 1000.0,
            sol.pose.rotation_error_rad(&gt).to_degrees(),
            sol.rmse_px
        );
    }

    // 2. RANSAC-PnP rejecting two gross outliers.
    let pts_3d_8 = [
        [-0.15, -0.10, -0.05],
        [0.15, -0.10, 0.02],
        [0.14, 0.12, -0.04],
        [-0.12, 0.11, 0.06],
        [0.0, -0.02, 0.12],
        [0.08, 0.05, -0.10],
        [-0.07, -0.06, 0.09],
        [0.11, -0.09, 0.08],
    ];
    let mut pts_2d_8: Vec<[f32; 2]> = pts_3d_8
        .iter()
        .filter_map(|&p| k.project(gt.transform_point(p)))
        .collect();
    pts_2d_8[1] = [15.0, 465.0]; // outlier
    pts_2d_8[5] = [625.0, 12.0]; // outlier

    if let Ok(sol) = solve_pnp_ransac(&pts_3d_8, &pts_2d_8, &k, RansacConfig::default()) {
        println!(
            "RANSAC-PnP : err_t = {:.3} mm | err_r = {:.3} deg | inliers = {}/{}",
            sol.pose.translation_error(&gt) * 1000.0,
            sol.pose.rotation_error_rad(&gt).to_degrees(),
            sol.inliers,
            pts_3d_8.len()
        );
    }

    // 3. Planar 80x80 mm fiducial quad pose.
    let quad_3d = [
        [-0.04, -0.04, 0.0],
        [0.04, -0.04, 0.0],
        [0.04, 0.04, 0.0],
        [-0.04, 0.04, 0.0],
    ];
    let quad_2d: [[f32; 2]; 4] = std::array::from_fn(|i| {
        k.project(gt.transform_point(quad_3d[i]))
            .unwrap_or([0.0; 2])
    });
    if let Ok(sol) = solve_planar_quad([0.08, 0.08], &quad_2d, &k) {
        println!(
            "Planar Quad: err_t = {:.3} mm | err_r = {:.3} deg | rmse = {:.4} px",
            sol.pose.translation_error(&gt) * 1000.0,
            sol.pose.rotation_error_rad(&gt).to_degrees(),
            sol.rmse_px
        );
    }
}
