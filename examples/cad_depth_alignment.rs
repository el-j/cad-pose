//! Depth-sensor-to-CAD pose alignment without a detector runtime.
//!
//! Run with: `cargo run --release --example cad_depth_alignment`

use cad_pose::{DepthIcpConfig, PointModel, Pose6D, refine_depth_icp};
use nalgebra::{UnitQuaternion, Vector3};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let model = PointModel::from_points(&[
        [-0.13, -0.09, -0.03],
        [-0.08, 0.11, 0.02],
        [0.14, -0.10, 0.05],
        [0.12, 0.08, -0.07],
        [-0.02, -0.15, 0.09],
        [0.03, 0.14, 0.08],
        [-0.15, 0.03, 0.00],
        [0.16, 0.01, 0.02],
        [0.00, -0.03, 0.13],
        [0.05, 0.05, -0.11],
        [-0.07, 0.06, 0.10],
        [0.08, -0.07, -0.08],
    ]);
    let truth = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.22, -0.18, 0.12),
        Vector3::new(0.14, -0.06, 0.82),
    );
    let mut depth_points = model
        .points
        .iter()
        .map(|sample| truth.transform_point(sample.position))
        .collect::<Vec<_>>();
    depth_points.push([6.0, 6.0, 6.0]);
    let initial = Pose6D::from_parts(
        truth.rotation * UnitQuaternion::from_euler_angles(0.015, -0.01, 0.008),
        truth.translation + Vector3::new(0.006, -0.004, 0.008),
    );

    let result = refine_depth_icp(&model, &depth_points, initial, &DepthIcpConfig::default())?;
    println!("=== cad-pose depth-to-CAD alignment ===");
    println!(
        "translation error: {:.3} mm",
        result.pose.translation_error(&truth) * 1000.0
    );
    println!(
        "rotation error: {:.3} deg",
        result.pose.rotation_error_rad(&truth).to_degrees()
    );
    println!(
        "fit: {}/{} points, target coverage {:.1}%, RMSE {:.3} mm, observability {:.3}",
        result.quality.inliers,
        result.quality.model_points,
        result.quality.target_coverage * 100.0,
        result.quality.rmse * 1000.0,
        result.quality.observability
    );
    println!(
        "quality score: {:.3}, converged: {} in {} iterations",
        result.quality.score(0.01),
        result.converged,
        result.iterations
    );
    Ok(())
}
