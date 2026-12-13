//! Synthetic example of a real-world detector adapter:
//! an external pure-Rust ML runtime supplies IDs and semantic 2D keypoints, while cad-pose
//! independently estimates 6DoF poses for every detected object.
//!
//! Run with: `cargo run --release --example multi_object_adapter`

use cad_pose::{
    IdentifiedShapeDefinition, IdentifiedShapeObservation, PinholeIntrinsics, Pose6D, RansacConfig,
    solve_identified_shapes,
};
use nalgebra::{UnitQuaternion, Vector3};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    // Replace these synthetic observations with outputs decoded from an RTen/tract/ORT model.
    let intrinsics = PinholeIntrinsics::new(640.0, 640.0, 320.0, 240.0, 640, 480);
    let chair_model = [
        [-0.22, -0.22, 0.90],
        [0.22, -0.22, 0.90],
        [0.22, 0.22, 0.90],
        [-0.22, 0.22, 0.90],
        [-0.18, -0.18, 0.10],
        [0.18, -0.18, 0.10],
        [0.18, 0.18, 0.10],
        [-0.18, 0.18, 0.10],
    ];
    let kettle_model = [
        [-0.10, -0.12, 0.04],
        [0.10, -0.12, 0.04],
        [0.10, 0.12, 0.04],
        [-0.10, 0.12, 0.04],
        [0.0, -0.14, 0.18],
        [0.0, 0.14, 0.18],
        [0.18, 0.0, 0.12],
    ];
    let chair_pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.05, -0.15, 0.02),
        Vector3::new(-0.45, 0.10, 2.4),
    );
    let kettle_pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(-0.1, 0.2, 0.05),
        Vector3::new(0.35, 0.18, 1.8),
    );
    let chair_pixels: Vec<[f32; 2]> = chair_model
        .iter()
        .map(|point| {
            intrinsics
                .project(chair_pose.transform_point(*point))
                .ok_or("chair keypoint projected behind camera")
        })
        .collect::<Result<_, _>>()?;
    let kettle_pixels: Vec<[f32; 2]> = kettle_model
        .iter()
        .map(|point| {
            intrinsics
                .project(kettle_pose.transform_point(*point))
                .ok_or("kettle keypoint projected behind camera")
        })
        .collect::<Result<_, _>>()?;
    let definitions = [
        IdentifiedShapeDefinition {
            id: 101,
            points_3d: &chair_model,
        },
        IdentifiedShapeDefinition {
            id: 202,
            points_3d: &kettle_model,
        },
    ];
    let observations = [
        IdentifiedShapeObservation {
            id: 101,
            points_2d: &chair_pixels,
        },
        IdentifiedShapeObservation {
            id: 202,
            points_2d: &kettle_pixels,
        },
    ];
    let solutions = solve_identified_shapes(
        &observations,
        &definitions,
        &intrinsics,
        RansacConfig::default(),
    )?;

    for solution in &solutions {
        println!(
            "object {}: {} correspondences, {} inliers, {:.3} px RMSE",
            solution.id, solution.correspondences, solution.pnp.inliers, solution.pnp.rmse_px
        );
    }
    println!(
        "chair error: {:.2} mm; kettle error: {:.2} mm",
        solutions[0].pnp.pose.translation_error(&chair_pose) * 1000.0,
        solutions[1].pnp.pose.translation_error(&kettle_pose) * 1000.0
    );
    Ok(())
}
