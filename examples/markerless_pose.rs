//! Runtime-independent markerless CAD-pose initialization with fit-quality diagnostics.
//!
//! Run with: `cargo run --release --example markerless_pose`

use cad_pose::{
    DetectedKeypoint, MarkerlessConfig, ModelKeypoint, ObjectDetection, PinholeIntrinsics, Pose6D,
    solve_markerless_pose_detailed,
};
use nalgebra::{UnitQuaternion, Vector3};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let intrinsics = PinholeIntrinsics::new(640.0, 640.0, 320.0, 240.0, 640, 480);
    let ground_truth = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.15, -0.25, 0.08),
        Vector3::new(0.02, -0.03, 0.75),
    );
    let model_keypoints = [
        ModelKeypoint {
            id: 10,
            point: [-0.15, -0.10, 0.02],
        },
        ModelKeypoint {
            id: 20,
            point: [0.15, -0.10, 0.00],
        },
        ModelKeypoint {
            id: 30,
            point: [0.14, 0.12, -0.03],
        },
        ModelKeypoint {
            id: 40,
            point: [-0.14, 0.11, 0.04],
        },
        ModelKeypoint {
            id: 50,
            point: [0.00, -0.02, 0.12],
        },
        ModelKeypoint {
            id: 60,
            point: [0.08, 0.05, -0.09],
        },
    ];
    let keypoints = model_keypoints
        .iter()
        .enumerate()
        .map(|(index, keypoint)| {
            let pixel = if index == 2 {
                [40.0, 30.0]
            } else {
                intrinsics
                    .project(ground_truth.transform_point(keypoint.point))
                    .ok_or("synthetic keypoint projected behind the camera")?
            };
            Ok(DetectedKeypoint {
                id: keypoint.id,
                pixel,
                confidence: if index == 2 { 0.85 } else { 0.95 },
            })
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let detection = ObjectDetection {
        label: "cad-part-instance".into(),
        confidence: 0.98,
        bbox: [160.0, 80.0, 480.0, 400.0],
        track_id: Some(7),
        keypoints,
    };

    let solution = solve_markerless_pose_detailed(
        &detection,
        &model_keypoints,
        &intrinsics,
        MarkerlessConfig::default(),
    )?;

    println!("=== cad-pose markerless object lock ===");
    println!("label: {}", detection.label);
    println!(
        "translation error: {:.3} mm",
        solution.pnp.pose.translation_error(&ground_truth) * 1000.0
    );
    println!(
        "rotation error: {:.3} deg",
        solution
            .pnp
            .pose
            .rotation_error_rad(&ground_truth)
            .to_degrees()
    );
    println!(
        "fit: {}/{} inliers ({:.1}%), {:.3} px RMSE",
        solution.pnp.inliers,
        solution.correspondences,
        solution.inlier_fraction() * 100.0,
        solution.pnp.rmse_px
    );
    Ok(())
}
