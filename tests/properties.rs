//! Property-based hostile-input tests for public image and pose-estimation boundaries.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{
    DistanceFieldWorkspace, EdgeConfig, EdgeModel, PinholeIntrinsics, QuadDetectorConfig,
    RansacConfig, VioConfig, VisualInertialTracker, detect_and_solve_quads, solve_pnp_ransac,
};
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn arbitrary_small_images_never_panic(
        width in 3usize..25,
        height in 3usize..20,
        bytes in prop::collection::vec(any::<u8>(), 0..500),
    ) {
        let mut gray = bytes;
        gray.resize(width * height, 128);
        let camera = PinholeIntrinsics::new(
            180.0,
            180.0,
            width as f32 * 0.5,
            height as f32 * 0.5,
            width as u32,
            height as u32,
        );
        let mut workspace = DistanceFieldWorkspace::new(width, height);
        let _ = workspace.compute_from_gray(&gray, width, height, 0);
        let distances = workspace.distances();
        prop_assert_eq!(distances.len(), width * height);
        prop_assert!(distances.iter().all(|value| value.is_finite() && *value >= 0.0));
        let _ = workspace.sample_dist_and_grad(1.0, 1.0);
        let _ = detect_and_solve_quads(
            &gray,
            width,
            height,
            [0.08, 0.08],
            &camera,
            &QuadDetectorConfig::default(),
        );
    }

    #[test]
    fn arbitrary_correspondences_fail_or_return_finite_poses(
        point_values in prop::collection::vec(-2.0f32..2.0, 8 * 3),
        pixel_values in prop::collection::vec(-2_000.0f32..2_000.0, 8 * 2),
        seed in any::<u64>(),
    ) {
        let points: Vec<[f32; 3]> = point_values
            .chunks_exact(3)
            .map(|values| [values[0], values[1], values[2]])
            .collect();
        let pixels: Vec<[f32; 2]> = pixel_values
            .chunks_exact(2)
            .map(|values| [values[0], values[1]])
            .collect();
        let camera = PinholeIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let result = solve_pnp_ransac(
            &points,
            &pixels,
            &camera,
            RansacConfig {
                max_iterations: 16,
                seed,
                ..RansacConfig::default()
            },
        );
        if let Ok(solution) = result {
            prop_assert!(solution.pose.translation.iter().all(|value| value.is_finite()));
            prop_assert!(solution.pose.rotation.coords.iter().all(|value| value.is_finite()));
            prop_assert!(solution.rmse_px.is_finite());
        }
    }

    #[test]
    fn arbitrary_floats_are_validated_without_poisoning_results(
        points in prop::array::uniform4(prop::array::uniform3(any::<f32>())),
        pixels in prop::array::uniform4(prop::array::uniform2(any::<f32>())),
    ) {
        let camera = PinholeIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        let result = cad_pose::solve_pnp(&points, &pixels, &camera);
        if let Ok(solution) = result {
            prop_assert!(solution.pose.translation.iter().all(|value| value.is_finite()));
            prop_assert!(solution.pose.rotation.coords.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn arbitrary_camera_frames_keep_vio_output_finite(
        first in prop::collection::vec(any::<u8>(), 32 * 32),
        second in prop::collection::vec(any::<u8>(), 32 * 32),
    ) {
        let camera = PinholeIntrinsics::new(50.0, 50.0, 16.0, 16.0, 32, 32);
        let mut tracker = VisualInertialTracker::new(VioConfig {
            max_features: 8,
            ..VioConfig::default()
        });
        let _ = tracker.process_frame(&first, 32, 32, &camera);
        let update = tracker.process_frame(&second, 32, 32, &camera);
        prop_assert!(update.pose.translation.iter().all(|value| value.is_finite()));
        prop_assert!(update.pose.rotation.coords.iter().all(|value| value.is_finite()));
        prop_assert!(update.delta_translation.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn arbitrary_edge_settings_cannot_exceed_safety_cap(
        angle in any::<f32>(),
        spacing in any::<f32>(),
    ) {
        let vertices = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let model = EdgeModel::from_triangles(
            &vertices,
            &[[0, 1, 2]],
            EdgeConfig {
                crease_angle_deg: angle,
                sample_spacing: spacing,
                max_points: usize::MAX,
                include_boundaries: true,
            },
        );
        prop_assert!(model.len() <= 1 << 20);
        prop_assert!(
            model.points.iter().all(|point| point.pos.iter().all(|value| value.is_finite()))
        );
    }
}
