//! Public quadrilateral detector and detector-to-pose integration tests.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{
    PinholeIntrinsics, Pose6D, QuadDetectorConfig, detect_and_solve_quads, detect_quads,
};
use nalgebra::{UnitQuaternion, Vector3};

fn square_image(width: usize, height: usize) -> Vec<u8> {
    let mut image = vec![220_u8; width * height];
    for y in 60..180 {
        for x in 90..230 {
            image[y * width + x] = 20;
        }
    }
    image
}

#[test]
fn detector_returns_empty_for_invalid_inputs_and_rejects_circles() {
    let config = QuadDetectorConfig::default();
    assert!(detect_quads(&[0_u8; 8], 4, 2, &config).is_empty());
    assert!(detect_quads(&[0_u8; 8], 16, 16, &config).is_empty());

    let mut circle = vec![220_u8; 320 * 240];
    for y in 40..200 {
        for x in 80..240 {
            let dx = x as f32 - 160.0;
            let dy = y as f32 - 120.0;
            if dx * dx + dy * dy < 60.0_f32.powi(2) {
                circle[y * 320 + x] = 20;
            }
        }
    }
    assert!(
        detect_quads(
            &circle,
            320,
            240,
            &QuadDetectorConfig {
                min_fill_ratio: 0.9,
                ..config
            },
        )
        .is_empty()
    );
}

#[test]
fn square_detection_and_pose_solution_are_end_to_end() {
    let width = 320;
    let height = 240;
    let image = square_image(width, height);
    let corners = detect_quads(&image, width, height, &QuadDetectorConfig::default());
    assert_eq!(corners.len(), 1);
    assert!(corners[0].iter().all(|p| p[0] >= 0.0 && p[1] >= 0.0));

    let camera = PinholeIntrinsics::new(360.0, 360.0, 160.0, 120.0, 320, 240);
    let found = detect_and_solve_quads(
        &image,
        width,
        height,
        [0.08, 0.06857143],
        &camera,
        &QuadDetectorConfig::default(),
    );
    assert_eq!(found.len(), 1);
    assert!(found[0].rmse_px < 4.0);
    assert!(found[0].pose.translation.z > 0.0);
    assert!(found[0].area_px > 0.0);
}

#[test]
fn impossible_pose_filter_does_not_create_detected_quad() {
    let width = 320;
    let height = 240;
    let found = detect_and_solve_quads(
        &square_image(width, height),
        width,
        height,
        [0.0, 0.0],
        &PinholeIntrinsics::new(1.0, 1.0, 160.0, 120.0, 320, 240),
        &QuadDetectorConfig::default(),
    );
    assert!(found.is_empty());
    let _ = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::zeros());
}

#[test]
fn detector_clamps_extreme_area_and_fill_configuration() {
    let image = square_image(320, 240);
    let config = QuadDetectorConfig {
        min_area_px: -100.0,
        max_area_fraction: 2.0,
        min_fill_ratio: -1.0,
        ..QuadDetectorConfig::default()
    };
    assert!(!detect_quads(&image, 320, 240, &config).is_empty());
}
