//! Public distance-field, Sobel, invalid-input, and resize/downsample tests.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::DistanceFieldWorkspace;
use cad_pose::distance_transform::downsample_2x;

#[test]
fn workspace_handles_invalid_small_and_resized_inputs_safely() {
    let mut workspace = DistanceFieldWorkspace::new(8, 8);
    assert_eq!(workspace.width(), 8);
    assert_eq!(workspace.height(), 8);

    assert_eq!(workspace.compute_from_gray(&[0_u8; 63], 8, 8, 10), 0);
    assert!(
        workspace
            .distances()
            .iter()
            .all(|distance| *distance >= 1.0e6)
    );

    workspace.ensure_size(12, 10);
    assert_eq!((workspace.width(), workspace.height()), (12, 10));
    assert_eq!(workspace.compute_from_gray(&[0_u8; 8], 2, 2, 0), 0);
    assert_eq!(workspace.distances().len(), 4);
    assert!(workspace.sample_dist_and_grad(2.0, 2.0).is_none());

    workspace.ensure_size(usize::MAX, 2);
    assert_eq!((workspace.width(), workspace.height()), (0, 0));
}

#[test]
fn adaptive_and_fixed_thresholds_detect_edges_without_false_edges_on_blank_images() {
    let width = 32;
    let height = 24;
    let mut blank = vec![128_u8; width * height];
    let mut workspace = DistanceFieldWorkspace::new(width, height);
    assert_eq!(workspace.compute_from_gray(&blank, width, height, 0), 0);
    assert!(
        workspace
            .distances()
            .iter()
            .all(|distance| *distance >= 1.0e6)
    );

    for y in 0..height {
        for x in width / 2..width {
            blank[y * width + x] = 240;
        }
    }
    assert!(workspace.compute_from_gray(&blank, width, height, 20) > 0);
    assert!(workspace.compute_from_gray(&blank, width, height, 0) > 0);
    assert!(workspace.sample_dist_and_grad(8.0, 12.0).is_some());
    assert!(workspace.sample_dist_and_grad(0.0, 0.0).is_none());
}

#[test]
fn adaptive_threshold_uses_only_nonzero_gradient_pixels() {
    let width = 256;
    let height = 160;
    let mut image = vec![128_u8; width * height];
    for y in 0..height {
        for x in 64..256 {
            image[y * width + x] = 248;
        }
    }
    for y in 60..100 {
        for x in 128..192 {
            image[y * width + x] = if (x / 4 + y / 4) % 2 == 0 { 120 } else { 136 };
        }
    }
    let mut workspace = DistanceFieldWorkspace::new(width, height);
    let count = workspace.compute_from_gray(&image, width, height, 0);
    assert!(count > 0);
    assert_eq!(count, 516);
}

#[test]
fn downsample_uses_box_filter_and_rejects_short_buffers() {
    let source = [
        0, 0, 100, 100, 0, 0, 100, 100, 200, 200, 255, 255, 200, 200, 255, 255,
    ];
    let mut destination = vec![99_u8; 1];
    assert_eq!(downsample_2x(&source, 4, 4, &mut destination), (2, 2));
    assert_eq!(destination, [0, 100, 200, 255]);
    assert_eq!(downsample_2x(&source[..8], 4, 4, &mut destination), (0, 0));
}
