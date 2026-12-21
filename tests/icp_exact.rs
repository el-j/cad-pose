//! Exact-value tests for the Edge-ICP inlier rules and the statistics it reports.
//!
//! The scene is a vertical step edge (columns 31 and 32 are edge pixels, so the nearest edge
//! centre right of it is at u = 32.5) and a model of points on a vertical line, all at depth 1 in
//! front of an identity camera with a 128 px focal length. Every model point then projects to a
//! pixel centre row at a chosen, exactly representable distance from the edge, so residuals,
//! inlier counts and the "converged" flag are known numbers rather than tolerances.
#![allow(clippy::unwrap_used, clippy::float_cmp)]

use cad_pose::{
    AlignerWorkspace, EdgeModel, EdgePoint, IcpConfig, PinholeIntrinsics, Pose6D, RefinedPose,
    refine_edge_icp_with_config,
};

const FOCAL: f32 = 128.0;
const EDGE_U: f32 = 32.5;

fn camera(width: usize, height: usize) -> PinholeIntrinsics {
    PinholeIntrinsics::new(FOCAL, FOCAL, 32.0, 24.0, width as u32, height as u32)
}

/// Dark (50) left of column 32, brighter (114) from it on: a 64-level step.
fn step(width: usize, height: usize) -> Vec<u8> {
    (0..width * height)
        .map(|i| if i % width < 32 { 50 } else { 114 })
        .collect()
}

/// One model point per `(u, v)` pixel position under the identity pose (depth 1).
fn model(pixels: &[(f32, f32)]) -> EdgeModel {
    EdgeModel {
        points: pixels
            .iter()
            .map(|&(u, v)| EdgePoint {
                pos: [(u - 32.0) / FOCAL, (v - 24.0) / FOCAL, 1.0],
                dir: [0.0, 1.0, 0.0],
                normal_a: [0.0, 0.0, -1.0],
                normal_b: None,
                tag: 0,
            })
            .collect(),
    }
}

/// Eight points in the column `u`, on pixel-centre rows 10.5, 13.5, ..., 31.5.
fn column(u: f32) -> Vec<(f32, f32)> {
    (0..8).map(|i| (u, 10.5 + 3.0 * i as f32)).collect()
}

fn config(fine_iterations: usize, min_inliers: usize, max_residual_px: f32) -> IcpConfig {
    IcpConfig {
        sobel_threshold: 100,
        huber_delta_px: 3.0,
        max_residual_px,
        fine_iterations,
        coarse_iterations: 0,
        min_inliers,
    }
}

fn refine(pixels: &[(f32, f32)], config: &IcpConfig, size: (usize, usize)) -> RefinedPose {
    let (width, height) = size;
    refine_edge_icp_with_config(
        &model(pixels),
        &step(width, height),
        width,
        height,
        &camera(width, height),
        Pose6D::identity(),
        config,
        &mut AlignerWorkspace::new(width, height),
    )
    .unwrap()
}

#[test]
fn reported_residual_ratio_and_convergence_are_exact() {
    // 5.5 px from the edge, no iterations: the statistics describe the initial pose exactly.
    let near = refine(&column(EDGE_U + 5.5), &config(0, 8, 40.0), (64, 48));
    assert_eq!(near.pose, Pose6D::identity());
    assert_eq!(near.mean_residual_px, 5.5);
    assert_eq!(near.inliers, 8);
    assert_eq!(near.inlier_ratio, 1.0);
    // Converged means "enough inliers and mean residual < 2 * huber_delta" = 6 px.
    assert!(near.converged);
    let at_limit = refine(&column(EDGE_U + 6.0), &config(0, 8, 40.0), (64, 48));
    assert_eq!(at_limit.mean_residual_px, 6.0);
    assert!(!at_limit.converged, "6 px is not below 2 * 3 px");
    assert!(!refine(&column(EDGE_U + 5.5), &config(0, 9, 40.0), (64, 48)).converged);

    // Every visible point beyond the hard limit: no inliers, and the mean residual reports the
    // limit itself (not 0 / 0).
    let none = refine(&column(EDGE_U + 5.5), &config(0, 8, 5.0), (64, 48));
    assert_eq!(none.inliers, 0);
    assert_eq!(none.mean_residual_px, 5.0);
    assert_eq!(none.inlier_ratio, 0.0);
    assert!(!none.converged);

    // Nothing visible (every point projects outside the image): infinite residual, ratio 0.
    let unseen = refine(&column(200.0), &config(0, 8, 40.0), (64, 48));
    assert_eq!(unseen.inliers, 0);
    assert_eq!(unseen.mean_residual_px, f32::INFINITY);
    assert_eq!(unseen.inlier_ratio, 0.0);
}

#[test]
fn the_solver_only_moves_with_enough_inliers_inside_the_hard_limit() {
    let moved = |pixels: &[(f32, f32)], config: &IcpConfig| {
        refine(pixels, config, (64, 48)).pose != Pose6D::identity()
    };
    let off = column(EDGE_U + 5.5);
    // Exactly `min_inliers` inliers is enough; one fewer is not.
    assert!(moved(&off, &config(10, 8, 40.0)));
    assert!(!moved(&off, &config(10, 9, 40.0)));
    // A point exactly at the hard limit is still an inlier (the rule is `dist > max_residual`).
    assert!(moved(&off, &config(10, 8, 5.5)));
    // Points beyond the limit are not inliers: 4 inliers + 4 outliers < 8.
    let mut mixed = column(EDGE_U + 2.0)[..4].to_vec();
    mixed.extend_from_slice(&column(EDGE_U + 10.0)[4..]);
    assert!(!moved(&mixed, &config(10, 8, 5.0)));
    assert!(moved(&mixed, &config(10, 4, 5.0)));
    // A point exactly on an edge-pixel centre (distance and gradient 0) still counts as an inlier
    // even though it adds nothing to the normal equations: 4 + 4 = 8 lets the others move it.
    let mut on_edge = column(EDGE_U)[..4].to_vec();
    on_edge.extend_from_slice(&column(EDGE_U + 5.5)[4..]);
    assert!(moved(&on_edge, &config(10, 8, 40.0)));
    assert!(!moved(&on_edge, &config(10, 9, 40.0)));
}

#[test]
fn the_coarse_pass_runs_only_on_frames_at_least_64_pixels_in_both_directions() {
    let off = column(EDGE_U + 5.5);
    let with_coarse = |size: (usize, usize)| {
        let coarse = IcpConfig {
            coarse_iterations: 5,
            ..config(10, 8, 40.0)
        };
        (
            refine(&off, &coarse, size),
            refine(&off, &config(10, 8, 40.0), size),
        )
    };
    // Where it runs, it changes the result (so the comparisons below can see it)...
    let (coarse, fine_only) = with_coarse((64, 64));
    assert_ne!(coarse, fine_only);
    // ...and below 64 px in either direction it is skipped entirely.
    for size in [(48, 48), (48, 64), (64, 48)] {
        let (coarse, fine_only) = with_coarse(size);
        assert_eq!(coarse, fine_only, "{size:?}");
    }
}

#[test]
fn the_reported_costs_use_the_fine_cauchy_scale_and_the_clamped_residual() {
    // Fine-level robust cost: Cauchy with scale 0.6 * huber_delta = 1.8 px on each residual,
    // clamped at max_residual_px: 0.5 * 1.8^2 * ln(1 + (r / 1.8)^2) per visible point.
    let cauchy = |r: f32| 0.5 * 1.8_f32 * 1.8 * (1.0 + (r / 1.8) * (r / 1.8)).ln();
    for (max_residual, r) in [(40.0, 5.5), (5.0, 5.0)] {
        let refined = refine(&column(EDGE_U + 5.5), &config(0, 8, max_residual), (64, 48));
        let expected = 8.0 * cauchy(r);
        assert!(
            (refined.initial_robust_cost - expected).abs() < 1e-4 * expected,
            "{max_residual}: {} vs {expected}",
            refined.initial_robust_cost
        );
        assert_eq!(refined.final_robust_cost, refined.initial_robust_cost);
    }
}

#[test]
fn the_coarse_pass_rejects_residuals_beyond_three_quarters_of_the_limit() {
    // 5.5 px from the edge at full resolution is about 2.5 px at half resolution. With only the
    // coarse pass running, it moves the pose when 0.75 * max_residual_px covers that distance
    // (3.5 -> 2.625 px) and not when it does not (3.25 -> 2.4375 px).
    let coarse_only = |max_residual: f32| {
        let config = IcpConfig {
            coarse_iterations: 5,
            ..config(0, 8, max_residual)
        };
        refine(&column(EDGE_U + 5.5), &config, (64, 64)).pose
    };
    assert_eq!(coarse_only(3.25), Pose6D::identity());
    let moved = coarse_only(3.5);
    assert!(moved.translation.x < -0.01, "{moved:?}");
}
