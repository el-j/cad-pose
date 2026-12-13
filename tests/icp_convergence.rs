//! Edge-ICP must converge to the true pose, not merely "do something".
//!
//! The scene is a rendered triangle whose outline is the only strong edge. Starting from a
//! perturbed pose, the refined pose has to land on the truth along all six degrees of freedom;
//! any error in the Jacobian, the damping, or the robust weighting would leave a residual
//! pose error that these tolerances do not allow.
#![allow(clippy::unwrap_used)]

use cad_pose::{
    AlignerWorkspace, EdgeConfig, EdgeModel, IcpConfig, PinholeIntrinsics, Pose6D, PoseError,
    refine_edge_icp_with_config,
};
use nalgebra::{UnitQuaternion, Vector3};

const W: usize = 320;
const H: usize = 240;
const CORNERS: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [0.12, 0.0, 0.0], [0.0, 0.09, 0.0]];

fn camera() -> PinholeIntrinsics {
    PinholeIntrinsics::new(420.0, 420.0, 160.0, 120.0, W as u32, H as u32)
}

fn model() -> EdgeModel {
    EdgeModel::from_triangles(
        &CORNERS,
        &[[0, 1, 2]],
        EdgeConfig {
            sample_spacing: 0.004,
            ..EdgeConfig::default()
        },
    )
}

fn render(camera: &PinholeIntrinsics, pose: &Pose6D) -> Vec<u8> {
    let corners: Vec<[f32; 2]> = CORNERS
        .iter()
        .map(|p| camera.project(pose.transform_point(*p)).unwrap())
        .collect();
    let mut image = vec![30_u8; W * H];
    for y in 0..H {
        for x in 0..W {
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            let side = |a: [f32; 2], b: [f32; 2]| {
                (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
            };
            let d = [
                side(corners[0], corners[1]),
                side(corners[1], corners[2]),
                side(corners[2], corners[0]),
            ];
            let inside = d.iter().all(|v| *v >= 0.0) || d.iter().all(|v| *v <= 0.0);
            if inside {
                image[y * W + x] = 220;
            }
        }
    }
    image
}

fn truth() -> Pose6D {
    Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.25, -0.2, 0.3),
        Vector3::new(-0.05, -0.04, 0.5),
    )
}

fn perturbed(truth: &Pose6D, dt: [f32; 3], drot: [f32; 3]) -> Pose6D {
    Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(drot[0], drot[1], drot[2]) * truth.rotation,
        truth.translation + Vector3::from(dt),
    )
}

/// Largest pixel distance between the model corners as seen under two poses. A single planar
/// triangle constrains depth and tilt only weakly, so image-space agreement (not metres or
/// radians) is the observable quantity.
fn corner_error_px(a: &Pose6D, b: &Pose6D) -> f32 {
    let camera = camera();
    CORNERS
        .iter()
        .map(|p| {
            let pa = camera.project(a.transform_point(*p)).unwrap();
            let pb = camera.project(b.transform_point(*p)).unwrap();
            ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2)).sqrt()
        })
        .fold(0.0, f32::max)
}

fn refine(start: Pose6D, config: &IcpConfig) -> cad_pose::RefinedPose {
    let camera = camera();
    let image = render(&camera, &truth());
    let mut workspace = AlignerWorkspace::new(W, H);
    refine_edge_icp_with_config(
        &model(),
        &image,
        W,
        H,
        &camera,
        start,
        config,
        &mut workspace,
    )
    .unwrap()
}

#[test]
fn icp_converges_to_the_true_pose_from_each_single_axis_perturbation() {
    let truth = truth();
    let offsets: [([f32; 3], [f32; 3]); 6] = [
        ([0.006, 0.0, 0.0], [0.0; 3]),
        ([0.0, -0.006, 0.0], [0.0; 3]),
        ([0.0, 0.0, 0.02], [0.0; 3]),
        ([0.0; 3], [0.12, 0.0, 0.0]),
        ([0.0; 3], [0.0, -0.12, 0.0]),
        ([0.0; 3], [0.0, 0.0, 0.12]),
    ];
    for (dt, drot) in offsets {
        let start = perturbed(&truth, dt, drot);
        let refined = refine(start, &IcpConfig::default());
        let before = corner_error_px(&start, &truth);
        let after = corner_error_px(&refined.pose, &truth);
        assert!(after < 2.0, "{dt:?} {drot:?}: {before} px -> {after} px");
        assert!(
            after < before * 0.55,
            "{dt:?} {drot:?}: {before} px -> {after} px"
        );
        assert!(refined.converged);
        assert!(refined.improved());
        assert!(refined.final_robust_cost < refined.initial_robust_cost * 0.5);
        assert!(
            refined.mean_residual_px < 1.0,
            "{}",
            refined.mean_residual_px
        );
        assert!(refined.inlier_ratio > 0.9);
    }
}

#[test]
fn icp_converges_from_a_combined_perturbation_and_both_pyramid_levels_contribute() {
    let truth = truth();
    let start = perturbed(&truth, [0.008, -0.006, 0.02], [0.04, -0.03, 0.05]);
    let full = refine(start, &IcpConfig::default());
    assert!(corner_error_px(&start, &truth) > 4.0);
    assert!(corner_error_px(&full.pose, &truth) < 1.0);

    // More work never hurts the robust objective.
    let little = refine(
        start,
        &IcpConfig {
            fine_iterations: 1,
            coarse_iterations: 0,
            ..IcpConfig::default()
        },
    );
    assert!(full.final_robust_cost <= little.final_robust_cost + 1e-3);
    assert!(little.final_robust_cost <= little.initial_robust_cost);
    assert!(full.relative_improvement() > little.relative_improvement() - 1e-6);

    // At the exact truth there is nothing left to improve and the pose must not drift away.
    let at_truth = refine(truth, &IcpConfig::default());
    assert!(corner_error_px(&at_truth.pose, &truth) < 0.5);
}

#[test]
fn icp_demands_the_configured_minimum_of_visible_edge_points() {
    let truth = truth();
    let camera = camera();
    let image = render(&camera, &truth);
    let mut workspace = AlignerWorkspace::new(W, H);
    let strict = refine_edge_icp_with_config(
        &model(),
        &image,
        W,
        H,
        &camera,
        truth,
        &IcpConfig {
            min_inliers: 1_000_000,
            ..IcpConfig::default()
        },
        &mut workspace,
    );
    match strict {
        Err(PoseError::NoVisibleEdges | PoseError::InsufficientInliers { .. }) => {}
        Ok(refined) => assert!(!refined.converged),
        Err(other) => unreachable!("unexpected error {other:?}"),
    }
}

#[test]
fn icp_convergence_rate_per_iteration_is_pinned() {
    // With a fixed iteration budget the residual after each step is a fingerprint of the whole
    // Gauss-Newton step: Jacobian, robust weights, orientation weights and damping. A defect in
    // any of them slows or stalls convergence and moves these numbers.
    let truth = truth();
    let start = perturbed(&truth, [0.008, -0.006, 0.02], [0.04, -0.03, 0.05]);
    let run = |coarse, fine| {
        refine(
            start,
            &IcpConfig {
                coarse_iterations: coarse,
                fine_iterations: fine,
                ..IcpConfig::default()
            },
        )
    };
    assert!((corner_error_px(&start, &truth) - 9.5).abs() < 0.2);

    let one = run(0, 1);
    let two = run(0, 2);
    let three = run(0, 3);
    let many = run(0, 15);
    let px = |r: &cad_pose::RefinedPose| corner_error_px(&r.pose, &truth);
    assert!((2.6..3.7).contains(&px(&one)), "{}", px(&one));
    assert!((1.3..1.9).contains(&px(&two)), "{}", px(&two));
    assert!(px(&three) < 0.95, "{}", px(&three));
    assert!(px(&many) < 0.8, "{}", px(&many));
    assert!(
        (38.0..52.0).contains(&one.final_robust_cost),
        "{}",
        one.final_robust_cost
    );
    assert!(
        (25.0..37.0).contains(&two.final_robust_cost),
        "{}",
        two.final_robust_cost
    );
    assert!(
        three.final_robust_cost < 11.0,
        "{}",
        three.final_robust_cost
    );
    assert!(many.final_robust_cost < 6.0, "{}", many.final_robust_cost);
    assert!(many.initial_robust_cost > 190.0 && many.initial_robust_cost < 230.0);

    // The reported statistics describe the returned pose.
    for r in [&one, &two, &three, &many] {
        assert_eq!(r.inliers, 91);
        assert_eq!(r.inlier_ratio, 1.0);
        assert!(r.converged);
    }
    assert!(
        (0.85..1.15).contains(&one.mean_residual_px),
        "{}",
        one.mean_residual_px
    );
    assert!(
        (0.65..0.95).contains(&two.mean_residual_px),
        "{}",
        two.mean_residual_px
    );
    assert!(
        (0.25..0.5).contains(&three.mean_residual_px),
        "{}",
        three.mean_residual_px
    );
    assert!(
        (0.15..0.35).contains(&many.mean_residual_px),
        "{}",
        many.mean_residual_px
    );

    // The coarse level alone (no fine iterations) still refines and reports honest statistics.
    let coarse_only = run(5, 0);
    assert!(px(&coarse_only) < 1.0, "{}", px(&coarse_only));
    assert_eq!(coarse_only.inliers, 91);
    assert!(coarse_only.mean_residual_px.is_finite() && coarse_only.mean_residual_px < 1.0);
    assert!(coarse_only.converged);
    let neither = run(0, 0);
    assert_eq!(neither.pose, start, "no iterations means no movement");
    assert_eq!(neither.final_robust_cost, neither.initial_robust_cost);
    assert!(!neither.improved());
    assert_eq!(neither.relative_improvement(), 0.0);
}
