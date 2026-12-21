//! Exact-value tests for depth registration: nearest-neighbour matching, the Huber cost, the
//! weighted rigid fit, the acceptance loop and the quality report. CAD surface sampling
//! (`PointModel`) is in `depth_icp_sampling.rs`.
//!
//! The fixtures use dyadic coordinates (multiples of 1/16 or 1/64) and Pythagorean offsets, so
//! every squared distance, distance and cost below is exact in `f32` and is compared with
//! `assert_eq!`. Where a value needs a square root or a division that is not exact, it is
//! written in closed form and compared with a tolerance of a few ulps.
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::float_cmp)]

use cad_pose::{
    AlignmentQuality, DepthIcpConfig, DepthIcpResult, PointModel, Pose6D, PoseError,
    refine_depth_icp,
};
use nalgebra::{UnitQuaternion, Vector3};

fn identity() -> Pose6D {
    Pose6D::identity()
}

fn translation(x: f32, y: f32, z: f32) -> Pose6D {
    Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(x, y, z))
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn assert_close(actual: f32, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (f64::from(actual) - expected).abs() <= tolerance,
        "{what}: got {actual}, expected {expected} (tolerance {tolerance})"
    );
}

// --- Fixture A: one fixed pose (no iteration), four matched points at known distances --------

/// Model points of fixture A. `m0..m3` are matched; `m4` and `m5` are not.
const A_MODEL: [[f32; 3]; 6] = [
    [1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 0.5, 0.0],
    [0.0, -0.5, 0.0],
    [0.0, 0.0, 4.0],
    // 0.5 from the depth point (0, 0, -3): outside the 0.4375 gate, but inside 0.4375 + 0.4375
    // and 0.4375 / 0.4375, so a mangled squared gate would match it.
    [0.0, 0.0, -2.5],
];

/// Offsets of the matched depth points from `m0..m3`: Pythagorean triples scaled by 1/16 give
/// the exact distances 2/16, 3/16 (from 1-2-2), 5/16 (from 3-4-0) and 7/16 (from 2-3-6).
const A_OFFSETS: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.125],
    [-0.0625, 0.125, 0.125],
    [0.1875, 0.25, 0.0],
    [0.125, -0.1875, 0.375],
];
const A_DISTANCES: [f32; 4] = [0.125, 0.1875, 0.3125, 0.4375];

fn a_depth() -> Vec<[f32; 3]> {
    let mut depth: Vec<[f32; 3]> = (0..4).map(|i| add(A_MODEL[i], A_OFFSETS[i])).collect();
    depth.push([0.0, 0.0, -3.0]);
    depth
}

/// Huber delta 0.25 splits the four distances two and two; the gate equals the largest one.
fn a_config() -> DepthIcpConfig {
    DepthIcpConfig {
        max_correspondence_distance: 0.4375,
        robust_delta: 0.25,
        max_iterations: 0,
        min_inliers: 4,
        ..DepthIcpConfig::default()
    }
}

fn a_run(config: &DepthIcpConfig) -> Result<DepthIcpResult, PoseError> {
    refine_depth_icp(
        &PointModel::from_points(&A_MODEL),
        &a_depth(),
        identity(),
        config,
    )
}

/// Huber cost of the four distances, branch by branch (delta = 0.25):
/// 0.125 and 0.1875 are quadratic, 0.3125 and 0.4375 are linear.
const A_COST: f32 = 0.5 * 0.125 * 0.125
    + 0.5 * 0.1875 * 0.1875
    + 0.25 * (0.3125 - 0.5 * 0.25)
    + 0.25 * (0.4375 - 0.5 * 0.25);

#[test]
fn fixture_distances_are_exact_pythagorean_offsets() {
    for (offset, distance) in A_OFFSETS.iter().zip(A_DISTANCES) {
        let squared = offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2];
        assert_eq!(squared, distance * distance);
    }
    assert_eq!(A_COST, 77.0 / 512.0);
}

#[test]
fn with_no_iteration_the_costs_and_quality_follow_the_initial_matches_exactly() {
    let result = a_run(&a_config()).expect("four matches");

    assert_eq!(result.pose, identity());
    assert_eq!(result.iterations, 0);
    assert!(!result.converged);
    assert_eq!(result.initial_cost, A_COST);
    assert_eq!(result.final_cost, A_COST);

    let quality = result.quality;
    assert_eq!(quality.inliers, 4);
    assert_eq!(quality.model_points, 6);
    assert_eq!(quality.inlier_fraction, 4.0 / 6.0);
    // Depth points 0..3 are matched, the fifth one is not.
    assert_eq!(quality.target_coverage, 0.8);
    let mean_square = A_DISTANCES.iter().map(|d| d * d).sum::<f32>() / 4.0;
    assert_eq!(mean_square, 87.0 / 1024.0);
    assert_eq!(quality.rmse, mean_square.sqrt());
    assert_eq!(quality.max_residual, 0.4375);
    // The matched model points have centroid 0 and the scatter matrix diag(2, 0.5, 0), so the
    // ratio of the two largest singular values is 0.25 and its square root 0.5.
    assert_close(quality.observability, 0.5, 1e-6, "observability");
}

#[test]
fn the_gate_is_inclusive_and_compares_squared_distances() {
    // Exactly at the gate (7/16): matched, as above. One ulp below the gate: dropped.
    let below = DepthIcpConfig {
        max_correspondence_distance: 0.4375_f32.next_down(),
        min_inliers: 3,
        ..a_config()
    };
    let result = a_run(&below).expect("three matches");
    assert_eq!(result.quality.inliers, 3);
    assert_eq!(result.quality.max_residual, 0.3125);
    assert_eq!(result.initial_cost, A_COST - 0.25 * (0.4375 - 0.125));
}

#[test]
fn the_huber_cost_switches_branch_at_the_delta() {
    // With delta 0.1875 the second distance sits exactly on the boundary, where both branches
    // agree (0.5 d^2 = delta (d - delta / 2) at d = delta); the third and fourth stay linear.
    let config = DepthIcpConfig {
        robust_delta: 0.1875,
        ..a_config()
    };
    let expected = 0.5 * 0.125 * 0.125
        + 0.5 * 0.1875 * 0.1875
        + 0.1875 * (0.3125 - 0.5 * 0.1875)
        + 0.1875 * (0.4375 - 0.5 * 0.1875);
    assert_eq!(a_run(&config).unwrap().initial_cost, expected);

    // A delta above every distance makes all four quadratic.
    let config = DepthIcpConfig {
        robust_delta: 1.0,
        ..a_config()
    };
    let squares = A_DISTANCES.iter().map(|d| 0.5 * d * d).sum::<f32>();
    assert_eq!(a_run(&config).unwrap().initial_cost, squares);

    // A delta below every distance makes all four linear.
    let config = DepthIcpConfig {
        robust_delta: 0.0625,
        ..a_config()
    };
    let linear = A_DISTANCES
        .iter()
        .map(|d| 0.0625 * (d - 0.5 * 0.0625))
        .sum::<f32>();
    assert_eq!(a_run(&config).unwrap().initial_cost, linear);
}

#[test]
fn non_positive_and_infinite_settings_fall_back_to_the_defaults() {
    // Fallback gate 0.05 and delta 0.01: no distance of fixture A is within 0.05.
    for bad in [0.0, -0.4375, f32::INFINITY, f32::NEG_INFINITY] {
        let config = DepthIcpConfig {
            max_correspondence_distance: bad,
            ..a_config()
        };
        assert_eq!(
            a_run(&config).unwrap_err(),
            PoseError::InsufficientInliers { needed: 4, got: 0 },
            "max distance {bad}"
        );
    }
    // Fallback delta 0.01: every distance is in the linear branch.
    let default_delta = DepthIcpConfig::default().robust_delta;
    let linear = A_DISTANCES
        .iter()
        .map(|d| default_delta * (d - 0.5 * default_delta))
        .sum::<f32>();
    for bad in [0.0, -1.0, f32::INFINITY, f32::NAN] {
        let config = DepthIcpConfig {
            robust_delta: bad,
            ..a_config()
        };
        assert_eq!(
            a_run(&config).unwrap().initial_cost,
            linear,
            "robust delta {bad}"
        );
    }
}

#[test]
fn a_nan_correspondence_distance_is_rejected() {
    let config = DepthIcpConfig {
        max_correspondence_distance: f32::NAN,
        ..a_config()
    };
    assert_eq!(a_run(&config).unwrap_err(), PoseError::NonFiniteInput);
    // Checked with the other input checks, before the work bound and the matching.
    let config = DepthIcpConfig {
        max_correspondence_distance: f32::NAN,
        max_correspondence_checks: 1,
        ..a_config()
    };
    assert_eq!(a_run(&config).unwrap_err(), PoseError::NonFiniteInput);
}

#[test]
fn exactly_min_inliers_matches_are_enough_and_one_fewer_is_not() {
    let five = DepthIcpConfig {
        min_inliers: 5,
        ..a_config()
    };
    assert_eq!(
        a_run(&five).unwrap_err(),
        PoseError::InsufficientInliers { needed: 5, got: 4 }
    );
    // Four needed, four matched; also with iterations, where the loop checks again.
    for max_iterations in [0, 1, 30] {
        let config = DepthIcpConfig {
            max_iterations,
            ..a_config()
        };
        assert_eq!(a_run(&config).unwrap().quality.inliers, 4);
    }
    // Below three the floor of three applies.
    let zero = DepthIcpConfig {
        min_inliers: 0,
        max_correspondence_distance: 0.1875,
        ..a_config()
    };
    assert_eq!(
        a_run(&zero).unwrap_err(),
        PoseError::InsufficientInliers { needed: 3, got: 2 }
    );
}

#[test]
fn three_matches_are_enough_for_the_quality_report() {
    let config = DepthIcpConfig {
        min_inliers: 0,
        max_correspondence_distance: 0.3125,
        ..a_config()
    };
    let quality = a_run(&config).expect("three matches").quality;
    assert_eq!(quality.inliers, 3);
    assert_eq!(quality.target_coverage, 0.6);
    assert_eq!(quality.inlier_fraction, 3.0 / 6.0);
}

// --- Fixture B: an exact tie and a model with an off-origin centroid ------------------------

#[test]
fn ties_go_to_the_first_depth_point_and_coverage_counts_distinct_points() {
    // p0 is exactly 0.25 from d0 and from d1; p3 is nearest to d1. Taking the first of the tied
    // points matches four distinct depth points; taking the last would match three.
    let model = PointModel::from_points(&[
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.5, 0.0, 0.0],
    ]);
    let depth = [
        [-0.25, 0.0, 0.0],
        [0.25, 0.0, 0.0],
        [2.0, 0.25, 0.0],
        [0.0, 2.0, 0.25],
    ];
    let config = DepthIcpConfig {
        max_correspondence_distance: 0.5,
        robust_delta: 1.0,
        max_iterations: 0,
        min_inliers: 4,
        ..DepthIcpConfig::default()
    };
    let result = refine_depth_icp(&model, &depth, identity(), &config).expect("four matches");
    assert_eq!(result.quality.inliers, 4);
    assert_eq!(result.quality.target_coverage, 1.0);
    assert_eq!(result.initial_cost, 4.0 * 0.5 * 0.25 * 0.25);
    assert_eq!(result.quality.rmse, 0.25);

    // Observability of the matched model points, in closed form: they lie in z = 0, so the
    // singular values of their scatter matrix are the eigenvalues of its 2 x 2 block.
    let points = [[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [0.5, 0.0]];
    let n = points.len() as f64;
    let (mx, my) = (
        points.iter().map(|p| p[0]).sum::<f64>() / n,
        points.iter().map(|p| p[1]).sum::<f64>() / n,
    );
    let sxx = points
        .iter()
        .map(|p| (p[0] - mx) * (p[0] - mx))
        .sum::<f64>();
    let syy = points
        .iter()
        .map(|p| (p[1] - my) * (p[1] - my))
        .sum::<f64>();
    let sxy = points
        .iter()
        .map(|p| (p[0] - mx) * (p[1] - my))
        .sum::<f64>();
    let half_trace = 0.5 * (sxx + syy);
    let radius = (0.25 * (sxx - syy) * (sxx - syy) + sxy * sxy).sqrt();
    let expected = ((half_trace - radius) / (half_trace + radius)).sqrt();
    assert_close(
        result.quality.observability,
        expected,
        1e-6,
        "observability",
    );
}
/// Closed-form observability of a planar (z = 0) point set: the square root of the ratio of the
/// two eigenvalues of its 2 x 2 scatter matrix about its own centroid.
fn planar_observability(points: &[[f64; 2]]) -> f64 {
    let n = points.len() as f64;
    let mx = points.iter().map(|p| p[0]).sum::<f64>() / n;
    let my = points.iter().map(|p| p[1]).sum::<f64>() / n;
    let sxx = points
        .iter()
        .map(|p| (p[0] - mx) * (p[0] - mx))
        .sum::<f64>();
    let syy = points
        .iter()
        .map(|p| (p[1] - my) * (p[1] - my))
        .sum::<f64>();
    let sxy = points
        .iter()
        .map(|p| (p[0] - mx) * (p[1] - my))
        .sum::<f64>();
    let half_trace = 0.5 * (sxx + syy);
    let radius = (0.25 * (sxx - syy) * (sxx - syy) + sxy * sxy).sqrt();
    ((half_trace - radius) / (half_trace + radius)).sqrt()
}

#[test]
fn observability_is_taken_about_the_centroid_of_the_matched_points_only() {
    // Four off-centre matched points and two unmatched model points. The scatter must be taken
    // about the mean of the four matched points (divided by 4, not by the 6 model points).
    let model = PointModel::from_points(&[
        [1.0, 1.0, 0.0],
        [3.0, 1.0, 0.0],
        [1.0, 2.0, 0.0],
        [2.5, 2.0, 0.0],
        [9.0, 9.0, 9.0],
        [-9.0, 9.0, -9.0],
    ]);
    let depth = [
        [1.0, 1.0, 0.25],
        [3.0, 1.0, 0.25],
        [1.0, 2.0, 0.25],
        [2.5, 2.0, 0.25],
    ];
    let config = DepthIcpConfig {
        max_correspondence_distance: 0.5,
        robust_delta: 1.0,
        max_iterations: 0,
        min_inliers: 4,
        ..DepthIcpConfig::default()
    };
    let quality = refine_depth_icp(&model, &depth, identity(), &config)
        .expect("four matches")
        .quality;
    assert_eq!(quality.inliers, 4);
    assert_eq!(quality.model_points, 6);
    let matched = [[1.0, 1.0], [3.0, 1.0], [1.0, 2.0], [2.5, 2.0]];
    let expected = planar_observability(&matched);
    assert_close(quality.observability, expected, 1e-6, "observability");
    // With the matched sum divided by all six model points instead (a hand mutation of
    // `measure_quality`), the result is 0.574 instead of 0.550.
}

// --- Fixture C: one weighted rigid fit with a closed-form answer ----------------------------

/// Six model points in symmetric pairs on the axes. Their depth points are shifted along z:
/// the x and y pairs by 1/8 (inside the Huber delta 1/4, weight 1), the z pair by 1/2 (weight
/// delta / d = 1/2). By symmetry the weighted cross-covariance is diag(2, 2, 1), so the fitted
/// rotation is the identity and the fitted translation is the weighted mean shift
/// (4 * 1/8 * 1 + 2 * 1/2 * 1/2) / (4 + 2 * 1/2) = 1/5 along z.
fn c_fixture() -> (PointModel, Vec<[f32; 3]>) {
    let model = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let shifts = [0.125, 0.125, 0.125, 0.125, 0.5, 0.5];
    let depth = model
        .iter()
        .zip(shifts)
        .map(|(point, shift)| add(*point, [0.0, 0.0, shift]))
        .collect();
    (PointModel::from_points(&model), depth)
}

fn c_config(max_iterations: usize) -> DepthIcpConfig {
    DepthIcpConfig {
        max_correspondence_distance: 1.0,
        robust_delta: 0.25,
        max_iterations,
        min_inliers: 6,
        ..DepthIcpConfig::default()
    }
}

#[test]
fn one_fit_moves_by_the_robustly_weighted_mean_shift() {
    let (model, depth) = c_fixture();
    let result = refine_depth_icp(&model, &depth, identity(), &c_config(1)).expect("fit");

    // Unweighted, the mean shift would be (4 * 1/8 + 2 * 1/2) / 6 = 1/4.
    assert_close(result.pose.translation.x, 0.0, 1e-6, "x");
    assert_close(result.pose.translation.y, 0.0, 1e-6, "y");
    assert_close(result.pose.translation.z, 0.2, 1e-6, "z");
    assert!(result.pose.rotation.angle() < 1e-6, "{result:?}");
    assert_eq!(result.iterations, 1);
    assert!(!result.converged);

    // Start: four quadratic terms at 1/8 and two linear terms at 1/2.
    let start = 4.0 * 0.5 * 0.125 * 0.125 + 2.0 * 0.25 * (0.5 - 0.125);
    assert_eq!(result.initial_cost, start);
    // After the step the residuals are 0.075 (quadratic) and 0.3 (linear).
    let after = 4.0 * 0.5 * 0.075 * 0.075 + 2.0 * 0.25 * (0.3 - 0.125);
    assert_close(result.final_cost, after, 1e-6, "final cost");
}

#[test]
fn without_iterations_the_pose_and_cost_stay_at_the_start() {
    let (model, depth) = c_fixture();
    let result = refine_depth_icp(&model, &depth, identity(), &c_config(0)).expect("no fit");
    assert_eq!(result.pose, identity());
    assert_eq!(result.final_cost, result.initial_cost);
    assert_eq!(result.iterations, 0);
}

// --- Fixture D: an exact rigid motion of an off-centre model --------------------------------

fn d_model() -> PointModel {
    // An irregular cloud whose centroid is far from the origin, so the centroid terms of the
    // fit matter.
    PointModel::from_points(&[
        [0.37, -0.09, -0.03],
        [0.42, 0.11, 0.02],
        [0.64, -0.10, 0.05],
        [0.62, 0.08, -0.07],
        [0.48, -0.15, 0.09],
        [0.53, 0.14, 0.08],
        [0.35, 0.03, 0.00],
        [0.66, 0.01, 0.02],
        [0.50, -0.03, 0.13],
        [0.55, 0.05, -0.11],
        [0.43, 0.06, 0.10],
        [0.58, -0.07, -0.08],
    ])
}

fn d_truth() -> Pose6D {
    Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.01, -0.008, 0.012),
        Vector3::new(0.004, -0.003, 0.005),
    )
}

fn d_depth() -> Vec<[f32; 3]> {
    let truth = d_truth();
    d_model()
        .points
        .iter()
        .map(|point| truth.transform_point(point.position))
        .collect()
}

#[test]
fn one_fit_recovers_an_exact_rigid_motion_of_an_off_centre_model() {
    let config = DepthIcpConfig {
        max_correspondence_distance: 0.05,
        robust_delta: 0.005,
        max_iterations: 1,
        ..DepthIcpConfig::default()
    };
    let result = refine_depth_icp(&d_model(), &d_depth(), identity(), &config).expect("fit");
    assert!(
        result.pose.translation_error(&d_truth()) < 2e-6,
        "{result:?}"
    );
    assert!(
        result.pose.rotation_error_rad(&d_truth()) < 2e-6,
        "{result:?}"
    );
    assert_eq!(result.iterations, 1);
    assert!(!result.converged);
    assert!(result.final_cost < 1e-9, "{result:?}");
}

#[test]
fn an_exact_motion_converges_on_the_second_iteration() {
    let config = DepthIcpConfig {
        max_correspondence_distance: 0.05,
        robust_delta: 0.005,
        ..DepthIcpConfig::default()
    };
    let result = refine_depth_icp(&d_model(), &d_depth(), identity(), &config).expect("fit");
    // The first fit lands on the truth; the second finds nothing left to move and stops.
    assert_eq!(result.iterations, 2);
    assert!(result.converged);
    assert!(
        result.pose.translation_error(&d_truth()) < 2e-6,
        "{result:?}"
    );
    assert!(result.quality.rmse < 1e-6, "{result:?}");
    assert_eq!(result.quality.inliers, 12);
    assert_eq!(result.quality.target_coverage, 1.0);
}

#[test]
fn starting_on_the_truth_converges_in_one_iteration() {
    let model = PointModel::from_points(&A_MODEL[..4]);
    let depth = A_MODEL[..4].to_vec();
    let config = DepthIcpConfig {
        min_inliers: 4,
        ..DepthIcpConfig::default()
    };
    let result = refine_depth_icp(&model, &depth, identity(), &config).expect("fit");
    assert_eq!(result.iterations, 1);
    assert!(result.converged);
    assert_eq!(result.initial_cost, 0.0);
}

// --- Fixture E: a fit that would pull a new, distant point into the gate --------------------

#[test]
fn a_candidate_that_raises_the_cost_is_rejected_and_the_loop_stops() {
    // Six axis points match their depth points exactly at the identity. The start is shifted
    // by -1/64 in y. The seventh model point q = (3, 0, 0) has a depth point 0.49 away in +y:
    // outside the 0.5 gate at the start (0.505625), inside it at the identity. So the fit (the
    // identity) has a lower cost on the six points but adds q's linear term, and is rejected.
    let axis = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut model_points = axis.to_vec();
    model_points.push([3.0, 0.0, 0.0]);
    let model = PointModel::from_points(&model_points);
    let mut depth = axis.to_vec();
    depth.push([3.0, 0.49, 0.0]);
    let start = translation(0.0, -0.015_625, 0.0);
    let config = DepthIcpConfig {
        max_correspondence_distance: 0.5,
        robust_delta: 0.25,
        min_inliers: 6,
        ..DepthIcpConfig::default()
    };

    let result = refine_depth_icp(&model, &depth, start, &config).expect("start is kept");

    assert_eq!(result.iterations, 1);
    assert!(!result.converged);
    assert_eq!(result.pose, start);
    let start_cost = 6.0 * 0.5 * 0.015_625 * 0.015_625;
    assert_eq!(result.initial_cost, start_cost);
    assert_eq!(result.final_cost, start_cost);
    assert_eq!(result.quality.inliers, 6);
}

// --- Fixture F: robust weights decide the fitted rotation ----------------------------------

#[test]
fn the_fitted_rotation_weighs_each_match_by_its_robust_weight() {
    // The x pair is matched with a tangential offset of 1/2 (a twist about z); the y and z
    // pairs match exactly. With Huber delta 1/4 the x pair has weight w = delta / d = 1/2, so
    // the weighted cross-covariance is [[2w, 0, 0], [2wa, 2, 0], [0, 0, 2]] (a = 1/2) and its
    // nearest rotation turns about z by atan(w a / (1 + w)) = atan(1/6). Unweighted it would be
    // atan(1/4), and with the weight inverted atan(1/3).
    let model = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut depth = model.to_vec();
    depth[0] = [1.0, 0.5, 0.0];
    depth[1] = [-1.0, -0.5, 0.0];
    let config = DepthIcpConfig {
        max_correspondence_distance: 1.0,
        robust_delta: 0.25,
        max_iterations: 1,
        min_inliers: 6,
        ..DepthIcpConfig::default()
    };
    let result = refine_depth_icp(
        &PointModel::from_points(&model),
        &depth,
        identity(),
        &config,
    )
    .expect("fit");

    let expected = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), (1.0_f32 / 6.0).atan());
    assert!(
        result.pose.rotation.angle_to(&expected) < 1e-6,
        "{:?}",
        result.pose.rotation.scaled_axis()
    );
    assert!(result.pose.translation.norm() < 1e-6, "{result:?}");
    assert_eq!(result.iterations, 1);
    assert_eq!(result.initial_cost, 2.0 * 0.25 * (0.5 - 0.125));
}

#[test]
fn weights_that_underflow_to_zero_are_degenerate() {
    // Every match is 3 away and the Huber delta is the smallest subnormal, so each weight
    // delta / d rounds to zero: the weighted fit has no mass and is refused.
    let model = PointModel::from_points(&A_MODEL[..4]);
    let depth: Vec<[f32; 3]> = A_MODEL[..4]
        .iter()
        .map(|p| add(*p, [0.0, 0.0, 3.0]))
        .collect();
    let config = DepthIcpConfig {
        max_correspondence_distance: 3.5,
        robust_delta: f32::from_bits(1),
        min_inliers: 4,
        ..DepthIcpConfig::default()
    };
    assert_eq!(f32::from_bits(1) / 3.0, 0.0);
    assert_eq!(
        refine_depth_icp(&model, &depth, identity(), &config).unwrap_err(),
        PoseError::DegenerateGeometry
    );
}

// --- Fixture G: a step that improves the cost by less than the 1e-5 slack -------------------

#[test]
fn a_candidate_that_lowers_the_cost_only_slightly_is_still_accepted() {
    // The x pair is matched 0.4 radially outwards (linear Huber branch, weight 0.625): a large
    // cost that a move along z barely changes. The y and z pairs are matched 2^-11 above their
    // model points. The fit moves the pose up by 4 s / 5.25 (s = 2^-11), which lowers the cost
    // by about 3e-7 out of 0.1375, a relative change of about 2.5e-6: below the 1e-5 slack, so
    // only the comparison `candidate > current * (1 + 1e-5)` keeps the step. A slack applied
    // the other way (`current * (1 - 1e-5)`) would refuse it and stop at the start.
    let s = 1.0 / 2048.0;
    let model = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let depth = [
        [1.4, 0.0, 0.0],
        [-1.4, 0.0, 0.0],
        [0.0, 1.0, s],
        [0.0, -1.0, s],
        [0.0, 0.0, 1.0 + s],
        [0.0, 0.0, -1.0 + s],
    ];
    let config = DepthIcpConfig {
        max_correspondence_distance: 0.5,
        robust_delta: 0.25,
        max_iterations: 1,
        min_inliers: 6,
        ..DepthIcpConfig::default()
    };
    let result = refine_depth_icp(
        &PointModel::from_points(&model),
        &depth,
        identity(),
        &config,
    )
    .expect("fit");
    let improvement = f64::from(result.initial_cost - result.final_cost);
    assert!(
        improvement > 0.0 && improvement < 1e-5 * f64::from(result.initial_cost),
        "{result:?}"
    );
    assert_close(
        result.pose.translation.z,
        4.0 * f64::from(s) / 5.25,
        1e-7,
        "z step",
    );
    assert!(!result.converged);
}

// --- Input checks ----------------------------------------------------------------------------

#[test]
fn coordinates_up_to_1e15_are_accepted_and_larger_ones_rejected() {
    let model = PointModel::from_points(&A_MODEL);
    let config = a_config();
    let larger = 1e15_f32.next_up();

    let mut depth = a_depth();
    depth.push([1e15, -1e15, 0.0]);
    let result = refine_depth_icp(&model, &depth, identity(), &config).expect("far outlier");
    assert_eq!(result.initial_cost, A_COST);

    for axis in 0..3 {
        let mut far = [0.0; 3];
        far[axis] = larger;
        let mut depth = a_depth();
        depth.push(far);
        assert_eq!(
            refine_depth_icp(&model, &depth, identity(), &config).unwrap_err(),
            PoseError::NonFiniteInput
        );
        let mut far_negative = [0.0; 3];
        far_negative[axis] = -larger;
        let mut depth = a_depth();
        depth.push(far_negative);
        assert_eq!(
            refine_depth_icp(&model, &depth, identity(), &config).unwrap_err(),
            PoseError::NonFiniteInput
        );
    }

    // Model points are public, so they are checked again (from_points already filters them).
    for bad in [f32::NAN, f32::INFINITY, larger, -larger] {
        let mut tampered = model.clone();
        tampered.points[4].position[2] = bad;
        assert_eq!(
            refine_depth_icp(&tampered, &a_depth(), identity(), &config).unwrap_err(),
            PoseError::NonFiniteInput,
            "model coordinate {bad}"
        );
    }
    let mut edge = model.clone();
    edge.points[4].position = [1e15, 1e15, -1e15];
    assert_eq!(
        refine_depth_icp(&edge, &a_depth(), identity(), &config)
            .unwrap()
            .initial_cost,
        A_COST
    );
}

#[test]
fn a_non_finite_start_pose_is_rejected() {
    let model = PointModel::from_points(&A_MODEL);
    let mut bad_translation = identity();
    bad_translation.translation.y = f32::NAN;
    assert_eq!(
        refine_depth_icp(&model, &a_depth(), bad_translation, &a_config()).unwrap_err(),
        PoseError::NonFiniteInput
    );
    let mut bad_rotation = identity();
    bad_rotation.rotation =
        UnitQuaternion::new_unchecked(nalgebra::Quaternion::new(f32::INFINITY, 0.0, 0.0, 0.0));
    assert_eq!(
        refine_depth_icp(&model, &a_depth(), bad_rotation, &a_config()).unwrap_err(),
        PoseError::NonFiniteInput
    );
}

#[test]
fn the_work_bound_is_inclusive_and_zero_means_the_default() {
    let model = PointModel::from_points(&A_MODEL);
    let depth = a_depth();
    let exact = DepthIcpConfig {
        max_correspondence_checks: 6 * 5,
        ..a_config()
    };
    assert_eq!(
        refine_depth_icp(&model, &depth, identity(), &exact)
            .unwrap()
            .initial_cost,
        A_COST
    );
    let one_less = DepthIcpConfig {
        max_correspondence_checks: 6 * 5 - 1,
        ..a_config()
    };
    assert_eq!(
        refine_depth_icp(&model, &depth, identity(), &one_less).unwrap_err(),
        PoseError::TooManyPointComparisons { limit: 29, got: 30 }
    );

    // Zero selects the default bound of 16 000 000 checks: fine for a small cloud, and an
    // error (reported against the default) for 4 001 x 4 000 points.
    let zero = DepthIcpConfig {
        max_correspondence_checks: 0,
        ..a_config()
    };
    assert_eq!(
        refine_depth_icp(&model, &depth, identity(), &zero)
            .unwrap()
            .initial_cost,
        A_COST
    );
    let big_model = PointModel::from_points(&vec![[0.0, 0.0, 0.0]; 4_001]);
    let big_depth = vec![[0.0, 0.0, 0.0]; 4_000];
    assert_eq!(
        refine_depth_icp(&big_model, &big_depth, identity(), &zero).unwrap_err(),
        PoseError::TooManyPointComparisons {
            limit: 16_000_000,
            got: 16_004_000
        }
    );
}

// --- AlignmentQuality::score ------------------------------------------------------------------

/// A real quality report (the type is non-exhaustive), overwritten with chosen values.
fn quality(
    inlier_fraction: f32,
    target_coverage: f32,
    rmse: f32,
    observability: f32,
) -> AlignmentQuality {
    let mut quality = a_run(&a_config()).unwrap().quality;
    quality.inlier_fraction = inlier_fraction;
    quality.target_coverage = target_coverage;
    quality.rmse = rmse;
    quality.max_residual = 0.5;
    quality.observability = observability;
    quality
}

#[test]
fn score_is_the_documented_weighted_sum() {
    // 0.7 sqrt(fraction * coverage) + 0.2 observability + 0.1 exp(-rmse / scale).
    let cases = [
        (0.64, 1.0, 0.0, 1.0, 1.0),
        (0.5, 0.5, 0.25, 0.5, 0.5),
        (1.0, 0.25, 0.5, 0.0, 0.25),
        (0.81, 0.36, 1.0, 0.75, 2.0),
    ];
    for (fraction, coverage, rmse, observability, scale) in cases {
        let expected = 0.7 * (f64::from(fraction) * f64::from(coverage)).sqrt()
            + 0.2 * f64::from(observability)
            + 0.1 * (-f64::from(rmse) / f64::from(scale)).exp();
        let score = quality(fraction, coverage, rmse, observability).score(scale);
        assert_close(score, expected, 1e-6, "score");
    }
    assert_close(quality(0.64, 1.0, 0.0, 1.0).score(1.0), 0.86, 1e-6, "score");
}

#[test]
fn score_is_clamped_to_the_unit_interval() {
    // A negative rmse would give exp(> 0) > 1 for the accuracy term; it is clamped to 1.
    assert_close(
        quality(0.25, 1.0, -1.0, 0.0).score(1.0),
        0.7 * 0.5 + 0.1,
        1e-6,
        "accuracy clamp",
    );
    // Values above one give a total above one; it is clamped to 1.
    assert_eq!(quality(4.0, 4.0, 0.0, 4.0).score(1.0), 1.0);
    // A negative observability gives a total below zero; it is clamped to 0.
    assert_eq!(quality(0.0, 0.0, 1e30, -4.0).score(1.0), 0.0);
}

#[test]
fn score_is_zero_for_any_unusable_input() {
    let good = quality(0.64, 1.0, 0.0, 1.0);
    assert!(good.score(1.0) > 0.8);

    let mut no_inliers = good;
    no_inliers.inliers = 0;
    assert_eq!(no_inliers.score(1.0), 0.0);

    for bad in [f32::NAN, f32::INFINITY] {
        let mut q = good;
        q.inlier_fraction = bad;
        assert_eq!(q.score(1.0), 0.0, "inlier_fraction {bad}");
        let mut q = good;
        q.target_coverage = bad;
        assert_eq!(q.score(1.0), 0.0, "target_coverage {bad}");
        let mut q = good;
        q.rmse = bad;
        assert_eq!(q.score(1.0), 0.0, "rmse {bad}");
        let mut q = good;
        q.max_residual = bad;
        assert_eq!(q.score(1.0), 0.0, "max_residual {bad}");
        let mut q = good;
        q.observability = bad;
        assert_eq!(q.score(1.0), 0.0, "observability {bad}");
        assert_eq!(good.score(bad), 0.0, "distance scale {bad}");
    }
    for scale in [0.0, -0.0, -1.0, f32::NEG_INFINITY] {
        assert_eq!(good.score(scale), 0.0, "distance scale {scale}");
    }
    // The smallest positive scale is valid: the accuracy term is exp(-0 / scale) = 1.
    assert_close(good.score(f32::MIN_POSITIVE), 0.86, 1e-6, "tiny scale");
}
