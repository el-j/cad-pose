//! Public CAD surface sampling and depth-registration tests.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{DepthIcpConfig, PointModel, Pose6D, PoseError, TaggedSubmesh, refine_depth_icp};
use nalgebra::{UnitQuaternion, Vector3};

fn irregular_model() -> PointModel {
    PointModel::from_points(&[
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
    ])
}

#[test]
fn depth_icp_recovers_pose_with_sparse_outliers_and_reports_quality() {
    let model = irregular_model();
    let truth = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.22, -0.18, 0.12),
        Vector3::new(0.14, -0.06, 0.82),
    );
    let mut depth_points = model
        .points
        .iter()
        .map(|point| truth.transform_point(point.position))
        .collect::<Vec<_>>();
    depth_points.extend([[9.0, 9.0, 9.0], [-8.0, 2.0, 7.0]]);
    let initial = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.22, -0.18, 0.12)
            * UnitQuaternion::from_euler_angles(0.01, -0.008, 0.006),
        truth.translation + Vector3::new(0.004, -0.003, 0.005),
    );

    let result = refine_depth_icp(&model, &depth_points, initial, &DepthIcpConfig::default())
        .expect("nearby correspondences should converge");

    assert!(result.pose.translation_error(&truth) < 1e-4);
    assert!(result.pose.rotation_error_rad(&truth) < 1e-3);
    assert!(result.quality.inliers >= model.len());
    assert!(result.quality.inlier_fraction > 0.99);
    assert!(result.quality.target_coverage > 0.8);
    assert!(result.quality.rmse < 1e-4);
    assert!(result.quality.observability > 0.1);
    assert!(result.quality.score(0.01) > 0.7);
    assert!(result.final_cost <= result.initial_cost + 1e-5);
    assert!(result.converged, "{result:#?}");
}

#[test]
fn sampled_mesh_is_deterministic_bounded_and_preserves_normals() {
    let vertices = [
        [-0.1, -0.1, 0.0],
        [0.1, -0.1, 0.0],
        [0.0, 0.1, 0.0],
        [0.0, 0.0, 0.08],
    ];
    let triangles = [[0, 1, 2], [0, 1, 3], [1, 2, 3]];
    let first = PointModel::from_triangles(&vertices, &triangles, 0.03, 32);
    let second = PointModel::from_triangles(&vertices, &triangles, 0.03, 32);

    assert_eq!(first, second);
    assert_eq!(first.len(), 32);
    assert!(first.points.iter().all(|point| {
        point.normal.iter().all(|value| value.is_finite())
            && (nalgebra::Vector3::from(point.normal).norm() - 1.0).abs() < 1e-5
    }));

    let tagged = PointModel::from_tagged_submeshes(
        &[
            TaggedSubmesh {
                vertices: &vertices,
                indices: &[[0, 1, 2]],
                tag: 7,
            },
            TaggedSubmesh {
                vertices: &vertices,
                indices: &[[0, 1, 3]],
                tag: 11,
            },
        ],
        0.1,
        32,
    );
    assert!(tagged.points.iter().any(|point| point.tag == 7));
    assert!(tagged.points.iter().any(|point| point.tag == 11));
}

#[test]
fn depth_icp_rejects_empty_non_finite_and_degenerate_inputs() {
    let model = irregular_model();
    let depth = model
        .points
        .iter()
        .map(|point| point.position)
        .collect::<Vec<_>>();
    assert_eq!(
        refine_depth_icp(
            &PointModel::default(),
            &depth,
            Pose6D::identity(),
            &DepthIcpConfig::default()
        )
        .unwrap_err(),
        PoseError::EmptyPointModel
    );
    assert_eq!(
        refine_depth_icp(&model, &[], Pose6D::identity(), &DepthIcpConfig::default()).unwrap_err(),
        PoseError::EmptyDepthPoints
    );
    assert_eq!(
        refine_depth_icp(
            &model,
            &[[f32::NAN, 0.0, 0.0]],
            Pose6D::identity(),
            &DepthIcpConfig::default()
        )
        .unwrap_err(),
        PoseError::NonFiniteInput
    );

    let line = PointModel::from_points(&[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]]);
    assert!(matches!(
        refine_depth_icp(
            &line,
            &[[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]],
            Pose6D::identity(),
            &DepthIcpConfig {
                min_inliers: 3,
                ..DepthIcpConfig::default()
            }
        ),
        Err(PoseError::DegenerateGeometry)
    ));
}

#[test]
fn depth_icp_reports_insufficient_correspondences_before_solving() {
    let model = irregular_model();
    let distant = [[4.0, 4.0, 4.0], [4.1, 4.0, 4.0], [4.0, 4.1, 4.0]];
    assert!(matches!(
        refine_depth_icp(
            &model,
            &distant,
            Pose6D::identity(),
            &DepthIcpConfig::default()
        ),
        Err(PoseError::InsufficientInliers { needed: 8, got: 0 })
    ));
}

#[test]
fn depth_icp_accepts_well_spread_millimeter_scale_models() {
    let model = PointModel::from_points(&[
        [-0.005, -0.005, -0.005],
        [0.005, -0.005, -0.005],
        [-0.005, 0.005, -0.005],
        [-0.005, -0.005, 0.005],
        [0.005, 0.005, 0.005],
        [0.005, 0.005, -0.005],
        [0.005, -0.005, 0.005],
        [-0.005, 0.005, 0.005],
    ]);
    let truth = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.1, -0.15, 0.2),
        Vector3::new(0.0, 0.0, 0.2),
    );
    let depth = model
        .points
        .iter()
        .map(|point| truth.transform_point(point.position))
        .collect::<Vec<_>>();
    let initial = Pose6D::from_parts(
        truth.rotation,
        truth.translation + Vector3::new(0.0002, 0.0, 0.0),
    );

    let result = refine_depth_icp(
        &model,
        &depth,
        initial,
        &DepthIcpConfig {
            max_correspondence_distance: 0.002,
            robust_delta: 0.0005,
            translation_tolerance: 1e-8,
            rotation_tolerance_rad: 1e-7,
            ..DepthIcpConfig::default()
        },
    )
    .expect("relative geometry should be scale independent");
    assert!(result.pose.translation_error(&truth) < 1e-6);
}

#[test]
fn depth_icp_enforces_brute_force_work_bound() {
    let model = irregular_model();
    let depth = model
        .points
        .iter()
        .map(|point| point.position)
        .collect::<Vec<_>>();
    assert!(matches!(
        refine_depth_icp(
            &model,
            &depth,
            Pose6D::identity(),
            &DepthIcpConfig {
                max_correspondence_checks: model.len() * depth.len() - 1,
                ..DepthIcpConfig::default()
            }
        ),
        Err(PoseError::TooManyPointComparisons {
            limit,
            got
        }) if got > limit
    ));
}

#[test]
fn alignment_quality_rejects_non_finite_score_inputs() {
    // `AlignmentQuality` is non-exhaustive, so outside the crate it comes from a fit; its public
    // fields can still be overwritten.
    let model = irregular_model();
    let depth = model
        .points
        .iter()
        .map(|point| point.position)
        .collect::<Vec<_>>();
    let mut quality = refine_depth_icp(&model, &depth, Pose6D::identity(), &Default::default())
        .expect("an exact fit")
        .quality;
    quality.inliers = 1;
    quality.model_points = 1;
    quality.inlier_fraction = 1.0;
    quality.target_coverage = 1.0;
    quality.rmse = f32::NAN;
    quality.max_residual = 0.0;
    quality.observability = 1.0;
    assert_eq!(quality.score(0.01), 0.0);
}
