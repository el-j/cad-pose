//! Exact and end-to-end tests of the point-to-plane metric of `refine_depth_icp`.

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::float_cmp)]

use cad_pose::{DepthIcpConfig, PointModel, Pose6D, refine_depth_icp};
use nalgebra::{UnitQuaternion, Vector3};

/// Four points on each of the +x, +y and +z faces of a cube of half size `scale`, with the
/// outward normals multiplied by `normal_length`.
fn three_faces(scale: f32, normal_length: f32) -> PointModel {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    for axis in 0..3 {
        for (u, v) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            let mut position = [0.0; 3];
            position[axis] = scale;
            position[(axis + 1) % 3] = u * scale;
            position[(axis + 2) % 3] = v * scale;
            let mut normal = [0.0; 3];
            normal[axis] = normal_length;
            positions.push(position);
            normals.push(normal);
        }
    }
    with_normals(&positions, &normals)
}

fn with_normals(positions: &[[f32; 3]], normals: &[[f32; 3]]) -> PointModel {
    let mut model = PointModel::from_points(positions);
    for (point, normal) in model.points.iter_mut().zip(normals) {
        point.normal = *normal;
    }
    model
}

fn positions(model: &PointModel) -> Vec<[f32; 3]> {
    model.points.iter().map(|point| point.position).collect()
}

fn shifted(x: f32, y: f32, z: f32) -> Pose6D {
    Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(x, y, z))
}

fn plane_config() -> DepthIcpConfig {
    DepthIcpConfig {
        point_to_plane: true,
        max_correspondence_distance: 0.25,
        robust_delta: 0.25,
        ..DepthIcpConfig::default()
    }
}

/// The shift is 1/8 along x: the four x-face points are off by 1/8 along their normal, the other
/// eight slide inside their own plane.
const SHIFT: f32 = 0.125;
const SQUARE: f32 = 0.5 * SHIFT * SHIFT;

fn start_cost(model: &PointModel, config: DepthIcpConfig) -> (f32, bool) {
    let config = DepthIcpConfig {
        max_iterations: 0,
        ..config
    };
    let start = shifted(SHIFT, 0.0, 0.0);
    let result = refine_depth_icp(model, &positions(model), start, &config).expect("start");
    assert_eq!(result.pose, start);
    (result.initial_cost, result.point_to_plane_used)
}

#[test]
fn the_plane_cost_ignores_sliding_and_the_point_cost_does_not() {
    let model = three_faces(1.0, 1.0);
    assert_eq!(start_cost(&model, plane_config()), (4.0 * SQUARE, true));
    let point = DepthIcpConfig {
        point_to_plane: false,
        ..plane_config()
    };
    assert_eq!(start_cost(&model, point), (12.0 * SQUARE, false));
}

#[test]
fn normals_are_normalized_and_half_length_is_the_shortest_accepted() {
    for length in [0.5, 2.0] {
        let model = three_faces(1.0, length);
        assert_eq!(start_cost(&model, plane_config()), (4.0 * SQUARE, true));
    }
    let model = three_faces(1.0, 0.25);
    assert_eq!(start_cost(&model, plane_config()), (12.0 * SQUARE, false));
}

#[test]
fn a_match_without_a_normal_costs_its_point_distance() {
    let mut model = three_faces(1.0, 1.0);
    // The last point is on the z face: it slides, so with a normal it would cost nothing.
    model.points[11].normal = [0.0; 3];
    assert_eq!(start_cost(&model, plane_config()), (5.0 * SQUARE, true));
}

#[test]
fn a_robust_weight_does_not_shorten_a_consistent_step() {
    // The x-face residuals (1/8) are beyond delta (1/16), so their weight is 1/2. All four agree,
    // so the weight cancels out of the x step and one iteration lands on the truth.
    let model = three_faces(1.0, 1.0);
    let config = DepthIcpConfig {
        robust_delta: 0.0625,
        max_iterations: 1,
        ..plane_config()
    };
    let start = shifted(SHIFT, 0.0, 0.0);
    let result = refine_depth_icp(&model, &positions(&model), start, &config).expect("fit");
    assert!(result.pose.translation.norm() < 1e-5, "{result:?}");
    assert!(result.pose.rotation.angle() < 1e-5, "{result:?}");
}

#[test]
fn rotation_is_recovered_at_a_tiny_coordinate_scale() {
    // At a half size of 1e-4 the rotation terms of the normal equations are about 1e-8, far below
    // the 1e-6 damping. Only the equilibration keeps the damping from freezing the rotation.
    let scale = 1e-4;
    let model = three_faces(scale, 1.0);
    let start = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.02, -0.015, 0.01),
        Vector3::zeros(),
    );
    let config = DepthIcpConfig {
        max_correspondence_distance: 0.25 * scale,
        robust_delta: 0.25 * scale,
        translation_tolerance: 1e-5 * scale,
        ..plane_config()
    };
    let result = refine_depth_icp(&model, &positions(&model), start, &config).expect("fit");
    assert!(result.pose.rotation.angle() < 1e-3, "{result:?}");
}

#[test]
fn a_flat_sheet_moves_along_its_normal_only() {
    // Three of the six degrees of freedom have an exactly zero diagonal here.
    let mut sheet = Vec::new();
    for x in [-1.0, 0.0, 1.0] {
        for y in [-1.0, 0.0, 1.0] {
            sheet.push([x, y, 0.0]);
        }
    }
    let model = with_normals(&sheet, &[[0.0, 0.0, 1.0]; 9]);
    let start = shifted(0.0625, 0.0, SHIFT);
    let result = refine_depth_icp(&model, &sheet, start, &plane_config()).expect("fit");
    assert!(result.converged && result.point_to_plane_used, "{result:?}");
    assert!(result.pose.translation.z.abs() < 1e-5, "{result:?}");
    assert!((result.pose.translation.x - 0.0625).abs() < 1e-5);
}

#[test]
fn a_large_correction_over_a_dense_cloud_is_kept() {
    // The start is off by more than the sample spacing, so most matches change on the way. The
    // finished pose must be judged by its own matches: scored on the first ones, which are the
    // closest to the start by construction, it looks worse and the start would be returned.
    let (h, s) = ([0.12_f32, 0.07, 0.04], [-1.0_f32, 1.0]);
    let vertices: Vec<[f32; 3]> = (0..8)
        .map(|i| [s[i & 1] * h[0], s[i >> 1 & 1] * h[1], s[i >> 2] * h[2]])
        .collect();
    let triangles = [
        [0, 2, 1],
        [1, 2, 3],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 2],
        [2, 4, 6],
        [1, 3, 5],
        [3, 7, 5],
    ];
    let model = PointModel::from_triangles(&vertices, &triangles, 0.03, 20_000);
    let depth = positions(&PointModel::from_triangles(
        &vertices, &triangles, 0.017, 20_000,
    ));
    let start = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.08, -0.06, 0.07),
        Vector3::new(0.009, -0.008, 0.007),
    );
    for (point_to_plane, limit) in [(false, 0.007), (true, 0.003)] {
        let config = DepthIcpConfig {
            point_to_plane,
            max_iterations: 40,
            ..DepthIcpConfig::default()
        };
        let result = refine_depth_icp(&model, &depth, start, &config).expect("fit");
        assert_eq!(result.point_to_plane_used, point_to_plane);
        assert!(result.pose.translation.norm() < limit, "{result:?}");
        assert!(result.pose.rotation.angle() < 0.03, "{result:?}");
    }
}
