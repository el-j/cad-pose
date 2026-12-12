//! Public model edge extraction and visibility tests.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{EdgeConfig, EdgeModel, EdgePoint, TaggedSubmesh};

#[test]
fn edge_point_visibility_supports_manifold_and_boundary_edges() {
    let point = EdgePoint {
        pos: [0.0; 3],
        dir: [1.0, 0.0, 0.0],
        normal_a: [0.0, 0.0, 1.0],
        normal_b: Some([0.0, 0.0, -1.0]),
        tag: 7,
    };
    assert!(point.is_facing_camera([0.0, 0.0, 2.0]));
    assert!(point.is_facing_camera([0.0, 0.0, -2.0]));

    let boundary = EdgePoint {
        normal_b: None,
        ..point
    };
    assert!(boundary.is_facing_camera([0.0, 0.0, -2.0]));
}

#[test]
fn triangle_extraction_obeys_tags_boundaries_and_point_caps() {
    let vertices = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let indices = [[0, 1, 2]];
    let config = EdgeConfig {
        crease_angle_deg: 30.0,
        sample_spacing: 0.2,
        max_points: 4,
        include_boundaries: true,
    };
    let model = EdgeModel::from_tagged_submeshes(
        &[TaggedSubmesh {
            vertices: &vertices,
            indices: &indices,
            tag: 42,
        }],
        config,
    );
    assert!(!model.is_empty());
    assert_eq!(model.len(), 4);
    assert!(model.points.iter().all(|point| point.tag == 42));
    assert!(model.points.iter().all(|point| point.normal_b.is_none()));

    let no_boundaries = EdgeModel::from_triangles(
        &vertices,
        &indices,
        EdgeConfig {
            include_boundaries: false,
            ..config
        },
    );
    assert!(no_boundaries.is_empty());
}

#[test]
fn invalid_triangles_and_zero_budget_produce_empty_models() {
    let invalid = [[0, 1, 9]];
    let vertices = [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    let model = EdgeModel::from_triangles(&vertices, &invalid, EdgeConfig::default());
    assert!(model.is_empty());

    let zero_budget = EdgeModel::from_triangles(
        &vertices,
        &[[0, 1, 2]],
        EdgeConfig {
            max_points: 0,
            ..EdgeConfig::default()
        },
    );
    assert!(zero_budget.is_empty());
}
