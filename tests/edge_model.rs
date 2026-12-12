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

#[test]
fn hostile_edge_config_values_are_sanitized_and_bounded() {
    let vertices = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let indices = [[0, 1, 2]];
    let default = EdgeModel::from_triangles(&vertices, &indices, EdgeConfig::default());
    let sanitized = EdgeModel::from_triangles(
        &vertices,
        &indices,
        EdgeConfig {
            crease_angle_deg: f32::NAN,
            sample_spacing: -1.0,
            max_points: usize::MAX,
            include_boundaries: true,
        },
    );
    assert_eq!(sanitized, default);
    assert!(sanitized.len() <= 1 << 20);
}

/// Edge extraction must not depend on `HashMap` iteration order: the same mesh gives the same model,
/// including *which* edges survive when `max_points` truncates.
#[test]
fn extraction_is_deterministic_even_when_the_point_cap_truncates() {
    let n = 14u32;
    let mut vertices = Vec::new();
    for y in 0..=n {
        for x in 0..=n {
            // A bumpy sheet, so many interior edges are creases too.
            let z = if (x + y) % 3 == 0 { 0.4 } else { 0.0 };
            vertices.push([x as f32, y as f32, z]);
        }
    }
    let mut indices = Vec::new();
    for y in 0..n {
        for x in 0..n {
            let i = y * (n + 1) + x;
            indices.push([i, i + 1, i + n + 1]);
            indices.push([i + 1, i + n + 2, i + n + 1]);
        }
    }
    let config = EdgeConfig {
        crease_angle_deg: 10.0,
        sample_spacing: 0.25,
        max_points: 150,
        include_boundaries: true,
    };
    let build = || {
        EdgeModel::from_tagged_submeshes(
            &[TaggedSubmesh {
                vertices: &vertices,
                indices: &indices,
                tag: 1,
            }],
            config,
        )
    };
    let first = build();
    assert_eq!(
        first.len(),
        150,
        "the cap must actually truncate for this test to mean something"
    );
    for _ in 0..20 {
        assert_eq!(build(), first);
    }
}
