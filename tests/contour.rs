//! View-dependent outline (silhouette) extraction tests for `ContourModel`.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{ContourConfig, ContourModel, EdgePoint};

/// Axis-aligned cube of side 1 centred at the origin. Vertex `i` has coordinate bits
/// `x = i & 1`, `y = (i >> 1) & 1`, `z = (i >> 2) & 1` (0 maps to -0.5, 1 to +0.5).
fn unit_cube() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let vertices = (0..8u32)
        .map(|i| {
            let c = |bit: u32| if (i >> bit) & 1 == 1 { 0.5 } else { -0.5 };
            [c(0), c(1), c(2)]
        })
        .collect();
    let indices = vec![
        [0, 2, 3],
        [0, 3, 1], // -z
        [4, 5, 7],
        [4, 7, 6], // +z
        [0, 1, 5],
        [0, 5, 4], // -y
        [2, 6, 7],
        [2, 7, 3], // +y
        [0, 4, 6],
        [0, 6, 2], // -x
        [1, 3, 7],
        [1, 7, 5], // +x
    ];
    (vertices, indices)
}

/// Open tube (no caps) of radius 1 around the y axis, `y` in `[-0.5, 0.5]`, with `sides` facets.
/// Vertex `2k` is the bottom and `2k + 1` the top of the line at angle `k * 360 / sides` degrees,
/// measured from +x towards +z.
fn open_tube(sides: u32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut vertices = Vec::new();
    for k in 0..sides {
        let angle = k as f32 * std::f32::consts::TAU / sides as f32;
        let (x, z) = (angle.cos(), angle.sin());
        vertices.push([x, -0.5, z]);
        vertices.push([x, 0.5, z]);
    }
    let mut indices = Vec::new();
    for k in 0..sides {
        let (b0, t0) = (2 * k, 2 * k + 1);
        let (b1, t1) = (2 * ((k + 1) % sides), 2 * ((k + 1) % sides) + 1);
        indices.push([b0, t1, b1]);
        indices.push([b0, t0, t1]);
    }
    (vertices, indices)
}

/// Unit normal of a triangle and its centroid.
fn normal_and_centroid(vertices: &[[f32; 3]], tri: [u32; 3]) -> ([f32; 3], [f32; 3]) {
    let [p0, p1, p2] = tri.map(|i| vertices[i as usize]);
    let u = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let v = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let n = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let centroid = [
        (p0[0] + p1[0] + p2[0]) / 3.0,
        (p0[1] + p1[1] + p2[1]) / 3.0,
        (p0[2] + p1[2] + p2[2]) / 3.0,
    ];
    (n, centroid)
}

fn spacing(sample_spacing: f32) -> ContourConfig {
    ContourConfig {
        sample_spacing,
        ..ContourConfig::default()
    }
}

fn silhouette(model: &ContourModel, camera: [f32; 3]) -> Vec<EdgePoint> {
    model.silhouette_points(camera).copied().collect()
}

#[test]
fn fixtures_have_outward_normals() {
    let (vertices, indices) = unit_cube();
    for tri in &indices {
        let (n, c) = normal_and_centroid(&vertices, *tri);
        assert!(n[0] * c[0] + n[1] * c[1] + n[2] * c[2] > 0.0, "{tri:?}");
    }
    let (vertices, indices) = open_tube(48);
    for tri in &indices {
        let (n, c) = normal_and_centroid(&vertices, *tri);
        assert!(n[0] * c[0] + n[2] * c[2] > 0.0, "{tri:?}");
    }
}

#[test]
fn default_config_values() {
    assert_eq!(
        ContourConfig::default(),
        ContourConfig {
            sample_spacing: 0.01,
            max_points: 4000,
        }
    );
}

#[test]
fn every_interior_edge_is_sampled_and_boundary_edges_are_not() {
    let (vertices, indices) = unit_cube();
    let model = ContourModel::from_triangles(&vertices, &indices, spacing(0.1));
    // 12 cube edges of length 1 (10 samples each) and 6 coplanar face diagonals of length
    // sqrt(2) (ceil(14.14) = 15 samples each): smooth edges are kept, unlike in `EdgeModel`.
    assert_eq!(model.len(), 12 * 10 + 6 * 15);
    assert!(!model.is_empty());
    assert!(model.points.iter().all(|p| p.normal_b.is_some()));
    assert!(model.points.iter().all(|p| p.tag == 0));
    let coplanar = model
        .points
        .iter()
        .filter(|p| p.normal_b == Some(p.normal_a))
        .count();
    assert_eq!(coplanar, 6 * 15);
}

#[test]
fn unit_cube_seen_along_an_axis_has_a_square_silhouette() {
    let (vertices, indices) = unit_cube();
    let model = ContourModel::from_triangles(&vertices, &indices, spacing(0.1));
    let outline = silhouette(&model, [0.0, 0.0, 5.0]);
    // From (0, 0, 5) the top face faces the camera and no side face does: the outline is the
    // square of the four top edges, 4 * ceil(1 / 0.1) samples.
    assert_eq!(outline.len(), 4 * 10);
    for p in &outline {
        let [x, y, z] = p.pos;
        assert!(
            (x.abs() - 0.5).abs() <= 1e-6 || (y.abs() - 0.5).abs() <= 1e-6,
            "{p:?}"
        );
        assert!(x.abs() <= 0.5 && y.abs() <= 0.5, "{p:?}");
        assert_eq!(z, 0.5, "only the top edges are on the outline: {p:?}");
    }
    let on_side = |pred: &dyn Fn(&EdgePoint) -> bool| outline.iter().filter(|p| pred(p)).count();
    assert_eq!(on_side(&|p| p.pos[0] == 0.5), 10);
    assert_eq!(on_side(&|p| p.pos[0] == -0.5), 10);
    assert_eq!(on_side(&|p| p.pos[1] == 0.5), 10);
    assert_eq!(on_side(&|p| p.pos[1] == -0.5), 10);
}

#[test]
fn a_face_seen_exactly_edge_on_does_not_face_the_camera() {
    let (vertices, indices) = unit_cube();
    let model = ContourModel::from_triangles(&vertices, &indices, spacing(0.1));
    // The camera lies in the plane of the +y face (dot product exactly 0): that face does not
    // count as facing, so the outline is still the four top edges.
    let outline = silhouette(&model, [0.0, 0.5, 5.0]);
    assert_eq!(outline.len(), 40);
    assert!(outline.iter().all(|p| p.pos[2] == 0.5));
}

#[test]
fn silhouette_changes_with_the_viewpoint() {
    let (vertices, indices) = unit_cube();
    let model = ContourModel::from_triangles(&vertices, &indices, spacing(0.1));
    let outline = silhouette(&model, [5.0, 5.0, 5.0]);
    // The hexagonal loop: the six cube edges between a front face (+x, +y, +z) and a back face.
    assert_eq!(outline.len(), 6 * 10);
    let mut directions: Vec<[i32; 3]> = outline
        .iter()
        .map(|p| p.dir.map(|d| d.abs().round() as i32))
        .collect();
    directions.sort_unstable();
    directions.dedup();
    assert_eq!(directions, vec![[0, 0, 1], [0, 1, 0], [1, 0, 0]]);
    for p in &outline {
        let near = p.pos.iter().filter(|&&c| c == 0.5).count();
        let far = p.pos.iter().filter(|&&c| c == -0.5).count();
        // One coordinate on a front face, one on a back face: never on the three edges meeting
        // at the near corner (two coordinates +0.5) nor at the far corner (two at -0.5).
        assert_eq!((near, far), (1, 1), "{p:?}");
    }

    let other = silhouette(&model, [-5.0, 5.0, 5.0]);
    assert_eq!(other.len(), 60);
    assert_ne!(other, outline);
    for p in &other {
        let [x, y, z] = p.pos;
        let near = [-x, y, z].iter().filter(|&&c| c == 0.5).count();
        let far = [-x, y, z].iter().filter(|&&c| c == -0.5).count();
        assert_eq!((near, far), (1, 1), "{p:?}");
    }
}

#[test]
fn smooth_cylinder_outline_follows_the_sides() {
    let sides = 48;
    let (vertices, indices) = open_tube(sides);
    let model = ContourModel::from_triangles(&vertices, &indices, spacing(0.1));
    let outline = silhouette(&model, [0.0, 0.0, 100.0]);
    // Seen from far along +z, exactly the two vertical lines at x = +1 and x = -1 separate a
    // facet that faces the camera from one that does not; facet diagonals and the rims
    // (boundary edges) never do.
    assert_eq!(outline.len(), 2 * 10);
    let facet = 2.0 * (std::f32::consts::PI / sides as f32).sin();
    assert!(outline.iter().all(|p| p.pos[0].abs() >= 1.0 - facet));
    assert_eq!(outline.iter().filter(|p| p.pos[0] == 1.0).count(), 10);
    assert_eq!(outline.iter().filter(|p| p.pos[0] == -1.0).count(), 10);
    assert!(outline.iter().all(|p| p.dir == [0.0, 1.0, 0.0]));

    // Turning the viewpoint a quarter turn moves the outline to the z extremes.
    let side = silhouette(&model, [100.0, 0.0, 0.0]);
    assert_eq!(side.len(), 20);
    assert!(side.iter().all(|p| p.pos[2].abs() >= 1.0 - facet));
    assert!(side.iter().all(|p| p.pos[0].abs() <= 1e-6));
}

#[test]
fn a_boundary_point_is_never_on_the_silhouette() {
    let point = EdgePoint {
        pos: [0.0; 3],
        dir: [1.0, 0.0, 0.0],
        normal_a: [0.0, 0.0, 1.0],
        normal_b: None,
        tag: 0,
    };
    let crease = EdgePoint {
        normal_b: Some([0.0, 1.0, 0.0]),
        ..point
    };
    let model = ContourModel {
        points: vec![point, crease],
    };
    let outline = silhouette(&model, [0.0, -1.0, 1.0]);
    assert_eq!(outline, vec![crease]);
    // Both faces facing, and neither facing, are not on the outline.
    assert!(silhouette(&model, [0.0, 1.0, 1.0]).is_empty());
    assert!(silhouette(&model, [0.0, -1.0, -1.0]).is_empty());
    assert_eq!(silhouette(&model, [0.0, 1.0, -1.0]), vec![crease]);

    // The view direction is taken from the point, not from the object origin: seen from
    // (0, -1, 1), a crease at height 2 has neither face towards the camera.
    let raised = ContourModel {
        points: vec![EdgePoint {
            pos: [0.0, 0.0, 2.0],
            ..crease
        }],
    };
    assert!(silhouette(&raised, [0.0, -1.0, 1.0]).is_empty());
    assert_eq!(silhouette(&raised, [0.0, -1.0, 3.0]).len(), 1);
}

#[test]
fn open_and_degenerate_meshes_never_panic() {
    let vertices = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ];
    let config = spacing(0.25);

    // A single triangle has only boundary edges.
    let single = ContourModel::from_triangles(&vertices, &[[0, 1, 2]], config);
    assert!(single.is_empty());
    assert_eq!(single.len(), 0);

    // Two triangles sharing the edge 0-1 (length 1, four samples at spacing 0.25).
    let pair = [[0, 1, 2], [1, 0, 3]];
    let base = ContourModel::from_triangles(&vertices, &pair, config);
    assert_eq!(base.len(), 4);
    assert!(base.points.iter().all(|p| p.dir == [1.0, 0.0, 0.0]));
    assert_eq!(base.points[0].pos, [0.125, 0.0, 0.0]);
    assert_eq!(base.points[0].normal_a, [0.0, 0.0, 1.0]);
    assert_eq!(base.points[0].normal_b, Some([0.0, 1.0, 0.0]));

    // A repeated index (zero area) and an out-of-range index are skipped.
    let with_bad = [[0, 1, 2], [2, 2, 3], [1, 0, 3], [0, 1, 99], [99, 0, 1]];
    assert_eq!(
        ContourModel::from_triangles(&vertices, &with_bad, config),
        base
    );

    // An edge shared by three triangles is non-manifold and has no well-defined outline.
    let fan = [[0, 1, 2], [1, 0, 3], [0, 1, 4]];
    assert!(ContourModel::from_triangles(&vertices, &fan, config).is_empty());

    // Zero budget and empty input.
    let zero = ContourModel::from_triangles(
        &vertices,
        &pair,
        ContourConfig {
            max_points: 0,
            ..config
        },
    );
    assert!(zero.is_empty());
    assert!(ContourModel::from_triangles(&[], &[], config).is_empty());
    assert!(ContourModel::from_triangles(&vertices, &[], config).is_empty());

    // Non-finite and non-positive spacings fall back to the default 0.01 (100 samples).
    let default = ContourModel::from_triangles(&vertices, &pair, spacing(0.01));
    assert_eq!(default.len(), 100);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.5] {
        assert_eq!(
            ContourModel::from_triangles(&vertices, &pair, spacing(bad)),
            default,
            "{bad}"
        );
    }
    // A huge budget is capped, not allocated.
    let huge = ContourModel::from_triangles(
        &vertices,
        &pair,
        ContourConfig {
            max_points: usize::MAX,
            ..config
        },
    );
    assert_eq!(huge, base);
}

#[test]
fn spacing_widens_to_respect_the_point_budget() {
    let (vertices, indices) = unit_cube();
    let config = ContourConfig {
        sample_spacing: 0.1,
        max_points: 30,
    };
    let model = ContourModel::from_triangles(&vertices, &indices, config);
    // Total interior length 12 + 6 sqrt(2) = 20.49 over 30 points widens the spacing to 0.683:
    // each unit edge gets two samples (edges sorted by vertex index, 0-1 first, then 0-2).
    assert_eq!(model.len(), 30);
    let first: Vec<[f32; 3]> = model.points[..4].iter().map(|p| p.pos).collect();
    assert_eq!(
        first,
        vec![
            [-0.25, -0.5, -0.5],
            [0.25, -0.5, -0.5],
            [-0.5, -0.25, -0.5],
            [-0.5, 0.25, -0.5],
        ]
    );
}

#[test]
fn model_is_deterministic() {
    let (vertices, indices) = open_tube(48);
    let config = ContourConfig {
        sample_spacing: 0.1,
        max_points: 25,
    };
    let first = ContourModel::from_triangles(&vertices, &indices, config);
    assert_eq!(first.len(), 25);
    for _ in 0..20 {
        assert_eq!(
            ContourModel::from_triangles(&vertices, &indices, config).points,
            first.points
        );
    }
    let full = ContourModel::from_triangles(&vertices, &indices, spacing(0.1));
    assert_eq!(
        ContourModel::from_triangles(&vertices, &indices, spacing(0.1)).points,
        full.points
    );
}
