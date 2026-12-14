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

/// [`open_tube`] closed by two flat caps: vertex `2 * sides` is the bottom centre and
/// `2 * sides + 1` the top centre, each joined to its rim by a triangle fan.
fn capped_tube(sides: u32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let (mut vertices, mut indices) = open_tube(sides);
    let (bottom, top) = (2 * sides, 2 * sides + 1);
    vertices.push([0.0, -0.5, 0.0]);
    vertices.push([0.0, 0.5, 0.0]);
    for k in 0..sides {
        let next = (k + 1) % sides;
        indices.push([bottom, 2 * k, 2 * next]);
        indices.push([top, 2 * next + 1, 2 * k + 1]);
    }
    (vertices, indices)
}

/// Flat `n` x `n` grid of unit squares in the z = 0 plane, two triangles per square.
fn grid(n: u32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let mut vertices = Vec::new();
    for y in 0..=n {
        for x in 0..=n {
            vertices.push([x as f32, y as f32, 0.0]);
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
    (vertices, indices)
}

/// Edges used by exactly two triangles, as sorted `(a, b)` pairs with `a < b` (test oracle).
fn interior_edges(indices: &[[u32; 3]]) -> Vec<(u32, u32)> {
    let mut uses = std::collections::BTreeMap::new();
    for t in indices {
        for (u, v) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *uses.entry((u.min(v), u.max(v))).or_insert(0) += 1;
        }
    }
    uses.into_iter()
        .filter(|&(_, n)| n == 2)
        .map(|(e, _)| e)
        .collect()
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
    let (vertices, indices) = capped_tube(48);
    for tri in &indices {
        let (n, c) = normal_and_centroid(&vertices, *tri);
        assert!(n[0] * c[0] + n[1] * c[1] + n[2] * c[2] > 0.0, "{tri:?}");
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
    let near = |x: f32, target: f32| (x - target).abs() <= 1e-6;
    assert_eq!(outline.iter().filter(|p| near(p.pos[0], 1.0)).count(), 10);
    assert_eq!(outline.iter().filter(|p| near(p.pos[0], -1.0)).count(), 10);
    assert!(outline.iter().all(|p| p.dir == [0.0, 1.0, 0.0]));

    // Turning the viewpoint a quarter turn moves the outline to the z extremes.
    let side = silhouette(&model, [100.0, 0.0, 0.0]);
    assert_eq!(side.len(), 20);
    assert!(side.iter().all(|p| p.pos[2].abs() >= 1.0 - facet));
    assert!(side.iter().all(|p| p.pos[0].abs() <= 1e-6));
}

#[test]
fn front_rim_edges_of_a_capped_cylinder_are_on_the_outline() {
    let sides = 48;
    let (vertices, indices) = capped_tube(sides);
    let model = ContourModel::from_triangles(&vertices, &indices, spacing(0.1));
    // Interior edges: 48 vertical lines, 48 facet diagonals, 2 x 48 rim edges, 2 x 48 spokes.
    assert_eq!(interior_edges(&indices).len(), 288);
    let outline = silhouette(&model, [0.0, 0.0, 100.0]);
    // From far along +z the caps face away and the 24 front facets face the camera, so the 24
    // front edges of each rim (chord 0.131, two samples each) join the two vertical lines.
    let rim: Vec<&EdgePoint> = outline.iter().filter(|p| p.pos[1].abs() == 0.5).collect();
    let sides_only: Vec<&EdgePoint> = outline.iter().filter(|p| p.pos[1].abs() < 0.5).collect();
    assert_eq!(rim.len(), 2 * 24 * 2);
    assert_eq!(sides_only.len(), 2 * 10);
    assert!(rim.iter().all(|p| p.pos[2] > 0.0 && p.dir[1] == 0.0));
    assert_eq!(rim.iter().filter(|p| p.pos[1] == 0.5).count(), 48);
    // The rim spans the whole front, including points near the axis.
    assert!(rim.iter().any(|p| p.pos[0].abs() < 0.1));
    assert!(sides_only.iter().all(|p| p.pos[0].abs() >= 0.999_999));
    assert_eq!(outline.len(), 96 + 20);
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

/// Lengths of the runs of consecutive points with the same direction: points per edge when
/// consecutive edges differ in direction (true for the cube's sorted edge list).
fn points_per_edge(model: &ContourModel) -> Vec<usize> {
    let mut runs: Vec<usize> = Vec::new();
    for (i, p) in model.points.iter().enumerate() {
        if i > 0 && model.points[i - 1].dir == p.dir {
            *runs.last_mut().unwrap() += 1;
        } else {
            runs.push(1);
        }
    }
    runs
}

#[test]
fn a_budget_that_exactly_fits_keeps_the_edge_model_rule() {
    let (vertices, indices) = unit_cube();
    let fits = |max_points| {
        ContourModel::from_triangles(
            &vertices,
            &indices,
            ContourConfig {
                sample_spacing: 0.1,
                max_points,
            },
        )
    };
    // 12 x 10 + 6 x 15 = 210 points at spacing 0.1: a budget of 210 is not exceeded.
    let exact = fits(210);
    assert_eq!(
        points_per_edge(&exact),
        vec![
            10, 10, 15, 10, 15, 15, 10, 10, 15, 10, 10, 15, 10, 10, 10, 15, 10, 10
        ]
    );
    assert_eq!(exact, fits(4000));
    // One point less and the budget is shared by length: 1 + floor(9.32) = 10 per unit edge,
    // 1 + floor(13.19) = 14 per diagonal (204), and the remaining 5 go to the five earliest unit
    // edges (remainder 0.32 beats 0.19).
    let shared = fits(209);
    assert_eq!(shared.len(), 209);
    assert_eq!(
        points_per_edge(&shared),
        vec![
            11, 11, 14, 11, 14, 14, 11, 11, 14, 10, 10, 14, 10, 10, 10, 14, 10, 10
        ]
    );
}

#[test]
fn a_budget_that_binds_is_shared_over_every_edge() {
    let (vertices, indices) = unit_cube();
    let config = ContourConfig {
        sample_spacing: 0.1,
        max_points: 30,
    };
    let model = ContourModel::from_triangles(&vertices, &indices, config);
    // Total interior length 12 + 6 sqrt(2) = 20.49 over 30 points widens the spacing to 0.683,
    // which would need 12 x 2 + 6 x 3 = 42 points. So all 18 edges keep one point and the other
    // 12 go by length: 0.586 of a point per unit edge, 0.828 per diagonal. The six diagonals
    // have the larger remainder, then the first six unit edges (ties to the earlier edge).
    assert_eq!(model.len(), 30);
    // Edges in (a, b) order: 0-1, 0-2, 0-3 (diagonal), 0-4, 0-5 (d), 0-6 (d), 1-3, 1-5, 1-7 (d),
    // 2-3, 2-6, 2-7 (d), 3-7, 4-5, 4-6, 4-7 (d), 5-7, 6-7. Consecutive edges differ in direction.
    assert_eq!(
        points_per_edge(&model),
        vec![2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 1, 1, 1, 2, 1, 1]
    );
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
    // Edge 2-6 (the eleventh) has its single point at its midpoint.
    assert_eq!(model.points[20].pos, [-0.5, 0.5, 0.0]);
    assert_eq!(model.points[29].pos, [0.0, 0.5, 0.5]);
}

#[test]
fn a_dense_mesh_is_strided_over_its_whole_extent() {
    let n = 20;
    let (vertices, indices) = grid(n);
    let edges = interior_edges(&indices);
    // 2 x 20 x 19 inner grid lines and 400 square diagonals.
    assert_eq!(edges.len(), 1160);
    let budget = 100;
    let config = ContourConfig {
        sample_spacing: 0.01,
        max_points: budget,
    };
    let model = ContourModel::from_triangles(&vertices, &indices, config);
    assert_eq!(model.len(), budget);
    // One midpoint on each edge at sorted position floor(k * 1160 / 100), k = 0..100.
    let expected: Vec<[f32; 3]> = (0..budget)
        .map(|k| {
            let (a, b) = edges[k * edges.len() / budget];
            let (pa, pb) = (vertices[a as usize], vertices[b as usize]);
            [
                pa[0] + (pb[0] - pa[0]) * 0.5,
                pa[1] + (pb[1] - pa[1]) * 0.5,
                0.0,
            ]
        })
        .collect();
    let got: Vec<[f32; 3]> = model.points.iter().map(|p| p.pos).collect();
    assert_eq!(got, expected);
    // Coverage reaches both ends of the mesh in y (edges are sorted by vertex index, row by
    // row): a prefix cut would stop after the first two rows. The outer border lines are
    // boundary edges, so the extremes are the midpoints 0.5 and 19.5.
    let min_y = got.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
    let max_y = got.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
    assert_eq!((min_y, max_y), (0.5, 19.5));
    let min_x = got.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min);
    let max_x = got.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max);
    assert_eq!((min_x, max_x), (0.5, 19.5));

    // A budget of exactly one point per edge keeps every edge once.
    let one_each = ContourModel::from_triangles(
        &vertices,
        &indices,
        ContourConfig {
            sample_spacing: 100.0,
            max_points: 1160,
        },
    );
    assert_eq!(one_each.len(), 1160);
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
}
