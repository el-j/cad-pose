//! Exact-value tests for CAD surface sampling (`PointModel`) used by depth registration: point
//! filtering, the barycentric sampling grid, normals, spacing, the point budget and the
//! triangles that are skipped. Expected positions are computed in `f64` in closed form.
#![allow(clippy::float_cmp)]

use cad_pose::{PointModel, TaggedSubmesh};

#[test]
fn from_points_keeps_finite_points_up_to_1e15_in_order() {
    let larger = 1e15_f32.next_up();
    let model = PointModel::from_points(&[
        [1.0, 2.0, 3.0],
        [f32::NAN, 0.0, 0.0],
        [1e15, -1e15, 0.0],
        [0.0, f32::INFINITY, 0.0],
        [0.0, 0.0, larger],
        [0.0, -larger, 0.0],
        [-4.0, 5.0, -6.0],
    ]);
    let positions: Vec<[f32; 3]> = model.points.iter().map(|p| p.position).collect();
    assert_eq!(
        positions,
        vec![[1.0, 2.0, 3.0], [1e15, -1e15, 0.0], [-4.0, 5.0, -6.0]]
    );
    assert!(
        model
            .points
            .iter()
            .all(|p| p.normal == [0.0; 3] && p.tag == 0)
    );
    assert_eq!(model.len(), 3);
    assert!(!model.is_empty());
}

/// The barycentric grid of one triangle: `(i, j)` for `i` in `0..=n`, `j` in `0..=n - i`.
fn grid(a: [f32; 3], b: [f32; 3], c: [f32; 3], n: usize) -> Vec<[f32; 3]> {
    let mut out = Vec::new();
    for i in 0..=n {
        for j in 0..=(n - i) {
            let (u, v) = (i as f64 / n as f64, j as f64 / n as f64);
            let w = 1.0 - u - v;
            out.push(
                [0, 1, 2].map(|k| {
                    (w * f64::from(a[k]) + u * f64::from(b[k]) + v * f64::from(c[k])) as f32
                }),
            );
        }
    }
    out
}

fn assert_positions(model: &PointModel, expected: &[[f32; 3]]) {
    assert_eq!(model.len(), expected.len());
    for (point, want) in model.points.iter().zip(expected) {
        for k in 0..3 {
            assert!(
                (point.position[k] - want[k]).abs() <= 1e-5,
                "{:?} vs {want:?}",
                point.position
            );
        }
    }
}

#[test]
fn a_triangle_is_sampled_on_its_barycentric_grid_with_its_unit_normal() {
    // Off the origin, with edges 3, 2 and sqrt(13) = 3.61: spacing 1 gives 4 subdivisions.
    let (a, b, c) = ([1.0, 1.0, 0.5], [4.0, 1.0, 0.5], [1.0, 3.0, 0.5]);
    let model = PointModel::from_triangles(&[a, b, c], &[[0, 1, 2]], 1.0, 100);
    assert_positions(&model, &grid(a, b, c, 4));
    // Counter-clockwise seen from +z: the normal is +z, normalized (the cross product is 6 long).
    assert!(model.points.iter().all(|p| p.normal == [0.0, 0.0, 1.0]));

    // Each vertex order puts the longest edge in a different place of the edge formula.
    let vertices = [a, b, c];
    for order in [[1_u32, 2, 0], [2, 0, 1]] {
        let [p, q, r] = order.map(|k| vertices[k as usize]);
        let model = PointModel::from_triangles(&vertices, &[order], 1.0, 100);
        assert_positions(&model, &grid(p, q, r, 4));
    }
    // Clockwise order flips the normal.
    let flipped = PointModel::from_triangles(&vertices, &[[0, 2, 1]], 1.0, 100);
    assert!(flipped.points.iter().all(|p| p.normal == [0.0, 0.0, -1.0]));
}

#[test]
fn the_spacing_sets_the_subdivisions_and_invalid_spacings_use_one_centimetre() {
    let (a, b, c) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    let vertices = [a, b, c];
    // Longest edge sqrt(2): spacing 0.5 gives ceil(2.83) = 3 subdivisions.
    let model = PointModel::from_triangles(&vertices, &[[0, 1, 2]], 0.5, 1_000);
    assert_positions(&model, &grid(a, b, c, 3));
    // A spacing longer than every edge still samples the three corners.
    let model = PointModel::from_triangles(&vertices, &[[0, 1, 2]], 10.0, 1_000);
    assert_positions(&model, &grid(a, b, c, 1));

    // The fallback 0.01 gives ceil(141.4) = 142 subdivisions: (143 * 144) / 2 points, within
    // the subdivision cap sqrt(2 * 1e6) = 1414 for a budget of a million points.
    for spacing in [0.01, 0.0, -0.5, f32::NAN, f32::INFINITY] {
        let model = PointModel::from_triangles(&vertices, &[[0, 1, 2]], spacing, 1_000_000);
        assert_eq!(model.len(), 143 * 144 / 2, "spacing {spacing}");
    }
}

#[test]
fn the_budget_caps_the_subdivisions_and_the_point_count() {
    let (a, b, c) = ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    let vertices = [a, b, c];
    // A budget of 50 caps the subdivisions at sqrt(100) = 10: the first 50 points of the
    // 10-subdivision grid (11 + 10 + 9 + 8 + 7 = 45, then 5 of the next row).
    let model = PointModel::from_triangles(&vertices, &[[0, 1, 2]], 1e-3, 50);
    assert_positions(&model, &grid(a, b, c, 10)[..50]);
    // A budget of 1 caps them at 1 and keeps only the first corner.
    let model = PointModel::from_triangles(&vertices, &[[0, 1, 2]], 1e-3, 1);
    assert_positions(&model, &[a]);
    // A budget of 0 gives an empty model.
    assert!(PointModel::from_triangles(&vertices, &[[0, 1, 2]], 1e-3, 0).is_empty());
}

#[test]
fn sampling_stops_exactly_at_the_budget_across_triangles_and_submeshes() {
    let vertices = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let first = TaggedSubmesh {
        vertices: &vertices,
        indices: &[[0, 1, 2], [0, 1, 3]],
        tag: 7,
    };
    let second = TaggedSubmesh {
        vertices: &vertices,
        indices: &[[0, 2, 3], [1, 2, 3]],
        tag: 11,
    };
    // Spacing 0.5: 3 subdivisions and 10 points per triangle.
    let all = PointModel::from_tagged_submeshes(&[first, second], 0.5, 1_000);
    assert_eq!(all.len(), 40);
    let tags: Vec<u32> = all.points.iter().map(|p| p.tag).collect();
    assert_eq!(tags, [[7; 20], [11; 20]].concat());
    assert_positions(
        &PointModel {
            points: all.points[30..].to_vec(),
        },
        &grid(vertices[1], vertices[2], vertices[3], 3),
    );

    // Budgets that end inside the first triangle, between triangles, inside the second
    // submesh, and exactly at the end. From a budget of 5 on, the subdivision cap
    // sqrt(2 * budget) is at least 3 and does not change the grid.
    for budget in [5, 10, 15, 20, 21, 33, 40] {
        let model = PointModel::from_tagged_submeshes(&[first, second], 0.5, budget);
        assert_eq!(
            model,
            PointModel {
                points: all.points[..budget].to_vec()
            }
        );
    }
}

#[test]
fn unusable_triangles_are_skipped() {
    let big = 1e15_f32;
    let larger = big.next_up();
    let vertices = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [2.0, 0.0, 0.0], // collinear with 0 and 1
        [f32::NAN, 0.0, 0.0],
        [0.0, larger, 0.0],
        [0.0, big, 0.0],
        [-big, -big, 0.0],
        [big, -big, 0.0],
    ];
    let valid = PointModel::from_triangles(&vertices, &[[0, 1, 2]], 10.0, 100);
    assert_eq!(valid.len(), 3);
    let skipped = [
        [0, 1, 9], // index equal to the vertex count
        [0, 9, 1],
        [9, 0, 1],
        [0, 1, 3], // zero area
        [0, 1, 4], // NaN vertex
        [4, 0, 1],
        [0, 5, 1], // coordinate above 1e15
        [7, 8, 6], // finite corners whose cross product overflows to infinity
    ];
    for triangle in skipped {
        let model = PointModel::from_triangles(&vertices, &[triangle, [0, 1, 2]], 10.0, 100);
        assert_eq!(model, valid, "triangle {triangle:?}");
    }
    // A corner at exactly 1e15 is accepted.
    let edge = PointModel::from_triangles(&vertices, &[[0, 1, 6]], 10.0, 100);
    assert!(!edge.is_empty());
    assert_eq!(edge.points[0].position, [0.0, 0.0, 0.0]);
}
