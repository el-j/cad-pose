//! Exact-value tests for the camera model, edge visibility, pose smoothing and the distance
//! field. Each expected number is derived by hand from the formula in the documentation.
#![allow(clippy::unwrap_used, clippy::float_cmp)]

use cad_pose::distance_transform::downsample_2x;
use cad_pose::{
    DistanceFieldWorkspace, EdgeConfig, EdgeModel, EdgePoint, PinholeIntrinsics, Pose6D,
    PoseSmoother, TaggedSubmesh,
};
use nalgebra::{UnitQuaternion, Vector3};

fn near(a: f32, b: f32, tolerance: f32) -> bool {
    (a - b).abs() <= tolerance
}

fn k(k1: f32, k2: f32) -> PinholeIntrinsics {
    PinholeIntrinsics {
        k1,
        k2,
        ..PinholeIntrinsics::new(500.0, 400.0, 320.0, 240.0, 640, 480)
    }
}

#[test]
fn projection_matches_the_pinhole_and_radial_distortion_formulas() {
    let plain = k(0.0, 0.0);
    let uv = plain.project([0.1, -0.2, 2.0]).unwrap();
    assert!(near(uv[0], 500.0 * 0.05 + 320.0, 1e-4) && near(uv[1], 400.0 * -0.1 + 240.0, 1e-4));

    // Distorted: x = 0.05, y = -0.1, r2 = 0.0125, radial = 1 + k1 r2 + k2 r2^2.
    let (k1, k2) = (0.1_f32, 0.01_f32);
    let radial = 1.0 + k1 * 0.0125 + k2 * 0.0125 * 0.0125;
    let uv = k(k1, k2).project([0.1, -0.2, 2.0]).unwrap();
    assert!(near(uv[0], 500.0 * 0.05 * radial + 320.0, 1e-4), "{uv:?}");
    assert!(near(uv[1], 400.0 * -0.1 * radial + 240.0, 1e-4), "{uv:?}");
    // k2 alone and k1 alone each distort (neither is ignored).
    let only_k2 = k(0.0, 0.5).project([0.3, 0.0, 1.0]).unwrap();
    assert!(near(
        only_k2[0],
        500.0 * 0.3 * (1.0 + 0.5 * 0.09 * 0.09) + 320.0,
        1e-3
    ));
    let only_k1 = k(0.5, 0.0).project([0.3, 0.0, 1.0]).unwrap();
    assert!(near(
        only_k1[0],
        500.0 * 0.3 * (1.0 + 0.5 * 0.09) + 320.0,
        1e-3
    ));

    // Depth limits: at or behind 1e-6 is rejected, non-finite anything is rejected.
    assert!(plain.project([0.0, 0.0, 1.0e-6]).is_none());
    assert!(plain.project([0.0, 0.0, 2.0e-6]).is_some());
    assert!(plain.project([0.0, 0.0, 0.0]).is_none());
    assert!(plain.project([0.0, 0.0, -1.0]).is_none());
    assert!(plain.project([f32::NAN, 0.0, 1.0]).is_none());
    assert!(plain.project([0.0, f32::INFINITY, 1.0]).is_none());
    assert!(plain.project([0.0, 0.0, f32::NAN]).is_none());
    assert!(plain.project([0.0, 0.0, f32::INFINITY]).is_none());
    assert!(
        plain.project([1.0e37, 0.0, 1.0e-5]).is_none(),
        "overflowing pixel"
    );
    assert!(
        PinholeIntrinsics::new(0.0, 1.0, 0.0, 0.0, 1, 1)
            .project([0.0, 0.0, 1.0])
            .is_none()
    );
}

#[test]
fn unprojection_inverts_projection_with_and_without_distortion() {
    let plain = k(0.0, 0.0);
    let ray = plain.unproject([420.0, 200.0]);
    assert_eq!(ray, [0.2, -0.1, 1.0]);
    for (k1, k2) in [
        (0.0, 0.0),
        (0.12, 0.0),
        (0.0, 0.05),
        (-0.15, 0.02),
        (0.2, -0.03),
        (-0.25, 0.0),
    ] {
        let camera = k(k1, k2);
        for point in [
            [0.05, -0.04, 1.0],
            [0.4, 0.1, 1.0],
            [-0.5, 0.3, 1.0],
            [0.0, 0.6, 1.0],
            [0.7, 0.0, 1.0],
        ] {
            let pixel = camera.project(point).unwrap();
            let ray = camera.unproject(pixel);
            assert!(
                near(ray[0], point[0], 2e-4) && near(ray[1], point[1], 2e-4),
                "k=({k1},{k2}) {point:?} -> {ray:?}"
            );
            assert_eq!(ray[2], 1.0);
        }
    }
    // The principal point (zero radius) is the optical axis and is never perturbed.
    assert_eq!(k(0.3, 0.1).unproject([320.0, 240.0]), [0.0, 0.0, 1.0]);
    // Invalid intrinsics or non-finite pixels give NaN rays, never a misleading finite one.
    for ray in [
        PinholeIntrinsics::new(0.0, 1.0, 0.0, 0.0, 1, 1).unproject([1.0, 1.0]),
        plain.unproject([f32::NAN, 1.0]),
        plain.unproject([1.0, f32::INFINITY]),
    ] {
        assert!(ray.iter().all(|v| v.is_nan()), "{ray:?}");
    }
    // A stronger distortion still converges to something finite and in front of the axis.
    let strong = k(0.8, 0.3);
    let ray = strong.unproject([600.0, 400.0]);
    assert!(ray.iter().all(|v| v.is_finite()));
    assert!(ray[0] > 0.0 && ray[1] > 0.0);
}

#[test]
fn intrinsics_constructors_and_scaling_are_exact() {
    assert!(k(0.0, 0.0).is_valid());
    for broken in [
        PinholeIntrinsics {
            fx: 0.0,
            ..k(0.0, 0.0)
        },
        PinholeIntrinsics {
            fy: -1.0,
            ..k(0.0, 0.0)
        },
        PinholeIntrinsics {
            fx: f32::NAN,
            ..k(0.0, 0.0)
        },
        PinholeIntrinsics {
            fy: f32::INFINITY,
            ..k(0.0, 0.0)
        },
        PinholeIntrinsics {
            cx: f32::NAN,
            ..k(0.0, 0.0)
        },
        PinholeIntrinsics {
            cy: f32::INFINITY,
            ..k(0.0, 0.0)
        },
        PinholeIntrinsics {
            width: 0,
            ..k(0.0, 0.0)
        },
        PinholeIntrinsics {
            height: 0,
            ..k(0.0, 0.0)
        },
        PinholeIntrinsics {
            k1: f32::NAN,
            ..k(0.0, 0.0)
        },
        PinholeIntrinsics {
            k2: f32::INFINITY,
            ..k(0.0, 0.0)
        },
    ] {
        assert!(!broken.is_valid(), "{broken:?}");
    }
    let fov = PinholeIntrinsics::from_fov_y(std::f32::consts::FRAC_PI_2, 800, 600);
    assert!(near(fov.fy, 300.0, 1e-3) && near(fov.fx, 300.0, 1e-3));
    assert_eq!((fov.cx, fov.cy), (400.0, 300.0));
    assert_eq!(
        (fov.width, fov.height, fov.k1, fov.k2),
        (800, 600, 0.0, 0.0)
    );
    let half = k(0.1, 0.2).scaled(320, 120);
    assert_eq!(
        (half.fx, half.fy, half.cx, half.cy),
        (250.0, 100.0, 160.0, 60.0)
    );
    assert_eq!(
        (half.width, half.height, half.k1, half.k2),
        (320, 120, 0.1, 0.2)
    );
    // A zero-sized source never divides by zero.
    let zero = PinholeIntrinsics {
        width: 0,
        height: 0,
        ..k(0.0, 0.0)
    }
    .scaled(10, 10);
    assert!(zero.fx.is_finite() && zero.fy.is_finite());
}

fn edge(pos: [f32; 3], normal_a: [f32; 3], normal_b: Option<[f32; 3]>) -> EdgePoint {
    EdgePoint {
        pos,
        dir: [1.0, 0.0, 0.0],
        normal_a,
        normal_b,
        tag: 0,
    }
}

#[test]
fn edge_visibility_uses_both_adjacent_faces_and_a_strict_comparison() {
    let p = [1.0, 2.0, 3.0];
    // Boundary edge (one face): always visible, even from behind the face.
    assert!(edge(p, [1.0, 0.0, 0.0], None).is_facing_camera([0.0, 2.0, 3.0]));
    // Two faces: visible when either one faces the camera.
    let both = edge(p, [-0.3, -0.5, -0.7], Some([0.1, 0.2, 0.3]));
    assert!(
        both.is_facing_camera([3.0, 5.0, 8.0]),
        "face b: 0.2 + 0.6 + 1.5 > 0"
    );
    let a_only = edge(p, [0.3, 0.5, 0.7], Some([-0.1, -0.2, -0.3]));
    assert!(
        a_only.is_facing_camera([3.0, 5.0, 8.0]),
        "face a: 0.6 + 1.5 + 3.5 > 0"
    );
    let neither = edge(p, [-0.3, -0.5, -0.7], Some([0.1, 0.2, -0.5]));
    assert!(
        !neither.is_facing_camera([3.0, 5.0, 8.0]),
        "0.2 + 0.6 - 2.5 < 0 and a < 0"
    );
    // The vector runs from the point to the camera (not the reverse).
    let one_face_forward = edge(p, [0.0, 0.0, 1.0], Some([0.0, 0.0, 1.0]));
    assert!(one_face_forward.is_facing_camera([1.0, 2.0, 4.0]));
    assert!(!one_face_forward.is_facing_camera([1.0, 2.0, 2.0]));
    // Exactly edge-on (dot product 0) is not facing.
    assert!(!one_face_forward.is_facing_camera([9.0, 9.0, 3.0]));
    let second_face_edge_on = edge(p, [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]));
    assert!(!second_face_edge_on.is_facing_camera([1.0, 5.0, 2.0]));
    assert!(second_face_edge_on.is_facing_camera([2.0, 5.0, 2.0]));
}

#[test]
fn edge_sampling_places_midpoints_on_boundaries_and_creases_with_exact_counts() {
    let triangle = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
    let config = EdgeConfig {
        sample_spacing: 0.01,
        ..EdgeConfig::default()
    };
    let model = EdgeModel::from_triangles(&triangle, &[[0, 1, 2]], config);
    // Edges (0,1), (0,2), (1,2) of lengths 0.1, 0.1, 0.1414 take ceil(len / 0.01) = 10, 10, 15
    // midpoint samples.
    assert_eq!(model.len(), 35);
    assert!(!model.is_empty());
    for (i, point) in model.points[..10].iter().enumerate() {
        assert!(
            near(point.pos[0], 0.005 + 0.01 * i as f32, 1e-6),
            "{:?}",
            point.pos
        );
        assert_eq!((point.pos[1], point.pos[2]), (0.0, 0.0));
        assert_eq!(point.dir, [1.0, 0.0, 0.0]);
        assert_eq!(point.normal_a, [0.0, 0.0, 1.0]);
        assert_eq!(point.normal_b, None);
    }
    assert!(near(model.points[10].pos[1], 0.005, 1e-6));
    let diagonal = &model.points[20];
    assert!(near(
        diagonal.dir[0],
        -std::f32::consts::FRAC_1_SQRT_2,
        1e-6
    ));
    assert!(near(diagonal.dir[1], std::f32::consts::FRAC_1_SQRT_2, 1e-6));
    // Without boundaries a single triangle has no edges at all.
    let no_boundary = EdgeConfig {
        include_boundaries: false,
        ..config
    };
    assert!(EdgeModel::from_triangles(&triangle, &[[0, 1, 2]], no_boundary).is_empty());

    // A 90 degree fold: the shared edge is a crease only when the threshold is below 90 degrees.
    let fold = [
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        [0.0, 0.0, 0.1],
    ];
    let indices = [[0, 1, 2], [0, 3, 1]];
    let only_creases = |angle: f32| {
        EdgeModel::from_triangles(
            &fold,
            &indices,
            EdgeConfig {
                crease_angle_deg: angle,
                include_boundaries: false,
                ..config
            },
        )
    };
    let sharp = only_creases(89.0);
    assert_eq!(sharp.len(), 10);
    assert!(sharp.points.iter().all(|p| p.normal_b.is_some()));
    assert!(only_creases(91.0).is_empty());
    assert!(
        only_creases(f32::NAN).len() <= 10,
        "NaN falls back to the default angle"
    );
    // The two normals of the crease are the two face normals.
    let (na, nb) = (sharp.points[0].normal_a, sharp.points[0].normal_b.unwrap());
    assert!(near(
        na[0] * nb[0] + na[1] * nb[1] + na[2] * nb[2],
        0.0,
        1e-6
    ));

    // Tags are copied per submesh; degenerate and out-of-range triangles are skipped.
    let tagged = EdgeModel::from_tagged_submeshes(
        &[
            TaggedSubmesh {
                vertices: &triangle,
                indices: &[[0, 1, 2]],
                tag: 7,
            },
            TaggedSubmesh {
                vertices: &triangle,
                indices: &[[0, 1, 2]],
                tag: 9,
            },
        ],
        config,
    );
    assert_eq!(tagged.len(), 70);
    assert_eq!(tagged.points.iter().filter(|p| p.tag == 7).count(), 35);
    assert_eq!(tagged.points.iter().filter(|p| p.tag == 9).count(), 35);
    let bad = EdgeModel::from_triangles(&triangle, &[[0, 1, 99], [0, 0, 0], [0, 1, 1]], config);
    assert!(bad.is_empty());

    // Spacing: invalid values fall back to the default; the point budget stretches the spacing and
    // never truncates mid-edge unevenly.
    let default_spacing = EdgeModel::from_triangles(
        &triangle,
        &[[0, 1, 2]],
        EdgeConfig {
            sample_spacing: 0.0,
            ..config
        },
    );
    assert!(default_spacing.len() > 3);
    let budget = EdgeModel::from_triangles(
        &triangle,
        &[[0, 1, 2]],
        EdgeConfig {
            max_points: 12,
            ..config
        },
    );
    assert!(budget.len() <= 12 && budget.len() >= 6, "{}", budget.len());
    assert!(
        EdgeModel::from_triangles(
            &triangle,
            &[[0, 1, 2]],
            EdgeConfig {
                max_points: 0,
                ..config
            }
        )
        .is_empty()
    );
    // Same mesh, same model, every time.
    assert_eq!(
        model,
        EdgeModel::from_triangles(&triangle, &[[0, 1, 2]], config)
    );
}

#[test]
fn smoothing_blends_by_motion_between_the_configured_alphas() {
    let still = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 1.0));
    let mut smoother = PoseSmoother::new(0.2, 0.9, 0.1, 0.5);
    assert_eq!(smoother.current(), None);
    assert_eq!(
        smoother.update(still),
        still,
        "the first measurement passes through"
    );
    assert_eq!(smoother.current(), Some(still));

    // Translation of 0.05 m is half of the 0.1 m motion scale: alpha = 0.2 + 0.7 * 0.5 = 0.55.
    let moved = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.05, 0.0, 1.0));
    let out = smoother.update(moved);
    assert!(
        near(out.translation.x, 0.05 * 0.55, 1e-6),
        "{}",
        out.translation.x
    );
    // Rotation motion is judged on its own scale: 0.25 rad is half of 0.5 rad.
    let mut smoother = PoseSmoother::new(0.2, 0.9, 0.1, 0.5);
    let _ = smoother.update(still);
    let turned = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.0, 0.0, 0.25),
        still.translation,
    );
    let out = smoother.update(turned);
    assert!(
        near(out.rotation.angle(), 0.25 * 0.55, 1e-4),
        "{}",
        out.rotation.angle()
    );
    // Huge motion saturates at the maximum alpha (0.9); tiny motion stays near the minimum.
    let mut smoother = PoseSmoother::new(0.2, 0.9, 0.1, 0.5);
    let _ = smoother.update(still);
    let far = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(5.0, 0.0, 1.0));
    assert!(near(smoother.update(far).translation.x, 4.5, 1e-4));
    let mut smoother = PoseSmoother::new(0.2, 0.9, 0.1, 0.5);
    let _ = smoother.update(still);
    let tiny = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(1.0e-6, 0.0, 1.0));
    assert!(near(smoother.update(tiny).translation.x, 0.2e-6, 1e-8));

    // Non-finite measurements are ignored and the last good pose is returned.
    let mut smoother = PoseSmoother::default();
    assert_eq!(
        smoother.update(Pose6D::from_parts(
            UnitQuaternion::identity(),
            Vector3::new(f32::NAN, 0.0, 0.0)
        )),
        Pose6D::identity()
    );
    let _ = smoother.update(still);
    let held = smoother.update(Pose6D::from_parts(
        UnitQuaternion::identity(),
        Vector3::new(0.0, f32::INFINITY, 0.0),
    ));
    assert_eq!(held, still);
    smoother.reset();
    assert_eq!(smoother.current(), None);
}

fn step_image(width: usize, height: usize, edge_x: usize, low: u8, high: u8) -> Vec<u8> {
    let mut image = vec![low; width * height];
    for y in 0..height {
        for x in edge_x..width {
            image[y * width + x] = high;
        }
    }
    image
}

#[test]
fn edge_extraction_pins_the_threshold_and_pixel_positions() {
    let (w, h) = (64, 48);
    let image = step_image(w, h, 32, 50, 114);
    let mut ws = DistanceFieldWorkspace::new(w, h);
    // The blurred Sobel response of a 64-level step peaks at exactly 192.
    for threshold in [1, 100, 192] {
        assert_eq!(
            ws.compute_from_gray(&image, w, h, threshold),
            88,
            "threshold {threshold}"
        );
    }
    for threshold in [193, 400] {
        assert_eq!(
            ws.compute_from_gray(&image, w, h, threshold),
            0,
            "threshold {threshold}"
        );
    }
    // Only the two columns either side of the step are edge pixels, in rows 2..h-2.
    assert_eq!(ws.compute_from_gray(&image, w, h, 100), 88);
    let zero_pixels: Vec<usize> = (0..w * h).filter(|&i| ws.distances()[i] == 0.0).collect();
    assert_eq!(zero_pixels.len(), 88);
    assert!(zero_pixels.iter().all(|i| matches!(i % w, 31 | 32)));
    assert!(zero_pixels.iter().all(|i| (2..h - 2).contains(&(i / w))));

    // Distance values: horizontal distance to the nearest edge column.
    assert_eq!(ws.distances()[20 * w + 10], 21.0);
    assert_eq!(ws.distances()[20 * w + 50], 18.0);
    assert_eq!(ws.distances()[20 * w + 30], 1.0);
    // Rows without edges (the border band) take the diagonal distance.
    assert!(near(ws.distances()[31], 2.0, 1e-5));

    // Automatic threshold: mean squared gradient * 2 clamped to [900, 12000] (a step of ~30 grey levels is rejected, ~40 accepted).
    for (low, high, expected) in [(40_u8, 70_u8, 0), (40, 80, 88), (60, 160, 88), (0, 255, 44)] {
        let count = ws.compute_from_gray(&step_image(w, h, 32, low, high), w, h, 0);
        assert_eq!(count, expected, "{low}->{high}");
    }
    // A horizontal step is found as a horizontal band of 2 x (w - 4) pixels.
    let mut horizontal = vec![50_u8; w * h];
    for y in 24..h {
        horizontal[y * w..(y + 1) * w].fill(114);
    }
    assert_eq!(ws.compute_from_gray(&horizontal, w, h, 100), 120);
    // A diagonal step exercises the 45 and 135 degree non-maximum suppression branches.
    for flip in [false, true] {
        let mut diagonal = vec![50_u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let (xx, yy) = if flip { (w - 1 - x, y) } else { (x, y) };
                if xx * 3 > yy * 4 + 40 {
                    diagonal[y * w + x] = 200;
                }
            }
        }
        let count = ws.compute_from_gray(&diagonal, w, h, 100);
        assert!(count > 40, "flip {flip}: {count}");
    }
}

#[test]
fn distance_samples_are_exact_at_pixel_centres_and_bounded_to_the_interior() {
    let (w, h) = (64, 48);
    let image = step_image(w, h, 32, 50, 114);
    let mut ws = DistanceFieldWorkspace::new(w, h);
    ws.compute_from_gray(&image, w, h, 100);

    // Right of the step: distance grows to the right and the gradient points +x.
    let (d, gx, gy) = ws.sample_dist_and_grad(37.5, 20.5).unwrap();
    assert_eq!((d, gx, gy), (5.0, 1.0, 0.0));
    let (d, gx, gy) = ws.sample_dist_and_grad(20.5, 20.5).unwrap();
    assert_eq!((d, gx, gy), (11.0, -1.0, 0.0));
    // On an edge pixel the distance and gradient are exactly zero.
    assert_eq!(ws.sample_dist_and_grad(32.5, 20.5), Some((0.0, 0.0, 0.0)));
    // At a pixel centre the sample equals the stored distance; elsewhere the gradient is a unit
    // vector and the distance is the true Euclidean distance to the nearest edge-pixel centre.
    for (x, y) in [(5, 5), (10, 12), (28, 30), (45, 8), (55, 40), (20, 41)] {
        let (d, gx, gy) = ws
            .sample_dist_and_grad(x as f32 + 0.5, y as f32 + 0.5)
            .unwrap();
        assert!(near(d, ws.distances()[y * w + x], 1e-4), "({x},{y}) {d}");
        assert!(near((gx * gx + gy * gy).sqrt(), 1.0, 1e-5));
    }
    let (d, gx, gy) = ws.sample_dist_and_grad(10.3, 5.8).unwrap();
    let nearest = (0..w * h)
        .filter(|&i| ws.distances()[i] == 0.0)
        .map(|i| ((i % w) as f32 + 0.5 - 10.3).hypot((i / w) as f32 + 0.5 - 5.8))
        .fold(f32::MAX, f32::min);
    assert!(near(d, nearest, 0.8), "{d} vs {nearest}");
    assert!(near((gx * gx + gy * gy).sqrt(), 1.0, 1e-5));
    assert!(
        gx < 0.0 && gy < 0.0 || gx > -1.0 && gx < 0.0,
        "points away from the edge: {gx} {gy}"
    );

    // Interior bounds: valid for 1.5 <= u < w - 2.5 and 1.5 <= v < h - 2.5.
    let (umax, vmax) = (w as f32 - 2.5, h as f32 - 2.5);
    for (u, v, inside) in [
        (1.49, 20.0, false),
        (1.5, 20.0, true),
        (umax - 0.01, 20.0, true),
        (umax, 20.0, false),
        (20.0, 1.49, false),
        (20.0, 1.5, true),
        (20.0, vmax - 0.01, true),
        (20.0, vmax, false),
        (f32::NAN, 20.0, false),
        (20.0, f32::NAN, false),
        (-5.0, -5.0, false),
        (1.0e9, 1.0e9, false),
    ] {
        assert_eq!(ws.sample_dist_and_grad(u, v).is_some(), inside, "({u},{v})");
    }
    // Workspaces smaller than 4 in either direction never sample.
    for (small_w, small_h) in [(3, 20), (20, 3), (0, 0)] {
        let tiny = DistanceFieldWorkspace::new(small_w, small_h);
        assert!(tiny.sample_dist_and_grad(2.0, 2.0).is_none());
    }
}

#[test]
fn downsampling_averages_blocks_with_floor_and_reports_exact_sizes() {
    let source: Vec<u8> = vec![
        1, 2, 10, 20, 7, //
        3, 5, 30, 40, 7, //
        0, 0, 255, 255, 7, //
        0, 1, 255, 254, 7, //
        9, 9, 9, 9, 9,
    ];
    let mut destination = Vec::new();
    // 5 x 5: odd trailing row/column are ignored; blocks (1,2,3,5)=11>>2=2, (10,20,30,40)=100>>2=25.
    assert_eq!(downsample_2x(&source, 5, 5, &mut destination), (2, 2));
    assert_eq!(&destination[..4], &[2, 25, 0, 254]);
    // A destination that is already larger keeps its length; a smaller one grows.
    let mut big = vec![77_u8; 100];
    assert_eq!(downsample_2x(&source, 5, 5, &mut big), (2, 2));
    assert_eq!(big.len(), 100);
    assert_eq!(&big[..4], &[2, 25, 0, 254]);
    assert_eq!(destination.len(), 4);
    // Exactly the required length is enough; one byte less is not.
    assert_eq!(downsample_2x(&source[..25], 5, 5, &mut destination), (2, 2));
    assert_eq!(downsample_2x(&source[..24], 5, 5, &mut destination), (0, 0));
    assert_eq!(downsample_2x(&[], 0, 0, &mut destination), (0, 0));
    assert_eq!(
        downsample_2x(&source, usize::MAX, 2, &mut destination),
        (0, 0)
    );
    // Maximum values never overflow the 8-bit result.
    let white = vec![255_u8; 16];
    let mut out = Vec::new();
    assert_eq!(downsample_2x(&white, 4, 4, &mut out), (2, 2));
    assert_eq!(out, [255; 4]);
}

fn unit_camera(k1: f32, k2: f32) -> PinholeIntrinsics {
    PinholeIntrinsics {
        k1,
        k2,
        ..PinholeIntrinsics::new(1.0, 1.0, 0.0, 0.0, 1, 1)
    }
}

#[test]
fn unprojection_newton_reaches_float_precision_under_strong_distortion() {
    // A unit focal length and a zero principal point make pixels equal normalized coordinates, so
    // the round trip has no pixel quantisation. Under mild distortion a wrong Newton derivative (or
    // a plain fixed-point step) still lands within 1e-4 after eight iterations; under these strong
    // coefficients only the exact derivative reaches the root to float precision.
    for (k1, k2, point) in [
        (0.3_f32, 0.1_f32, [0.9_f32, 0.27, 1.0]),
        (0.8, 0.3, [0.6, 0.18, 1.0]),
    ] {
        let camera = unit_camera(k1, k2);
        let pixel = camera.project(point).unwrap();
        let ray = camera.unproject(pixel);
        assert!(
            near(ray[0], point[0], 1e-6) && near(ray[1], point[1], 1e-6),
            "k=({k1},{k2}) {point:?} -> {ray:?}"
        );
    }
}

#[test]
fn unprojection_skips_the_correction_on_the_axis_and_where_newton_cannot_step() {
    // A distorted radius of exactly 1e-9 counts as the optical axis: no correction, even with a
    // k1 so large that k1 r^2 = 0.01 would otherwise shrink the ray by about one percent.
    let huge = unit_camera(1.0e16, 0.0);
    assert_eq!(huge.unproject([1.0e-9, 0.0]), [1.0e-9, 0.0, 1.0]);
    let above = f32::from_bits(1.0e-9_f32.to_bits() + 1);
    let corrected = huge.unproject([above, 0.0]);
    assert!(
        corrected[0] < above * 0.995 && corrected[0] > above * 0.98,
        "{corrected:?}"
    );
    // k1 = -2, k2 = 1: the forward curve r (1 - 2 r^2 + r^4) is flat at r = 1/sqrt(5), so the Newton
    // derivative there is (almost) zero. The ray comes back uncorrected rather than thrown far away.
    let flat = unit_camera(-2.0, 1.0);
    for bits in [0x3ee4_f92d_u32, 0x3ee4_f92e] {
        let x = f32::from_bits(bits);
        assert_eq!(flat.unproject([x, 0.0]), [x, 0.0, 1.0], "{bits:#x}");
    }
    // k1 = -1 folds back at r = 1/sqrt(3) (largest distorted radius 0.385), so a distorted radius
    // of 4 has no inverse. Newton ends on a negative radius, which is not applied: a mirrored ray
    // through the opposite side of the image would be worse than the uncorrected one.
    let barrel = unit_camera(-1.0, 0.0);
    assert_eq!(barrel.unproject([4.0, 0.0]), [4.0, 0.0, 1.0]);
}

#[test]
fn edge_sampling_counts_are_exact_for_default_spacing_budgets_and_tiny_edges() {
    // Away from the origin, so `|b - a|` and `|b + a|` differ for every edge. The legs are
    // 0.125 long and the hypotenuse 0.1768: ceil(12.5) + ceil(12.5) + ceil(17.68) = 44 samples.
    let triangle = [[1.0, 1.0, 0.0], [1.125, 1.0, 0.0], [1.0, 1.125, 0.0]];
    let config = EdgeConfig {
        sample_spacing: 0.01,
        ..EdgeConfig::default()
    };
    let model = EdgeModel::from_triangles(&triangle, &[[0, 1, 2]], config);
    assert_eq!(model.len(), 44);
    // A zero spacing is invalid and falls back to the 0.01 default (not to "as dense as the
    // budget allows").
    let fallback = EdgeConfig {
        sample_spacing: 0.0,
        ..config
    };
    assert_eq!(
        EdgeModel::from_triangles(&triangle, &[[0, 1, 2]], fallback),
        model
    );
    // A 12-point budget stretches the spacing to the total edge length / 12 = 0.4268 / 12, which
    // gives 4 + 4 + 5 samples; the budget then stops at exactly 12.
    let budget = EdgeModel::from_triangles(
        &triangle,
        &[[0, 1, 2]],
        EdgeConfig {
            max_points: 12,
            ..config
        },
    );
    assert_eq!(budget.len(), 12);
    for (i, point) in budget.points[..4].iter().enumerate() {
        let expected = 1.0 + 0.125 * (i as f32 + 0.5) / 4.0;
        assert!(near(point.pos[0], expected, 1e-6), "{:?}", budget.points);
        assert_eq!(point.pos[1], 1.0);
    }

    // Triangles with any one index out of range are skipped (never indexed).
    for bad in [[99, 1, 2], [0, 99, 2], [0, 1, 99]] {
        assert!(EdgeModel::from_triangles(&triangle, &[bad], config).is_empty());
    }

    // An edge exactly 1e-6 long is dropped (the rule is `> 1e-6`); the triangle's two other
    // edges still give samples, all of them off the x axis.
    let sliver = [[0.0, 0.0, 0.0], [1.0e-6, 0.0, 0.0], [0.0, 0.01, 0.0]];
    let thin = EdgeModel::from_triangles(&sliver, &[[0, 1, 2]], config);
    assert!(!thin.is_empty());
    assert!(
        thin.points.iter().all(|p| p.pos[1] > 0.0),
        "{:?}",
        thin.points
    );
}

#[test]
fn edge_visibility_uses_every_component_of_the_view_vector() {
    // Each case isolates one coordinate: the other face never faces the camera, so the answer
    // depends on a single product of the dot product.
    let away = Some([0.0, 0.0, -1.0]);
    let p = [1.0, 2.0, 3.0];
    // y: the camera is below the point (vy = 1 - 2 = -1), so an upward face is turned away.
    let up = edge(p, [0.0, 1.0, 0.0], away);
    assert!(!up.is_facing_camera([1.0, 1.0, 3.0]));
    assert!(up.is_facing_camera([1.0, 3.0, 3.0]));
    // z alone decides for face a: 0 * vx + 0 * vy + 1 * vz with vz = 1.
    let front = edge(p, [0.0, 0.0, 1.0], Some([1.0, 0.0, 0.0]));
    assert!(front.is_facing_camera([0.0, 2.0, 4.0]));
    // Face b sums x and y: 1 * (2 - 1) + 1 * (1 - 2) = 0 is edge-on (not facing); with vy = 0 it
    // faces the camera.
    let b = edge(p, [0.0, 0.0, -1.0], Some([1.0, 1.0, 0.0]));
    assert!(!b.is_facing_camera([2.0, 1.0, 3.0]));
    assert!(b.is_facing_camera([2.0, 2.0, 3.0]));
}

/// Edge pixels (distance exactly zero) in row-major order as `(x, y)`.
fn edge_pixels(ws: &DistanceFieldWorkspace) -> Vec<(usize, usize)> {
    let w = ws.width();
    (0..w * ws.height())
        .filter(|&i| ws.distances()[i] == 0.0)
        .map(|i| (i % w, i / w))
        .collect()
}

#[test]
fn automatic_threshold_is_twice_the_mean_over_pixels_with_any_gradient() {
    // A 20-level step on a background with a faint 1-level stripe every third column. The stripes
    // give many pixels a small nonzero gradient, so twice the mean over *those* pixels stays far
    // below the step's crest and both step columns are edges. Averaging over a wrong pixel count,
    // or multiplying instead of dividing, lands on the 12000 clamp and loses the step.
    let (w, h) = (24, 12);
    let image: Vec<u8> = (0..w * h)
        .map(|i| {
            let x = i % w;
            100 + if x >= 12 { 20 } else { 0 } + u8::from(x % 3 == 0)
        })
        .collect();
    let mut ws = DistanceFieldWorkspace::new(w, h);
    assert_eq!(ws.compute_from_gray(&image, w, h, 0), 16);
    let expected: Vec<(usize, usize)> = (2..10).flat_map(|y| [(11, y), (12, y)]).collect();
    assert_eq!(edge_pixels(&ws), expected);
    // The crest's squared magnitude lies in [60^2, 61^2): far below the 12000 ceiling.
    assert_eq!(ws.compute_from_gray(&image, w, h, 60), 16);
    assert_eq!(ws.compute_from_gray(&image, w, h, 61), 0);
}

#[test]
fn non_maximum_suppression_puts_the_12_to_5_slope_in_the_diagonal_bin() {
    // A linear ramp keeps the blurred Sobel gradient exactly (8 a, 8 b); with a : b = 12 : 5 it
    // lies exactly on tan(22.5 deg) ~ 5/12, which the detector assigns to the diagonal bin (the
    // horizontal and vertical bins are strict). One dark or bright pixel makes the neighbours'
    // magnitudes differ, so the bin choice decides which pixels survive suppression.
    let (w, h) = (8, 8);
    let mut ws = DistanceFieldWorkspace::new(w, h);

    let mut mostly_horizontal: Vec<u8> = (0..w * h)
        .map(|i| (12 * (i % w) + 5 * (i / w)) as u8)
        .collect();
    mostly_horizontal[w + 3] = 0;
    ws.compute_from_gray(&mostly_horizontal, w, h, 1);
    assert_eq!(
        edge_pixels(&ws),
        [
            (3, 2),
            (4, 2),
            (3, 3),
            (2, 4),
            (3, 4),
            (2, 5),
            (3, 5),
            (4, 5),
            (5, 5)
        ]
    );

    let mut mostly_vertical: Vec<u8> = (0..w * h)
        .map(|i| (5 * (i % w) + 12 * (i / w)) as u8)
        .collect();
    mostly_vertical[2 * w + 5] = 255;
    mostly_vertical[4 * w] = 0;
    ws.compute_from_gray(&mostly_vertical, w, h, 1);
    assert_eq!(
        edge_pixels(&ws),
        [
            (3, 2),
            (4, 2),
            (2, 3),
            (3, 3),
            (4, 3),
            (2, 4),
            (4, 5),
            (5, 5)
        ]
    );
}
