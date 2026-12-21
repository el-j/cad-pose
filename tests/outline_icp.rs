//! Outline-aware Edge-ICP: the silhouette of a smooth part pulls on the pose.
//!
//! The fixture is a convex rounded box: a bar along X whose cross-section is a rounded square,
//! closed by rounded ends. Its only crease is a straight ridge along the top, so the
//! [`EdgeModel`] is a line of points, which cannot fix a shift along that line. The outline of
//! the rounded body can. The image is rendered by filling the shaded triangles of the mesh (far
//! to near), so it has a real outline and a visible ridge, nothing else.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use cad_pose::{
    AlignerWorkspace, ContourConfig, ContourModel, EdgeConfig, EdgeModel, IcpConfig,
    PinholeIntrinsics, Pose6D, PoseError, RefinedPose, refine_edge_icp_with_config,
    refine_edge_icp_with_contour,
};
use nalgebra::{UnitQuaternion, Vector3};

const W: usize = 640;
const H: usize = 480;

fn camera() -> PinholeIntrinsics {
    PinholeIntrinsics::new(800.0, 800.0, 320.0, 240.0, W as u32, H as u32)
}

/// Half-width (Y), half-height (Z) and corner radius of the cross-section, half-length of the
/// straight part along X, and the X radius of each rounded end.
const HALF_Y: f32 = 0.03;
const HALF_Z: f32 = 0.025;
const CORNER: f32 = 0.012;
const HALF_X: f32 = 0.06;
const END: f32 = 0.03;
/// Facets per rounded corner of the cross-section, and rings per rounded end.
const ARC: u32 = 8;
const END_RINGS: u32 = 8;
/// Roof slope of the straight part: its two halves meet at a 2 x 22 = 44 degree ridge, above the
/// 35 degree crease angle.
const ROOF_DEG: f32 = 22.0;
/// The roof slope of end ring `k` of `END_RINGS` is `ROOF_DEG * (1 - k / END_RINGS)^FADE`.
const FADE: i32 = 3;

/// Cross-section in the YZ plane, starting at the top and running through +Y first: a rounded
/// rectangle whose top is a roof sloping down at `roof` radians on both sides of the centre.
fn section(roof: f32) -> Vec<[f32; 2]> {
    let (cy, cz) = (HALF_Y - CORNER, HALF_Z - CORNER);
    let arc = |centre: [f32; 2], from: f32, to: f32| {
        (0..=ARC).map(move |k| {
            // `t` is the angle of the outward normal from +Z towards +Y.
            let t = from + (to - from) * k as f32 / ARC as f32;
            [centre[0] + CORNER * t.sin(), centre[1] + CORNER * t.cos()]
        })
    };
    let half_pi = std::f32::consts::FRAC_PI_2;
    let pi = std::f32::consts::PI;
    let roof_start = [cy + CORNER * roof.sin(), cz + CORNER * roof.cos()];
    let ridge = roof_start[1] + roof_start[0] * roof.tan();
    // Right half (+Y) from the top ridge down to the bottom centre, then the left half back up.
    let mut out = vec![[0.0, ridge]];
    out.extend(arc([cy, cz], roof, half_pi));
    out.extend(arc([cy, -cz], half_pi, pi));
    out.push([0.0, -HALF_Z]);
    let left: Vec<[f32; 2]> = out[1..out.len() - 1]
        .iter()
        .rev()
        .map(|p| [-p[0], p[1]])
        .collect();
    out.extend(left);
    out
}

/// Convex rounded box along X: the straight part carries the roof ridge; each rounded end is a
/// stack of scaled sections, closed at a pole, whose roof flattens out with the cube of the ring
/// position so that no crease reaches into the ends. `ridge == false` gives a flat top all along.
fn rounded_box(ridge: bool) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
    let roof = if ridge { ROOF_DEG.to_radians() } else { 0.0 };
    let seg = section(roof).len() as u32;
    // (x, scale, roof) per ring, from the -X end to the +X end.
    let mut rings: Vec<(f32, f32, f32)> = Vec::new();
    let end_ring = |k: u32| {
        let phi = std::f32::consts::FRAC_PI_2 * k as f32 / END_RINGS as f32;
        let fade = (1.0 - k as f32 / END_RINGS as f32).powi(FADE);
        (HALF_X + END * phi.sin(), phi.cos(), roof * fade)
    };
    for k in (1..END_RINGS).rev() {
        let (x, scale, r) = end_ring(k);
        rings.push((-x, scale, r));
    }
    rings.push((-HALF_X, 1.0, roof));
    rings.push((HALF_X, 1.0, roof));
    for k in 1..END_RINGS {
        rings.push(end_ring(k));
    }
    let mut vertices = Vec::new();
    for &(x, scale, r) in &rings {
        vertices.extend(section(r).iter().map(|p| [x, scale * p[0], scale * p[1]]));
    }
    let ring_count = rings.len() as u32;
    let left_pole = vertices.len() as u32;
    vertices.push([-HALF_X - END, 0.0, 0.0]);
    let right_pole = left_pole + 1;
    vertices.push([HALF_X + END, 0.0, 0.0]);
    let mut indices = Vec::new();
    for r in 0..ring_count - 1 {
        for j in 0..seg {
            let a = r * seg + j;
            let b = r * seg + (j + 1) % seg;
            let c = (r + 1) * seg + j;
            let d = (r + 1) * seg + (j + 1) % seg;
            indices.push([a, c, b]);
            indices.push([b, c, d]);
        }
    }
    let last = (ring_count - 1) * seg;
    for j in 0..seg {
        let b = (j + 1) % seg;
        indices.push([left_pole, j, b]);
        indices.push([right_pole, last + b, last + j]);
    }
    (vertices, indices)
}

fn normal(v: &[[f32; 3]], t: [u32; 3]) -> Vector3<f32> {
    let p = |i: u32| Vector3::from(v[i as usize]);
    (p(t[1]) - p(t[0])).cross(&(p(t[2]) - p(t[0]))).normalize()
}

/// Fills every front-facing triangle, far to near, with a Lambert shade on a dark background.
fn render(vertices: &[[f32; 3]], indices: &[[u32; 3]], pose: &Pose6D) -> Vec<u8> {
    let camera = camera();
    // Light fixed to the object, from the -Y side, so the two halves of the roof differ.
    let light = Vector3::new(0.2, -0.8, 0.55).normalize();
    let mut tris: Vec<(f32, [[f32; 2]; 3], u8)> = Vec::new();
    for &t in indices {
        let pc: Vec<[f32; 3]> = t
            .iter()
            .map(|&i| pose.transform_point(vertices[i as usize]))
            .collect();
        let n_cam = Vector3::from(pose.transform_vector(normal(vertices, t).into()));
        let centre = (Vector3::from(pc[0]) + Vector3::from(pc[1]) + Vector3::from(pc[2])) / 3.0;
        if n_cam.dot(&centre) >= 0.0 {
            continue;
        }
        let uv = [
            camera.project(pc[0]).unwrap(),
            camera.project(pc[1]).unwrap(),
            camera.project(pc[2]).unwrap(),
        ];
        let lambert = normal(vertices, t).dot(&light).max(0.0);
        tris.push((centre.z, uv, (90.0 + 70.0 * lambert) as u8));
    }
    tris.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut image = vec![20_u8; W * H];
    for (_, uv, shade) in tris {
        let lo = |k: usize| {
            uv.iter()
                .map(|q| q[k])
                .fold(f32::INFINITY, f32::min)
                .max(0.0) as usize
        };
        let hi = |k: usize, n: usize| {
            (uv.iter().map(|q| q[k]).fold(0.0, f32::max).ceil() as usize).min(n)
        };
        for y in lo(1)..hi(1, H) {
            for x in lo(0)..hi(0, W) {
                let p = [x as f32 + 0.5, y as f32 + 0.5];
                let side = |a: [f32; 2], b: [f32; 2]| {
                    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
                };
                let d = [side(uv[0], uv[1]), side(uv[1], uv[2]), side(uv[2], uv[0])];
                if d.iter().all(|v| *v >= 0.0) || d.iter().all(|v| *v <= 0.0) {
                    image[y * W + x] = shade;
                }
            }
        }
    }
    image
}

/// Truth pose: the camera looks down on the roof at an angle, from 0.3 m.
fn truth() -> Pose6D {
    Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(std::f32::consts::PI - 0.9, 0.5, 0.35),
        Vector3::new(0.01, -0.005, 0.3),
    )
}

/// 2 mm sample spacing for both models.
fn models(ridge: bool) -> (EdgeModel, ContourModel) {
    let (vertices, indices) = rounded_box(ridge);
    let edges = EdgeModel::from_triangles(
        &vertices,
        &indices,
        EdgeConfig {
            sample_spacing: 0.002,
            ..EdgeConfig::default()
        },
    );
    let contour = ContourModel::from_triangles(
        &vertices,
        &indices,
        ContourConfig {
            sample_spacing: 0.002,
            ..ContourConfig::default()
        },
    );
    (edges, contour)
}

/// The truth pose shifted by 6 mm along the ridge and turned by 0.05 rad about `axis` (camera
/// frame).
fn start(axis: [f32; 3]) -> Pose6D {
    let truth = truth();
    let along_ridge = truth.transform_vector([0.006, 0.0, 0.0]);
    Pose6D::from_parts(
        UnitQuaternion::from_axis_angle(&nalgebra::Unit::new_normalize(Vector3::from(axis)), 0.05)
            * truth.rotation,
        truth.translation + Vector3::from(along_ridge),
    )
}

const AXES: [[f32; 3]; 6] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.6, 0.0, 0.8],
    [-0.48, 0.6, 0.64],
    [0.0, -0.6, 0.8],
];

fn with_contour(
    edges: &EdgeModel,
    contour: &ContourModel,
    image: &[u8],
    start: Pose6D,
    config: &IcpConfig,
) -> Result<RefinedPose, PoseError> {
    let mut workspace = AlignerWorkspace::new(W, H);
    refine_edge_icp_with_contour(
        edges,
        contour,
        image,
        W,
        H,
        &camera(),
        start,
        config,
        &mut workspace,
    )
}

fn plain(
    edges: &EdgeModel,
    image: &[u8],
    start: Pose6D,
    config: &IcpConfig,
) -> Result<RefinedPose, PoseError> {
    let mut workspace = AlignerWorkspace::new(W, H);
    refine_edge_icp_with_config(edges, image, W, H, &camera(), start, config, &mut workspace)
}

#[test]
fn fixture_has_a_single_straight_ridge_and_outward_faces() {
    let (vertices, indices) = rounded_box(true);
    for &t in &indices {
        let centre = (Vector3::from(vertices[t[0] as usize])
            + Vector3::from(vertices[t[1] as usize])
            + Vector3::from(vertices[t[2] as usize]))
            / 3.0;
        assert!(normal(&vertices, t).dot(&centre) > 0.0, "inward face {t:?}");
    }
    let (edges, contour) = models(true);
    let ridge_z = section(ROOF_DEG.to_radians())[0][1];
    // 0.12 m of ridge at 2 mm spacing; nothing else is a crease.
    assert_eq!(edges.len(), 60);
    for p in &edges.points {
        assert_eq!(p.pos[1], 0.0);
        assert_eq!(p.pos[2], ridge_z);
        assert!(p.pos[0].abs() < HALF_X, "{:?}", p.pos);
    }
    assert!(!contour.is_empty());
    // Without the roof there is no crease at all.
    let (flat_edges, flat_contour) = models(false);
    assert!(flat_edges.is_empty());
    assert!(!flat_contour.is_empty());
}

#[test]
fn outline_term_recovers_a_pose_that_inner_edges_alone_cannot() {
    let truth = truth();
    let (vertices, indices) = rounded_box(true);
    let image = render(&vertices, &indices, &truth);
    let (edges, contour) = models(true);
    let config = IcpConfig::default();
    for axis in AXES {
        let start = start(axis);
        assert!((start.translation_error(&truth) - 0.006).abs() < 1e-6);
        assert!((start.rotation_error_rad(&truth) - 0.05).abs() < 1e-4);

        let outline = with_contour(&edges, &contour, &image, start, &config).unwrap();
        let t = outline.pose.translation_error(&truth);
        let r = outline.pose.rotation_error_rad(&truth);
        assert!(t < 2e-3, "axis {axis:?}: translation error {t}");
        assert!(r < 2e-2, "axis {axis:?}: rotation error {r}");

        // The ridge alone leaves the shift along itself free.
        let ridge_only = with_contour(&edges, &ContourModel::default(), &image, start, &config)
            .unwrap()
            .pose
            .translation_error(&truth);
        assert!(ridge_only > t, "axis {axis:?}: {ridge_only} <= {t}");
        assert!(
            ridge_only > 2e-3,
            "axis {axis:?}: ridge alone reached {ridge_only}"
        );
    }
}

#[test]
fn a_part_without_creases_is_tracked_by_its_outline_alone() {
    let truth = truth();
    let (vertices, indices) = rounded_box(false);
    let image = render(&vertices, &indices, &truth);
    let (edges, contour) = models(false);
    let config = IcpConfig::default();
    assert_eq!(
        plain(&edges, &image, start(AXES[0]), &config),
        Err(PoseError::EmptyEdgeModel)
    );
    for axis in AXES {
        let refined = with_contour(&edges, &contour, &image, start(axis), &config).unwrap();
        let t = refined.pose.translation_error(&truth);
        assert!(t < 2e-3, "axis {axis:?}: translation error {t}");
        assert!(refined.improved());
    }
}

#[test]
fn empty_contour_equals_the_plain_solver() {
    let truth = truth();
    let (vertices, indices) = rounded_box(true);
    let image = render(&vertices, &indices, &truth);
    let (edges, _) = models(true);
    let empty = ContourModel::default();
    let configs = [
        IcpConfig::default(),
        IcpConfig {
            coarse_iterations: 0,
            ..IcpConfig::default()
        },
        IcpConfig {
            fine_iterations: 3,
            huber_delta_px: 1.5,
            ..IcpConfig::default()
        },
    ];
    for config in &configs {
        for axis in AXES {
            let start = start(axis);
            let reference = plain(&edges, &image, start, config).unwrap();
            let same = with_contour(&edges, &empty, &image, start, config).unwrap();
            // `==` on f32 fields: not a single bit may move.
            assert_eq!(same, reference);
            assert_eq!(
                same.pose.translation.map(f32::to_bits),
                reference.pose.translation.map(f32::to_bits)
            );
            assert_eq!(
                same.pose.rotation.coords.map(f32::to_bits),
                reference.pose.rotation.coords.map(f32::to_bits)
            );
        }
    }
    // Error paths agree as well.
    let blank = vec![90_u8; W * H];
    assert_eq!(
        with_contour(&edges, &empty, &blank, truth, &configs[0]),
        plain(&edges, &blank, truth, &configs[0])
    );
}

#[test]
fn statistics_count_the_outline_points() {
    let truth = truth();
    let (vertices, indices) = rounded_box(true);
    let image = render(&vertices, &indices, &truth);
    let (edges, contour) = models(true);
    // No iteration at all: the statistics describe the start pose itself.
    let frozen = IcpConfig {
        coarse_iterations: 0,
        fine_iterations: 0,
        ..IcpConfig::default()
    };
    let camera_obj = truth.camera_origin_in_object();
    let facing = edges
        .points
        .iter()
        .filter(|p| p.is_facing_camera(camera_obj))
        .count();
    let outline = contour.silhouette_points(camera_obj).count();
    assert_eq!(facing, 60);
    assert!(outline > 60, "{outline}");

    let ridge = plain(&edges, &image, truth, &frozen).unwrap();
    let both = with_contour(&edges, &contour, &image, truth, &frozen).unwrap();
    assert_eq!(ridge.inliers, facing);
    assert_eq!(both.inliers, facing + outline);
    assert_eq!(both.inlier_ratio, 1.0);
    assert_eq!(both.pose, truth);
    // At the truth every point lies within about a pixel of its image edge.
    assert!(both.mean_residual_px < 1.0, "{}", both.mean_residual_px);
    // The outline adds its own cost on top of the ridge's.
    assert!(both.initial_robust_cost > ridge.initial_robust_cost);
    assert_eq!(both.final_robust_cost, both.initial_robust_cost);
}

#[test]
fn outline_icp_never_gets_worse() {
    let truth = truth();
    let (vertices, indices) = rounded_box(true);
    let mut image = render(&vertices, &indices, &truth);
    // Deterministic noise of up to +-40 grey levels on every pixel.
    let mut state = 0x2545_f491_u32;
    for px in &mut image {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let noise = (state % 81) as i32 - 40;
        *px = (i32::from(*px) + noise).clamp(0, 255) as u8;
    }
    let (edges, contour) = models(true);
    let config = IcpConfig::default();
    let mut improved = 0;
    for axis in AXES {
        for scale in [1.0_f32, 3.0, 6.0] {
            let base = start(axis);
            let start = Pose6D::from_parts(
                base.rotation,
                truth.translation + (base.translation - truth.translation) * scale,
            );
            let refined = with_contour(&edges, &contour, &image, start, &config).unwrap();
            assert!(
                refined.final_robust_cost <= refined.initial_robust_cost,
                "axis {axis:?} x{scale}: {} > {}",
                refined.final_robust_cost,
                refined.initial_robust_cost
            );
            if refined.improved() {
                improved += 1;
            } else {
                assert_eq!(refined.pose, start, "no improvement must return the start");
            }
        }
    }
    assert!(improved > 0, "the noisy image must still be trackable");
}

#[test]
fn invalid_inputs_keep_their_errors() {
    let truth = truth();
    let (vertices, indices) = rounded_box(true);
    let image = render(&vertices, &indices, &truth);
    let (edges, contour) = models(true);
    let config = IcpConfig::default();
    let mut workspace = AlignerWorkspace::new(W, H);
    let invalid = PinholeIntrinsics::new(0.0, 800.0, 320.0, 240.0, W as u32, H as u32);
    assert_eq!(
        refine_edge_icp_with_contour(
            &edges,
            &contour,
            &image,
            W,
            H,
            &invalid,
            truth,
            &config,
            &mut workspace,
        ),
        Err(PoseError::InvalidIntrinsics)
    );
    assert_eq!(
        with_contour(
            &EdgeModel::default(),
            &ContourModel::default(),
            &image,
            truth,
            &config
        ),
        Err(PoseError::EmptyEdgeModel)
    );
    assert_eq!(
        with_contour(&edges, &contour, &image[..W * H - 1], truth, &config),
        Err(PoseError::ImageSizeMismatch {
            expected: W * H,
            got: W * H - 1,
        })
    );
    let blank = vec![90_u8; W * H];
    assert_eq!(
        with_contour(&edges, &contour, &blank, truth, &config),
        Err(PoseError::NoVisibleEdges)
    );
}
