//! Articulated tracking end to end: a base block with an arm hinged to its end. The image is
//! rendered synthetically at a known root pose and arm angle, then the solver starts 4 mm and
//! 0.3 rad away and recovers both. See `docs/ARTICULATED.md`.
//!
//! `tests/articulated_example.rs` runs this file's `run` in CI, so it cannot rot.

use cad_pose::{
    AlignerWorkspace, ArticulatedModel, ArticulatedPart, ArticulatedSolution, ContourConfig,
    ContourModel, EdgeConfig, EdgeModel, IcpConfig, Joint, JointKind, PinholeIntrinsics, Pose6D,
    PoseError, refine_articulated,
};
use nalgebra::{UnitQuaternion, Vector3};

const W: usize = 640;
const H: usize = 480;
/// The arm angle the image is rendered at, in radians.
pub const TRUE_ANGLE: f32 = 0.6;

type Mesh = (Vec<[f32; 3]>, Vec<[u32; 3]>);

/// An axis-aligned box from `lo` to `hi`, wound so that every face normal points outwards.
fn cuboid(lo: [f32; 3], hi: [f32; 3]) -> Mesh {
    let corner = |i: u32| {
        [
            if i & 1 == 0 { lo[0] } else { hi[0] },
            if i & 2 == 0 { lo[1] } else { hi[1] },
            if i & 4 == 0 { lo[2] } else { hi[2] },
        ]
    };
    let faces = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let indices = faces
        .iter()
        .flat_map(|f| [[f[0], f[1], f[2]], [f[0], f[2], f[3]]])
        .collect();
    ((0..8).map(corner).collect(), indices)
}

/// Both edge points (creases) and outline points of one rigid part.
fn tracked_part(id: &str, (vertices, indices): &Mesh) -> ArticulatedPart {
    ArticulatedPart {
        id: id.into(),
        edges: EdgeModel::from_triangles(
            vertices,
            indices,
            EdgeConfig {
                sample_spacing: 0.002,
                ..EdgeConfig::default()
            },
        ),
        contour: ContourModel::from_triangles(
            vertices,
            indices,
            ContourConfig {
                sample_spacing: 0.002,
                ..ContourConfig::default()
            },
        ),
    }
}

fn camera() -> PinholeIntrinsics {
    PinholeIntrinsics::new(800.0, 800.0, 320.0, 240.0, W as u32, H as u32)
}

/// Fills every front-facing triangle, far to near, with a Lambert shade on a dark background.
fn render(parts: &[(&Mesh, Pose6D)]) -> Vec<u8> {
    let camera = camera();
    let light = Vector3::new(0.3, -0.5, -0.8).normalize();
    let mut tris: Vec<(f32, [[f32; 2]; 3], u8)> = Vec::new();
    for ((vertices, indices), pose) in parts {
        for &t in indices {
            let p = |i: u32| Vector3::from(vertices[i as usize]);
            let normal = (p(t[1]) - p(t[0])).cross(&(p(t[2]) - p(t[0]))).normalize();
            let n_cam = Vector3::from(pose.transform_vector(normal.into()));
            let pc = t.map(|i| Vector3::from(pose.transform_point(vertices[i as usize])));
            let centre = (pc[0] + pc[1] + pc[2]) / 3.0;
            if n_cam.dot(&centre) >= 0.0 {
                continue;
            }
            let uv = pc.map(|q| camera.project(q.into()).unwrap_or([0.0, 0.0]));
            let shade = (60.0 + 150.0 * (-n_cam).dot(&light).max(0.0)) as u8;
            tris.push((centre.z, uv, shade));
        }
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

/// What `run` measured.
#[derive(Debug)]
pub struct Outcome {
    /// The solver's result.
    pub solution: ArticulatedSolution,
    /// Root translation error before and after, in metres.
    pub root_error_m: (f32, f32),
    /// Arm angle error before and after, in radians.
    pub angle_error_rad: (f32, f32),
}

/// Builds the model, renders the truth, starts off by 4 mm and 0.3 rad, and solves.
pub fn run() -> Result<Outcome, PoseError> {
    let base = cuboid([-0.06, -0.02, -0.02], [0.055, 0.02, 0.02]);
    let arm = cuboid([0.065, -0.012, -0.012], [0.145, 0.012, 0.012]);
    // The arm turns about +z through x = 0.06, between the two boxes. At angle 0 its frame
    // equals the base frame, so the arm mesh is written in the base frame.
    let hinge = Joint {
        id: 1,
        parent: "base".into(),
        child: "arm".into(),
        kind: JointKind::Revolute,
        axis: [0.0, 0.0, 1.0],
        origin: [0.06, 0.0, 0.0],
        min_rad: -1.5,
        max_rad: 1.5,
        mounts: Vec::new(),
    };
    let model = ArticulatedModel::new(
        vec![tracked_part("base", &base), tracked_part("arm", &arm)],
        vec![hinge],
        "base",
    )?;

    let truth = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(std::f32::consts::PI - 0.7, 0.3, 0.25),
        Vector3::new(-0.03, 0.0, 0.4),
    );
    let poses = model.part_poses(&truth, &[TRUE_ANGLE])?;
    let image = render(&[(&base, poses[0].1), (&arm, poses[1].1)]);

    let start = Pose6D::from_parts(
        truth.rotation,
        truth.translation + Vector3::new(0.0024, 0.0, 0.0032),
    );
    let start_angle = 0.3;
    let mut workspace = AlignerWorkspace::new(W, H);
    let solution = refine_articulated(
        &model,
        &image,
        W,
        H,
        &camera(),
        start,
        &[start_angle],
        &IcpConfig::default(),
        &mut workspace,
    )?;
    Ok(Outcome {
        root_error_m: (
            start.translation_error(&truth),
            solution.root.translation_error(&truth),
        ),
        angle_error_rad: (
            (start_angle - TRUE_ANGLE).abs(),
            (solution.angles[0] - TRUE_ANGLE).abs(),
        ),
        solution,
    })
}

#[allow(dead_code)]
fn main() -> Result<(), PoseError> {
    let outcome = run()?;
    println!(
        "arm angle: {:.4} rad (error {:.4} -> {:.4})",
        outcome.solution.angles[0], outcome.angle_error_rad.0, outcome.angle_error_rad.1
    );
    println!(
        "root error: {:.2} mm -> {:.2} mm",
        outcome.root_error_m.0 * 1e3,
        outcome.root_error_m.1 * 1e3
    );
    println!("at limit: {:?}", outcome.solution.at_limit);
    Ok(())
}
