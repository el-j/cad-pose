//! Articulated Edge-ICP: the root pose and the joint angles are solved together.
//!
//! The fixture is a two-link arm made of boxes: a base block and an arm hinged to its +X end
//! about the base's Z axis, with a 1 cm gap at the hinge so that neither box covers the other on
//! screen. The image is rendered by filling the shaded triangles of both boxes, far to near, at
//! the part poses that `ArticulatedModel::part_poses` gives for the truth.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::float_cmp)]

use cad_pose::{
    AlignerWorkspace, ArticulatedModel, ArticulatedPart, ArticulatedSolution, ContourConfig,
    ContourModel, EdgeConfig, EdgeModel, IcpConfig, Joint, JointKind, PinholeIntrinsics, Pose6D,
    PoseError, refine_articulated, refine_edge_icp_with_contour,
};
use nalgebra::{UnitQuaternion, Vector3};

const W: usize = 640;
const H: usize = 480;

fn camera() -> PinholeIntrinsics {
    PinholeIntrinsics::new(800.0, 800.0, 320.0, 240.0, W as u32, H as u32)
}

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
    let vertices = (0..8).map(corner).collect();
    // Two triangles per face, counter-clockwise seen from outside.
    let faces = [
        [0, 2, 3, 1], // -z
        [4, 5, 7, 6], // +z
        [0, 1, 5, 4], // -y
        [2, 6, 7, 3], // +y
        [0, 4, 6, 2], // -x
        [1, 3, 7, 5], // +x
    ];
    let indices = faces
        .iter()
        .flat_map(|f| [[f[0], f[1], f[2]], [f[0], f[2], f[3]]])
        .collect();
    (vertices, indices)
}

fn base_mesh() -> Mesh {
    cuboid([-0.06, -0.02, -0.02], [0.055, 0.02, 0.02])
}

fn arm_mesh() -> Mesh {
    cuboid([0.065, -0.012, -0.012], [0.145, 0.012, 0.012])
}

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

/// The arm's hinge: about +Z of the base, through the middle of the gap.
fn hinge(min_rad: f32, max_rad: f32) -> Joint {
    Joint {
        id: 1,
        parent: "base".into(),
        child: "arm".into(),
        kind: JointKind::Revolute,
        axis: [0.0, 0.0, 1.0],
        origin: [0.06, 0.0, 0.0],
        min_rad,
        max_rad,
        mounts: Vec::new(),
    }
}

fn arm_model(min_rad: f32, max_rad: f32) -> ArticulatedModel {
    ArticulatedModel::new(
        vec![
            tracked_part("base", &base_mesh()),
            tracked_part("arm", &arm_mesh()),
        ],
        vec![hinge(min_rad, max_rad)],
        "base",
    )
    .unwrap()
}

fn face_normal(v: &[[f32; 3]], t: [u32; 3]) -> Vector3<f32> {
    let p = |i: u32| Vector3::from(v[i as usize]);
    (p(t[1]) - p(t[0])).cross(&(p(t[2]) - p(t[0]))).normalize()
}

/// Fills every front-facing triangle of every `(mesh, pose)`, far to near, with a Lambert shade
/// (light fixed in the camera frame) on a dark background.
fn render(parts: &[(&Mesh, Pose6D)]) -> Vec<u8> {
    let camera = camera();
    let light = Vector3::new(0.3, -0.5, -0.8).normalize();
    let mut tris: Vec<(f32, [[f32; 2]; 3], u8)> = Vec::new();
    for ((vertices, indices), pose) in parts.iter().map(|(m, p)| (*m, *p)) {
        for &t in indices {
            let pc: Vec<Vector3<f32>> = t
                .iter()
                .map(|&i| Vector3::from(pose.transform_point(vertices[i as usize])))
                .collect();
            let n_cam = Vector3::from(pose.transform_vector(face_normal(vertices, t).into()));
            let centre = (pc[0] + pc[1] + pc[2]) / 3.0;
            if n_cam.dot(&centre) >= 0.0 {
                continue;
            }
            let uv = [0, 1, 2].map(|k| camera.project(pc[k].into()).unwrap());
            let lambert = (-n_cam).dot(&light).max(0.0);
            tris.push((centre.z, uv, (60.0 + 150.0 * lambert) as u8));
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

/// Deterministic noise of up to +-`amplitude` grey levels on every pixel.
fn add_noise(image: &mut [u8], amplitude: i32) {
    let mut state = 0x2545_f491_u32;
    for px in image {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let noise = (state % (2 * amplitude as u32 + 1)) as i32 - amplitude;
        *px = (i32::from(*px) + noise).clamp(0, 255) as u8;
    }
}

/// Truth root pose: the camera looks down on the arm at an angle, from 0.4 m.
fn truth_root() -> Pose6D {
    Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(std::f32::consts::PI - 0.7, 0.3, 0.25),
        Vector3::new(-0.03, 0.0, 0.4),
    )
}

/// The arm rendered at `angle` (through a model wide enough to hold it).
fn arm_image(root: &Pose6D, angle: f32) -> Vec<u8> {
    let poses = arm_model(-1.5, 1.5).part_poses(root, &[angle]).unwrap();
    render(&[(&base_mesh(), poses[0].1), (&arm_mesh(), poses[1].1)])
}

/// `root` moved by `offset` metres in the camera frame.
fn shifted(root: &Pose6D, offset: [f32; 3]) -> Pose6D {
    Pose6D::from_parts(root.rotation, root.translation + Vector3::from(offset))
}

/// Root perturbations of exactly 4 mm in three directions.
const OFFSETS_4MM: [[f32; 3]; 3] = [
    [0.0024, 0.0, 0.0032],
    [0.0, -0.004, 0.0],
    [-0.002, 0.002, 0.002 * std::f32::consts::SQRT_2],
];

fn solve(
    model: &ArticulatedModel,
    image: &[u8],
    root: Pose6D,
    angles: &[f32],
    config: &IcpConfig,
) -> Result<ArticulatedSolution, PoseError> {
    let mut workspace = AlignerWorkspace::new(W, H);
    refine_articulated(
        model,
        image,
        W,
        H,
        &camera(),
        root,
        angles,
        config,
        &mut workspace,
    )
}

#[test]
fn fixture_shows_both_parts_and_the_offsets_are_4mm() {
    for offset in OFFSETS_4MM {
        let norm = Vector3::from(offset).norm();
        assert!((norm - 0.004).abs() < 1e-6, "{offset:?}: {norm}");
    }
    let image = arm_image(&truth_root(), 0.6);
    let lit = image.iter().filter(|&&p| p != 20).count();
    assert!(lit > 5_000, "{lit} lit pixels");
    // Every edge point of both parts projects inside the image.
    let model = arm_model(-1.5, 1.5);
    let poses = model.part_poses(&truth_root(), &[0.6]).unwrap();
    for (part, (_, pose)) in model.parts().iter().zip(&poses) {
        for p in &part.edges.points {
            let uv = camera().project(pose.transform_point(p.pos)).unwrap();
            assert!(uv[0] > 20.0 && uv[0] < W as f32 - 20.0, "{uv:?}");
            assert!(uv[1] > 20.0 && uv[1] < H as f32 - 20.0, "{uv:?}");
        }
    }
}

#[test]
fn recovers_the_joint_angle_of_a_two_link_arm() {
    let truth = truth_root();
    let image = arm_image(&truth, 0.6);
    let model = arm_model(-1.5, 1.5);
    for offset in OFFSETS_4MM {
        let start = shifted(&truth, offset);
        let solution = solve(&model, &image, start, &[0.3], &IcpConfig::default()).unwrap();
        let angle_error = (solution.angles[0] - 0.6).abs();
        let t = solution.root.translation_error(&truth);
        assert!(
            angle_error < 0.03,
            "{offset:?}: angle {}",
            solution.angles[0]
        );
        assert!(t < 3e-3, "{offset:?}: translation error {t}");
        assert_eq!(solution.at_limit, [false]);
        assert_eq!(solution.refined.pose, solution.root);
        assert!(solution.refined.improved());
    }
}

#[test]
fn angle_outside_the_range_stops_at_the_limit_and_is_flagged() {
    let truth = truth_root();
    let image = arm_image(&truth, 0.9);
    let model = arm_model(0.0, 0.5);
    for (offset, start_angle) in [([0.0; 3], 0.3), (OFFSETS_4MM[0], 0.3), ([0.0; 3], 0.45)] {
        let start = shifted(&truth, offset);
        let solution = solve(&model, &image, start, &[start_angle], &IcpConfig::default()).unwrap();
        assert_eq!(solution.angles, [0.5], "{offset:?} from {start_angle}");
        assert_eq!(solution.at_limit, [true]);
        assert!(solution.refined.improved());
    }
}

#[test]
fn never_gets_worse_and_is_deterministic() {
    let truth = truth_root();
    let mut image = arm_image(&truth, 0.6);
    add_noise(&mut image, 40);
    let model = arm_model(-1.5, 1.5);
    let config = IcpConfig::default();
    let mut improved = 0;
    // Kept small: every solve here runs twice, and the suite must stay well inside the CI
    // mutation timeout in debug builds.
    for offset in [[0.0; 3], [0.012, -0.01, 0.0]] {
        for start_angle in [0.0_f32, 1.2, 2.5] {
            let start = shifted(&truth, offset);
            let first = solve(&model, &image, start, &[start_angle], &config).unwrap();
            let second = solve(&model, &image, start, &[start_angle], &config).unwrap();
            assert_eq!(first, second, "{offset:?} from {start_angle}");
            assert_eq!(
                first.root.translation.map(f32::to_bits),
                second.root.translation.map(f32::to_bits)
            );
            assert_eq!(
                first.angles.iter().map(|a| a.to_bits()).collect::<Vec<_>>(),
                second
                    .angles
                    .iter()
                    .map(|a| a.to_bits())
                    .collect::<Vec<_>>()
            );
            let r = &first.refined;
            assert!(
                r.final_robust_cost <= r.initial_robust_cost,
                "{offset:?} from {start_angle}: {} > {}",
                r.final_robust_cost,
                r.initial_robust_cost
            );
            if r.improved() {
                improved += 1;
            } else {
                // No improvement returns the start, with the angle clamped into its range.
                assert_eq!(first.root, start);
                assert_eq!(first.angles, [start_angle.clamp(-1.5, 1.5)]);
            }
        }
    }
    assert!(improved > 0, "the noisy image must still be trackable");
}

#[test]
fn wrong_angle_count_or_nan_start_is_an_error() {
    let truth = truth_root();
    let image = arm_image(&truth, 0.6);
    let model = arm_model(-1.5, 1.5);
    let config = IcpConfig::default();
    let count = PoseError::InvalidJoint {
        reason: "angle count does not match joint count",
    };
    for angles in [&[][..], &[0.1, 0.2][..]] {
        assert_eq!(
            solve(&model, &image, truth, angles, &config),
            Err(count.clone())
        );
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            solve(&model, &image, truth, &[bad], &config),
            Err(PoseError::NonFiniteInput)
        );
        assert_eq!(
            solve(
                &model,
                &image,
                shifted(&truth, [bad, 0.0, 0.0]),
                &[0.3],
                &config
            ),
            Err(PoseError::NonFiniteInput)
        );
    }
    assert_eq!(
        solve(
            &model,
            &image,
            shifted(&truth, [0.0, 0.0, 2e15]),
            &[0.3],
            &config
        ),
        Err(PoseError::NonFiniteInput)
    );
    // The angle checks come first, then the checks of the rigid solver, in its order.
    let invalid = PinholeIntrinsics::new(0.0, 800.0, 320.0, 240.0, W as u32, H as u32);
    let mut workspace = AlignerWorkspace::new(W, H);
    let mut with_camera = |camera: &PinholeIntrinsics, angles: &[f32]| {
        refine_articulated(
            &model,
            &image,
            W,
            H,
            camera,
            truth,
            angles,
            &config,
            &mut workspace,
        )
    };
    assert_eq!(with_camera(&invalid, &[]), Err(count));
    assert_eq!(
        with_camera(&invalid, &[0.3]),
        Err(PoseError::InvalidIntrinsics)
    );
    let empty = ArticulatedModel::new(
        vec![
            ArticulatedPart {
                id: "base".into(),
                ..Default::default()
            },
            ArticulatedPart {
                id: "arm".into(),
                ..Default::default()
            },
        ],
        vec![hinge(-1.5, 1.5)],
        "base",
    )
    .unwrap();
    assert_eq!(
        solve(&empty, &image, truth, &[0.3], &config),
        Err(PoseError::EmptyEdgeModel)
    );
    assert_eq!(
        solve(&model, &image[..W * H - 1], truth, &[0.3], &config),
        Err(PoseError::ImageSizeMismatch {
            expected: W * H,
            got: W * H - 1,
        })
    );
    let blank = vec![90_u8; W * H];
    assert_eq!(
        solve(&model, &blank, truth, &[0.3], &config),
        Err(PoseError::NoVisibleEdges)
    );
}

/// The base with a bracket bolted to its +X end by a fixed joint.
fn bracket_model(angle_ignored_origin: [f32; 3]) -> ArticulatedModel {
    let bracket = Joint {
        id: 4,
        parent: "base".into(),
        child: "bracket".into(),
        kind: JointKind::Fixed,
        axis: [0.0, 0.0, 1.0],
        origin: angle_ignored_origin,
        min_rad: 0.0,
        max_rad: 0.0,
        mounts: Vec::new(),
    };
    ArticulatedModel::new(
        vec![
            tracked_part("base", &base_mesh()),
            tracked_part("bracket", &arm_mesh()),
        ],
        vec![bracket],
        "base",
    )
    .unwrap()
}

#[test]
fn fixed_joint_model_equals_rigid_icp() {
    fixed_joint_case(0);
}

// The configurations run as separate tests so that they run in parallel.
#[test]
fn fixed_joint_model_equals_rigid_icp_without_the_coarse_level() {
    fixed_joint_case(1);
}

#[test]
fn fixed_joint_model_equals_rigid_icp_with_few_iterations_and_a_narrow_loss() {
    fixed_joint_case(2);
}

/// With only a fixed joint the solver equals rigid ICP on the merged model, bit for bit, in
/// configuration `which` (default, no coarse level, or 3 fine iterations with a 1.5 px loss).
fn fixed_joint_case(which: usize) {
    let truth = truth_root();
    let poses = bracket_model([0.06, 0.0, 0.0])
        .part_poses(&truth, &[0.0])
        .unwrap();
    let mut image = render(&[(&base_mesh(), poses[0].1), (&arm_mesh(), poses[1].1)]);
    add_noise(&mut image, 10);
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
    for origin in [[0.06, 0.0, 0.0], [-1.0, 2.0, 0.5]] {
        let model = bracket_model(origin);
        let (edges, contour) = model.merged(&[0.0]).unwrap();
        for config in &configs[which..=which] {
            for offset in [OFFSETS_4MM[0], [0.01, -0.008, 0.0]] {
                let start = shifted(&truth, offset);
                let mut workspace = AlignerWorkspace::new(W, H);
                let rigid = refine_edge_icp_with_contour(
                    &edges,
                    &contour,
                    &image,
                    W,
                    H,
                    &camera(),
                    start,
                    config,
                    &mut workspace,
                )
                .unwrap();
                // The fixed joint's angle is ignored, whatever it is.
                for angle in [0.0, 0.7] {
                    let solution = solve(&model, &image, start, &[angle], config).unwrap();
                    // `==` on f32 fields: not a single bit may move.
                    assert_eq!(solution.refined, rigid, "{origin:?} {offset:?}");
                    assert_eq!(solution.root, rigid.pose);
                    assert_eq!(
                        solution.root.translation.map(f32::to_bits),
                        rigid.pose.translation.map(f32::to_bits)
                    );
                    assert_eq!(
                        solution.root.rotation.coords.map(f32::to_bits),
                        rigid.pose.rotation.coords.map(f32::to_bits)
                    );
                    assert_eq!(solution.angles, [0.0]);
                    // A fixed joint cannot move, so it is never at a limit.
                    assert_eq!(solution.at_limit, [false]);
                }
            }
        }
    }
}

/// The arm model plus an untracked part (no points) on a second joint of the base.
fn arm_with_ghost(ghost: Joint) -> ArticulatedModel {
    ArticulatedModel::new(
        vec![
            tracked_part("base", &base_mesh()),
            tracked_part("arm", &arm_mesh()),
            ArticulatedPart {
                id: "ghost".into(),
                ..Default::default()
            },
        ],
        vec![hinge(-1.5, 1.5), ghost],
        "base",
    )
    .unwrap()
}

fn ghost_joint(min_rad: f32, max_rad: f32) -> Joint {
    Joint {
        id: 2,
        child: "ghost".into(),
        axis: [1.0, 0.0, 0.0],
        origin: [-0.06, 0.0, 0.0],
        min_rad,
        max_rad,
        ..hinge(min_rad, max_rad)
    }
}

#[test]
fn a_joint_without_visible_points_keeps_its_start_angle() {
    let truth = truth_root();
    let image = arm_image(&truth, 0.6);
    let start = shifted(&truth, OFFSETS_4MM[1]);
    let config = IcpConfig::default();
    let model = arm_with_ghost(ghost_joint(-1.0, 1.0));
    let solution = solve(&model, &image, start, &[0.3, 0.25], &config).unwrap();
    // The ghost angle is bit-identical to its start, and not at a limit.
    assert_eq!(solution.angles[1].to_bits(), 0.25_f32.to_bits());
    assert_eq!(solution.at_limit, [false, false]);
    // The visible joint is solved as without the ghost.
    let alone = solve(&arm_model(-1.5, 1.5), &image, start, &[0.3], &config).unwrap();
    assert_eq!(solution.angles[0], alone.angles[0]);
    assert_eq!(solution.root, alone.root);
    assert_eq!(solution.refined, alone.refined);

    // A start outside the range is clamped first, and then it is at the limit.
    let clamped = solve(&model, &image, start, &[0.3, 2.0], &config).unwrap();
    assert_eq!(clamped.angles[1], 1.0);
    assert_eq!(clamped.at_limit, [false, true]);
    let clamped = solve(&model, &image, start, &[0.3, -7.0], &config).unwrap();
    assert_eq!(clamped.angles[1], -1.0);
    assert_eq!(clamped.at_limit, [false, true]);

    // A locked revolute joint (min == max) stays at its single value.
    let locked = arm_with_ghost(ghost_joint(0.2, 0.2));
    let solution = solve(&locked, &image, start, &[0.3, -0.9], &config).unwrap();
    assert_eq!(solution.angles[1], 0.2);
    // It cannot move, so it is never at a limit.
    assert_eq!(solution.at_limit, [false, false]);
}

#[test]
fn a_fixed_joint_is_never_at_a_limit_while_a_revolute_one_is() {
    // The arm (range [0, 0.5]) is driven to its limit by a truth of 0.9; a bolted plate on the
    // base (fixed joint, angle 0 inside its one-point range) is not flagged.
    let truth = truth_root();
    let image = arm_image(&truth, 0.9);
    let plate = Joint {
        id: 3,
        child: "plate".into(),
        kind: JointKind::Fixed,
        min_rad: 0.0,
        max_rad: 0.0,
        ..hinge(0.0, 0.0)
    };
    let model = ArticulatedModel::new(
        vec![
            tracked_part("base", &base_mesh()),
            tracked_part("arm", &arm_mesh()),
            ArticulatedPart {
                id: "plate".into(),
                ..Default::default()
            },
        ],
        vec![hinge(0.0, 0.5), plate],
        "base",
    )
    .unwrap();
    let solution = solve(&model, &image, truth, &[0.3, 0.0], &IcpConfig::default()).unwrap();
    assert_eq!(solution.angles, [0.5, 0.0]);
    assert_eq!(solution.at_limit, [true, false]);
}

#[test]
fn a_start_angle_outside_the_range_is_clamped_before_solving() {
    // From 2.0 with a [-1.5, 1.5] range the solver starts at 1.5; a run from 1.5 itself is
    // identical.
    let truth = truth_root();
    let image = arm_image(&truth, 0.6);
    let model = arm_model(-1.5, 1.5);
    let config = IcpConfig::default();
    let outside = solve(&model, &image, truth, &[2.0], &config).unwrap();
    let inside = solve(&model, &image, truth, &[1.5], &config).unwrap();
    assert_eq!(outside, inside);
}

/// A one-part model of eight points 7.5 px right of a vertical step edge (see
/// `tests/icp_exact.rs`): at depth 1 in front of a 128 px camera, column u = 40.
fn column_model() -> ArticulatedModel {
    let points = (0..8)
        .map(|i| cad_pose::EdgePoint {
            pos: [8.0 / 128.0, (10.5 + 3.0 * i as f32 - 24.0) / 128.0, 1.0],
            dir: [0.0, 1.0, 0.0],
            normal_a: [0.0, 0.0, -1.0],
            normal_b: None,
            tag: 0,
        })
        .collect();
    let solo = ArticulatedPart {
        id: "solo".into(),
        edges: EdgeModel { points },
        contour: ContourModel::default(),
    };
    ArticulatedModel::new(vec![solo], Vec::new(), "solo").unwrap()
}

#[test]
fn a_level_iterates_only_with_at_least_min_inliers() {
    let image: Vec<u8> = (0..64 * 48)
        .map(|i| if i % 64 < 32 { 50 } else { 114 })
        .collect();
    let camera = PinholeIntrinsics::new(128.0, 128.0, 32.0, 24.0, 64, 48);
    let config = |min_inliers: usize| IcpConfig {
        sobel_threshold: 100,
        huber_delta_px: 3.0,
        max_residual_px: 40.0,
        fine_iterations: 5,
        coarse_iterations: 0,
        min_inliers,
    };
    let run = |min_inliers: usize| {
        refine_articulated(
            &column_model(),
            &image,
            64,
            48,
            &camera,
            Pose6D::identity(),
            &[],
            &config(min_inliers),
            &mut AlignerWorkspace::new(64, 48),
        )
        .unwrap()
    };
    // Exactly as many inliers as required: the level iterates and pulls the points left.
    let enough = run(8);
    assert_eq!(enough.refined.inliers, 8);
    assert!(enough.root.translation.x < -1e-3, "{:?}", enough.root);
    assert!(enough.refined.improved());
    // One more required than there are: no iteration, the start comes back untouched.
    let short = run(9);
    assert_eq!(short.root, Pose6D::identity());
    assert_eq!(short.refined.mean_residual_px, 7.5);
    assert_eq!(short.refined.inliers, 8);
    assert_eq!(
        short.refined.final_robust_cost,
        short.refined.initial_robust_cost
    );
}

#[test]
fn a_model_without_joints_equals_rigid_icp_down_to_the_early_exit() {
    // On the step edge the steps shrink below the 1e-5 early exit long before 40 iterations
    // are used up, so the two solvers must stop on the same iteration to agree bit for bit.
    let image: Vec<u8> = (0..64 * 48)
        .map(|i| if i % 64 < 32 { 50 } else { 114 })
        .collect();
    let camera = PinholeIntrinsics::new(128.0, 128.0, 32.0, 24.0, 64, 48);
    let model = column_model();
    let (edges, contour) = model.merged(&[]).unwrap();
    for fine_iterations in [5, 40] {
        let config = IcpConfig {
            sobel_threshold: 100,
            huber_delta_px: 3.0,
            max_residual_px: 40.0,
            fine_iterations,
            coarse_iterations: 0,
            min_inliers: 8,
        };
        let rigid = refine_edge_icp_with_contour(
            &edges,
            &contour,
            &image,
            64,
            48,
            &camera,
            Pose6D::identity(),
            &config,
            &mut AlignerWorkspace::new(64, 48),
        )
        .unwrap();
        let solution = refine_articulated(
            &model,
            &image,
            64,
            48,
            &camera,
            Pose6D::identity(),
            &[],
            &config,
            &mut AlignerWorkspace::new(64, 48),
        )
        .unwrap();
        assert_eq!(solution.refined, rigid, "{fine_iterations} iterations");
        assert_eq!(
            solution.root.translation.map(f32::to_bits),
            rigid.pose.translation.map(f32::to_bits)
        );
        assert_eq!(
            solution.root.rotation.coords.map(f32::to_bits),
            rigid.pose.rotation.coords.map(f32::to_bits)
        );
    }
}
