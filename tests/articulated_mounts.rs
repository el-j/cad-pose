//! Mount observations: pixels where a joint's mount points were seen, added to the articulated
//! solver as weighted reprojection residuals.
//!
//! The main fixture is a block with a disc hinged about the disc's own axis, 1.5 cm off the
//! block's +X end. Turning the disc about that axis does not change its outline, so the image
//! alone cannot tell its angle; three mount pixels can. The images are rendered by filling the
//! shaded triangles of both parts, far to near, at the part poses of the truth.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::float_cmp)]

use cad_pose::{
    AlignerWorkspace, ArticulatedModel, ArticulatedPart, ArticulatedSolution, ContourConfig,
    ContourModel, EdgeConfig, EdgeModel, IcpConfig, Joint, JointKind, Mount, MountObservation,
    PinholeIntrinsics, Pose6D, PoseError, refine_articulated, refine_articulated_with_mounts,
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
    (vertices, indices)
}

/// Centre of the disc and of its hinge, in the block's frame.
const DISC_CENTRE: [f32; 3] = [0.10, 0.0, 0.0];
const DISC_RADIUS: f32 = 0.03;
const DISC_HALF_THICKNESS: f32 = 0.01;
const DISC_SIDES: u32 = 64;

/// A closed `DISC_SIDES`-gon prism about the Z axis through `DISC_CENTRE`, wound outwards.
fn disc_mesh() -> Mesh {
    let [cx, cy, _] = DISC_CENTRE;
    let n = DISC_SIDES;
    let mut vertices = Vec::new();
    for z in [-DISC_HALF_THICKNESS, DISC_HALF_THICKNESS] {
        for i in 0..n {
            let t = std::f32::consts::TAU * i as f32 / n as f32;
            vertices.push([cx + DISC_RADIUS * t.cos(), cy + DISC_RADIUS * t.sin(), z]);
        }
    }
    let bottom_centre = 2 * n;
    vertices.push([cx, cy, -DISC_HALF_THICKNESS]);
    let top_centre = 2 * n + 1;
    vertices.push([cx, cy, DISC_HALF_THICKNESS]);
    let mut indices = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        let (a, b, c, d) = (i, j, n + j, n + i);
        indices.push([a, b, c]);
        indices.push([a, c, d]);
        indices.push([top_centre, n + i, n + j]);
        indices.push([bottom_centre, j, i]);
    }
    (vertices, indices)
}

fn block_mesh() -> Mesh {
    cuboid([-0.06, -0.02, -0.02], [0.055, 0.02, 0.02])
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

/// Angles of the three mount points on the disc, 2 cm from its axis in its mid-plane.
const MOUNT_PHASES: [f32; 3] = [0.3, 0.3 + 2.0944, 0.3 + 4.1888];
const MOUNT_RADIUS: f32 = 0.02;

fn disc_mounts() -> Vec<Mount> {
    MOUNT_PHASES
        .iter()
        .map(|t| {
            let p = [
                DISC_CENTRE[0] + MOUNT_RADIUS * t.cos(),
                DISC_CENTRE[1] + MOUNT_RADIUS * t.sin(),
                0.0,
            ];
            Mount {
                parent_point: p,
                child_point: p,
            }
        })
        .collect()
}

/// The disc's hinge: about the block's Z axis through the disc centre.
fn disc_hinge() -> Joint {
    Joint {
        id: 4,
        parent: "block".into(),
        child: "disc".into(),
        kind: JointKind::Revolute,
        axis: [0.0, 0.0, 1.0],
        origin: DISC_CENTRE,
        min_rad: -1.5,
        max_rad: 1.5,
        mounts: disc_mounts(),
    }
}

fn disc_model() -> ArticulatedModel {
    ArticulatedModel::new(
        vec![
            tracked_part("block", &block_mesh()),
            tracked_part("disc", &disc_mesh()),
        ],
        vec![disc_hinge()],
        "block",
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

/// Truth root pose: the camera looks down on the block at an angle, from 0.4 m.
fn truth_root() -> Pose6D {
    Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(std::f32::consts::PI - 0.7, 0.3, 0.25),
        Vector3::new(-0.03, 0.0, 0.4),
    )
}

const TRUTH_ANGLE: f32 = 0.4;
/// The start angle is 0.7 rad off: each mount point starts about 14 mm from its truth.
const START_ANGLE: f32 = -0.3;

fn disc_image() -> Vec<u8> {
    let poses = disc_model()
        .part_poses(&truth_root(), &[TRUTH_ANGLE])
        .unwrap();
    render(&[(&block_mesh(), poses[0].1), (&disc_mesh(), poses[1].1)])
}

/// `root` moved by `offset` metres in the camera frame.
fn shifted(root: &Pose6D, offset: [f32; 3]) -> Pose6D {
    Pose6D::from_parts(root.rotation, root.translation + Vector3::from(offset))
}

/// Camera-frame positions of the disc's mount points at `root` and `angle`.
fn mount_positions(root: &Pose6D, angle: f32) -> Vec<Vector3<f32>> {
    let poses = disc_model().part_poses(root, &[angle]).unwrap();
    disc_mounts()
        .iter()
        .map(|m| Vector3::from(poses[1].1.transform_point(m.child_point)))
        .collect()
}

/// Largest distance between the mount points of a solution and of the truth, in metres: in the
/// camera frame, and relative to the block (with the root pose taken as exact).
fn mount_errors(solution: &ArticulatedSolution) -> (f32, f32) {
    let largest = |root: &Pose6D, truth: &Pose6D| {
        let truth = mount_positions(truth, TRUTH_ANGLE);
        mount_positions(root, solution.angles[0])
            .iter()
            .zip(&truth)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f32::max)
    };
    (
        largest(&solution.root, &truth_root()),
        largest(&Pose6D::identity(), &Pose6D::identity()),
    )
}

/// The three mounts as seen in the truth image, each moved by a fixed sub-pixel offset (a
/// detector is never exact).
fn mount_observations(weight: f32) -> Vec<MountObservation> {
    let offsets = [[0.3, -0.2], [-0.25, 0.3], [0.2, 0.25]];
    mount_positions(&truth_root(), TRUTH_ANGLE)
        .iter()
        .zip(offsets)
        .enumerate()
        .map(|(index, (p, offset))| {
            let uv = camera().project((*p).into()).unwrap();
            MountObservation {
                joint_id: 4,
                mount_index: index,
                pixel: [uv[0] + offset[0], uv[1] + offset[1]],
                weight,
            }
        })
        .collect()
}

fn solve(
    model: &ArticulatedModel,
    image: &[u8],
    root: Pose6D,
    angles: &[f32],
    observations: &[MountObservation],
) -> Result<ArticulatedSolution, PoseError> {
    let mut workspace = AlignerWorkspace::new(W, H);
    refine_articulated_with_mounts(
        model,
        image,
        W,
        H,
        &camera(),
        root,
        angles,
        observations,
        &IcpConfig::default(),
        &mut workspace,
    )
}

#[test]
fn the_disc_fixture_is_on_screen_and_its_outline_ignores_the_angle() {
    let image = disc_image();
    let lit = image.iter().filter(|&&p| p != 20).count();
    assert!(lit > 5_000, "{lit} lit pixels");
    // Every model point and every mount projects well inside the image.
    let model = disc_model();
    let poses = model.part_poses(&truth_root(), &[TRUTH_ANGLE]).unwrap();
    for (part, (_, pose)) in model.parts().iter().zip(&poses) {
        assert!(!part.edges.points.is_empty());
        for p in &part.edges.points {
            let uv = camera().project(pose.transform_point(p.pos)).unwrap();
            assert!(uv[0] > 20.0 && uv[0] < W as f32 - 20.0, "{uv:?}");
            assert!(uv[1] > 20.0 && uv[1] < H as f32 - 20.0, "{uv:?}");
        }
    }
    for observation in mount_observations(1.0) {
        let [u, v] = observation.pixel;
        assert!(u > 20.0 && u < W as f32 - 20.0 && v > 20.0 && v < H as f32 - 20.0);
    }
    // Turning the disc by a whole facet leaves the rendered image unchanged, pixel for pixel
    // outside a thin band: the outline carries no angle information.
    let facet = std::f32::consts::TAU / DISC_SIDES as f32;
    let turned = model
        .part_poses(&truth_root(), &[TRUTH_ANGLE + facet])
        .unwrap();
    let other = render(&[(&block_mesh(), turned[0].1), (&disc_mesh(), turned[1].1)]);
    let differing = image.iter().zip(&other).filter(|(a, b)| a != b).count();
    assert!(differing < 200, "{differing} pixels differ");
    // The start is far from the truth: every mount point starts more than 10 mm away.
    let start = mount_positions(&truth_root(), START_ANGLE);
    let truth = mount_positions(&truth_root(), TRUTH_ANGLE);
    for (a, b) in start.iter().zip(&truth) {
        assert!((a - b).norm() > 0.010, "{}", (a - b).norm());
    }
}

#[test]
fn three_visible_mounts_pin_a_poorly_textured_part() {
    let model = disc_model();
    let image = disc_image();
    let start = shifted(&truth_root(), [0.0024, 0.0, 0.0032]);

    // The image alone leaves the disc's angle where it started (measured: 14.0 mm off; the bound
    // is 5 mm so that float differences between platforms cannot flip it).
    let plain = solve(&model, &image, start, &[START_ANGLE], &[]).unwrap();
    let (plain_error, _) = mount_errors(&plain);
    assert!(plain_error > 0.005, "without mounts: {plain_error} m");

    // Three mount pixels fix it, from two root starts 4 mm off the truth. Weight 30 lets three
    // mounts hold their own against the ~800 edge points, whose finite-difference angle columns
    // are noise for a rim that only slides along itself; at weight 1 the angle stalls halfway
    // (measured: 7 to 8 mm off), at 20 to 50 every start tried converges.
    let observations = mount_observations(30.0);
    for offset in [[0.0024, 0.0, 0.0032], [0.0, -0.004, 0.0]] {
        let start = shifted(&truth_root(), offset);
        let solution = solve(&model, &image, start, &[START_ANGLE], &observations).unwrap();
        let (error, relative) = mount_errors(&solution);
        // Measured: at most 0.67 mm in the camera frame (most of it the root tilt, which the
        // edges determine only weakly) and 0.06 mm relative to the block.
        assert!(error < 0.002, "{offset:?}: mount error {error} m");
        assert!(
            relative < 0.0003,
            "{offset:?}: relative mount error {relative} m"
        );
        assert!(
            (solution.angles[0] - TRUTH_ANGLE).abs() < 0.05,
            "{offset:?}: angle {}",
            solution.angles[0]
        );
        assert!(solution.refined.improved());
        assert_eq!(solution.at_limit, [false]);
    }
}

/// A block with a lid (two mounts) and a bracket (one mount, on a fixed joint), no points.
fn bare_model() -> ArticulatedModel {
    let part = |id: &str| ArticulatedPart {
        id: id.into(),
        ..Default::default()
    };
    let mount = Mount {
        parent_point: [0.0, 0.0, 0.1],
        child_point: [0.0, 0.0, 0.1],
    };
    ArticulatedModel::new(
        vec![part("block"), part("lid"), part("bracket")],
        vec![
            Joint {
                id: 7,
                parent: "block".into(),
                child: "lid".into(),
                kind: JointKind::Revolute,
                axis: [1.0, 0.0, 0.0],
                origin: [0.0; 3],
                min_rad: 0.0,
                max_rad: 1.0,
                mounts: vec![mount, mount],
            },
            Joint {
                id: 9,
                parent: "block".into(),
                child: "bracket".into(),
                kind: JointKind::Fixed,
                axis: [0.0, 0.0, 1.0],
                origin: [0.0; 3],
                min_rad: 0.0,
                max_rad: 0.0,
                mounts: vec![mount],
            },
        ],
        "block",
    )
    .unwrap()
}

fn observation(
    joint_id: u32,
    mount_index: usize,
    pixel: [f32; 2],
    weight: f32,
) -> MountObservation {
    MountObservation {
        joint_id,
        mount_index,
        pixel,
        weight,
    }
}

/// Validation runs before any image work, so a tiny image and a model without points suffice:
/// observations that pass validation end in `EmptyEdgeModel`.
fn validate(
    angles: &[f32],
    intrinsics: &PinholeIntrinsics,
    observations: &[MountObservation],
) -> PoseError {
    let mut workspace = AlignerWorkspace::new(8, 8);
    refine_articulated_with_mounts(
        &bare_model(),
        &[0; 64],
        8,
        8,
        intrinsics,
        Pose6D::identity(),
        angles,
        observations,
        &IcpConfig::default(),
        &mut workspace,
    )
    .expect_err("a model without points cannot be refined")
}

#[test]
fn observations_with_unknown_joint_or_index_are_errors() {
    let k = PinholeIntrinsics::new(10.0, 10.0, 4.0, 4.0, 8, 8);
    let angles = [0.5, 0.0];
    let ok = observation(7, 1, [3.0, 4.0], 1.0);
    let check = |observations: &[MountObservation]| validate(&angles, &k, observations);
    let unknown_joint = PoseError::InvalidJoint {
        reason: "observation joint does not exist",
    };
    let bad_index = PoseError::InvalidJoint {
        reason: "observation mount index is out of range",
    };

    // Valid observations (the fixed joint's mount, the lid's last mount, duplicates, a zero
    // weight, a negative zero weight, a pixel of exactly 1e15) reach the image checks.
    let fine = [
        ok,
        ok,
        observation(9, 0, [-1e15, 1e15], 0.0),
        observation(7, 0, [0.0, 0.0], -0.0),
    ];
    assert_eq!(check(&fine), PoseError::EmptyEdgeModel);
    assert_eq!(check(&[]), PoseError::EmptyEdgeModel);

    assert_eq!(check(&[observation(8, 0, [3.0, 4.0], 1.0)]), unknown_joint);
    assert_eq!(check(&[observation(7, 2, [3.0, 4.0], 1.0)]), bad_index);
    assert_eq!(check(&[observation(9, 1, [3.0, 4.0], 1.0)]), bad_index);
    assert_eq!(
        check(&[observation(9, usize::MAX, [3.0, 4.0], 1.0)]),
        bad_index
    );

    for pixel in [
        [f32::NAN, 0.0],
        [0.0, f32::INFINITY],
        [f32::NEG_INFINITY, 0.0],
        [2e15, 0.0],
        [0.0, -2e15],
    ] {
        assert_eq!(
            check(&[observation(7, 0, pixel, 1.0)]),
            PoseError::NonFiniteInput,
            "{pixel:?}"
        );
    }
    for weight in [f32::NAN, f32::INFINITY, -1.0, -f32::MIN_POSITIVE] {
        assert_eq!(
            check(&[observation(7, 0, [3.0, 4.0], weight)]),
            PoseError::NonFiniteInput,
            "{weight}"
        );
    }

    // Checked in order: the first bad observation decides, and within one observation the joint
    // comes first, then the mount index, then the pixel, then the weight.
    let nan = f32::NAN;
    assert_eq!(
        check(&[ok, observation(8, 5, [nan, 0.0], nan)]),
        unknown_joint
    );
    assert_eq!(check(&[observation(7, 5, [nan, 0.0], nan)]), bad_index);
    assert_eq!(
        check(&[
            observation(7, 0, [nan, 0.0], 1.0),
            observation(8, 0, [0.0; 2], 1.0)
        ]),
        PoseError::NonFiniteInput
    );

    // The angle and root checks come before the observations, the image checks after them.
    assert_eq!(
        validate(&[0.5], &k, &[observation(8, 0, [0.0; 2], 1.0)]),
        PoseError::InvalidJoint {
            reason: "angle count does not match joint count"
        }
    );
    assert_eq!(
        validate(&[nan, 0.0], &k, &[observation(8, 0, [0.0; 2], 1.0)]),
        PoseError::NonFiniteInput
    );
    let broken = PinholeIntrinsics::new(0.0, 10.0, 4.0, 4.0, 8, 8);
    assert_eq!(
        validate(&angles, &broken, &[observation(8, 0, [0.0; 2], 1.0)]),
        unknown_joint
    );
    assert_eq!(
        validate(&angles, &broken, &[ok]),
        PoseError::InvalidIntrinsics
    );
}

/// The two-box arm of `tests/articulated_solve.rs`, with one mount at the arm's far end.
fn arm_model() -> ArticulatedModel {
    let tip = [0.145, 0.0, 0.0];
    ArticulatedModel::new(
        vec![
            tracked_part("base", &cuboid([-0.06, -0.02, -0.02], [0.055, 0.02, 0.02])),
            tracked_part(
                "arm",
                &cuboid([0.065, -0.012, -0.012], [0.145, 0.012, 0.012]),
            ),
        ],
        vec![Joint {
            id: 1,
            parent: "base".into(),
            child: "arm".into(),
            kind: JointKind::Revolute,
            axis: [0.0, 0.0, 1.0],
            origin: [0.06, 0.0, 0.0],
            min_rad: -1.5,
            max_rad: 1.5,
            mounts: vec![
                Mount {
                    parent_point: tip,
                    child_point: tip,
                },
                Mount {
                    parent_point: behind_the_camera(),
                    child_point: behind_the_camera(),
                },
            ],
        }],
        "base",
    )
    .unwrap()
}

/// A point on the arm's hinge axis (so the arm angle does not move it) 1 m behind the camera at
/// the truth root pose.
fn behind_the_camera() -> [f32; 3] {
    let truth = truth_root();
    let hinge = truth.transform_point([0.06, 0.0, 0.0]);
    let axis = truth.transform_vector([0.0, 0.0, 1.0]);
    let t = (-1.0 - hinge[2]) / axis[2];
    [0.06, 0.0, t]
}

fn arm_image() -> Vec<u8> {
    let model = arm_model();
    let poses = model.part_poses(&truth_root(), &[0.6]).unwrap();
    let base = cuboid([-0.06, -0.02, -0.02], [0.055, 0.02, 0.02]);
    let arm = cuboid([0.065, -0.012, -0.012], [0.145, 0.012, 0.012]);
    render(&[(&base, poses[0].1), (&arm, poses[1].1)])
}

#[test]
fn zero_weight_observation_changes_nothing() {
    let model = arm_model();
    let image = arm_image();
    let start = shifted(&truth_root(), [0.0, -0.004, 0.0]);
    let mut workspace = AlignerWorkspace::new(W, H);
    let plain = refine_articulated(
        &model,
        &image,
        W,
        H,
        &camera(),
        start,
        &[0.3],
        &IcpConfig::default(),
        &mut workspace,
    )
    .unwrap();
    assert!(plain.refined.improved());
    // A tip pixel 30 px off: it would pull the arm if it had any weight.
    let tip = camera()
        .project(mount_positions_arm(&truth_root(), 0.6))
        .unwrap();
    let off = [tip[0] + 30.0, tip[1] - 30.0];
    for observations in [
        Vec::new(),
        vec![observation(1, 0, off, 0.0)],
        vec![observation(1, 0, off, -0.0), observation(1, 0, off, 0.0)],
    ] {
        let with = solve(&model, &image, start, &[0.3], &observations).unwrap();
        assert_eq!(with, plain, "{observations:?}");
    }
    // The same pixel with weight does move the result.
    let pulled = solve(
        &model,
        &image,
        start,
        &[0.3],
        &[observation(1, 0, off, 1.0)],
    )
    .unwrap();
    assert_ne!(pulled.angles, plain.angles);
}

#[test]
fn a_mount_behind_the_camera_contributes_nothing() {
    let model = arm_model();
    let image = arm_image();
    let start = shifted(&truth_root(), [0.0024, 0.0, 0.0032]);
    let behind = truth_root().transform_point(behind_the_camera());
    assert!((behind[2] + 1.0).abs() < 1e-4, "{behind:?}");
    // Turned with the arm, it stays where it is.
    let turned = arm_model().part_poses(&truth_root(), &[0.3]).unwrap()[1]
        .1
        .transform_point(behind_the_camera());
    assert!((Vector3::from(turned) - Vector3::from(behind)).norm() < 1e-4);
    let plain = solve(&model, &image, start, &[0.3], &[]).unwrap();
    // Mount 1 sits about 1 m behind the camera at every pose the solver visits.
    let behind = solve(
        &model,
        &image,
        start,
        &[0.3],
        &[observation(1, 1, [320.0, 240.0], 5.0)],
    )
    .unwrap();
    assert_eq!(behind, plain);
}

/// Camera-frame position of the arm's tip mount at `root` and `angle`.
fn mount_positions_arm(root: &Pose6D, angle: f32) -> [f32; 3] {
    let poses = arm_model().part_poses(root, &[angle]).unwrap();
    poses[1].1.transform_point([0.145, 0.0, 0.0])
}
