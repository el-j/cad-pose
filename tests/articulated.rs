//! Articulated model tests: tree validation, forward kinematics and merged models.
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use cad_pose::{
    ArticulatedModel, ArticulatedPart, ContourModel, EdgeModel, EdgePoint, Joint, JointKind, Mount,
    Pose6D, PoseError,
};
use nalgebra::{Quaternion, Unit, UnitQuaternion, Vector3};
use std::f32::consts::{FRAC_PI_2, PI};

fn edge_point(pos: [f32; 3]) -> EdgePoint {
    EdgePoint {
        pos,
        dir: [1.0, 0.0, 0.0],
        normal_a: [0.0, 0.0, 1.0],
        normal_b: None,
        tag: 99,
    }
}

fn part(id: &str, points: &[[f32; 3]]) -> ArticulatedPart {
    ArticulatedPart {
        id: id.to_owned(),
        edges: EdgeModel {
            points: points.iter().map(|&p| edge_point(p)).collect(),
        },
        contour: ContourModel::default(),
    }
}

fn parts(ids: &[&str]) -> Vec<ArticulatedPart> {
    ids.iter().map(|id| part(id, &[])).collect()
}

#[allow(clippy::too_many_arguments)]
fn revolute(
    id: u32,
    parent: &str,
    child: &str,
    axis: [f32; 3],
    origin: [f32; 3],
    min_rad: f32,
    max_rad: f32,
) -> Joint {
    Joint {
        id,
        parent: parent.to_owned(),
        child: child.to_owned(),
        kind: JointKind::Revolute,
        axis,
        origin,
        min_rad,
        max_rad,
        mounts: Vec::new(),
    }
}

/// Revolute joint about `+z` through the parent origin, range `[-pi, pi]`.
fn hinge(id: u32, parent: &str, child: &str) -> Joint {
    revolute(id, parent, child, [0.0, 0.0, 1.0], [0.0; 3], -PI, PI)
}

fn fixed(id: u32, parent: &str, child: &str, origin: [f32; 3]) -> Joint {
    Joint {
        kind: JointKind::Fixed,
        min_rad: 0.0,
        max_rad: 0.0,
        ..revolute(id, parent, child, [0.0, 0.0, 1.0], origin, 0.0, 0.0)
    }
}

fn reason_of<T: std::fmt::Debug>(result: Result<T, PoseError>) -> &'static str {
    match result {
        Err(PoseError::InvalidJoint { reason }) => reason,
        other => panic!("expected InvalidJoint, got {other:?}"),
    }
}

fn assert_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
    for axis in 0..3 {
        assert!(
            (actual[axis] - expected[axis]).abs() <= tolerance,
            "actual {actual:?} expected {expected:?} (tolerance {tolerance})"
        );
    }
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    (Vector3::from(a) - Vector3::from(b)).norm()
}

/// Pose of part `id` in a `part_poses` result.
fn pose_of(poses: &[(String, Pose6D)], id: &str) -> Pose6D {
    poses
        .iter()
        .find(|(part_id, _)| part_id == id)
        .map(|(_, pose)| *pose)
        .expect("part present")
}

/// base -> arm (about +z through [1,0,0]) -> hand (about +z through [2,0,0]).
fn three_link_arm() -> ArticulatedModel {
    ArticulatedModel::new(
        parts(&["base", "arm", "hand"]),
        vec![
            revolute(1, "base", "arm", [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], -PI, PI),
            revolute(2, "arm", "hand", [0.0, 0.0, 1.0], [2.0, 0.0, 0.0], -PI, PI),
        ],
        "base",
    )
    .expect("valid tree")
}

#[test]
fn two_link_arm_forward_kinematics_matches_hand_computation() {
    let model = ArticulatedModel::new(
        parts(&["base", "arm"]),
        vec![revolute(
            1,
            "base",
            "arm",
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            -PI,
            PI,
        )],
        "base",
    )
    .expect("valid tree");
    assert_eq!(model.joint_count(), 1);

    let poses = model
        .part_poses(&Pose6D::identity(), &[FRAC_PI_2])
        .expect("valid angles");
    let ids: Vec<&str> = poses.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["base", "arm"]);
    assert_eq!(poses[0].1, Pose6D::identity());
    let arm = poses[1].1;
    assert_close(arm.transform_point([2.0, 0.0, 0.0]), [1.0, 1.0, 0.0], 1e-6);
    // The joint origin is a fixed point of the rotation.
    assert_close(arm.transform_point([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0], 1e-6);
    assert_close(arm.transform_vector([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], 1e-6);

    // Translating the root moves every part by the same amount and leaves rotations alone.
    let lifted_root = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 3.0));
    let lifted = model
        .part_poses(&lifted_root, &[FRAC_PI_2])
        .expect("valid angles");
    assert_eq!(lifted[0].1, lifted_root);
    assert_eq!(lifted[1].1.rotation, arm.rotation);
    assert_eq!(
        lifted[1].1.translation,
        arm.translation + Vector3::new(0.0, 0.0, 3.0)
    );
    assert_close(
        lifted[1].1.transform_point([2.0, 0.0, 0.0]),
        [1.0, 1.0, 3.0],
        1e-6,
    );
}

#[test]
fn grandchild_poses_compose_parent_first() {
    let model = three_link_arm();
    let poses = model
        .part_poses(&Pose6D::identity(), &[FRAC_PI_2, FRAC_PI_2])
        .expect("valid angles");
    // Hand point [3,0,0]: about [2,0,0] to [2,1,0], then about [1,0,0] to [0,1,0].
    let hand = pose_of(&poses, "hand");
    assert_close(hand.transform_point([3.0, 0.0, 0.0]), [0.0, 1.0, 0.0], 1e-6);
    assert_eq!(poses[2].1, poses[1].1.compose(&hand_local(FRAC_PI_2)));

    // A rotated, translated root: every part pose is the root pose composed with its
    // root-frame pose.
    let root = Pose6D::from_parts(
        UnitQuaternion::from_axis_angle(&Vector3::x_axis(), FRAC_PI_2),
        Vector3::new(0.5, -1.0, 4.0),
    );
    let moved = model
        .part_poses(&root, &[FRAC_PI_2, FRAC_PI_2])
        .expect("valid angles");
    assert_eq!(moved[0].1, root);
    for ((_, at_identity), (_, at_root)) in poses.iter().zip(&moved) {
        let expected = root.compose(at_identity);
        assert!(at_root.rotation_error_rad(&expected) < 1e-6);
        assert!(at_root.translation_error(&expected) < 1e-6);
    }
    // [3,0,0] -> [0,1,0] in the root frame, then x rotation by 90 deg: [0,0,1], plus offset.
    assert_close(
        moved[2].1.transform_point([3.0, 0.0, 0.0]),
        [0.5, -1.0, 5.0],
        1e-6,
    );
}

/// Local transform of the hand joint of [`three_link_arm`] at `angle`, computed independently.
fn hand_local(angle: f32) -> Pose6D {
    let rotation = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), angle);
    let origin = Vector3::new(2.0, 0.0, 0.0);
    Pose6D::from_parts(rotation, origin - rotation * origin)
}

#[test]
fn fixed_joint_ignores_angles() {
    let model = ArticulatedModel::new(
        parts(&["body", "bracket"]),
        vec![fixed(4, "body", "bracket", [5.0, 0.0, 0.0])],
        "body",
    )
    .expect("valid tree");
    let root = Pose6D::from_parts(
        UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 0.3),
        Vector3::new(1.0, 2.0, 3.0),
    );
    for angle in [0.0, 1.0, -3.0, 1e30, -f32::MAX] {
        let poses = model.part_poses(&root, &[angle]).expect("valid angles");
        assert_eq!(poses[1].1, root, "angle {angle}");
    }
}

#[test]
fn angles_are_clamped_to_the_range() {
    let model = ArticulatedModel::new(
        parts(&["base", "lever"]),
        vec![revolute(
            1,
            "base",
            "lever",
            [0.0, 0.0, 1.0],
            [0.0; 3],
            -0.5,
            0.5,
        )],
        "base",
    )
    .expect("valid tree");
    let lever_at = |angle: f32| {
        model
            .part_poses(&Pose6D::identity(), &[angle])
            .expect("valid angles")[1]
            .1
    };
    let at_max = Pose6D::from_parts(
        UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.5),
        Vector3::zeros(),
    );
    assert_eq!(lever_at(10.0), at_max);
    assert_eq!(lever_at(0.5), at_max);
    assert_eq!(lever_at(f32::MAX), at_max);
    assert!((lever_at(10.0).rotation.angle() - 0.5).abs() < 1e-6);
    assert_eq!(lever_at(-10.0), lever_at(-0.5));
    assert!((lever_at(-10.0).rotation.scaled_axis().z + 0.5).abs() < 1e-6);
    // Inside the range nothing is clamped.
    assert!((lever_at(0.25).rotation.angle() - 0.25).abs() < 1e-6);
    assert!((lever_at(-0.25).rotation.scaled_axis().z + 0.25).abs() < 1e-6);
}

#[test]
fn a_revolute_joint_with_equal_limits_is_locked() {
    let model = ArticulatedModel::new(
        parts(&["base", "lever"]),
        vec![revolute(
            1,
            "base",
            "lever",
            [0.0, 0.0, 1.0],
            [0.0; 3],
            0.2,
            0.2,
        )],
        "base",
    )
    .expect("equal limits are allowed");
    for angle in [-1.0, 0.2, 3.0] {
        let lever = model
            .part_poses(&Pose6D::identity(), &[angle])
            .expect("valid angles")[1]
            .1;
        assert!((lever.rotation.angle() - 0.2).abs() < 1e-6);
    }
}

/// A valid three-part chain `a -> b -> c`, broken by each case of `rejects_each_invalid_tree`.
fn valid_chain() -> (Vec<ArticulatedPart>, Vec<Joint>) {
    (
        parts(&["a", "b", "c"]),
        vec![hinge(1, "a", "b"), hinge(2, "b", "c")],
    )
}

#[test]
fn rejects_each_invalid_tree() {
    type Case = (&'static str, Vec<ArticulatedPart>, Vec<Joint>, &'static str);
    let with_joint = |index: usize, edit: &dyn Fn(&mut Joint)| {
        let (parts, mut joints) = valid_chain();
        edit(&mut joints[index]);
        (parts, joints)
    };
    let bad_mount = |mount: Mount| {
        with_joint(1, &move |j| {
            j.mounts = vec![
                Mount {
                    parent_point: [0.0; 3],
                    child_point: [0.0; 3],
                },
                mount,
            ];
        })
    };
    let mut cases: Vec<Case> = Vec::new();
    let mut push = |name, (parts, joints): (Vec<ArticulatedPart>, Vec<Joint>), reason| {
        cases.push((name, parts, joints, reason));
    };

    push(
        "duplicate part id",
        (parts(&["a", "b", "b"]), vec![hinge(1, "a", "b")]),
        "duplicate part id",
    );
    push(
        "duplicate joint id",
        with_joint(1, &|j| j.id = 1),
        "duplicate joint id",
    );
    push(
        "unknown parent",
        with_joint(1, &|j| j.parent = "z".into()),
        "joint parent part does not exist",
    );
    push(
        "unknown child",
        with_joint(1, &|j| j.child = "z".into()),
        "joint child part does not exist",
    );
    push(
        "parent is child",
        with_joint(1, &|j| j.child = "b".into()),
        "joint parent and child are the same part",
    );
    push(
        "NaN axis",
        with_joint(1, &|j| j.axis = [0.0, f32::NAN, 1.0]),
        "joint axis is not finite",
    );
    push(
        "infinite axis",
        with_joint(1, &|j| j.axis = [0.0, 0.0, f32::INFINITY]),
        "joint axis is not finite",
    );
    push(
        "negative infinite axis",
        with_joint(1, &|j| j.axis = [f32::NEG_INFINITY, 0.0, 0.0]),
        "joint axis is not finite",
    );
    push(
        "zero axis",
        with_joint(1, &|j| j.axis = [0.0, -0.0, 0.0]),
        "joint axis is zero",
    );
    push(
        "NaN origin",
        with_joint(1, &|j| j.origin = [0.0, 0.0, f32::NAN]),
        "joint origin is not finite",
    );
    push(
        "infinite origin",
        with_joint(1, &|j| j.origin = [f32::INFINITY, 0.0, 0.0]),
        "joint origin is not finite",
    );
    push(
        "NaN lower limit",
        with_joint(1, &|j| j.min_rad = f32::NAN),
        "joint limit is not finite",
    );
    push(
        "infinite upper limit",
        with_joint(1, &|j| j.max_rad = f32::INFINITY),
        "joint limit is not finite",
    );
    push(
        "infinite lower limit",
        with_joint(1, &|j| j.min_rad = f32::NEG_INFINITY),
        "joint limit is not finite",
    );
    push(
        "reversed range",
        with_joint(1, &|j| (j.min_rad, j.max_rad) = (0.5, -0.5)),
        "joint min_rad is greater than max_rad",
    );
    push(
        "fixed joint with a range",
        with_joint(1, &|j| {
            j.kind = JointKind::Fixed;
            (j.min_rad, j.max_rad) = (-0.1, 0.1);
        }),
        "fixed joint limits are not zero",
    );
    push(
        "fixed joint with a nonzero upper limit",
        with_joint(1, &|j| {
            j.kind = JointKind::Fixed;
            (j.min_rad, j.max_rad) = (0.0, 0.1);
        }),
        "fixed joint limits are not zero",
    );
    push(
        "fixed joint with a nonzero lower limit",
        with_joint(1, &|j| {
            j.kind = JointKind::Fixed;
            (j.min_rad, j.max_rad) = (-0.1, 0.0);
        }),
        "fixed joint limits are not zero",
    );
    push(
        "fixed joint locked away from zero",
        with_joint(1, &|j| {
            j.kind = JointKind::Fixed;
            (j.min_rad, j.max_rad) = (0.3, 0.3);
        }),
        "fixed joint limits are not zero",
    );
    push(
        "NaN mount parent point",
        bad_mount(Mount {
            parent_point: [f32::NAN, 0.0, 0.0],
            child_point: [0.0; 3],
        }),
        "joint mount point is not finite",
    );
    push(
        "infinite mount child point",
        bad_mount(Mount {
            parent_point: [0.0; 3],
            child_point: [0.0, 0.0, f32::INFINITY],
        }),
        "joint mount point is not finite",
    );
    push(
        "root with a parent",
        (
            parts(&["a", "b", "c"]),
            vec![hinge(1, "a", "b"), hinge(2, "b", "c"), hinge(3, "c", "a")],
        ),
        "root part has a parent joint",
    );
    push(
        "two parents",
        (
            parts(&["a", "b", "c"]),
            vec![hinge(1, "a", "b"), hinge(2, "a", "c"), hinge(3, "b", "c")],
        ),
        "part has more than one parent joint",
    );
    push(
        "duplicate joints between the same parts",
        (
            parts(&["a", "b", "c"]),
            vec![hinge(1, "a", "b"), hinge(3, "a", "b"), hinge(2, "b", "c")],
        ),
        "part has more than one parent joint",
    );
    push(
        "orphan part",
        (parts(&["a", "b", "c"]), vec![hinge(1, "a", "b")]),
        "part has no parent joint",
    );
    push(
        "orphan first in the part list",
        (parts(&["c", "a", "b"]), vec![hinge(1, "a", "b")]),
        "part has no parent joint",
    );
    push(
        "cycle away from the root",
        (
            parts(&["a", "b", "c", "d"]),
            vec![hinge(1, "a", "b"), hinge(2, "c", "d"), hinge(3, "d", "c")],
        ),
        "joints form a cycle",
    );
    push(
        "cycle of three",
        (
            parts(&["a", "b", "c", "d"]),
            vec![hinge(1, "b", "c"), hinge(2, "c", "d"), hinge(3, "d", "b")],
        ),
        "joints form a cycle",
    );

    for (name, parts, joints, reason) in cases {
        assert_eq!(
            reason_of(ArticulatedModel::new(parts, joints, "a")),
            reason,
            "case: {name}"
        );
    }

    let (chain_parts, chain_joints) = valid_chain();
    assert_eq!(
        reason_of(ArticulatedModel::new(chain_parts, chain_joints, "z")),
        "root part does not exist"
    );
    assert_eq!(
        reason_of(ArticulatedModel::new(Vec::new(), Vec::new(), "a")),
        "root part does not exist"
    );
    assert_eq!(
        reason_of(ArticulatedModel::new(Vec::new(), Vec::new(), "")),
        "root part does not exist"
    );
    let (chain_parts, chain_joints) = valid_chain();
    assert!(ArticulatedModel::new(chain_parts, chain_joints, "a").is_ok());
}

#[test]
fn the_first_broken_rule_in_input_order_is_reported() {
    // Joint 1 has a zero axis, joint 2 an unknown child: joint 1 is checked first.
    let (parts, mut joints) = valid_chain();
    joints[0].axis = [0.0; 3];
    joints[1].child = "z".into();
    assert_eq!(
        reason_of(ArticulatedModel::new(parts, joints, "a")),
        "joint axis is zero"
    );
    // Duplicate part ids are found before any joint is looked at.
    let mut joints = valid_chain().1;
    joints[0].axis = [0.0; 3];
    assert_eq!(
        reason_of(ArticulatedModel::new(parts_dup(), joints, "a")),
        "duplicate part id"
    );
}

fn parts_dup() -> Vec<ArticulatedPart> {
    parts(&["a", "b", "c", "a"])
}

#[test]
fn root_only_model_has_no_joints_and_follows_the_root_pose() {
    let model = ArticulatedModel::new(vec![part("solo", &[[1.0, 2.0, 3.0]])], Vec::new(), "solo")
        .expect("a single part is a valid tree");
    assert_eq!(model.joint_count(), 0);
    let root = Pose6D::from_parts(
        UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.7),
        Vector3::new(0.0, 0.0, 2.0),
    );
    let poses = model.part_poses(&root, &[]).expect("no angles needed");
    assert_eq!(poses, vec![("solo".to_owned(), root)]);
    let (edges, contour) = model.merged(&[]).expect("no angles needed");
    assert_eq!(
        edges.points,
        vec![EdgePoint {
            tag: 0,
            ..edge_point([1.0, 2.0, 3.0])
        }]
    );
    assert!(contour.is_empty());
    assert_eq!(
        reason_of(model.part_poses(&root, &[0.0])),
        "angle count does not match joint count"
    );
}

#[test]
fn part_poses_and_merged_reject_bad_angles_and_root_poses() {
    let model = three_link_arm();
    let identity = Pose6D::identity();
    for angles in [&[][..], &[0.1][..], &[0.1, 0.2, 0.3][..]] {
        assert_eq!(
            reason_of(model.part_poses(&identity, angles)),
            "angle count does not match joint count"
        );
        assert_eq!(
            reason_of(model.merged(angles)),
            "angle count does not match joint count"
        );
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for angles in [[bad, 0.0], [0.0, bad]] {
            assert_eq!(
                model.part_poses(&identity, &angles),
                Err(PoseError::NonFiniteInput)
            );
            assert_eq!(model.merged(&angles), Err(PoseError::NonFiniteInput));
        }
    }
    let nan_translation = Pose6D::from_parts(
        UnitQuaternion::identity(),
        Vector3::new(0.0, f32::INFINITY, 0.0),
    );
    let nan_rotation = Pose6D::from_parts(
        UnitQuaternion::new_unchecked(Quaternion::new(1.0, 0.0, f32::NAN, 0.0)),
        Vector3::zeros(),
    );
    for root in [nan_translation, nan_rotation] {
        assert_eq!(
            model.part_poses(&root, &[0.0, 0.0]),
            Err(PoseError::NonFiniteInput)
        );
    }
    // A fixed joint's slot is still checked.
    let fixed_model =
        ArticulatedModel::new(parts(&["a", "b"]), vec![fixed(1, "a", "b", [0.0; 3])], "a")
            .expect("valid tree");
    assert_eq!(
        fixed_model.part_poses(&identity, &[f32::NAN]),
        Err(PoseError::NonFiniteInput)
    );
}

#[test]
fn parts_may_be_listed_before_their_parents() {
    // Input order: grandchild, root, child. Poses come back in input order.
    let model = ArticulatedModel::new(
        parts(&["hand", "base", "arm"]),
        vec![
            revolute(2, "arm", "hand", [0.0, 0.0, 1.0], [2.0, 0.0, 0.0], -PI, PI),
            revolute(1, "base", "arm", [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], -PI, PI),
        ],
        "base",
    )
    .expect("valid tree");
    // angles[i] belongs to joints[i]: hand joint first.
    let poses = model
        .part_poses(&Pose6D::identity(), &[FRAC_PI_2, 0.0])
        .expect("valid angles");
    let ids: Vec<&str> = poses.iter().map(|(id, _)| id.as_str()).collect();
    assert_eq!(ids, ["hand", "base", "arm"]);
    assert_eq!(poses[1].1, Pose6D::identity());
    assert_eq!(poses[2].1, Pose6D::identity());
    assert_close(
        poses[0].1.transform_point([3.0, 0.0, 0.0]),
        [2.0, 1.0, 0.0],
        1e-6,
    );
}

#[test]
fn very_deep_chains_are_built_and_evaluated_without_recursion() {
    const LINKS: usize = 10_000;
    let names: Vec<String> = (0..=LINKS).map(|i| format!("p{i}")).collect();
    // Parts and joints in reverse order, so the topological order has to be computed.
    let chain_parts: Vec<ArticulatedPart> = names.iter().rev().map(|n| part(n, &[])).collect();
    let fixed_joints: Vec<Joint> = (0..LINKS)
        .rev()
        .map(|i| fixed(i as u32, &names[i], &names[i + 1], [i as f32, 0.0, 0.0]))
        .collect();
    let model = ArticulatedModel::new(chain_parts.clone(), fixed_joints, "p0").expect("chain");
    assert_eq!(model.joint_count(), LINKS);
    let root = Pose6D::from_parts(
        UnitQuaternion::from_axis_angle(&Vector3::x_axis(), 0.4),
        Vector3::new(1.0, 2.0, 3.0),
    );
    let poses = model.part_poses(&root, &[7.0; LINKS]).expect("angles");
    assert_eq!(poses.len(), LINKS + 1);
    assert!(poses.iter().all(|(_, pose)| *pose == root));

    // A revolute chain about +z through the origin: the rotations add up.
    let hinges: Vec<Joint> = (0..LINKS)
        .rev()
        .map(|i| hinge(i as u32, &names[i], &names[i + 1]))
        .collect();
    let model = ArticulatedModel::new(chain_parts, hinges, "p0").expect("chain");
    let step = 1e-4_f32;
    let poses = model
        .part_poses(&Pose6D::identity(), &[step; LINKS])
        .expect("angles");
    let last = pose_of(&poses, &names[LINKS]);
    assert!((last.rotation.scaled_axis().z - 1.0).abs() < 1e-4);
    assert_eq!(pose_of(&poses, "p0"), Pose6D::identity());
}

/// Pose of the child of a single revolute joint about `axis` through the origin at `angle`.
fn child_pose_for_axis(axis: [f32; 3], angle: f32) -> Pose6D {
    let model = ArticulatedModel::new(
        parts(&["a", "b"]),
        vec![revolute(1, "a", "b", axis, [0.0; 3], -PI, PI)],
        "a",
    )
    .expect("finite non-zero axis");
    model
        .part_poses(&Pose6D::identity(), &[angle])
        .expect("angles")[1]
        .1
}

#[test]
fn axes_are_normalised_at_every_finite_scale() {
    let unit_z = child_pose_for_axis([0.0, 0.0, 1.0], 0.7);
    let smallest_subnormal = f32::from_bits(1);
    for scale in [1e-30, smallest_subnormal, 2.5, 1e30, f32::MAX] {
        assert_eq!(
            child_pose_for_axis([0.0, 0.0, scale], 0.7),
            unit_z,
            "scale {scale}"
        );
    }
    assert_eq!(
        child_pose_for_axis([0.0, 0.0, -f32::MAX], -0.7),
        unit_z,
        "a negated axis turns the other way"
    );
    // Equal components of any magnitude give the same diagonal axis, bit for bit.
    let diagonal = child_pose_for_axis([1.0, 1.0, 1.0], 0.7);
    for scale in [f32::MAX, -f32::MAX, smallest_subnormal, 1e-30] {
        let pose = child_pose_for_axis([scale; 3], 0.7 * scale.signum());
        assert_eq!(pose, diagonal, "scale {scale}");
    }
    // A 3-4-5 axis scaled by a power of two normalises exactly as the unscaled one.
    let three_four = child_pose_for_axis([3.0, 4.0, 0.0], 0.7);
    for exponent in [-140, -100, 0, 100] {
        // Exact in f64; `2f32.powi(-140)` would go through 2^140 = inf and give 0.
        let scale = 2f64.powi(exponent) as f32;
        assert_ne!(scale, 0.0);
        assert_eq!(
            child_pose_for_axis([3.0 * scale, 4.0 * scale, 0.0], 0.7),
            three_four,
            "2^{exponent}"
        );
    }
    // And that axis is [0.6, 0.8, 0]: compare with an independent Rodrigues rotation.
    let axis = Unit::new_normalize(Vector3::new(0.6, 0.8, 0.0));
    let expected = UnitQuaternion::from_axis_angle(&axis, 0.7);
    assert!(three_four.rotation.angle_to(&expected) < 1e-6);
    assert_eq!(three_four.translation, Vector3::zeros());
}

#[test]
fn three_mount_control_arm_keeps_mount_points_attached_at_the_solved_angle() {
    // Pivot axis through two inner mounts; the outer mount is off-axis.
    let axis = Vector3::new(1.0_f32, 2.0, 2.0) / 3.0;
    let origin = Vector3::new(0.3_f32, -0.2, 0.1);
    let inner_a = origin;
    let inner_b = origin + axis * 0.8;
    // A unit vector perpendicular to the axis, and the outer mount 0.5 from the axis.
    let radial = Vector3::new(2.0_f32, -1.0, 0.0) / 5.0_f32.sqrt();
    let outer_child = origin + axis * 0.4 + radial * 0.5;
    let true_angle = 0.37_f32;
    let outer_parent = origin
        + UnitQuaternion::from_axis_angle(&Unit::new_unchecked(axis), true_angle)
            * (outer_child - origin);
    let as_array = |v: Vector3<f32>| [v.x, v.y, v.z];
    let mounts = vec![
        Mount {
            parent_point: as_array(inner_a),
            child_point: as_array(inner_a),
        },
        Mount {
            parent_point: as_array(inner_b),
            child_point: as_array(inner_b),
        },
        Mount {
            parent_point: as_array(outer_parent),
            child_point: as_array(outer_child),
        },
    ];
    let joint = Joint {
        mounts: mounts.clone(),
        // Unnormalised on purpose: the model normalises it.
        ..revolute(
            7,
            "subframe",
            "control_arm",
            [3.0, 6.0, 6.0],
            as_array(origin),
            -1.0,
            1.0,
        )
    };
    let model = ArticulatedModel::new(parts(&["subframe", "control_arm"]), vec![joint], "subframe")
        .expect("valid tree");

    // Closed-form mating angle: signed angle between the axis-perpendicular parts of the two
    // outer mount points about the axis.
    let perpendicular = |p: Vector3<f32>| {
        let v = p - origin;
        v - axis * v.dot(&axis)
    };
    let from = perpendicular(outer_child);
    let to = perpendicular(outer_parent);
    let solved = axis.dot(&from.cross(&to)).atan2(from.dot(&to));
    assert!((solved - true_angle).abs() < 1e-5);

    let root = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.2, -0.5, 1.1),
        Vector3::new(0.1, 0.4, 2.5),
    );
    let mount_gap = |angle: f32, mount: &Mount| {
        let poses = model.part_poses(&root, &[angle]).expect("angles");
        distance(
            poses[0].1.transform_point(mount.parent_point),
            poses[1].1.transform_point(mount.child_point),
        )
    };
    for mount in &mounts {
        assert!(mount_gap(solved, mount) < 1e-5, "{mount:?}");
    }
    // Off the solved angle the inner mounts stay on the axis but the outer one separates.
    assert!(mount_gap(solved + 0.1, &mounts[0]) < 1e-5);
    assert!(mount_gap(solved + 0.1, &mounts[1]) < 1e-5);
    assert!(mount_gap(solved + 0.1, &mounts[2]) > 0.04);
}

#[test]
fn merged_model_has_the_sum_of_points_and_part_tags() {
    let contour_point = |pos: [f32; 3]| EdgePoint {
        normal_b: Some([1.0, 0.0, 0.0]),
        ..edge_point(pos)
    };
    // The child is listed first, so tags follow the input index, not the tree order.
    let arm = ArticulatedPart {
        id: "arm".into(),
        edges: EdgeModel {
            points: vec![
                edge_point([2.0, 0.0, 0.0]),
                edge_point([1.0, 0.0, 0.0]),
                edge_point([3.0, 0.0, 1.0]),
            ],
        },
        contour: ContourModel {
            points: vec![
                contour_point([2.0, 0.0, 0.0]),
                contour_point([1.0, 1.0, 0.0]),
            ],
        },
    };
    let base = ArticulatedPart {
        id: "base".into(),
        edges: EdgeModel {
            points: vec![edge_point([0.5, 0.5, 0.5]), edge_point([-1.0, 0.0, 0.0])],
        },
        contour: ContourModel {
            points: vec![contour_point([0.0, 0.0, 2.0])],
        },
    };
    let model = ArticulatedModel::new(
        vec![arm.clone(), base.clone()],
        vec![revolute(
            1,
            "base",
            "arm",
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            -PI,
            PI,
        )],
        "base",
    )
    .expect("valid tree");
    let (edges, contour) = model.merged(&[FRAC_PI_2]).expect("valid angles");
    assert_eq!(edges.len(), 5);
    assert_eq!(contour.len(), 3);
    let edge_tags: Vec<u32> = edges.points.iter().map(|p| p.tag).collect();
    let contour_tags: Vec<u32> = contour.points.iter().map(|p| p.tag).collect();
    assert_eq!(edge_tags, [0, 0, 0, 1, 1]);
    assert_eq!(contour_tags, [0, 0, 1]);

    // Child points rotate a quarter turn about [1,0,0]; directions and normals rotate too.
    let expected_arm = [[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 2.0, 1.0]];
    for (point, expected) in edges.points.iter().zip(expected_arm) {
        assert_close(point.pos, expected, 1e-6);
        assert_close(point.dir, [0.0, 1.0, 0.0], 1e-6);
        assert_close(point.normal_a, [0.0, 0.0, 1.0], 1e-6);
        assert_eq!(point.normal_b, None);
    }
    assert_close(contour.points[0].pos, [1.0, 1.0, 0.0], 1e-6);
    assert_close(contour.points[1].pos, [0.0, 0.0, 0.0], 1e-6);
    for point in &contour.points[..2] {
        assert_close(point.normal_b.expect("kept"), [0.0, 1.0, 0.0], 1e-6);
    }
    // Root points are copied unchanged apart from the tag.
    assert_eq!(
        edges.points[3..],
        [
            EdgePoint {
                tag: 1,
                ..base.edges.points[0]
            },
            EdgePoint {
                tag: 1,
                ..base.edges.points[1]
            },
        ]
    );
    assert_eq!(
        contour.points[2],
        EdgePoint {
            tag: 1,
            ..base.contour.points[0]
        }
    );

    // The merged model agrees with part_poses at the identity root pose.
    let poses = model
        .part_poses(&Pose6D::identity(), &[FRAC_PI_2])
        .expect("valid angles");
    for (point, source) in edges.points.iter().zip(&arm.edges.points) {
        assert_eq!(point.pos, poses[0].1.transform_point(source.pos));
        assert_eq!(point.dir, poses[0].1.transform_vector(source.dir));
    }
}

#[test]
fn models_are_deterministic() {
    let build = three_link_arm;
    let angles = [0.3, -1.2];
    let root = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.1, 0.2, 0.3),
        Vector3::new(0.0, 0.0, 1.0),
    );
    assert_eq!(build(), build());
    assert_eq!(
        build().part_poses(&root, &angles),
        build().part_poses(&root, &angles)
    );
    assert_eq!(build().merged(&angles), build().merged(&angles));
}

#[test]
fn accessors_expose_parts_joints_and_root_in_input_order() {
    let model = ArticulatedModel::new(
        vec![part("arm", &[[1.0, 2.0, 3.0]]), part("base", &[])],
        vec![revolute(
            7,
            "base",
            "arm",
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 0.0],
            -1.0,
            1.0,
        )],
        "base",
    )
    .expect("valid tree");
    assert_eq!(model.root(), "base");
    let ids: Vec<&str> = model.parts().iter().map(|p| p.id.as_str()).collect();
    assert_eq!(ids, ["arm", "base"]);
    assert_eq!(model.parts()[0].edges.points[0].pos, [1.0, 2.0, 3.0]);
    assert_eq!(model.joints().len(), 1);
    let joint = &model.joints()[0];
    assert_eq!(joint.id, 7);
    assert_eq!(
        (joint.parent.as_str(), joint.child.as_str()),
        ("base", "arm")
    );
    // The stored axis is the normalised one.
    assert_eq!(joint.axis, [0.0, 0.0, 1.0]);
    assert_eq!(
        (joint.origin, joint.min_rad, joint.max_rad),
        ([1.0, 0.0, 0.0], -1.0, 1.0)
    );
}

#[test]
fn root_pose_components_above_1e15_are_rejected() {
    let model = three_link_arm();
    let limit = 1.0e15_f32;
    let above = limit.next_up();
    let at = |value: f32, index: usize| {
        let mut translation = Vector3::zeros();
        let mut coords = [0.0_f32, 0.0, 0.0, 1.0];
        if index < 3 {
            translation[index] = value;
        } else {
            coords[index - 3] = value;
        }
        let rotation = UnitQuaternion::new_unchecked(Quaternion::new(
            coords[3], coords[0], coords[1], coords[2],
        ));
        Pose6D::from_parts(rotation, translation)
    };
    for index in 0..7 {
        for sign in [1.0_f32, -1.0] {
            assert_eq!(
                model.part_poses(&at(sign * above, index), &[0.0, 0.0]),
                Err(PoseError::NonFiniteInput),
                "component {index}, sign {sign}"
            );
            assert!(
                model
                    .part_poses(&at(sign * limit, index), &[0.0, 0.0])
                    .is_ok(),
                "component {index}, sign {sign}"
            );
        }
    }
}
