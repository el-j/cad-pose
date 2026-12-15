//! Articulated models: rigid parts connected by fixed and revolute joints.
//!
//! An [`ArticulatedModel`] is a tree of [`ArticulatedPart`]s. One part is the root; every other
//! part hangs from exactly one parent through a [`Joint`]. Given the object-to-camera pose of the
//! root and one angle per joint, [`ArticulatedModel::part_poses`] places every part (forward
//! kinematics), and [`ArticulatedModel::merged`] moves every part's edge and outline points into
//! the root frame so the whole assembly can be tracked as one model.
//!
//! # Frames
//!
//! A joint's `axis`, `origin` and mount `parent_point`s are expressed in the parent part's frame.
//! At angle 0 the child frame coincides with the parent frame, so a child's points (and its
//! mount `child_point`s) are written in the parent frame of the assembled pose at angle 0. At
//! angle `θ` the child is turned by `θ` about the axis through `origin`, right-handed (counter-
//! clockwise looking down the axis towards its base):
//!
//! `p_parent = origin + R(axis, θ) · (p_child − origin)`.
//!
//! # Example
//!
//! ```
//! use cad_pose::articulated::{ArticulatedModel, ArticulatedPart, Joint, JointKind};
//! use cad_pose::Pose6D;
//!
//! let part = |id: &str| ArticulatedPart { id: id.into(), ..Default::default() };
//! // A door hinged about +y through x = -0.4, opening at most 1.2 rad.
//! let hinge = Joint {
//!     id: 1,
//!     parent: "frame".into(),
//!     child: "door".into(),
//!     kind: JointKind::Revolute,
//!     axis: [0.0, 1.0, 0.0],
//!     origin: [-0.4, 0.0, 0.0],
//!     min_rad: 0.0,
//!     max_rad: 1.2,
//!     mounts: Vec::new(),
//! };
//! let model = ArticulatedModel::new(vec![part("frame"), part("door")], vec![hinge], "frame")?;
//! let poses = model.part_poses(&Pose6D::identity(), &[std::f32::consts::FRAC_PI_2])?;
//! // Clamped to 1.2 rad; the hinge line itself does not move.
//! assert!((poses[1].1.rotation.angle() - 1.2).abs() < 1e-6);
//! let on_hinge = poses[1].1.transform_point([-0.4, 0.5, 0.0]);
//! assert!((on_hinge[0] + 0.4).abs() < 1e-6 && on_hinge[2].abs() < 1e-6);
//! # Ok::<(), cad_pose::PoseError>(())
//! ```

mod solve;

pub use solve::{ArticulatedSolution, refine_articulated, refine_articulated_with_mounts};

use std::collections::{HashMap, HashSet};

use nalgebra::{Unit, UnitQuaternion, Vector3};

use crate::camera::Pose6D;
use crate::contour::ContourModel;
use crate::edge_model::{EdgeModel, EdgePoint};
use crate::error::PoseError;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// How a [`Joint`] lets its child part move relative to its parent part.
///
/// The enum is `#[non_exhaustive]`: a later release may add a kind (a prismatic joint, say), so a
/// `match` outside this crate needs a wildcard arm.
///
/// ```
/// use cad_pose::JointKind;
///
/// assert_ne!(JointKind::Fixed, JointKind::Revolute);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[non_exhaustive]
pub enum JointKind {
    /// The child is rigidly attached: it never moves relative to the parent. Its limits must
    /// both be `0.0`, and its angle is ignored (it still takes a slot in the angle vector).
    Fixed,
    /// The child turns about the joint axis by an angle clamped into `[min_rad, max_rad]`.
    Revolute,
}

/// A pair of points, one on each side of a joint, that coincide when the joint is mated.
///
/// Mounts are carried for consumers that fit joint angles to observations (for example a
/// suspension arm bolted to a subframe at its pivots); forward kinematics does not use them.
///
/// ```
/// use cad_pose::Mount;
///
/// // A pivot bolt on the joint axis is at the same place in both frames.
/// let pivot = Mount { parent_point: [0.2, 0.0, 0.1], child_point: [0.2, 0.0, 0.1] };
/// assert_eq!(pivot.parent_point, pivot.child_point);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Mount {
    /// The point in the parent part's frame.
    pub parent_point: [f32; 3],
    /// The point in the child part's frame (the parent frame at angle 0).
    pub child_point: [f32; 3],
}

/// Where a joint's mount point was seen in the image, for
/// [`refine_articulated_with_mounts`].
///
/// The observed point is the mount's `child_point`, which moves with the joint's child part
/// (see [`Mount`]). `weight` scales the observation's squared pixel error in the solver's cost:
/// `0.5 · weight · (Δu² + Δv²)`, next to the robust cost of the edge points (whose residuals are
/// in pixels too). A weight of `0.0` makes the observation have no effect at all.
///
/// The weight is unitless: it says how many in-scale edge points one observation counts as. A
/// few mounts compete with hundreds of edge points, so tens are typical and a weight of `1.0`
/// is usually far too weak to decide anything the image leaves open. The cost
/// grows linearly with the weight; one so large that it overflows to infinity (around `1e38`
/// here) leaves nothing to improve, so the start is returned unchanged, with infinite costs
/// and no error.
///
/// ```
/// use cad_pose::MountObservation;
///
/// // Mount 0 of joint 4 was detected at pixel (412.5, 230.0); weight 30 makes it count as
/// // about thirty edge points.
/// let seen = MountObservation { joint_id: 4, mount_index: 0, pixel: [412.5, 230.0], weight: 30.0 };
/// assert_eq!(seen.pixel, [412.5, 230.0]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct MountObservation {
    /// [`Joint::id`] of the joint whose mount was seen.
    pub joint_id: u32,
    /// Index of the mount in that joint's [`Joint::mounts`].
    pub mount_index: usize,
    /// Observed image position `[u, v]` of the mount's child point, in pixels of the full-size
    /// image (finite, at most `1e15` in magnitude).
    pub pixel: [f32; 2],
    /// Unitless weight of the observation (finite, not negative): how many in-scale edge points
    /// it counts as. Tens are typical; `1.0` is usually far too weak. `0.0` drops it.
    pub weight: f32,
}

/// A joint connecting a parent part to a child part.
///
/// ```
/// use cad_pose::{Joint, JointKind};
///
/// // A hinge about +z through x = 1, limited to a quarter turn either way.
/// let hinge = Joint {
///     id: 1,
///     parent: "base".into(),
///     child: "arm".into(),
///     kind: JointKind::Revolute,
///     axis: [0.0, 0.0, 1.0],
///     origin: [1.0, 0.0, 0.0],
///     min_rad: -std::f32::consts::FRAC_PI_2,
///     max_rad: std::f32::consts::FRAC_PI_2,
///     mounts: Vec::new(),
/// };
/// assert_eq!(hinge.kind, JointKind::Revolute);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Joint {
    /// Joint id, unique within a model.
    pub id: u32,
    /// Id of the parent part.
    pub parent: String,
    /// Id of the child part.
    pub child: String,
    /// Kind of motion the joint allows.
    pub kind: JointKind,
    /// Rotation axis in the parent part's frame. Any finite non-zero vector; the model stores
    /// it normalised. Checked for every kind, [`JointKind::Fixed`] included.
    pub axis: [f32; 3],
    /// A point on the rotation axis, in the parent part's frame.
    pub origin: [f32; 3],
    /// Lower angle limit in radians (finite, at most `max_rad`).
    pub min_rad: f32,
    /// Upper angle limit in radians (finite, at least `min_rad`).
    pub max_rad: f32,
    /// Points that coincide when the joint is mated (finite).
    pub mounts: Vec<Mount>,
}

/// One rigid part of an [`ArticulatedModel`], with the points used to track it.
///
/// ```
/// use cad_pose::{ArticulatedPart, ContourModel, EdgeModel};
///
/// let part = ArticulatedPart {
///     id: "base".into(),
///     edges: EdgeModel::default(),
///     contour: ContourModel::default(),
/// };
/// assert!(part.edges.is_empty());
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ArticulatedPart {
    /// Part id, unique within a model.
    pub id: String,
    /// Crease and boundary points of the part, in the part's own frame.
    pub edges: EdgeModel,
    /// Interior edge points for outline selection, in the part's own frame.
    pub contour: ContourModel,
}

/// One step of forward kinematics: `child` is placed from `parent` through `joint`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Link {
    /// Index of the child part.
    child: usize,
    /// Index of the parent part.
    parent: usize,
    /// Index of the joint (and of its angle).
    joint: usize,
}

/// A validated tree of rigid parts connected by joints.
///
/// Built with [`ArticulatedModel::new`], which checks every rule listed there. Angles are given
/// as a slice with one entry per joint: `angles[i]` belongs to the `i`-th joint passed to `new`
/// (fixed joints included). Results list parts in the order they were passed to `new`.
///
/// ```
/// use cad_pose::{ArticulatedModel, ArticulatedPart, Joint, JointKind, Pose6D};
///
/// let part = |id: &str| ArticulatedPart { id: id.into(), ..Default::default() };
/// let hinge = Joint {
///     id: 1,
///     parent: "base".into(),
///     child: "arm".into(),
///     kind: JointKind::Revolute,
///     axis: [0.0, 0.0, 1.0],
///     origin: [1.0, 0.0, 0.0],
///     min_rad: -3.0,
///     max_rad: 3.0,
///     mounts: Vec::new(),
/// };
/// let model = ArticulatedModel::new(vec![part("base"), part("arm")], vec![hinge], "base")?;
/// let poses = model.part_poses(&Pose6D::identity(), &[std::f32::consts::FRAC_PI_2])?;
/// let tip = poses[1].1.transform_point([2.0, 0.0, 0.0]);
/// assert!((tip[0] - 1.0).abs() < 1e-6 && (tip[1] - 1.0).abs() < 1e-6);
/// # Ok::<(), cad_pose::PoseError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ArticulatedModel {
    parts: Vec<ArticulatedPart>,
    /// The joints as given, with normalised axes.
    joints: Vec<Joint>,
    /// Index of the root part.
    root: usize,
    /// Every non-root part once, each after its parent (breadth-first from the root).
    links: Vec<Link>,
    /// Per part (indexed like `parts`): the parent part and the joint it hangs from; `None` for
    /// the root.
    parent_of: Vec<Option<(usize, usize)>>,
}

const DUPLICATE_PART: &str = "duplicate part id";
const TOO_MANY_PARTS: &str = "more parts than a u32 tag can number";
const UNKNOWN_ROOT: &str = "root part does not exist";
const DUPLICATE_JOINT: &str = "duplicate joint id";
const UNKNOWN_PARENT: &str = "joint parent part does not exist";
const UNKNOWN_CHILD: &str = "joint child part does not exist";
const SELF_JOINT: &str = "joint parent and child are the same part";
const AXIS_NOT_FINITE: &str = "joint axis is not finite";
const AXIS_ZERO: &str = "joint axis is zero";
const ORIGIN_NOT_FINITE: &str = "joint origin is not finite";
const LIMIT_NOT_FINITE: &str = "joint limit is not finite";
const LIMITS_REVERSED: &str = "joint min_rad is greater than max_rad";
const FIXED_WITH_RANGE: &str = "fixed joint limits are not zero";
const MOUNT_NOT_FINITE: &str = "joint mount point is not finite";
const ROOT_HAS_PARENT: &str = "root part has a parent joint";
const TWO_PARENTS: &str = "part has more than one parent joint";
const NO_PARENT: &str = "part has no parent joint";
const CYCLE: &str = "joints form a cycle";
const ANGLE_COUNT: &str = "angle count does not match joint count";
const POSE_BUFFER: &str = "pose buffer length does not match part count";

fn invalid(reason: &'static str) -> PoseError {
    PoseError::InvalidJoint { reason }
}

fn all_finite(v: [f32; 3]) -> bool {
    v.iter().all(|c| c.is_finite())
}

/// Normalises a joint axis.
///
/// The norm is computed in `f64`, where the square of any finite `f32` neither overflows
/// (`f32::MAX²` ≈ 1.2e77) nor underflows (the smallest subnormal squared, ≈ 2e-90, is a normal
/// `f64`). So every finite non-zero axis, however tiny or huge, has a well-defined direction
/// and is accepted; only an exactly zero vector is rejected. No threshold is involved.
fn unit_axis(axis: [f32; 3]) -> Result<[f32; 3], PoseError> {
    if !all_finite(axis) {
        return Err(invalid(AXIS_NOT_FINITE));
    }
    let [x, y, z] = axis.map(f64::from);
    let norm = (x * x + y * y + z * z).sqrt();
    if norm == 0.0 {
        return Err(invalid(AXIS_ZERO));
    }
    Ok([(x / norm) as f32, (y / norm) as f32, (z / norm) as f32])
}

/// Checks the fields of one joint and returns it with a normalised axis.
fn checked_joint(mut joint: Joint) -> Result<Joint, PoseError> {
    joint.axis = unit_axis(joint.axis)?;
    if !all_finite(joint.origin) {
        return Err(invalid(ORIGIN_NOT_FINITE));
    }
    if !(joint.min_rad.is_finite() && joint.max_rad.is_finite()) {
        return Err(invalid(LIMIT_NOT_FINITE));
    }
    if joint.min_rad > joint.max_rad {
        return Err(invalid(LIMITS_REVERSED));
    }
    if joint.kind == JointKind::Fixed && (joint.min_rad != 0.0 || joint.max_rad != 0.0) {
        return Err(invalid(FIXED_WITH_RANGE));
    }
    let mount_finite = |m: &Mount| all_finite(m.parent_point) && all_finite(m.child_point);
    if !joint.mounts.iter().all(mount_finite) {
        return Err(invalid(MOUNT_NOT_FINITE));
    }
    Ok(joint)
}

/// Child-to-parent transform of a validated joint at `angle` (not yet clamped).
fn joint_transform(joint: &Joint, angle: f32) -> Pose6D {
    // `clamp` panics only for NaN or reversed bounds; `new` guarantees finite, ordered limits.
    // A fixed joint's limits are both 0, so it yields exactly the identity.
    let angle = angle.clamp(joint.min_rad, joint.max_rad);
    let axis = Unit::new_unchecked(Vector3::from(joint.axis));
    let rotation = UnitQuaternion::from_axis_angle(&axis, angle);
    let origin = Vector3::from(joint.origin);
    Pose6D::from_parts(rotation, origin - rotation * origin)
}

/// Largest magnitude accepted for a root-pose component, as for every other coordinate the
/// crate takes (see [`PoseError::NonFiniteInput`]).
const MAX_COORD: f32 = 1.0e15;

/// `true` when every quaternion and translation component of `pose` is finite and at most
/// [`MAX_COORD`] in magnitude.
fn pose_in_range(pose: &Pose6D) -> bool {
    let ok = |c: &f32| c.is_finite() && c.abs() <= MAX_COORD;
    pose.rotation.coords.iter().all(ok) && pose.translation.iter().all(ok)
}

/// `p` moved by `pose` (position transformed; direction and normals rotated) and tagged `tag`.
pub(crate) fn moved_point(p: &EdgePoint, pose: &Pose6D, tag: u32) -> EdgePoint {
    EdgePoint {
        pos: pose.transform_point(p.pos),
        dir: pose.transform_vector(p.dir),
        normal_a: pose.transform_vector(p.normal_a),
        normal_b: p.normal_b.map(|n| pose.transform_vector(n)),
        tag,
    }
}

impl ArticulatedModel {
    /// Validates a part tree and builds the model.
    ///
    /// Joint axes are normalised on store (see [`Joint::axis`]). The checks run in this order and
    /// the first violation is returned as [`PoseError::InvalidJoint`] with the quoted reason:
    ///
    /// 1. Part ids are unique: `"duplicate part id"`.
    /// 2. The part count fits a `u32` tag: `"more parts than a u32 tag can number"`.
    /// 3. `root` names a part (so an empty model is rejected here): `"root part does not exist"`.
    /// 4. Each joint, in input order:
    ///    - its id is unique: `"duplicate joint id"`;
    ///    - its parent exists: `"joint parent part does not exist"`;
    ///    - its child exists: `"joint child part does not exist"`;
    ///    - parent and child differ: `"joint parent and child are the same part"`;
    ///    - its axis is finite: `"joint axis is not finite"`;
    ///    - its axis is not the zero vector: `"joint axis is zero"`;
    ///    - its origin is finite: `"joint origin is not finite"`;
    ///    - both limits are finite: `"joint limit is not finite"`;
    ///    - `min_rad <= max_rad`: `"joint min_rad is greater than max_rad"`;
    ///    - a fixed joint has `min_rad == max_rad == 0`: `"fixed joint limits are not zero"`;
    ///    - every mount point is finite: `"joint mount point is not finite"`;
    ///    - its child is not the root: `"root part has a parent joint"`;
    ///    - its child has no earlier parent joint (this also catches two joints between the same
    ///      pair of parts): `"part has more than one parent joint"`.
    /// 5. Every non-root part, in input order, has a parent joint: `"part has no parent joint"`.
    /// 6. Every part is reachable from the root: `"joints form a cycle"`. Once rules 4 and 5
    ///    hold, every part has exactly one parent and the root none, so a part that cannot be
    ///    reached lies on (or hangs from) a cycle of parent links.
    ///
    /// The tree is walked iteratively, so arbitrarily deep chains are fine.
    ///
    /// # Errors
    ///
    /// [`PoseError::InvalidJoint`] as listed above.
    ///
    /// ```
    /// use cad_pose::{ArticulatedModel, ArticulatedPart, Joint, JointKind, PoseError};
    ///
    /// let part = |id: &str| ArticulatedPart { id: id.into(), ..Default::default() };
    /// let bracket = Joint {
    ///     id: 1,
    ///     parent: "body".into(),
    ///     child: "bracket".into(),
    ///     kind: JointKind::Fixed,
    ///     axis: [0.0, 0.0, 0.0],
    ///     origin: [0.0; 3],
    ///     min_rad: 0.0,
    ///     max_rad: 0.0,
    ///     mounts: Vec::new(),
    /// };
    /// let result = ArticulatedModel::new(vec![part("body"), part("bracket")], vec![bracket], "body");
    /// assert_eq!(result, Err(PoseError::InvalidJoint { reason: "joint axis is zero" }));
    /// ```
    pub fn new(
        parts: Vec<ArticulatedPart>,
        joints: Vec<Joint>,
        root: &str,
    ) -> Result<Self, PoseError> {
        let mut index: HashMap<&str, usize> = HashMap::with_capacity(parts.len());
        for (i, part) in parts.iter().enumerate() {
            if index.insert(part.id.as_str(), i).is_some() {
                return Err(invalid(DUPLICATE_PART));
            }
        }
        if u32::try_from(parts.len()).is_err() {
            return Err(invalid(TOO_MANY_PARTS));
        }
        let root = *index.get(root).ok_or_else(|| invalid(UNKNOWN_ROOT))?;

        let mut ids = HashSet::with_capacity(joints.len());
        // Per part: the (parent part, joint) it hangs from.
        let mut parent_of: Vec<Option<(usize, usize)>> = vec![None; parts.len()];
        let mut checked = Vec::with_capacity(joints.len());
        let mut joint_child = Vec::with_capacity(joints.len());
        for (j, joint) in joints.into_iter().enumerate() {
            if !ids.insert(joint.id) {
                return Err(invalid(DUPLICATE_JOINT));
            }
            let parent = *index
                .get(joint.parent.as_str())
                .ok_or_else(|| invalid(UNKNOWN_PARENT))?;
            let child = *index
                .get(joint.child.as_str())
                .ok_or_else(|| invalid(UNKNOWN_CHILD))?;
            if parent == child {
                return Err(invalid(SELF_JOINT));
            }
            checked.push(checked_joint(joint)?);
            if child == root {
                return Err(invalid(ROOT_HAS_PARENT));
            }
            if parent_of[child].replace((parent, j)).is_some() {
                return Err(invalid(TWO_PARENTS));
            }
            joint_child.push(child);
        }
        // `index` borrows `parts`, which is moved into the model below.
        drop(index);

        // Children of every part, as joint indices (in the order of the child parts).
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); parts.len()];
        for (child, slot) in parent_of.iter().enumerate() {
            match *slot {
                Some((parent, joint)) => children[parent].push(joint),
                None if child != root => return Err(invalid(NO_PARENT)),
                None => {}
            }
        }
        // Breadth-first walk from the root; each part is visited once, after its parent.
        let mut links: Vec<Link> = Vec::with_capacity(parts.len() - 1);
        let mut frontier = root;
        for head in 0.. {
            for &joint in &children[frontier] {
                links.push(Link {
                    child: joint_child[joint],
                    parent: frontier,
                    joint,
                });
            }
            match links.get(head) {
                Some(link) => frontier = link.child,
                None => break,
            }
        }
        if links.len() + 1 != parts.len() {
            return Err(invalid(CYCLE));
        }

        Ok(Self {
            parts,
            joints: checked,
            root,
            links,
            parent_of,
        })
    }

    /// The parts, in the order they were passed to [`new`](ArticulatedModel::new).
    ///
    /// ```
    /// use cad_pose::{ArticulatedModel, ArticulatedPart};
    ///
    /// let solo = ArticulatedPart { id: "solo".into(), ..Default::default() };
    /// let model = ArticulatedModel::new(vec![solo], Vec::new(), "solo")?;
    /// assert_eq!(model.parts()[0].id, "solo");
    /// # Ok::<(), cad_pose::PoseError>(())
    /// ```
    #[must_use]
    pub fn parts(&self) -> &[ArticulatedPart] {
        &self.parts
    }

    /// The joints, in the order they were passed to [`new`](ArticulatedModel::new) (so
    /// `joints()[i]` is the joint of `angles[i]`), each with its axis normalised.
    ///
    /// ```
    /// use cad_pose::{ArticulatedModel, ArticulatedPart, Joint, JointKind};
    ///
    /// let part = |id: &str| ArticulatedPart { id: id.into(), ..Default::default() };
    /// let hinge = Joint {
    ///     id: 1,
    ///     parent: "base".into(),
    ///     child: "arm".into(),
    ///     kind: JointKind::Revolute,
    ///     axis: [0.0, 0.0, 4.0],
    ///     origin: [0.0; 3],
    ///     min_rad: -1.0,
    ///     max_rad: 1.0,
    ///     mounts: Vec::new(),
    /// };
    /// let model = ArticulatedModel::new(vec![part("base"), part("arm")], vec![hinge], "base")?;
    /// assert_eq!(model.joints()[0].axis, [0.0, 0.0, 1.0]);
    /// # Ok::<(), cad_pose::PoseError>(())
    /// ```
    #[must_use]
    pub fn joints(&self) -> &[Joint] {
        &self.joints
    }

    /// Id of the root part.
    ///
    /// ```
    /// use cad_pose::{ArticulatedModel, ArticulatedPart};
    ///
    /// let solo = ArticulatedPart { id: "solo".into(), ..Default::default() };
    /// let model = ArticulatedModel::new(vec![solo], Vec::new(), "solo")?;
    /// assert_eq!(model.root(), "solo");
    /// # Ok::<(), cad_pose::PoseError>(())
    /// ```
    #[must_use]
    pub fn root(&self) -> &str {
        &self.parts[self.root].id
    }

    /// The parent part and the joint that part `part` (an index into [`parts`](Self::parts))
    /// hangs from; `None` for the root part and for an index out of range.
    pub(crate) fn parent_link(&self, part: usize) -> Option<(usize, usize)> {
        self.parent_of.get(part).copied().flatten()
    }

    /// Number of joints, and so the length of the angle slice the other methods take.
    ///
    /// ```
    /// use cad_pose::{ArticulatedModel, ArticulatedPart};
    ///
    /// let solo = ArticulatedPart { id: "solo".into(), ..Default::default() };
    /// let model = ArticulatedModel::new(vec![solo], Vec::new(), "solo")?;
    /// assert_eq!(model.joint_count(), 0);
    /// # Ok::<(), cad_pose::PoseError>(())
    /// ```
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.joints.len()
    }

    /// Object-to-camera pose of every part, in the order the parts were passed to [`new`].
    ///
    /// The root part gets `root_pose`; every other part gets its parent's pose composed with the
    /// child-to-parent transform of its joint (see the [module docs](self)). `angles[i]` is the
    /// angle of the `i`-th joint passed to [`new`]; each is clamped into that joint's
    /// `[min_rad, max_rad]`, so a fixed joint's angle has no effect. The work is one pass over
    /// the tree; it allocates a scratch vector of poses, the returned vector and its part-id
    /// strings.
    ///
    /// # Errors
    ///
    /// - [`PoseError::InvalidJoint`] with reason `"angle count does not match joint count"` when
    ///   `angles.len() != self.joint_count()`.
    /// - [`PoseError::NonFiniteInput`] when an angle (fixed joints included) is NaN or infinite,
    ///   or when a component of `root_pose` (the four quaternion coordinates and the three
    ///   translation components) is NaN, infinite or above `1e15` in magnitude, the bound every
    ///   coordinate input of the crate has.
    ///
    /// [`new`]: ArticulatedModel::new
    ///
    /// ```
    /// use cad_pose::{ArticulatedModel, ArticulatedPart, Joint, JointKind, Pose6D};
    /// use nalgebra::{UnitQuaternion, Vector3};
    ///
    /// let part = |id: &str| ArticulatedPart { id: id.into(), ..Default::default() };
    /// let lid = Joint {
    ///     id: 1,
    ///     parent: "box".into(),
    ///     child: "lid".into(),
    ///     kind: JointKind::Revolute,
    ///     axis: [1.0, 0.0, 0.0],
    ///     origin: [0.0, 0.0, 0.5],
    ///     min_rad: 0.0,
    ///     max_rad: 1.5,
    ///     mounts: Vec::new(),
    /// };
    /// let model = ArticulatedModel::new(vec![part("box"), part("lid")], vec![lid], "box")?;
    /// let root = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 2.0));
    /// // 9.0 rad is clamped to the 1.5 rad limit.
    /// let poses = model.part_poses(&root, &[9.0])?;
    /// assert_eq!(poses[0], ("box".to_string(), root));
    /// assert!((poses[1].1.rotation.angle() - 1.5).abs() < 1e-6);
    /// # Ok::<(), cad_pose::PoseError>(())
    /// ```
    pub fn part_poses(
        &self,
        root_pose: &Pose6D,
        angles: &[f32],
    ) -> Result<Vec<(String, Pose6D)>, PoseError> {
        let mut poses = vec![*root_pose; self.parts.len()];
        self.part_poses_into(root_pose, angles, &mut poses)?;
        Ok(self
            .parts
            .iter()
            .map(|part| part.id.clone())
            .zip(poses)
            .collect())
    }

    /// [`part_poses`](Self::part_poses) without allocating: writes the pose of `parts()[i]`
    /// into `out[i]`. Checks and errors are those of `part_poses`, plus
    /// [`PoseError::InvalidJoint`] with reason `"pose buffer length does not match part count"`
    /// when `out.len() != parts().len()`; on any error `out` is left untouched.
    pub(crate) fn part_poses_into(
        &self,
        root_pose: &Pose6D,
        angles: &[f32],
        out: &mut [Pose6D],
    ) -> Result<(), PoseError> {
        self.check_inputs(root_pose, angles)?;
        if out.len() != self.parts.len() {
            return Err(invalid(POSE_BUFFER));
        }
        self.propagate(root_pose, angles, out);
        Ok(())
    }

    /// Every part's edge and outline points moved into the root part's frame, as one model.
    ///
    /// Parts are concatenated in the order they were passed to [`new`]; each point's
    /// position is transformed and its direction and normals rotated by the part's pose
    /// relative to the root (as [`part_poses`] with an identity root pose), and its `tag` is set
    /// to the part's index in that order. Angles are checked and clamped as in [`part_poses`].
    ///
    /// # Errors
    ///
    /// The angle errors of [`part_poses`].
    ///
    /// [`new`]: ArticulatedModel::new
    /// [`part_poses`]: ArticulatedModel::part_poses
    ///
    /// ```
    /// use cad_pose::{ArticulatedModel, ArticulatedPart, EdgeModel, EdgePoint, Joint, JointKind};
    ///
    /// let point = EdgePoint {
    ///     pos: [2.0, 0.0, 0.0],
    ///     dir: [1.0, 0.0, 0.0],
    ///     normal_a: [0.0, 0.0, 1.0],
    ///     normal_b: None,
    ///     tag: 7,
    /// };
    /// let part = |id: &str| ArticulatedPart {
    ///     id: id.into(),
    ///     edges: EdgeModel { points: vec![point] },
    ///     ..Default::default()
    /// };
    /// let hinge = Joint {
    ///     id: 1,
    ///     parent: "base".into(),
    ///     child: "arm".into(),
    ///     kind: JointKind::Revolute,
    ///     axis: [0.0, 0.0, 1.0],
    ///     origin: [1.0, 0.0, 0.0],
    ///     min_rad: -3.0,
    ///     max_rad: 3.0,
    ///     mounts: Vec::new(),
    /// };
    /// let model = ArticulatedModel::new(vec![part("base"), part("arm")], vec![hinge], "base")?;
    /// let (edges, contour) = model.merged(&[std::f32::consts::FRAC_PI_2])?;
    /// assert_eq!(edges.len(), 2);
    /// assert!(contour.is_empty());
    /// assert_eq!((edges.points[0].tag, edges.points[1].tag), (0, 1));
    /// assert_eq!(edges.points[0].pos, [2.0, 0.0, 0.0]);
    /// assert!((edges.points[1].pos[1] - 1.0).abs() < 1e-6);
    /// # Ok::<(), cad_pose::PoseError>(())
    /// ```
    pub fn merged(&self, angles: &[f32]) -> Result<(EdgeModel, ContourModel), PoseError> {
        self.check_angles(angles)?;
        let identity = Pose6D::identity();
        let mut poses = vec![identity; self.parts.len()];
        self.propagate(&identity, angles, &mut poses);

        let edge_total = self.parts.iter().map(|p| p.edges.points.len()).sum();
        let contour_total = self.parts.iter().map(|p| p.contour.points.len()).sum();
        let mut edges = Vec::with_capacity(edge_total);
        let mut contour = Vec::with_capacity(contour_total);
        // `new` guarantees the part count fits a u32, so the tags are exact.
        for ((part, pose), tag) in self.parts.iter().zip(&poses).zip(0u32..) {
            let moved = |p: &EdgePoint| moved_point(p, pose, tag);
            edges.extend(part.edges.points.iter().map(moved));
            contour.extend(part.contour.points.iter().map(moved));
        }
        Ok((
            EdgeModel { points: edges },
            ContourModel { points: contour },
        ))
    }

    /// The checks of [`part_poses`](Self::part_poses): the angle count, then finite angles, then
    /// a root pose whose components are finite and at most `1e15` in magnitude.
    fn check_inputs(&self, root_pose: &Pose6D, angles: &[f32]) -> Result<(), PoseError> {
        self.check_angles(angles)?;
        if pose_in_range(root_pose) {
            Ok(())
        } else {
            Err(PoseError::NonFiniteInput)
        }
    }

    /// Rejects an angle slice of the wrong length or with a non-finite entry.
    fn check_angles(&self, angles: &[f32]) -> Result<(), PoseError> {
        if angles.len() != self.joints.len() {
            return Err(invalid(ANGLE_COUNT));
        }
        if !angles.iter().all(|a| a.is_finite()) {
            return Err(PoseError::NonFiniteInput);
        }
        Ok(())
    }

    /// Writes every part's pose into `out` (indexed like `self.parts`, same length) in one pass
    /// over the links, parents before children.
    fn propagate(&self, root_pose: &Pose6D, angles: &[f32], out: &mut [Pose6D]) {
        out[self.root] = *root_pose;
        for link in &self.links {
            let local = joint_transform(&self.joints[link.joint], angles[link.joint]);
            out[link.child] = out[link.parent].compose(&local);
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]

    use super::*;

    fn part(id: &str) -> ArticulatedPart {
        ArticulatedPart {
            id: id.into(),
            ..Default::default()
        }
    }

    fn hinge(id: u32, parent: &str, child: &str, origin: [f32; 3]) -> Joint {
        Joint {
            id,
            parent: parent.into(),
            child: child.into(),
            kind: JointKind::Revolute,
            axis: [0.0, 0.0, 1.0],
            origin,
            min_rad: -3.0,
            max_rad: 3.0,
            mounts: Vec::new(),
        }
    }

    /// `hand` (listed first) <- `arm` <- `base` (root, listed last).
    fn chain() -> ArticulatedModel {
        ArticulatedModel::new(
            vec![part("hand"), part("arm"), part("base")],
            vec![
                hinge(1, "base", "arm", [1.0, 0.0, 0.0]),
                hinge(2, "arm", "hand", [2.0, 0.0, 0.0]),
            ],
            "base",
        )
        .expect("valid tree")
    }

    #[test]
    fn part_poses_into_fills_the_buffer_like_part_poses() {
        let model = chain();
        let root = Pose6D::from_parts(
            UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3),
            Vector3::new(0.5, -0.25, 2.0),
        );
        let angles = [0.4, -0.7];
        let mut out = [Pose6D::identity(); 3];
        model
            .part_poses_into(&root, &angles, &mut out)
            .expect("valid input");
        let reference = model.part_poses(&root, &angles).expect("valid input");
        for (pose, (_, expected)) in out.iter().zip(&reference) {
            assert_eq!(pose, expected);
        }
        assert_eq!(out[2], root);
    }

    #[test]
    fn part_poses_into_checks_its_inputs_and_leaves_the_buffer_alone_on_error() {
        let model = chain();
        let marker = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(9.0, 9.0, 9.0));
        let root = Pose6D::identity();
        for len in [0, 2, 4] {
            let mut out = vec![marker; len];
            assert_eq!(
                model.part_poses_into(&root, &[0.0, 0.0], &mut out),
                Err(PoseError::InvalidJoint {
                    reason: "pose buffer length does not match part count"
                })
            );
            assert!(out.iter().all(|pose| *pose == marker));
        }
        let mut out = [marker; 3];
        assert_eq!(
            model.part_poses_into(&root, &[0.0], &mut out),
            Err(PoseError::InvalidJoint {
                reason: "angle count does not match joint count"
            })
        );
        assert_eq!(
            model.part_poses_into(&root, &[0.0, f32::NAN], &mut out),
            Err(PoseError::NonFiniteInput)
        );
        let far = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 2e15));
        assert_eq!(
            model.part_poses_into(&far, &[0.0, 0.0], &mut out),
            Err(PoseError::NonFiniteInput)
        );
        assert!(out.iter().all(|pose| *pose == marker));
    }

    #[test]
    fn parent_links_name_the_parent_part_and_the_joint() {
        let model = chain();
        assert_eq!(model.parent_link(0), Some((1, 1)));
        assert_eq!(model.parent_link(1), Some((2, 0)));
        assert_eq!(model.parent_link(2), None);
        assert_eq!(model.parent_link(3), None);
    }

    #[test]
    fn moved_point_moves_position_and_rotates_directions() {
        let pose = Pose6D::from_parts(
            UnitQuaternion::from_axis_angle(&Vector3::z_axis(), std::f32::consts::FRAC_PI_2),
            Vector3::new(1.0, 2.0, 3.0),
        );
        let point = EdgePoint {
            pos: [1.0, 0.0, 0.0],
            dir: [0.0, 1.0, 0.0],
            normal_a: [1.0, 0.0, 0.0],
            normal_b: Some([0.0, 0.0, 1.0]),
            tag: 3,
        };
        let moved = moved_point(&point, &pose, 8);
        assert_eq!(moved.tag, 8);
        assert_eq!(moved.pos, pose.transform_point(point.pos));
        assert_eq!(moved.dir, pose.transform_vector(point.dir));
        assert_eq!(moved.normal_a, pose.transform_vector(point.normal_a));
        assert_eq!(moved.normal_b, Some(pose.transform_vector([0.0, 0.0, 1.0])));
        assert!((moved.pos[0] - 1.0).abs() < 1e-6 && (moved.pos[1] - 3.0).abs() < 1e-6);
        assert!((moved.dir[0] + 1.0).abs() < 1e-6 && moved.dir[1].abs() < 1e-6);
        let open = EdgePoint {
            normal_b: None,
            ..point
        };
        assert_eq!(moved_point(&open, &pose, 0).normal_b, None);
    }
}
