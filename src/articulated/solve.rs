//! Articulated Edge-ICP: the root pose and the joint angles of an [`ArticulatedModel`] fitted
//! together to one grayscale image.
//!
//! The solver is the rigid Edge-ICP of [`crate::icp`] with more unknowns. It uses the same
//! pyramid, distance fields, robust losses, per-point weights and cost guards (shared code:
//! `icp::align` and `icp::contribution`). Only the Gauss–Newton system grows: from 6 unknowns
//! to `6 + m`, where `m` is the number of joints that can move.
//!
//! # Structure
//!
//! `Articulated` implements `icp::Aligner` for the model. Each iteration of its level solver
//! asks `Articulated::assemble` for the normal equations. `assemble` adds one row per matched
//! image point into a `NormalEquations`, and `Articulated::cost` is the sum of the matching
//! robust costs. Mount observations are a second residual kind: `assemble` adds two rows (`u`
//! and `v`) per observation after the edge rows, and `cost` adds their squared errors after the
//! robust edge cost; the loop does not change. Without observations both are exactly the edge
//! terms, so [`refine_articulated`] is the empty-observation case of
//! [`refine_articulated_with_mounts`].

use nalgebra::{DMatrix, DVector, Unit, UnitQuaternion, Vector3, Vector6};

use super::{ArticulatedModel, JointKind, MAX_COORD, MountObservation, invalid};
use crate::camera::{PinholeIntrinsics, Pose6D};
use crate::distance_transform::DistanceFieldWorkspace;
use crate::error::PoseError;
use crate::icp::{
    Aligner, AlignerWorkspace, Contribution, Damping, GrayImage, IcpConfig, LevelParams,
    LevelStats, MIN_DEPTH, PointSource, RefinedPose, STEP_TOLERANCE, align, contribution,
    eval_robust_cost, measure_level_stats, sample_at,
};

/// Step, in radians, of the central finite difference that gives the Jacobian column of a
/// joint angle.
const ANGLE_STEP_RAD: f32 = 1e-3;

/// A final angle within this many radians of a joint limit is reported as at the limit.
const AT_LIMIT_RAD: f32 = 1e-4;

/// Number of pose unknowns: the twist `[wx, wy, wz, vx, vy, vz]` of the root pose.
const POSE_DOF: usize = 6;

const OBSERVATION_JOINT: &str = "observation joint does not exist";
const OBSERVATION_INDEX: &str = "observation mount index is out of range";

/// Result of [`refine_articulated`] and [`refine_articulated_with_mounts`].
///
/// Only the solver builds it: the struct is `#[non_exhaustive]`, so a later release can add a
/// field without breaking callers. Its fields are read like this:
///
/// ```
/// use cad_pose::ArticulatedSolution;
///
/// /// The joints the solver left against a limit, as `(joint index, angle)`.
/// fn pinned_joints(solution: &ArticulatedSolution) -> Vec<(usize, f32)> {
///     solution
///         .angles
///         .iter()
///         .zip(&solution.at_limit)
///         .enumerate()
///         .filter(|(_, (_, at_limit))| **at_limit)
///         .map(|(index, (angle, _))| (index, *angle))
///         .collect()
/// }
/// # let _ = pinned_joints;
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ArticulatedSolution {
    /// Refined object-to-camera pose of the root part (equal to `refined.pose`).
    pub root: Pose6D,
    /// One angle per joint, in the order of [`ArticulatedModel::joints`], each inside its
    /// joint's `[min_rad, max_rad]`. A fixed joint's angle is `0.0`.
    pub angles: Vec<f32>,
    /// Per joint: `true` when the solver moved the joint and its final angle is within `1e-4`
    /// rad of `min_rad` or of `max_rad`. A fixed joint, or a revolute joint with
    /// `min_rad == max_rad`, cannot move, so it is never at a limit (`false`).
    pub at_limit: Vec<bool>,
    /// Residual statistics and robust costs, exactly as [`crate::refine_edge_icp_with_contour`]
    /// reports them, taken over the points of every part at the returned root pose and angles.
    pub refined: RefinedPose,
}

/// Refines the root pose and the joint angles of an [`ArticulatedModel`] against a
/// single-channel 8-bit grayscale image.
///
/// This is [`refine_articulated_with_mounts`] without observations, and returns exactly what
/// that function returns for an empty observation slice.
///
/// The matched points are those of [`ArticulatedModel::merged`] at the current angles: each
/// part's [`EdgeModel`](crate::EdgeModel) points that face the camera, then each part's outline
/// points (see [`crate::refine_edge_icp_with_contour`]). They are matched, weighted and costed
/// exactly as in that function, and the same coarse-to-fine pyramid and `config` apply. With
/// only fixed joints the result is bit for bit that of `refine_edge_icp_with_contour` on the
/// merged model.
///
/// # Method
///
/// Levenberg–Marquardt over `6 + m` unknowns: the root pose (as a left-multiplied twist, with
/// the analytic Jacobian of the rigid solver) and the angles of the `m` revolute joints whose
/// range is not a single point. The Jacobian column of an angle is the central finite
/// difference, with a step of `1e-3` rad, of each matched point's distance-field residual; the
/// joint is turned both ways without clamping. A point that leaves the image, or comes within
/// 2 cm of the camera plane, at either side of the difference gets a `0` entry. A step is
/// accepted only if the robust cost does not increase. After each step every angle is clamped
/// into its range, and an angle that sits on a limit while the gradient pushes it outwards is
/// held fixed for that step.
///
/// An angle on which no matched point depends (for example the joint of a part without
/// visible points) has a zero Jacobian column. Its row of the normal equations is then zero
/// apart from the damping, so its step is exactly zero and the angle keeps its start value; it
/// is reported at a limit only if that value is within `1e-4` rad of one. A fixed or locked
/// joint (`min_rad == max_rad`) is not an unknown and is never reported at a limit.
///
/// Before solving, every start angle is clamped into its range (a fixed joint's to `0.0`). The
/// returned state is never worse than that start: if the full-resolution robust cost at the
/// end is above the one at `initial_root` and the clamped start angles, exactly that start is
/// returned. The function is deterministic.
///
/// Each iteration costs `O(n · (6 + d))` for `n` model points and `d` movable joints between a
/// point's part and the root, plus `O((6 + m)³)` for the dense factorization.
///
/// # Errors
///
/// Checked in this order:
///
/// - [`PoseError::InvalidJoint`] with reason `"angle count does not match joint count"` when
///   `initial_angles.len() != model.joint_count()`.
/// - [`PoseError::NonFiniteInput`] when a start angle is NaN or infinite, or a component of
///   `initial_root` is NaN, infinite or above `1e15` in magnitude (as
///   [`ArticulatedModel::part_poses`]).
/// - Then the errors of [`crate::refine_edge_icp_with_contour`]:
///   [`PoseError::InvalidIntrinsics`], [`PoseError::EmptyEdgeModel`] (no part has any point),
///   [`PoseError::ImageSizeMismatch`] and [`PoseError::NoVisibleEdges`].
///
/// ```
/// use cad_pose::{
///     AlignerWorkspace, ArticulatedModel, ArticulatedPart, IcpConfig, PinholeIntrinsics,
///     Pose6D, PoseError, refine_articulated,
/// };
///
/// let solo = ArticulatedPart { id: "solo".into(), ..Default::default() };
/// let model = ArticulatedModel::new(vec![solo], Vec::new(), "solo")?;
/// let camera = PinholeIntrinsics::new(500.0, 500.0, 32.0, 24.0, 64, 48);
/// let image = vec![0_u8; 64 * 48];
/// let mut workspace = AlignerWorkspace::new(64, 48);
/// let result = refine_articulated(
///     &model,
///     &image,
///     64,
///     48,
///     &camera,
///     Pose6D::identity(),
///     &[],
///     &IcpConfig::default(),
///     &mut workspace,
/// );
/// // A part without points cannot be tracked.
/// assert_eq!(result, Err(PoseError::EmptyEdgeModel));
/// # Ok::<(), PoseError>(())
/// ```
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors refine_edge_icp_with_contour, whose public 0.x signature is kept stable"
)]
pub fn refine_articulated(
    model: &ArticulatedModel,
    gray_image: &[u8],
    width: usize,
    height: usize,
    intrinsics: &PinholeIntrinsics,
    initial_root: Pose6D,
    initial_angles: &[f32],
    config: &IcpConfig,
    workspace: &mut AlignerWorkspace,
) -> Result<ArticulatedSolution, PoseError> {
    refine_articulated_with_mounts(
        model,
        gray_image,
        width,
        height,
        intrinsics,
        initial_root,
        initial_angles,
        &[],
        config,
        workspace,
    )
}

/// [`refine_articulated`] with mount observations: pixels where mount points of the model's
/// joints were seen, used as soft constraints next to the image edges.
///
/// Each [`MountObservation`] names a joint by [`Joint::id`](super::Joint::id) and one of its
/// [`mounts`](super::Joint::mounts). The mount's `child_point` is a point of the joint's child
/// part, written in that part's frame (the parent frame at angle 0, see [`Mount`](super::Mount)).
/// At the current root pose and angles it is projected into the image, and its pixel error
/// `e = projected − pixel` adds `0.5 · weight · (e_u² + e_v²)` to the cost that the solver
/// lowers and that [`RefinedPose::initial_robust_cost`] and
/// [`RefinedPose::final_robust_cost`] report. That is a plain least-squares term with no robust
/// loss: the caller vouches for the observations and sets how strongly they pull through
/// `weight`; the cost grows linearly with it. One pixel of mount error at weight `1.0` costs as
/// much as one pixel of edge distance well inside the robust loss's scale. Observations may
/// repeat (two equal observations act as one of twice the weight).
///
/// The weight is unitless: it says how many in-scale edge points one observation counts as. A
/// few mounts compete with hundreds of edge points, so tens are typical and a weight of `1.0`
/// is usually far too weak to decide an angle the image leaves open. The cost grows
/// linearly with the weight; one so large that it overflows to infinity (around `1e38` in the
/// test fixture) leaves nothing to improve, so the start is returned unchanged, with infinite
/// costs and no error. For example, for a disc turning
/// about its own axis, whose rim points only slide along the rim (their finite-difference angle
/// columns are noise), three mounts at weight `1.0` stop about halfway; at weight `30` they fix
/// the disc to a fraction of a millimetre (see `tests/articulated_mounts.rs`).
///
/// The statistics `mean_residual_px`, `inlier_ratio`, `inliers` and `converged` describe the
/// edge points only. Mounts are not image points: they never count as visible or as inliers,
/// so they cannot keep a level iterating without matched edges, nor prevent
/// [`PoseError::NoVisibleEdges`].
///
/// # Method
///
/// As in [`refine_articulated`], with two more rows in the normal equations per observation,
/// one for `e_u` and one for `e_v`, each with weight `weight` (the same as rows scaled by
/// `√weight`). Their Jacobian columns are those of the root pose (the analytic derivative of
/// the projection, as for edge points) and of the angle of every movable joint between the
/// mount's part and the root (the mount's own joint included): the central finite difference,
/// with a step of `1e-3` rad, of the projected pixel, a column entry being `0` when either
/// turned point is hidden.
///
/// Mount pixels are always computed with the full-resolution `intrinsics`, at the coarse level
/// too, where the edge residuals are in half-size pixels; so there the mounts weigh about four
/// times as much relative to the edges as at the fine level, whose result is returned.
///
/// A mount within 2 cm of the camera plane or behind the camera, like an edge point there, is
/// hidden: it adds no rows and no cost at that state. An observation with weight `0.0` (or
/// `-0.0`) is dropped after validation, so it changes nothing at all: the result equals the one
/// without it.
///
/// Every step is accepted only if this cost (edges and mounts) does not increase, and the
/// never-worse guarantee of [`refine_articulated`] holds for it. The function is deterministic.
/// Each iteration adds `O(k · (6 + d)²)` for `k` observations and `d` movable joints above a
/// mount's part; validation is `O(k · j)` for `j` joints.
///
/// # Errors
///
/// Checked in this order:
///
/// - The input errors of [`refine_articulated`]: [`PoseError::InvalidJoint`] for a wrong angle
///   count, then [`PoseError::NonFiniteInput`] for a bad start angle or root pose.
/// - Then the observations, in order; for each one:
///   - [`PoseError::InvalidJoint`] with reason `"observation joint does not exist"` when no
///     joint has id `joint_id`;
///   - [`PoseError::InvalidJoint`] with reason `"observation mount index is out of range"` when
///     `mount_index` is not below that joint's mount count;
///   - [`PoseError::NonFiniteInput`] when a pixel coordinate is NaN, infinite or above `1e15`
///     in magnitude;
///   - [`PoseError::NonFiniteInput`] when `weight` is NaN, infinite or negative.
/// - Then the image errors of [`refine_articulated`]: [`PoseError::InvalidIntrinsics`],
///   [`PoseError::EmptyEdgeModel`], [`PoseError::ImageSizeMismatch`] and
///   [`PoseError::NoVisibleEdges`].
///
/// ```
/// use cad_pose::{
///     AlignerWorkspace, ArticulatedModel, ArticulatedPart, IcpConfig, Joint, JointKind, Mount,
///     MountObservation, PinholeIntrinsics, Pose6D, PoseError, refine_articulated_with_mounts,
/// };
///
/// let part = |id: &str| ArticulatedPart { id: id.into(), ..Default::default() };
/// let bolt = Mount { parent_point: [0.1, 0.0, 0.0], child_point: [0.1, 0.0, 0.0] };
/// let hinge = Joint {
///     id: 3,
///     parent: "frame".into(),
///     child: "lid".into(),
///     kind: JointKind::Revolute,
///     axis: [0.0, 0.0, 1.0],
///     origin: [0.0; 3],
///     min_rad: 0.0,
///     max_rad: 1.5,
///     mounts: vec![bolt],
/// };
/// let model = ArticulatedModel::new(vec![part("frame"), part("lid")], vec![hinge], "frame")?;
/// let camera = PinholeIntrinsics::new(500.0, 500.0, 32.0, 24.0, 64, 48);
/// let image = vec![0_u8; 64 * 48];
/// let mut workspace = AlignerWorkspace::new(64, 48);
/// let solve = |observations: &[MountObservation], workspace: &mut AlignerWorkspace| {
///     refine_articulated_with_mounts(
///         &model,
///         &image,
///         64,
///         48,
///         &camera,
///         Pose6D::identity(),
///         &[0.5],
///         observations,
///         &IcpConfig::default(),
///         workspace,
///     )
/// };
/// // The hinge has one mount, so index 1 does not exist.
/// let wrong = MountObservation { joint_id: 3, mount_index: 1, pixel: [40.0, 30.0], weight: 30.0 };
/// assert_eq!(
///     solve(&[wrong], &mut workspace),
///     Err(PoseError::InvalidJoint { reason: "observation mount index is out of range" })
/// );
/// // A valid observation passes; these parts have no points to track.
/// let seen = MountObservation { mount_index: 0, ..wrong };
/// assert_eq!(solve(&[seen], &mut workspace), Err(PoseError::EmptyEdgeModel));
/// # Ok::<(), PoseError>(())
/// ```
#[expect(
    clippy::too_many_arguments,
    reason = "refine_articulated's arguments plus the observations"
)]
pub fn refine_articulated_with_mounts(
    model: &ArticulatedModel,
    gray_image: &[u8],
    width: usize,
    height: usize,
    intrinsics: &PinholeIntrinsics,
    initial_root: Pose6D,
    initial_angles: &[f32],
    observations: &[MountObservation],
    config: &IcpConfig,
    workspace: &mut AlignerWorkspace,
) -> Result<ArticulatedSolution, PoseError> {
    let start = start_state(model, initial_root, initial_angles)?;
    let targets = mount_targets(model, observations)?;
    let mut aligner = Articulated::new(model, *intrinsics, &targets);
    let image = GrayImage {
        pixels: gray_image,
        width,
        height,
    };
    let (state, refined) = align(&mut aligner, image, intrinsics, start, config, workspace)?;
    // A joint that is not an unknown (fixed, or locked by `min_rad == max_rad`) cannot move,
    // so it is never at a limit.
    let at_limit = model
        .joints
        .iter()
        .zip(&state.angles)
        .zip(&aligner.unknown_of)
        .map(|((joint, &angle), unknown)| {
            unknown.is_some() && at_limit(angle, joint.min_rad, joint.max_rad)
        })
        .collect();
    Ok(ArticulatedSolution {
        root: state.root,
        angles: state.angles,
        at_limit,
        refined,
    })
}

/// The solver's start: `root` and every angle clamped into its joint's range (a fixed joint's
/// to `0.0`), after the checks of [`ArticulatedModel::part_poses`]. It touches no solver
/// buffer: the part poses of the solver are only ever written by `Articulated::place`.
fn start_state(model: &ArticulatedModel, root: Pose6D, angles: &[f32]) -> Result<State, PoseError> {
    model.check_inputs(&root, angles)?;
    let angles = model
        .joints
        .iter()
        .zip(angles)
        .map(|(joint, &angle)| angle.clamp(joint.min_rad, joint.max_rad))
        .collect();
    Ok(State { root, angles })
}

/// A validated mount observation with a positive weight.
#[derive(Debug, Clone, Copy, PartialEq)]
struct MountTarget {
    /// Index of the joint (into `model.joints`).
    joint: usize,
    /// The mount's `child_point`, in the frame of the joint's child part.
    point: [f32; 3],
    /// Observed pixel, full resolution.
    pixel: [f32; 2],
    /// Weight, positive and finite.
    weight: f32,
}

/// Checks `observations` in order (see [`refine_articulated_with_mounts`] for the rules) and
/// returns those with a positive weight. One with weight `0.0` changes nothing, so it is
/// dropped; were it kept, a row entry of `0 · ∞` (a mount far off the optical axis) would put
/// NaN into the normal equations.
fn mount_targets(
    model: &ArticulatedModel,
    observations: &[MountObservation],
) -> Result<Vec<MountTarget>, PoseError> {
    let mut targets = Vec::with_capacity(observations.len());
    for observation in observations {
        let joint = model
            .joints
            .iter()
            .position(|j| j.id == observation.joint_id)
            .ok_or_else(|| invalid(OBSERVATION_JOINT))?;
        let mount = model.joints[joint]
            .mounts
            .get(observation.mount_index)
            .ok_or_else(|| invalid(OBSERVATION_INDEX))?;
        let in_range = |c: &f32| c.is_finite() && c.abs() <= MAX_COORD;
        let weight = observation.weight;
        if !observation.pixel.iter().all(in_range) || !(weight.is_finite() && weight >= 0.0) {
            return Err(PoseError::NonFiniteInput);
        }
        if weight > 0.0 {
            targets.push(MountTarget {
                joint,
                point: mount.child_point,
                pixel: observation.pixel,
                weight,
            });
        }
    }
    Ok(targets)
}

/// The pixel of the camera-frame point `pc` with its pose Jacobian (see
/// [`PinholeIntrinsics::projection_jacobian`]), or `None` when `pc` is within [`MIN_DEPTH`] of
/// the camera plane (the rule of edge points) or does not project.
fn mount_projection(
    intrinsics: &PinholeIntrinsics,
    pc: [f32; 3],
) -> Option<([f32; 2], [Vector6<f32>; 2])> {
    if pc[2] <= MIN_DEPTH {
        return None;
    }
    intrinsics
        .project(pc)
        .zip(intrinsics.projection_jacobian(pc))
}

/// The joints from part `part` up to the root, the part's own joint first. A part has fewer
/// ancestors than the model has parts, which bounds the walk.
fn ancestor_joints(model: &ArticulatedModel, part: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::successors(model.parent_link(part), |&(up, _)| model.parent_link(up))
        .take(model.parts.len())
        .map(|(_, joint)| joint)
}

/// `true` when `angle` is within [`AT_LIMIT_RAD`] of `min_rad` or of `max_rad`.
fn at_limit(angle: f32, min_rad: f32, max_rad: f32) -> bool {
    angle - min_rad <= AT_LIMIT_RAD || max_rad - angle <= AT_LIMIT_RAD
}

/// What the articulated solver moves.
#[derive(Debug, Clone, PartialEq)]
struct State {
    root: Pose6D,
    /// One per joint, each inside its range.
    angles: Vec<f32>,
}

/// A movable joint's axis in the root frame at the current angles, with the two rotations of
/// the finite difference.
#[derive(Debug, Clone, Copy)]
struct JointFrame {
    /// A point on the axis, in the root frame.
    origin: Vector3<f32>,
    /// Rotation by `+ANGLE_STEP_RAD` about the axis.
    forward: UnitQuaternion<f32>,
    /// Rotation by `-ANGLE_STEP_RAD` about the axis.
    backward: UnitQuaternion<f32>,
}

impl JointFrame {
    /// The frame of a joint with `axis` and `origin` given in the frame of a parent part whose
    /// pose relative to the root is `parent`.
    fn new(parent: &Pose6D, axis: [f32; 3], origin: [f32; 3]) -> Self {
        let axis = Unit::new_normalize(Vector3::from(parent.transform_vector(axis)));
        Self {
            origin: Vector3::from(parent.transform_point(origin)),
            forward: UnitQuaternion::from_axis_angle(&axis, ANGLE_STEP_RAD),
            backward: UnitQuaternion::from_axis_angle(&axis, -ANGLE_STEP_RAD),
        }
    }

    /// The root-frame point `pos` turned about the joint axis by `+ANGLE_STEP_RAD` and by
    /// `-ANGLE_STEP_RAD`.
    fn turned(&self, pos: [f32; 3]) -> [[f32; 3]; 2] {
        let arm = Vector3::from(pos) - self.origin;
        [self.forward, self.backward].map(|turn| (self.origin + turn * arm).into())
    }

    /// Central-difference derivative, with respect to this joint's angle, of the distance-field
    /// residual of the root-frame point `pos` seen at `root`. `0.0` when either turned point is
    /// not sampled (see `icp::sample_at`).
    fn derivative(
        &self,
        pos: [f32; 3],
        root: &Pose6D,
        intrinsics: &PinholeIntrinsics,
        dt: &DistanceFieldWorkspace,
    ) -> f32 {
        let [plus, minus] = self
            .turned(pos)
            .map(|moved| sample_at(dt, intrinsics, root.transform_point(moved)).map(|s| s.0));
        central_difference(plus, minus)
    }

    /// Central-difference derivative, with respect to this joint's angle, of the pixel `[u, v]`
    /// of the root-frame point `pos` seen at `root`. Both entries are `0.0` when either turned
    /// point is hidden (see `mount_projection`).
    fn pixel_derivative(
        &self,
        pos: [f32; 3],
        root: &Pose6D,
        intrinsics: &PinholeIntrinsics,
    ) -> [f32; 2] {
        let [plus, minus] = self.turned(pos).map(|moved| {
            mount_projection(intrinsics, root.transform_point(moved)).map(|(uv, _)| uv)
        });
        [0, 1].map(|k| central_difference(plus.map(|uv| uv[k]), minus.map(|uv| uv[k])))
    }
}

/// `(plus - minus) / (2 * ANGLE_STEP_RAD)`, or `0.0` when either sample is missing.
fn central_difference(plus: Option<f32>, minus: Option<f32>) -> f32 {
    match (plus, minus) {
        (Some(plus), Some(minus)) => (plus - minus) / (2.0 * ANGLE_STEP_RAD),
        _ => 0.0,
    }
}

/// Dense Gauss–Newton normal equations `H x = -g` over the solver's unknowns.
#[derive(Debug, Clone)]
struct NormalEquations {
    h: DMatrix<f32>,
    g: DVector<f32>,
}

impl NormalEquations {
    fn new(unknowns: usize) -> Self {
        Self {
            h: DMatrix::zeros(unknowns, unknowns),
            g: DVector::zeros(unknowns),
        }
    }

    fn clear(&mut self) {
        self.h.fill(0.0);
        self.g.fill(0.0);
    }

    /// Adds the residual `residual` with IRLS weight `weight`, whose derivative with respect to
    /// unknown `columns[k]` is `values[k]` (every other derivative is zero; `columns` holds no
    /// index twice): `H += w J Jᵀ`, `g += w r J`, entry by entry in the order of the rigid
    /// solver.
    fn add_row(&mut self, columns: &[usize], values: &[f32], weight: f32, residual: f32) {
        for (&row, &a) in columns.iter().zip(values) {
            for (&col, &b) in columns.iter().zip(values) {
                self.h[(row, col)] += (a * b) * weight;
            }
            self.g[row] += a * (weight * residual);
        }
    }

    /// Holds unknown `index` at its value for this step: its row and column of `H` become
    /// those of the identity and its entry of `g` becomes zero, so its step is exactly zero.
    fn hold(&mut self, index: usize) {
        self.h.row_mut(index).fill(0.0);
        self.h.column_mut(index).fill(0.0);
        self.h[(index, index)] = 1.0;
        self.g[index] = 0.0;
    }

    /// The damped Gauss–Newton step `-(H + D)⁻¹ g`, with the damping `D` of the rigid solver,
    /// or `None` when the damped matrix cannot be factorized or the step is not finite.
    fn step(&self, damping: &Damping) -> Option<DVector<f32>> {
        let mut damped = self.h.clone();
        for d in 0..damped.nrows() {
            damped[(d, d)] += damping.increment(self.h[(d, d)]);
        }
        let step = -damped.cholesky()?.solve(&self.g);
        step.iter().all(|s| s.is_finite()).then_some(step)
    }
}

/// A mount observation placed in the model: the part that carries the point.
#[derive(Debug, Clone, Copy, PartialEq)]
struct MountRow {
    /// Index of the part the point belongs to (the child part of the mount's joint).
    part: usize,
    /// The point, in that part's frame.
    point: [f32; 3],
    /// Observed pixel, full resolution.
    pixel: [f32; 2],
    /// Weight, positive and finite.
    weight: f32,
}

/// A mount that is not hidden, at one state.
#[derive(Debug, Clone, Copy)]
struct SeenMount {
    /// Its position in the root frame.
    pos: [f32; 3],
    /// Its pixel error `projected − observed`.
    error: [f32; 2],
    /// The derivative of its pixel `[u, v]` with respect to the root pose's left twist.
    jacobian: [Vector6<f32>; 2],
}

/// The articulated model as an `icp::Aligner`, with its scratch buffers.
struct Articulated<'m> {
    model: &'m ArticulatedModel,
    /// The full-resolution camera: mount pixels are always computed with it.
    camera: PinholeIntrinsics,
    /// The mount observations to fit, in input order.
    mounts: Vec<MountRow>,
    /// Joint index of each angle unknown (unknown `POSE_DOF + v` is joint `movable[v]`).
    movable: Vec<usize>,
    /// Per joint: its angle unknown `v`, or `None` for a joint that cannot move.
    unknown_of: Vec<Option<usize>>,
    /// Per joint: the index of its parent part.
    joint_parent: Vec<usize>,
    /// Per part: its pose relative to the root part at the angles last placed.
    relative: Vec<Pose6D>,
    /// Per angle unknown: its joint frame at the angles last placed.
    frames: Vec<JointFrame>,
    normal: NormalEquations,
    /// Columns and values of the row being added (for a mount, of its `u` row), and the values
    /// of a mount's `v` row.
    columns: Vec<usize>,
    values: Vec<f32>,
    values_v: Vec<f32>,
}

impl<'m> Articulated<'m> {
    /// The solver of `model`, fitting `mounts` with the full-resolution `camera`.
    fn new(model: &'m ArticulatedModel, camera: PinholeIntrinsics, mounts: &[MountTarget]) -> Self {
        let movable: Vec<usize> = model
            .joints
            .iter()
            .enumerate()
            .filter(|(_, joint)| joint.kind == JointKind::Revolute && joint.min_rad < joint.max_rad)
            .map(|(j, _)| j)
            .collect();
        let mut unknown_of = vec![None; model.joints.len()];
        for (v, &j) in movable.iter().enumerate() {
            unknown_of[j] = Some(v);
        }
        let mut joint_parent = vec![0; model.joints.len()];
        let mut joint_child = vec![0; model.joints.len()];
        for part in 0..model.parts.len() {
            if let Some((parent, joint)) = model.parent_link(part) {
                joint_parent[joint] = parent;
                joint_child[joint] = part;
            }
        }
        let mounts = mounts
            .iter()
            .map(|m| MountRow {
                part: joint_child[m.joint],
                point: m.point,
                pixel: m.pixel,
                weight: m.weight,
            })
            .collect();
        let unknowns = POSE_DOF + movable.len();
        let identity_frame = JointFrame {
            origin: Vector3::zeros(),
            forward: UnitQuaternion::identity(),
            backward: UnitQuaternion::identity(),
        };
        Self {
            model,
            camera,
            mounts,
            frames: vec![identity_frame; movable.len()],
            movable,
            unknown_of,
            joint_parent,
            relative: vec![Pose6D::identity(); model.parts.len()],
            normal: NormalEquations::new(unknowns),
            columns: Vec::with_capacity(unknowns),
            values: Vec::with_capacity(unknowns),
            values_v: Vec::with_capacity(unknowns),
        }
    }

    /// Places every part (relative to the root) at `angles`.
    fn place(&mut self, angles: &[f32]) -> Result<(), PoseError> {
        self.model
            .part_poses_into(&Pose6D::identity(), angles, &mut self.relative)
    }

    /// The points of every part at the angles last placed.
    fn source(&self) -> PointSource<'_> {
        PointSource::Parts(&self.model.parts, &self.relative)
    }

    /// Fills `self.normal` with the normal equations at `state` and returns how many points
    /// were visible and how many were inliers. Every matched image point adds one row: the
    /// analytic pose Jacobian, plus the finite-difference column of every movable joint between
    /// the point's part and the root. Then every mount that is not hidden adds its `u` and `v`
    /// rows, built the same way with the full-resolution camera (mounts are not counted).
    fn assemble(
        &mut self,
        dt: &DistanceFieldWorkspace,
        intrinsics: &PinholeIntrinsics,
        state: &State,
        params: &LevelParams,
    ) -> Result<(usize, usize), PoseError> {
        self.place(&state.angles)?;
        for (frame, &joint) in self.frames.iter_mut().zip(&self.movable) {
            let j = &self.model.joints[joint];
            *frame = JointFrame::new(&self.relative[self.joint_parent[joint]], j.axis, j.origin);
        }
        self.normal.clear();
        let mut visible = 0;
        let mut inliers = 0;
        let source = PointSource::Parts(&self.model.parts, &self.relative);
        let camera = state.root.camera_origin_in_object();
        for (pt, scale) in source.facing(camera) {
            let c = contribution(dt, intrinsics, &state.root, &pt, scale, params);
            visible += usize::from(c.is_visible());
            inliers += usize::from(c.is_inlier());
            let Contribution::Row {
                dist,
                jacobian,
                weight,
            } = c
            else {
                continue;
            };
            self.columns.clear();
            self.values.clear();
            self.columns.extend(0..POSE_DOF);
            self.values.extend(jacobian.iter());
            for joint in ancestor_joints(self.model, pt.tag as usize) {
                if let Some(v) = self.unknown_of[joint] {
                    self.columns.push(POSE_DOF + v);
                    self.values.push(self.frames[v].derivative(
                        pt.pos,
                        &state.root,
                        intrinsics,
                        dt,
                    ));
                }
            }
            self.normal
                .add_row(&self.columns, &self.values, weight, dist);
        }
        for index in 0..self.mounts.len() {
            self.add_mount_rows(self.mounts[index], &state.root);
        }
        Ok((visible, inliers))
    }

    /// `mount` at `root` and the angles last placed, or `None` when it is hidden.
    fn place_mount(&self, mount: &MountRow, root: &Pose6D) -> Option<SeenMount> {
        let pos = self.relative[mount.part].transform_point(mount.point);
        let (uv, jacobian) = mount_projection(&self.camera, root.transform_point(pos))?;
        Some(SeenMount {
            pos,
            error: [uv[0] - mount.pixel[0], uv[1] - mount.pixel[1]],
            jacobian,
        })
    }

    /// Adds the `u` and `v` rows of `mount` at `root` (and the angles last placed), unless the
    /// mount is hidden.
    fn add_mount_rows(&mut self, mount: MountRow, root: &Pose6D) {
        let Some(SeenMount {
            pos,
            error: [e_u, e_v],
            jacobian: [j_u, j_v],
        }) = self.place_mount(&mount, root)
        else {
            return;
        };
        self.columns.clear();
        self.values.clear();
        self.values_v.clear();
        self.columns.extend(0..POSE_DOF);
        self.values.extend(j_u.iter());
        self.values_v.extend(j_v.iter());
        for joint in ancestor_joints(self.model, mount.part) {
            if let Some(v) = self.unknown_of[joint] {
                let [du, dv] = self.frames[v].pixel_derivative(pos, root, &self.camera);
                self.columns.push(POSE_DOF + v);
                self.values.push(du);
                self.values_v.push(dv);
            }
        }
        self.normal
            .add_row(&self.columns, &self.values, mount.weight, e_u);
        self.normal
            .add_row(&self.columns, &self.values_v, mount.weight, e_v);
    }

    /// `0.5 · weight · |e|²` summed over the mounts that are not hidden at `root` (and the
    /// angles last placed), added to `cost` one by one in input order.
    fn add_mount_cost(&self, mut cost: f32, root: &Pose6D) -> f32 {
        for mount in &self.mounts {
            if let Some(SeenMount {
                error: [e_u, e_v], ..
            }) = self.place_mount(mount, root)
            {
                cost += 0.5 * mount.weight * (e_u * e_u + e_v * e_v);
            }
        }
        cost
    }

    /// Holds every angle that sits on a limit while the gradient pushes it outwards.
    fn hold_angles_at_limits(&mut self, angles: &[f32]) {
        for (v, &joint) in self.movable.iter().enumerate() {
            let j = &self.model.joints[joint];
            let gradient = self.normal.g[POSE_DOF + v];
            let angle = angles[joint];
            // The step is about `-gradient / H`, so a positive gradient lowers the angle.
            if (angle <= j.min_rad && gradient > 0.0) || (angle >= j.max_rad && gradient < 0.0) {
                self.normal.hold(POSE_DOF + v);
            }
        }
    }

    /// `state` moved by `step`: the root by the twist in its first six entries, each movable
    /// angle by its entry, clamped into its range.
    fn stepped(&self, state: &State, step: &DVector<f32>) -> State {
        let twist = Vector6::from_iterator(step.iter().take(POSE_DOF).copied());
        let mut angles = state.angles.clone();
        for (v, &joint) in self.movable.iter().enumerate() {
            let j = &self.model.joints[joint];
            angles[joint] = (angles[joint] + step[POSE_DOF + v]).clamp(j.min_rad, j.max_rad);
        }
        State {
            root: state.root.apply_left_twist(&twist),
            angles,
        }
    }
}

impl Aligner for Articulated<'_> {
    type State = State;

    fn is_empty(&self) -> bool {
        self.source().is_empty()
    }

    fn pose(state: &State) -> Pose6D {
        state.root
    }

    fn cost(
        &mut self,
        dt: &DistanceFieldWorkspace,
        intrinsics: &PinholeIntrinsics,
        state: &State,
        params: &LevelParams,
    ) -> Result<f32, PoseError> {
        self.place(&state.angles)?;
        let edges = eval_robust_cost(self.source(), dt, intrinsics, &state.root, params);
        Ok(self.add_mount_cost(edges, &state.root))
    }

    fn run_level(
        &mut self,
        dt: &DistanceFieldWorkspace,
        intrinsics: &PinholeIntrinsics,
        state: &mut State,
        params: LevelParams,
    ) -> Result<LevelStats, PoseError> {
        let mut damping = Damping::new();
        for _ in 0..params.max_iters {
            let current = self.cost(dt, intrinsics, state, &params)?;
            let (visible, inliers) = self.assemble(dt, intrinsics, state, &params)?;
            if visible == 0 {
                return Err(PoseError::NoVisibleEdges);
            }
            if inliers < params.min_inliers {
                break;
            }
            self.hold_angles_at_limits(&state.angles);
            let Some(step) = self.normal.step(&damping) else {
                damping.failed();
                continue;
            };
            if step.norm() < STEP_TOLERANCE {
                break;
            }
            let candidate = self.stepped(state, &step);
            if self.cost(dt, intrinsics, &candidate, &params)? <= current {
                *state = candidate;
                damping.accepted();
            } else {
                damping.rejected();
            }
        }
        // Always describe the state actually returned.
        self.stats(dt, intrinsics, state, params.max_residual)
    }

    fn stats(
        &mut self,
        dt: &DistanceFieldWorkspace,
        intrinsics: &PinholeIntrinsics,
        state: &State,
        max_residual: f32,
    ) -> Result<LevelStats, PoseError> {
        self.place(&state.angles)?;
        Ok(measure_level_stats(
            self.source(),
            dt,
            intrinsics,
            &state.root,
            max_residual,
        ))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::float_cmp, clippy::panic)]

    use super::*;
    use crate::articulated::{ArticulatedPart, Joint, Mount};
    use crate::contour::ContourModel;
    use crate::edge_model::{EdgeModel, EdgePoint};

    /// 128 px focal length, principal point (32, 24): a point at depth 1 projects to
    /// `u = 128 x + 32`, `v = 128 y + 24`.
    fn camera() -> PinholeIntrinsics {
        PinholeIntrinsics::new(128.0, 128.0, 32.0, 24.0, 64, 48)
    }

    /// Distance field of a vertical step edge: columns 31 and 32 are edge pixels, so right of
    /// it the distance is to the edge-pixel centre at u = 32.5 of the same row.
    fn step_field() -> DistanceFieldWorkspace {
        let image: Vec<u8> = (0..64 * 48)
            .map(|i| if i % 64 < 32 { 50 } else { 114 })
            .collect();
        let mut dt = DistanceFieldWorkspace::new(64, 48);
        assert!(dt.compute_from_gray(&image, 64, 48, 100) > 0);
        dt
    }

    fn point(pos: [f32; 3]) -> EdgePoint {
        EdgePoint {
            pos,
            dir: [0.0, 1.0, 0.0],
            normal_a: [0.0, 0.0, -1.0],
            normal_b: None,
            tag: 0,
        }
    }

    fn part(id: &str, points: &[[f32; 3]]) -> ArticulatedPart {
        ArticulatedPart {
            id: id.into(),
            edges: EdgeModel {
                points: points.iter().map(|&p| point(p)).collect(),
            },
            contour: ContourModel::default(),
        }
    }

    fn joint(id: u32, parent: &str, child: &str, kind: JointKind, range: [f32; 2]) -> Joint {
        Joint {
            id,
            parent: parent.into(),
            child: child.into(),
            kind,
            axis: [0.0, 0.0, 1.0],
            origin: [0.0, 0.0, 1.0],
            min_rad: range[0],
            max_rad: range[1],
            mounts: Vec::new(),
        }
    }

    fn level() -> LevelParams {
        LevelParams {
            max_iters: 1,
            huber_delta: 1.8,
            max_residual: 40.0,
            min_inliers: 1,
            use_cauchy: true,
        }
    }

    #[test]
    fn at_limit_holds_within_1e_4_of_either_bound_inclusive() {
        let tolerance = 1e-4_f32;
        assert!(at_limit(0.0, 0.0, 1.0));
        assert!(at_limit(tolerance, 0.0, 1.0));
        assert!(!at_limit(tolerance.next_up(), 0.0, 1.0));
        assert!(at_limit(1.0, 0.0, 1.0));
        // Measured from the upper bound: 1.0 - 0.75 is exact.
        assert!(!at_limit(0.75, -1.0, 1.0));
        assert!(at_limit(-0.5, -0.5, 0.5));
        assert!(!at_limit(0.25, -0.5, 0.5));
        // A single-point range is always at its limit.
        assert!(at_limit(0.2, 0.2, 0.2));
    }

    #[test]
    fn at_limit_measures_each_bound_separately() {
        // Only the upper bound is near: 0.5 - 0.49995 < 1e-4.
        assert!(at_limit(0.49995, -0.5, 0.5));
        // Only the lower bound is near.
        assert!(at_limit(-0.49995, -0.5, 0.5));
        // Just outside the tolerance from each bound.
        assert!(!at_limit(0.4998, -0.5, 0.5));
        assert!(!at_limit(-0.4998, -0.5, 0.5));
    }

    #[test]
    fn the_start_state_is_checked_and_clamped_without_any_solver_buffer() {
        let model = tree();
        let root = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 2.0));
        // Fixed (ignored 3.0) -> 0; revolute [-1, 1]: 7.0 -> 1, -0.25 stays; locked 0.5.
        let start = start_state(&model, root, &[3.0, 7.0, -4.0, -0.25]).expect("valid input");
        assert_eq!(start.root, root);
        assert_eq!(start.angles, [0.0, 1.0, 0.5, -0.25]);
        assert_eq!(
            start_state(&model, root, &[0.0; 3]),
            Err(PoseError::InvalidJoint {
                reason: "angle count does not match joint count"
            })
        );
        assert_eq!(
            start_state(&model, root, &[0.0, f32::NAN, 0.0, 0.0]),
            Err(PoseError::NonFiniteInput)
        );
        let far = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(2e15, 0.0, 0.0));
        assert_eq!(
            start_state(&model, far, &[0.0; 4]),
            Err(PoseError::NonFiniteInput)
        );
        // A fresh solver's part poses are written only by `place`.
        let aligner = Articulated::new(&model, camera(), &[]);
        assert!(aligner.relative.iter().all(|p| *p == Pose6D::identity()));
    }

    #[test]
    fn central_difference_is_exact_and_zero_without_both_samples() {
        // 2 * 1e-3 in f32 is exactly 0.002_f32 (doubling is exact).
        assert_eq!(central_difference(Some(0.75), Some(0.25)), 0.5 / 0.002_f32);
        assert_eq!(central_difference(Some(0.25), Some(0.75)), -0.5 / 0.002_f32);
        assert_eq!(central_difference(None, Some(0.25)), 0.0);
        assert_eq!(central_difference(Some(0.25), None), 0.0);
        assert_eq!(central_difference(None, None), 0.0);
    }

    #[test]
    fn angle_column_matches_the_closed_form_central_difference() {
        let dt = step_field();
        // A joint about the optical axis through (0, 0, 1); the point is 7.5 px right of the
        // edge centre (u = 40) on pixel row 40 (v = 40.5).
        let (x0, y0) = (8.0 / 128.0, 16.5 / 128.0);
        let frame = JointFrame::new(&Pose6D::identity(), [0.0, 0.0, 3.0], [0.0, 0.0, 1.0]);
        let column = frame.derivative([x0, y0, 1.0], &Pose6D::identity(), &camera(), &dt);
        // Closed form in f64: turned by +-h about z, the point stays at depth 1, and its
        // distance is to (32.5, 40.5).
        let h = f64::from(ANGLE_STEP_RAD);
        let dist = |a: f64| {
            let (x, y) = (f64::from(x0), f64::from(y0));
            let u = 128.0 * (x * a.cos() - y * a.sin()) + 32.0;
            let v = 128.0 * (x * a.sin() + y * a.cos()) + 24.0;
            (u - 32.5).hypot(v - 40.5)
        };
        let expected = (dist(h) - dist(-h)) / (2.0 * h);
        // About -16.5 px/rad; f32 rounding of the positions (about 4e-6 px) over the 0.002 rad
        // base bounds the difference.
        assert!((expected + 16.5).abs() < 1e-3, "{expected}");
        assert!(
            (f64::from(column) - expected).abs() < 5e-3,
            "{column} vs {expected}"
        );
        // A joint whose turn moves the point off the image (behind the camera here) gives 0.
        let far = JointFrame::new(&Pose6D::identity(), [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        let behind = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, -0.99));
        assert_eq!(far.derivative([x0, y0, 1.0], &behind, &camera(), &dt), 0.0);
    }

    #[test]
    fn joint_frames_are_placed_by_the_parent_pose() {
        let parent = Pose6D::from_parts(
            UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f32::consts::FRAC_PI_2),
            Vector3::new(1.0, 2.0, 3.0),
        );
        let frame = JointFrame::new(&parent, [0.0, 0.0, 2.0], [0.0, 1.0, 0.0]);
        assert_eq!(
            frame.origin,
            Vector3::from(parent.transform_point([0.0, 1.0, 0.0]))
        );
        // The axis +z of the parent is -y in the root frame.
        let (axis, angle) = frame.forward.axis_angle().expect("non-zero turn");
        assert!((axis.into_inner() - Vector3::new(0.0, -1.0, 0.0)).norm() < 1e-6);
        assert!((angle - ANGLE_STEP_RAD).abs() < 1e-9);
        assert_eq!(frame.backward, frame.forward.inverse());
    }

    #[test]
    fn normal_equations_add_rows_hold_unknowns_and_step() {
        let mut normal = NormalEquations::new(3);
        normal.add_row(&[0, 2], &[2.0, 3.0], 0.5, 4.0);
        normal.add_row(&[2], &[1.0], 2.0, -1.0);
        let h = |r: usize, c: usize| normal.h[(r, c)];
        assert_eq!([h(0, 0), h(0, 1), h(0, 2)], [2.0, 0.0, 3.0]);
        assert_eq!([h(1, 0), h(1, 1), h(1, 2)], [0.0, 0.0, 0.0]);
        assert_eq!([h(2, 0), h(2, 1), h(2, 2)], [3.0, 0.0, 4.5 + 2.0]);
        assert_eq!(normal.g.as_slice(), [4.0, 0.0, 6.0 - 2.0]);

        // The untouched unknown 1 has a zero row: its step is exactly zero.
        let damping = Damping::new();
        let step = normal.step(&damping).expect("positive definite");
        assert_eq!(step[1], 0.0);
        let damped = |d: usize| normal.h[(d, d)] + damping.increment(normal.h[(d, d)]);
        let (d0, d2) = (damped(0), damped(2));
        let det = d0 * d2 - 9.0;
        let expected0 = -(d2 * 4.0 - 3.0 * 4.0) / det;
        assert!(
            (step[0] - expected0).abs() < 1e-6,
            "{} vs {expected0}",
            step[0]
        );

        normal.hold(2);
        assert_eq!(
            [normal.h[(0, 2)], normal.h[(2, 0)], normal.h[(2, 2)]],
            [0.0, 0.0, 1.0]
        );
        assert_eq!(normal.h[(0, 0)], 2.0);
        assert_eq!(normal.g.as_slice(), [4.0, 0.0, 0.0]);
        let held = normal.step(&damping).expect("positive definite");
        assert_eq!(held[2], 0.0);
        assert!(
            (held[0] + 4.0 / d0).abs() < 1e-6,
            "{} vs {}",
            held[0],
            -4.0 / d0
        );

        normal.clear();
        assert!(normal.h.iter().chain(normal.g.iter()).all(|&v| v == 0.0));
    }

    #[test]
    fn a_non_finite_system_gives_no_step() {
        let mut normal = NormalEquations::new(1);
        normal.add_row(&[0], &[1.0], 1.0, f32::INFINITY);
        assert_eq!(normal.step(&Damping::new()), None);
    }

    /// base -> arm (revolute, unknown 0) -> hand (revolute, unknown 1), plus a fixed bracket and
    /// a locked plate on the base, listed in an order that is not the tree order.
    fn tree() -> ArticulatedModel {
        ArticulatedModel::new(
            vec![
                part("hand", &[[0.125, 0.0625, 1.0]]),
                part("bracket", &[]),
                part("arm", &[[0.0625, 0.125, 1.0]]),
                part("plate", &[]),
                part("base", &[]),
            ],
            vec![
                joint(1, "base", "bracket", JointKind::Fixed, [0.0, 0.0]),
                joint(2, "arm", "hand", JointKind::Revolute, [-1.0, 1.0]),
                joint(3, "base", "plate", JointKind::Revolute, [0.5, 0.5]),
                joint(4, "base", "arm", JointKind::Revolute, [-1.0, 1.0]),
            ],
            "base",
        )
        .expect("valid tree")
    }

    #[test]
    fn only_revolute_joints_with_a_range_are_unknowns() {
        let model = tree();
        let aligner = Articulated::new(&model, camera(), &[]);
        assert_eq!(aligner.movable, [1, 3]);
        assert_eq!(aligner.unknown_of, [None, Some(0), None, Some(1)]);
        // Parent part of each joint: base (4), arm (2), base, base.
        assert_eq!(aligner.joint_parent, [4, 2, 4, 4]);
        assert_eq!(aligner.normal.h.shape(), (8, 8));
        assert_eq!(aligner.relative.len(), 5);
        assert_eq!(aligner.frames.len(), 2);
        assert!(aligner.mounts.is_empty());
    }

    /// `hand` <- `arm` <- `base` (root) and a fixed `bracket` on the base, none with points.
    /// Unknown 0 is joint 0 (id 2, arm -> hand, about +x through (0, 0.1, 1)); unknown 1 is
    /// joint 1 (id 4, base -> arm, about +z through (0, 0, 1)); joint 2 (id 5) is fixed.
    fn mount_tree() -> ArticulatedModel {
        let mount = |p: [f32; 3]| Mount {
            parent_point: p,
            child_point: p,
        };
        let joint = |id, parent, child, kind, axis, origin: [f32; 3], range: [f32; 2]| Joint {
            id,
            parent,
            child,
            kind,
            axis,
            origin,
            min_rad: range[0],
            max_rad: range[1],
            mounts: Vec::new(),
        };
        ArticulatedModel::new(
            vec![
                part("hand", &[]),
                part("arm", &[]),
                part("base", &[]),
                part("bracket", &[]),
            ],
            vec![
                Joint {
                    mounts: vec![mount([0.05, 0.15, 1.1])],
                    ..joint(
                        2,
                        "arm".into(),
                        "hand".into(),
                        JointKind::Revolute,
                        [1.0, 0.0, 0.0],
                        [0.0, 0.1, 1.0],
                        [-1.0, 1.0],
                    )
                },
                Joint {
                    mounts: vec![mount([0.0625, 0.125, 1.0])],
                    ..joint(
                        4,
                        "base".into(),
                        "arm".into(),
                        JointKind::Revolute,
                        [0.0, 0.0, 1.0],
                        [0.0, 0.0, 1.0],
                        [-1.0, 1.0],
                    )
                },
                Joint {
                    mounts: vec![
                        mount([0.0, 0.0, 0.02]),
                        mount([0.0, 0.0, 0.02_f32.next_up()]),
                        // Far off the optical axis: its Jacobian products overflow to infinity.
                        mount([1e14, 0.0, 0.021]),
                    ],
                    ..joint(
                        5,
                        "base".into(),
                        "bracket".into(),
                        JointKind::Fixed,
                        [0.0, 0.0, 1.0],
                        [0.0; 3],
                        [0.0, 0.0],
                    )
                },
            ],
            "base",
        )
        .expect("valid tree")
    }

    fn seen(joint_id: u32, mount_index: usize, pixel: [f32; 2], weight: f32) -> MountObservation {
        MountObservation {
            joint_id,
            mount_index,
            pixel,
            weight,
        }
    }

    /// The solver of `model` with `observations` (which must be valid) and the 128 px camera.
    fn mounted<'m>(
        model: &'m ArticulatedModel,
        observations: &[MountObservation],
    ) -> Articulated<'m> {
        let targets = mount_targets(model, observations).expect("valid observations");
        Articulated::new(model, camera(), &targets)
    }

    #[test]
    fn observations_resolve_to_their_joint_and_point_and_zero_weights_are_dropped() {
        let model = mount_tree();
        let targets = mount_targets(
            &model,
            &[
                seen(5, 1, [1.0, 2.0], 0.5),
                seen(4, 0, [3.0, 4.0], 0.0),
                seen(2, 0, [5.0, 6.0], 2.0),
                seen(4, 0, [7.0, 8.0], -0.0),
            ],
        )
        .expect("valid observations");
        assert_eq!(
            targets,
            [
                MountTarget {
                    joint: 2,
                    point: [0.0, 0.0, 0.02_f32.next_up()],
                    pixel: [1.0, 2.0],
                    weight: 0.5,
                },
                MountTarget {
                    joint: 0,
                    point: [0.05, 0.15, 1.1],
                    pixel: [5.0, 6.0],
                    weight: 2.0,
                },
            ]
        );
        // Each mount is carried by its joint's child part: bracket (3), then hand (0).
        let aligner = Articulated::new(&model, camera(), &targets);
        let parts: Vec<usize> = aligner.mounts.iter().map(|m| m.part).collect();
        assert_eq!(parts, [3, 0]);
        assert_eq!(aligner.mounts[1].point, [0.05, 0.15, 1.1]);
        assert_eq!(aligner.mounts[1].pixel, [5.0, 6.0]);
        assert_eq!(aligner.mounts[1].weight, 2.0);
    }

    /// Identity root, all angles 0: the arm's mount at (1/16, 1/8, 1) projects to (40, 40).
    #[test]
    fn a_mount_residual_its_rows_and_its_cost_are_exact() {
        let model = mount_tree();
        let mut aligner = mounted(&model, &[seen(4, 0, [37.0, 44.0], 2.0)]);
        let state = State {
            root: Pose6D::identity(),
            angles: vec![0.0; 3],
        };
        let dt = step_field();
        // e = (40 - 37, 40 - 44) = (3, -4): 0.5 * 2 * 25.
        let cost = aligner
            .cost(&dt, &camera(), &state, &level())
            .expect("valid");
        assert_eq!(cost, 25.0);
        let counts = aligner
            .assemble(&dt, &camera(), &state, &level())
            .expect("valid");
        assert_eq!(counts, (0, 0), "mounts are not counted as points");

        // Pose rows at (x, y, z) = (1/16, 1/8, 1), times the 128 px focal length:
        // du = 128 (-xy, 1 + x², -y, 1, 0, -x), dv = 128 (-(1 + y²), xy, x, 0, 1, -y).
        let j_u = [-1.0, 128.5, -16.0, 128.0, 0.0, -8.0];
        let j_v = [-130.0, 1.0, 8.0, 0.0, 128.0, -16.0];
        let normal = &aligner.normal;
        for r in 0..6 {
            for c in 0..6 {
                let expected = 2.0 * (j_u[r] * j_u[c] + j_v[r] * j_v[c]);
                assert_eq!(normal.h[(r, c)], expected, "H({r}, {c})");
            }
        }
        // g = w (e_u J_u + e_v J_v) = 2 (3 J_u - 4 J_v).
        let g_pose: Vec<f32> = normal.g.iter().take(6).copied().collect();
        assert_eq!(g_pose, [1034.0, 763.0, -160.0, 768.0, -1024.0, 80.0]);
        // The hand's joint is not above the arm: its row and column stay zero.
        assert!(normal.h.row(6).iter().all(|&v| v == 0.0));
        assert!(normal.h.column(6).iter().all(|&v| v == 0.0));
        assert_eq!(normal.g[6], 0.0);
        // The arm's angle turns the point about z through (0, 0, 1): d(x, y)/dθ = (-1/8, 1/16),
        // so du/dθ = -16 and dv/dθ = 8 px/rad, and g = 2 (3 (-16) - 4 (8)) = -160,
        // H = 2 (16² + 8²) = 640 and H(vx, θ) = 2 (128 (-16) + 0 (8)) = -4096, up to the f32
        // rounding of the 0.002 rad difference (about 4e-6 px / 0.002 rad = 2e-3 px/rad on each
        // derivative, times the factors that multiply it).
        assert!((normal.g[7] + 160.0).abs() < 0.05, "{}", normal.g[7]);
        assert!(
            (normal.h[(7, 7)] - 640.0).abs() < 0.3,
            "{}",
            normal.h[(7, 7)]
        );
        assert!(
            (normal.h[(3, 7)] + 4096.0).abs() < 1.0,
            "{}",
            normal.h[(3, 7)]
        );
        assert_eq!(normal.h[(3, 7)], normal.h[(7, 3)]);
    }

    /// A tilted root and turned joints: the mount on the hand depends on both angles.
    fn chain_state() -> State {
        State {
            root: Pose6D::from_parts(
                UnitQuaternion::from_euler_angles(0.1, -0.15, 0.2),
                Vector3::new(0.02, -0.03, 0.3),
            ),
            angles: vec![0.3, -0.2, 0.0],
        }
    }

    #[test]
    fn mount_rows_are_the_projection_jacobian_and_the_angle_differences() {
        let model = mount_tree();
        let state = chain_state();
        let mut aligner = mounted(&model, &[seen(2, 0, [30.0, 20.0], 1.5)]);
        let dt = step_field();
        aligner
            .assemble(&dt, &camera(), &state, &level())
            .expect("valid");

        // Rebuilt by hand: the hand hangs from joint 0 (unknown 0), the arm from joint 1
        // (unknown 1), child first.
        let mut relative = vec![Pose6D::identity(); 4];
        model
            .part_poses_into(&Pose6D::identity(), &state.angles, &mut relative)
            .expect("valid angles");
        let frame = |j: usize, parent: usize| {
            let joint = &model.joints[j];
            JointFrame::new(&relative[parent], joint.axis, joint.origin)
        };
        let frames = [frame(0, 1), frame(1, 2)];
        let pos = relative[0].transform_point([0.05, 0.15, 1.1]);
        let pc = state.root.transform_point(pos);
        let (uv, [j_u, j_v]) = mount_projection(&camera(), pc).expect("in front");
        let d = frames.map(|f| f.pixel_derivative(pos, &state.root, &camera()));
        let columns = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut u: Vec<f32> = j_u.iter().copied().collect();
        let mut v: Vec<f32> = j_v.iter().copied().collect();
        u.extend([d[0][0], d[1][0]]);
        v.extend([d[0][1], d[1][1]]);
        let mut expected = NormalEquations::new(8);
        expected.add_row(&columns, &u, 1.5, uv[0] - 30.0);
        expected.add_row(&columns, &v, 1.5, uv[1] - 20.0);
        assert_eq!(aligner.normal.h, expected.h);
        assert_eq!(aligner.normal.g, expected.g);

        // Closed form of the angle columns: the point moves by a × (p - o) per radian in the
        // root frame, which the root rotates into the camera frame; the pinhole maps a
        // camera-frame motion (dx, dy, dz) to (f (dx - x dz / z) / z, f (dy - y dz / z) / z).
        let pixel_rate = |motion: Vector3<f32>| {
            let [x, y, z] = pc;
            let m = state.root.rotation * motion;
            [
                128.0 * (m.x - x * m.z / z) / z,
                128.0 * (m.y - y * m.z / z) / z,
            ]
        };
        for (k, (j, parent)) in [(0, 1), (1, 2)].into_iter().enumerate() {
            let joint = &model.joints[j];
            let axis = Vector3::from(relative[parent].transform_vector(joint.axis));
            let origin = Vector3::from(relative[parent].transform_point(joint.origin));
            let exact = pixel_rate(axis.cross(&(Vector3::from(pos) - origin)));
            let rate = exact[0].hypot(exact[1]);
            assert!(rate > 5.0, "joint {j}: {rate} px/rad is not a weak case");
            for (got, want) in d[k].iter().zip(exact) {
                assert!(
                    (got - want).abs() < 2e-3 * rate,
                    "joint {j}: {got} vs {want}"
                );
            }
        }

        // The pose columns against a central difference of the left twist.
        let h = 1e-3_f32;
        for k in 0..6 {
            let mut twist = Vector6::zeros();
            twist[k] = h;
            let at = |t: Vector6<f32>| {
                camera()
                    .project(state.root.apply_left_twist(&t).transform_point(pos))
                    .expect("in front")
            };
            let (plus, minus) = (at(twist), at(-twist));
            for (axis, column) in [(0, &j_u), (1, &j_v)] {
                let numeric = (plus[axis] - minus[axis]) / (2.0 * h);
                let tolerance = 0.02 + 1e-3 * column[k].abs();
                assert!(
                    (numeric - column[k]).abs() < tolerance,
                    "twist {k} axis {axis}: {numeric} vs {}",
                    column[k]
                );
            }
        }
    }

    #[test]
    fn mount_pixels_use_the_full_resolution_camera_at_every_level() {
        let model = mount_tree();
        let state = chain_state();
        let observations = [seen(2, 0, [30.0, 20.0], 1.5), seen(4, 0, [3.0, 4.0], 0.5)];
        let mut full = mounted(&model, &observations);
        let mut coarse = mounted(&model, &observations);
        let dt = step_field();
        let half = camera().scaled(32, 24);
        let costs = [
            full.cost(&dt, &camera(), &state, &level()).expect("valid"),
            coarse.cost(&dt, &half, &state, &level()).expect("valid"),
        ];
        assert!(costs[0] > 0.0);
        assert_eq!(costs[0], costs[1]);
        full.assemble(&dt, &camera(), &state, &level())
            .expect("valid");
        coarse
            .assemble(&dt, &half, &state, &level())
            .expect("valid");
        assert!(full.normal.g.iter().all(|&v| v != 0.0));
        assert_eq!(full.normal.h, coarse.normal.h);
        assert_eq!(full.normal.g, coarse.normal.g);
    }

    #[test]
    fn a_mount_within_2_cm_of_the_camera_plane_is_hidden() {
        let model = mount_tree();
        let state = State {
            root: Pose6D::identity(),
            angles: vec![0.0; 3],
        };
        let dt = step_field();
        // Mount 0 of the fixed bracket is exactly 2 cm deep: no rows, no cost.
        let mut at_plane = mounted(&model, &[seen(5, 0, [1.0, 2.0], 1.0)]);
        assert_eq!(at_plane.cost(&dt, &camera(), &state, &level()), Ok(0.0));
        at_plane
            .assemble(&dt, &camera(), &state, &level())
            .expect("valid");
        assert!(
            at_plane
                .normal
                .h
                .iter()
                .chain(at_plane.normal.g.iter())
                .all(|&v| v == 0.0)
        );
        // Mount 1 is one ulp deeper: it projects to the principal point (32, 24).
        let mut beyond = mounted(&model, &[seen(5, 1, [1.0, 2.0], 1.0)]);
        assert_eq!(
            beyond.cost(&dt, &camera(), &state, &level()),
            Ok(0.5 * (31.0 * 31.0 + 22.0 * 22.0))
        );
        beyond
            .assemble(&dt, &camera(), &state, &level())
            .expect("valid");
        // A fixed joint is not an unknown: only the pose columns are filled.
        assert!(beyond.normal.g.iter().take(6).any(|&v| v != 0.0));
        assert_eq!(&beyond.normal.g.as_slice()[6..], [0.0, 0.0]);
        // Behind the camera is hidden too.
        let behind = State {
            root: Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, -1.0)),
            ..state
        };
        assert_eq!(beyond.cost(&dt, &camera(), &behind, &level()), Ok(0.0));
    }

    #[test]
    fn a_zero_weight_mount_leaves_the_system_untouched_even_where_rows_overflow() {
        let model = mount_tree();
        let state = State {
            root: Pose6D::identity(),
            angles: vec![0.0; 3],
        };
        let dt = step_field();
        // With any weight, the far mount's rows hold 0 * inf = NaN or inf.
        let mut weighted = mounted(&model, &[seen(5, 2, [0.0, 0.0], 1.0)]);
        weighted
            .assemble(&dt, &camera(), &state, &level())
            .expect("valid");
        assert!(weighted.normal.h.iter().any(|v| !v.is_finite()));
        // At weight 0 it is dropped: the system is exactly zero.
        let mut silent = mounted(&model, &[seen(5, 2, [0.0, 0.0], 0.0)]);
        silent
            .assemble(&dt, &camera(), &state, &level())
            .expect("valid");
        assert!(
            silent
                .normal
                .h
                .iter()
                .chain(silent.normal.g.iter())
                .all(|&v| v == 0.0)
        );
        assert_eq!(silent.cost(&dt, &camera(), &state, &level()), Ok(0.0));
    }

    #[test]
    fn a_pixel_derivative_is_zero_when_a_turned_point_is_hidden() {
        // About y through the origin: turning (1, 0, 0.0205) by -+1e-3 rad moves it to a depth
        // of about 0.0215 and 0.0195, the second inside the 2 cm limit.
        let frame = JointFrame::new(&Pose6D::identity(), [0.0, 1.0, 0.0], [0.0; 3]);
        let [plus, minus] = frame.turned([1.0, 0.0, 0.0205]);
        assert!(plus[2] < 0.02 && minus[2] > 0.02, "{plus:?} {minus:?}");
        assert_eq!(
            frame.pixel_derivative([1.0, 0.0, 0.0205], &Pose6D::identity(), &camera()),
            [0.0, 0.0]
        );
        // Deeper, both turned points are seen and the derivative is not zero.
        let [du, dv] = frame.pixel_derivative([0.05, 0.0, 1.0], &Pose6D::identity(), &camera());
        assert!(du != 0.0 && dv == 0.0, "{du} {dv}");
    }

    #[test]
    fn rows_carry_the_columns_of_every_movable_joint_above_the_point() {
        let model = tree();
        let dt = step_field();
        let k = camera();
        let params = level();
        let state = State {
            root: Pose6D::identity(),
            angles: vec![0.0, 0.1, 0.5, -0.2],
        };
        let mut aligner = Articulated::new(&model, camera(), &[]);
        let (visible, inliers) = aligner
            .assemble(&dt, &k, &state, &params)
            .expect("valid state");
        assert_eq!((visible, inliers), (2, 2));

        // Rebuild the same rows by hand: the arm point (part 2) depends on joint 3 (unknown 1);
        // the hand point (part 0) on joints 1 and 3 (unknowns 0 and 1), child first.
        let mut relative = vec![Pose6D::identity(); 5];
        model
            .part_poses_into(&Pose6D::identity(), &state.angles, &mut relative)
            .expect("valid angles");
        let frame = |j: usize, parent: usize| {
            let joint = &model.joints[j];
            JointFrame::new(&relative[parent], joint.axis, joint.origin)
        };
        let (hand_frame, arm_frame) = (frame(1, 2), frame(3, 4));
        let mut expected = NormalEquations::new(8);
        let source = PointSource::Parts(&model.parts, &relative);
        for (pt, scale) in source.facing(state.root.camera_origin_in_object()) {
            let Contribution::Row {
                dist,
                jacobian,
                weight,
            } = contribution(&dt, &k, &state.root, &pt, scale, &params)
            else {
                panic!("both points are matched");
            };
            let mut columns: Vec<usize> = (0..6).collect();
            let mut values: Vec<f32> = jacobian.iter().copied().collect();
            let d = |f: &JointFrame| f.derivative(pt.pos, &state.root, &k, &dt);
            match pt.tag {
                0 => {
                    columns.extend([6, 7]);
                    values.extend([d(&hand_frame), d(&arm_frame)]);
                }
                2 => {
                    columns.push(7);
                    values.push(d(&arm_frame));
                }
                other => panic!("unexpected part {other}"),
            }
            assert!(values[6..].iter().all(|&v| v != 0.0), "{values:?}");
            expected.add_row(&columns, &values, weight, dist);
        }
        assert_eq!(aligner.normal.h, expected.h);
        assert_eq!(aligner.normal.g, expected.g);
    }

    #[test]
    fn angles_on_a_limit_are_held_only_while_pushed_outwards() {
        let model = tree();
        let mut aligner = Articulated::new(&model, camera(), &[]);
        // Unknown 0 is joint 1 (range [-1, 1]); unknown 1 is joint 3 (range [-1, 1]).
        let cases: [([f32; 2], [f32; 2], [bool; 2]); 6] = [
            // At the lower bound: held when the gradient is positive (the step goes down).
            ([-1.0, -1.0], [0.5, -0.5], [true, false]),
            // At the upper bound: held when the gradient is negative.
            ([1.0, 1.0], [0.5, -0.5], [false, true]),
            // A zero gradient is not pushing.
            ([-1.0, 1.0], [0.0, 0.0], [false, false]),
            // Inside the range nothing is held.
            ([0.0, 0.999], [0.5, -0.5], [false, false]),
            ([-0.999, 0.0], [0.5, -0.5], [false, false]),
            // On a bound with the gradient pointing inwards nothing is held either.
            ([1.0, -1.0], [0.5, -0.5], [false, false]),
        ];
        for (angles, gradient, held) in cases {
            aligner.normal.clear();
            for v in 0..8 {
                for w in 0..8 {
                    aligner.normal.h[(v, w)] = 1.0;
                }
            }
            aligner.normal.g[6] = gradient[0];
            aligner.normal.g[7] = gradient[1];
            let all = [0.0, angles[0], 0.5, angles[1]];
            aligner.hold_angles_at_limits(&all);
            for (v, &is_held) in held.iter().enumerate() {
                let index = 6 + v;
                let off_diagonal = aligner.normal.h[(0, index)];
                assert_eq!(
                    off_diagonal == 0.0,
                    is_held,
                    "{angles:?} {gradient:?} unknown {v}"
                );
                let expected_g = if is_held { 0.0 } else { gradient[v] };
                assert_eq!(aligner.normal.g[index], expected_g);
            }
        }
    }

    #[test]
    fn steps_move_the_root_and_clamp_only_movable_angles() {
        let model = tree();
        let aligner = Articulated::new(&model, camera(), &[]);
        let state = State {
            root: Pose6D::identity(),
            angles: vec![0.0, 0.9, 0.5, -0.2],
        };
        let step = DVector::from_vec(vec![0.01, -0.02, 0.03, 0.1, 0.2, 0.3, 0.5, 0.25]);
        let next = aligner.stepped(&state, &step);
        let twist = Vector6::new(0.01, -0.02, 0.03, 0.1, 0.2, 0.3);
        assert_eq!(next.root, state.root.apply_left_twist(&twist));
        // Joint 1 goes 0.9 + 0.5 and stops at 1.0; joint 3 goes -0.2 + 0.25. The fixed and
        // locked joints are untouched.
        assert_eq!(next.angles, [0.0, 1.0, 0.5, -0.2 + 0.25]);
        let back = DVector::from_vec(vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -2.5, -1.0]);
        assert_eq!(
            aligner.stepped(&state, &back).angles,
            [0.0, -1.0, 0.5, -1.0]
        );
    }

    #[test]
    fn part_points_are_the_merged_points_in_the_same_order() {
        let outline = |pos: [f32; 3], tag: u32| EdgePoint {
            pos,
            dir: [1.0, 0.0, 0.0],
            normal_a: [0.0, 0.0, -1.0],
            normal_b: Some([1.0, 0.0, 0.0]),
            tag,
        };
        let with_contour = |id: &str, edges: &[[f32; 3]], rim: &[[f32; 3]]| ArticulatedPart {
            contour: ContourModel {
                points: rim.iter().map(|&p| outline(p, 5)).collect(),
            },
            ..part(id, edges)
        };
        let model = ArticulatedModel::new(
            vec![
                with_contour(
                    "base",
                    &[[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]],
                    &[[0.0, 0.1, 1.0]],
                ),
                with_contour(
                    "arm",
                    &[[0.2, 0.0, 1.0]],
                    &[[0.2, 0.1, 1.0], [0.3, 0.1, 1.0]],
                ),
            ],
            vec![joint(1, "base", "arm", JointKind::Revolute, [-1.0, 1.0])],
            "base",
        )
        .expect("valid tree");
        let angles = [0.4];
        let (edges, contour) = model.merged(&angles).expect("valid angles");
        let mut relative = vec![Pose6D::identity(); 2];
        model
            .part_poses_into(&Pose6D::identity(), &angles, &mut relative)
            .expect("valid angles");
        let parts = PointSource::Parts(&model.parts, &relative);
        let merged = PointSource::EdgesAndContour(&edges, &contour);
        for camera in [[0.0, 0.0, 0.0], [5.0, 0.0, 1.0], [-5.0, 0.0, 1.0]] {
            let a: Vec<_> = parts.facing(camera).collect();
            let b: Vec<_> = merged.facing(camera).collect();
            assert_eq!(a, b, "camera {camera:?}");
        }
        // From the origin every point is seen: edges of both parts first, then the outlines.
        let seen: Vec<(u32, f32)> = parts
            .facing([0.0, 0.0, 0.0])
            .map(|(p, s)| (p.tag, s))
            .collect();
        assert_eq!(
            seen,
            [(0, 1.0), (0, 1.0), (1, 1.0), (0, 1.0), (1, 1.0), (1, 1.0)]
        );
        // From -x no face of the outline points faces the camera, so only the edges are seen.
        assert_eq!(parts.facing([-5.0, 0.0, 1.0]).count(), 3);
    }

    #[test]
    fn a_parts_source_is_empty_only_without_any_point() {
        let poses = [Pose6D::identity(); 2];
        let empty = [part("a", &[]), part("b", &[])];
        assert!(PointSource::Parts(&empty, &poses).is_empty());
        let edge = [part("a", &[]), part("b", &[[0.0; 3]])];
        assert!(!PointSource::Parts(&edge, &poses).is_empty());
        let rim = [
            part("a", &[]),
            ArticulatedPart {
                contour: ContourModel {
                    points: vec![point([0.0; 3])],
                },
                ..part("b", &[])
            },
        ];
        assert!(!PointSource::Parts(&rim, &poses).is_empty());
    }
}
