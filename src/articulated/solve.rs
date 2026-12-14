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
//! robust costs. A further residual kind (for example mount observations) is added by adding
//! its rows in `assemble` and its cost in `cost`; the loop does not change.

use nalgebra::{DMatrix, DVector, Unit, UnitQuaternion, Vector3, Vector6};

use super::{ArticulatedModel, JointKind};
use crate::camera::{PinholeIntrinsics, Pose6D};
use crate::distance_transform::DistanceFieldWorkspace;
use crate::error::PoseError;
use crate::icp::{
    Aligner, AlignerWorkspace, Contribution, Damping, GrayImage, IcpConfig, LevelParams,
    LevelStats, PointSource, RefinedPose, STEP_TOLERANCE, align, contribution, eval_robust_cost,
    measure_level_stats, sample_at,
};

/// Step, in radians, of the central finite difference that gives the Jacobian column of a
/// joint angle.
const ANGLE_STEP_RAD: f32 = 1e-3;

/// A final angle within this many radians of a joint limit is reported as at the limit.
const AT_LIMIT_RAD: f32 = 1e-4;

/// Number of pose unknowns: the twist `[wx, wy, wz, vx, vy, vz]` of the root pose.
const POSE_DOF: usize = 6;

/// Result of [`refine_articulated`].
///
/// ```
/// use cad_pose::{ArticulatedSolution, Pose6D, RefinedPose};
///
/// let refined = RefinedPose {
///     pose: Pose6D::identity(),
///     mean_residual_px: 0.4,
///     inlier_ratio: 1.0,
///     inliers: 120,
///     converged: true,
///     initial_robust_cost: 80.0,
///     final_robust_cost: 12.0,
/// };
/// let solution = ArticulatedSolution {
///     root: refined.pose,
///     angles: vec![0.6],
///     at_limit: vec![false],
///     refined,
/// };
/// assert!(solution.refined.improved());
/// ```
#[derive(Debug, Clone, PartialEq)]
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
    let start = start_state(model, initial_root, initial_angles)?;
    let mut aligner = Articulated::new(model);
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
        let arm = Vector3::from(pos) - self.origin;
        let residual = |turn: &UnitQuaternion<f32>| {
            let moved = self.origin + turn * arm;
            sample_at(dt, intrinsics, root.transform_point(moved.into())).map(|s| s.0)
        };
        central_difference(residual(&self.forward), residual(&self.backward))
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

/// The articulated model as an `icp::Aligner`, with its scratch buffers.
struct Articulated<'m> {
    model: &'m ArticulatedModel,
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
    /// Columns and values of the row being added.
    columns: Vec<usize>,
    values: Vec<f32>,
}

impl<'m> Articulated<'m> {
    fn new(model: &'m ArticulatedModel) -> Self {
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
        for part in 0..model.parts.len() {
            if let Some((parent, joint)) = model.parent_link(part) {
                joint_parent[joint] = parent;
            }
        }
        let unknowns = POSE_DOF + movable.len();
        let identity_frame = JointFrame {
            origin: Vector3::zeros(),
            forward: UnitQuaternion::identity(),
            backward: UnitQuaternion::identity(),
        };
        Self {
            model,
            frames: vec![identity_frame; movable.len()],
            movable,
            unknown_of,
            joint_parent,
            relative: vec![Pose6D::identity(); model.parts.len()],
            normal: NormalEquations::new(unknowns),
            columns: Vec::with_capacity(unknowns),
            values: Vec::with_capacity(unknowns),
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
    /// the point's part and the root.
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
            // The joints from the point's part up to the root; a part has fewer ancestors than
            // the model has parts, which bounds the walk.
            let model = self.model;
            let ancestors =
                std::iter::successors(model.parent_link(pt.tag as usize), |&(up, _)| {
                    model.parent_link(up)
                })
                .take(model.parts.len());
            for (_, joint) in ancestors {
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
        Ok((visible, inliers))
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
        Ok(eval_robust_cost(
            self.source(),
            dt,
            intrinsics,
            &state.root,
            params,
        ))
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
    use crate::articulated::{ArticulatedPart, Joint};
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
        let aligner = Articulated::new(&model);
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
        let aligner = Articulated::new(&model);
        assert_eq!(aligner.movable, [1, 3]);
        assert_eq!(aligner.unknown_of, [None, Some(0), None, Some(1)]);
        // Parent part of each joint: base (4), arm (2), base, base.
        assert_eq!(aligner.joint_parent, [4, 2, 4, 4]);
        assert_eq!(aligner.normal.h.shape(), (8, 8));
        assert_eq!(aligner.relative.len(), 5);
        assert_eq!(aligner.frames.len(), 2);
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
        let mut aligner = Articulated::new(&model);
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
        let mut aligner = Articulated::new(&model);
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
        let aligner = Articulated::new(&model);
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
