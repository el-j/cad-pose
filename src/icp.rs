//! Real-time Huber-weighted SE(3) Edge-ICP pose refinement against live grayscale frames.

use crate::articulated::{ArticulatedPart, moved_point};
use crate::camera::{PinholeIntrinsics, Pose6D};
use crate::contour::{ContourModel, is_silhouette};
use crate::distance_transform::{DistanceFieldWorkspace, downsample_2x};
use crate::edge_model::{EdgeModel, EdgePoint};
use crate::error::PoseError;
use nalgebra::{Matrix6, Vector6};

/// Tuning parameters for [`refine_edge_icp_with_config`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IcpConfig {
    /// Sobel gradient magnitude threshold (0..1020) for edge extraction. Default: `65`.
    pub sobel_threshold: u32,
    /// Huber robust loss transition threshold in pixels. Residuals above this are down-weighted
    /// so hands, tools, and reflections cannot pull the pose off-target. Default: `3.0`.
    pub huber_delta_px: f32,
    /// Hard rejection distance in pixels (fine level). Default: `40.0`.
    pub max_residual_px: f32,
    /// Maximum Gauss–Newton / Levenberg–Marquardt iterations at the fine level. Default: `15`.
    pub fine_iterations: usize,
    /// Maximum iterations at the 2× downsampled coarse pyramid level (`0` disables pyramid).
    /// Default: `15`.
    pub coarse_iterations: usize,
    /// Minimum number of valid projected edge points required to accept an update. Default: `12`.
    pub min_inliers: usize,
}

impl Default for IcpConfig {
    fn default() -> Self {
        Self {
            sobel_threshold: 65,
            huber_delta_px: 3.0,
            max_residual_px: 40.0,
            fine_iterations: 15,
            coarse_iterations: 15,
            min_inliers: 12,
        }
    }
}

/// Output of [`refine_edge_icp`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefinedPose {
    /// Refined object-to-camera 6DoF pose.
    pub pose: Pose6D,
    /// Mean edge distance residual (pixels) over inlier points at the fine level.
    pub mean_residual_px: f32,
    /// Fraction (`0.0..=1.0`) of visible projected points within `max_residual_px`.
    pub inlier_ratio: f32,
    /// Total number of inlier edge points used in the final iteration.
    pub inliers: usize,
    /// `true` if the solver converged cleanly with sufficient inliers.
    pub converged: bool,
    /// Robust objective at the initial pose, evaluated on the full-resolution distance field.
    pub initial_robust_cost: f32,
    /// Robust objective at the returned pose, never greater than `initial_robust_cost`.
    pub final_robust_cost: f32,
}

impl RefinedPose {
    /// Returns `true` when the returned pose lowers the full-resolution robust objective.
    #[must_use]
    pub fn improved(&self) -> bool {
        self.final_robust_cost < self.initial_robust_cost
    }

    /// Relative robust-cost improvement in `0.0..=1.0`; `0.0` means no measurable improvement.
    #[must_use]
    pub fn relative_improvement(&self) -> f32 {
        if !self.initial_robust_cost.is_finite() || self.initial_robust_cost <= 0.0 {
            return 0.0;
        }
        ((self.initial_robust_cost - self.final_robust_cost) / self.initial_robust_cost)
            .clamp(0.0, 1.0)
    }
}

/// Reusable workspace holding pre-allocated buffers for zero-allocation per-frame Edge-ICP.
#[derive(Debug, Clone)]
pub struct AlignerWorkspace {
    fine_dt: DistanceFieldWorkspace,
    coarse_dt: DistanceFieldWorkspace,
    half_gray: Vec<u8>,
}

impl AlignerWorkspace {
    /// Pre-allocates all scratch buffers for images up to `width × height`.
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        let hw = width / 2;
        let hh = height / 2;
        Self {
            fine_dt: DistanceFieldWorkspace::new(width, height),
            coarse_dt: DistanceFieldWorkspace::new(hw, hh),
            half_gray: vec![0; hw * hh],
        }
    }
}

/// Refines an initial 6DoF pose against a single-channel 8-bit grayscale image using
/// coarse-to-fine Huber-weighted SE(3) Edge-ICP with default [`IcpConfig`].
pub fn refine_edge_icp(
    model: &EdgeModel,
    gray_image: &[u8],
    width: usize,
    height: usize,
    intrinsics: &PinholeIntrinsics,
    initial_pose: Pose6D,
    workspace: &mut AlignerWorkspace,
) -> Result<RefinedPose, PoseError> {
    refine_edge_icp_with_config(
        model,
        gray_image,
        width,
        height,
        intrinsics,
        initial_pose,
        &IcpConfig::default(),
        workspace,
    )
}

/// Refines an initial 6DoF pose using custom [`IcpConfig`].
#[expect(
    clippy::too_many_arguments,
    reason = "public 0.x signature kept stable; a parameter struct would be a breaking change"
)]
pub fn refine_edge_icp_with_config(
    model: &EdgeModel,
    gray_image: &[u8],
    width: usize,
    height: usize,
    intrinsics: &PinholeIntrinsics,
    initial_pose: Pose6D,
    config: &IcpConfig,
    workspace: &mut AlignerWorkspace,
) -> Result<RefinedPose, PoseError> {
    let mut rigid = Rigid(PointSource::Edges(model));
    let image = GrayImage {
        pixels: gray_image,
        width,
        height,
    };
    align(
        &mut rigid,
        image,
        intrinsics,
        initial_pose,
        config,
        workspace,
    )
    .map(|(_, r)| r)
}

/// Scale of the robust weight and robust cost of an outline point from a [`ContourModel`],
/// relative to a crease or boundary point of the [`EdgeModel`] (which has scale `1.0`).
///
/// An outline point is matched exactly like an edge point (same distance field, same Cauchy or
/// Huber weight, same orientation weight); this constant only sets how much it counts. At `1.0`
/// every visible point, crease or outline, counts the same.
///
/// This is the current value, not a stability promise: a later release may tune it.
pub const OUTLINE_WEIGHT: f32 = 1.0;

// Two `.cargo/mutants.toml` exclusions (`* -> /` in `contribution` and `eval_robust_cost`) are
// equivalent mutants only while every per-point scale is exactly 1.0. Changing the weight must
// fail the build here until those exclusions are deleted.
const _: () = assert!(OUTLINE_WEIGHT == 1.0, "update .cargo/mutants.toml");

/// Refines an initial 6DoF pose like [`refine_edge_icp_with_config`], matching the outline of a
/// smooth part as well as its creases.
///
/// In every iteration the matched points are the [`EdgeModel`] points that face the camera plus
/// the [`ContourModel::silhouette_points`] for the current camera position, so the outline of a
/// rounded part (which runs along smooth edges the `EdgeModel` does not keep) pulls on the pose.
/// Outline points use the same robust weights as edge points, scaled by [`OUTLINE_WEIGHT`]. The
/// robust costs in [`RefinedPose`] and its inlier statistics are taken over the same point set.
///
/// An interior crease edge is sampled by both models, so while it lies on the outline it is
/// matched twice. With an empty `contour` the result is exactly that of
/// [`refine_edge_icp_with_config`].
///
/// # Errors
///
/// As [`refine_edge_icp_with_config`], except that [`PoseError::EmptyEdgeModel`] is returned only
/// when `model` and `contour` are both empty: a part without creases can be tracked by its outline
/// alone.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors refine_edge_icp_with_config, whose public 0.x signature is kept stable"
)]
pub fn refine_edge_icp_with_contour(
    model: &EdgeModel,
    contour: &ContourModel,
    gray_image: &[u8],
    width: usize,
    height: usize,
    intrinsics: &PinholeIntrinsics,
    initial_pose: Pose6D,
    config: &IcpConfig,
    workspace: &mut AlignerWorkspace,
) -> Result<RefinedPose, PoseError> {
    let mut rigid = Rigid(PointSource::EdgesAndContour(model, contour));
    let image = GrayImage {
        pixels: gray_image,
        width,
        height,
    };
    align(
        &mut rigid,
        image,
        intrinsics,
        initial_pose,
        config,
        workspace,
    )
    .map(|(_, r)| r)
}

/// The 3D points the solver matches against the image.
#[derive(Clone, Copy)]
pub(crate) enum PointSource<'a> {
    /// Crease and boundary points only (the plain solver).
    Edges(&'a EdgeModel),
    /// Crease and boundary points plus the view-dependent outline of a [`ContourModel`].
    EdgesAndContour(&'a EdgeModel, &'a ContourModel),
    /// The edge and outline points of every part of an articulated model, each part moved by
    /// its pose relative to the root part (`poses[i]` for `parts[i]`). The points are those of
    /// [`ArticulatedModel::merged`](crate::ArticulatedModel::merged) for the same poses, in the
    /// same order and with the same tags (the part index).
    Parts(&'a [ArticulatedPart], &'a [Pose6D]),
}

impl<'a> PointSource<'a> {
    /// `true` when there is no point to match at all.
    pub(crate) fn is_empty(self) -> bool {
        match self {
            Self::Edges(model) => model.is_empty(),
            Self::EdgesAndContour(model, contour) => model.is_empty() && contour.is_empty(),
            Self::Parts(parts, _) => parts
                .iter()
                .all(|part| part.edges.is_empty() && part.contour.is_empty()),
        }
    }

    /// The points to match seen from `camera_origin_obj`, each with its weight scale: the edge
    /// points that face the camera (scale `1.0`) in model order, then the outline points (scale
    /// [`OUTLINE_WEIGHT`]) in contour order. For [`PointSource::Parts`] the parts' edge points
    /// come first, part by part, then their outline points, and the tests run on the moved
    /// points. Allocation-free.
    pub(crate) fn facing(
        self,
        camera_origin_obj: [f32; 3],
    ) -> impl Iterator<Item = (EdgePoint, f32)> + 'a {
        let (model, contour, parts) = match self {
            Self::Edges(model) => (Some(model), None, None),
            Self::EdgesAndContour(model, contour) => (Some(model), Some(contour), None),
            Self::Parts(parts, poses) => (None, None, Some((parts, poses))),
        };
        let edges = model
            .into_iter()
            .flat_map(|model| &model.points)
            .filter(move |pt| pt.is_facing_camera(camera_origin_obj))
            .map(|pt| (*pt, 1.0));
        let outline = contour
            .into_iter()
            .flat_map(move |contour| contour.silhouette_points(camera_origin_obj))
            .map(|pt| (*pt, OUTLINE_WEIGHT));
        // `ArticulatedModel::new` guarantees that the part count fits a u32 tag.
        let placed = move |pick: fn(&ArticulatedPart) -> &[EdgePoint]| {
            parts.into_iter().flat_map(move |(parts, poses)| {
                parts
                    .iter()
                    .zip(poses)
                    .zip(0_u32..)
                    .flat_map(move |((part, pose), tag)| {
                        pick(part).iter().map(move |pt| moved_point(pt, pose, tag))
                    })
            })
        };
        let part_edges = placed(|part| &part.edges.points)
            .filter(move |pt| pt.is_facing_camera(camera_origin_obj))
            .map(|pt| (pt, 1.0));
        let part_outline = placed(|part| &part.contour.points)
            .filter(move |pt| is_silhouette(pt, camera_origin_obj))
            .map(|pt| (pt, OUTLINE_WEIGHT));
        edges.chain(part_edges).chain(outline).chain(part_outline)
    }
}

/// A borrowed single-channel 8-bit image.
#[derive(Clone, Copy)]
pub(crate) struct GrayImage<'a> {
    /// Row-major pixels, at least `width * height` of them.
    pub(crate) pixels: &'a [u8],
    pub(crate) width: usize,
    pub(crate) height: usize,
}

/// A model aligned by [`align`]: the pyramid, the cost guards and the statistics are shared,
/// the state and the level solver are the model's.
pub(crate) trait Aligner {
    /// What the solver moves (a pose, or a pose and joint angles).
    type State: Clone;

    /// `true` when there is no point to match at all.
    fn is_empty(&self) -> bool;

    /// The object-to-camera pose of `state`.
    fn pose(state: &Self::State) -> Pose6D;

    /// Robust cost of `state` with the loss of `params` (see [`eval_robust_cost`]).
    fn cost(
        &mut self,
        dt: &DistanceFieldWorkspace,
        intrinsics: &PinholeIntrinsics,
        state: &Self::State,
        params: &LevelParams,
    ) -> Result<f32, PoseError>;

    /// Runs one pyramid level from `state`, which it updates.
    fn run_level(
        &mut self,
        dt: &DistanceFieldWorkspace,
        intrinsics: &PinholeIntrinsics,
        state: &mut Self::State,
        params: LevelParams,
    ) -> Result<LevelStats, PoseError>;

    /// Inlier statistics of `state` (see [`measure_level_stats`]).
    fn stats(
        &mut self,
        dt: &DistanceFieldWorkspace,
        intrinsics: &PinholeIntrinsics,
        state: &Self::State,
        max_residual: f32,
    ) -> Result<LevelStats, PoseError>;
}

/// The rigid Edge-ICP model: one pose, the points of one [`PointSource`].
struct Rigid<'a>(PointSource<'a>);

impl Aligner for Rigid<'_> {
    type State = Pose6D;

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn pose(state: &Pose6D) -> Pose6D {
        *state
    }

    fn cost(
        &mut self,
        dt: &DistanceFieldWorkspace,
        intrinsics: &PinholeIntrinsics,
        state: &Pose6D,
        params: &LevelParams,
    ) -> Result<f32, PoseError> {
        Ok(eval_robust_cost(self.0, dt, intrinsics, state, params))
    }

    fn run_level(
        &mut self,
        dt: &DistanceFieldWorkspace,
        intrinsics: &PinholeIntrinsics,
        state: &mut Pose6D,
        params: LevelParams,
    ) -> Result<LevelStats, PoseError> {
        run_level(self.0, dt, intrinsics, state, params)
    }

    fn stats(
        &mut self,
        dt: &DistanceFieldWorkspace,
        intrinsics: &PinholeIntrinsics,
        state: &Pose6D,
        max_residual: f32,
    ) -> Result<LevelStats, PoseError> {
        Ok(measure_level_stats(
            self.0,
            dt,
            intrinsics,
            state,
            max_residual,
        ))
    }
}

/// Shared body of the Edge-ICP entry points: validates the inputs, runs the coarse and fine
/// levels, and never returns a state whose full-resolution robust cost is above that of
/// `initial` (it returns `initial` itself then). Returns the final state and its report.
pub(crate) fn align<A: Aligner>(
    aligner: &mut A,
    image: GrayImage<'_>,
    intrinsics: &PinholeIntrinsics,
    initial: A::State,
    config: &IcpConfig,
    workspace: &mut AlignerWorkspace,
) -> Result<(A::State, RefinedPose), PoseError> {
    let GrayImage {
        pixels: gray_image,
        width,
        height,
    } = image;
    if !intrinsics.is_valid() {
        return Err(PoseError::InvalidIntrinsics);
    }
    if aligner.is_empty() {
        return Err(PoseError::EmptyEdgeModel);
    }
    let expected = width.saturating_mul(height);
    if gray_image.len() < expected {
        return Err(PoseError::ImageSizeMismatch {
            expected,
            got: gray_image.len(),
        });
    }

    let huber_delta_px = if config.huber_delta_px.is_finite() {
        config.huber_delta_px.max(1e-3)
    } else {
        IcpConfig::default().huber_delta_px
    };
    let max_residual_px = if config.max_residual_px.is_finite() {
        config.max_residual_px.max(1e-3)
    } else {
        IcpConfig::default().max_residual_px
    };
    let mut state = initial.clone();

    // Coarse 2x pyramid pass widens the capture basin for larger initial perturbations.
    if config.coarse_iterations > 0 && width >= 64 && height >= 64 {
        let (hw, hh) = downsample_2x(gray_image, width, height, &mut workspace.half_gray);
        let coarse_edges = workspace.coarse_dt.compute_from_gray(
            &workspace.half_gray[..hw * hh],
            hw,
            hh,
            config.sobel_threshold,
        );
        if coarse_edges > 0 {
            let coarse_k = intrinsics.scaled(hw as u32, hh as u32);
            let _ = aligner.run_level(
                &workspace.coarse_dt,
                &coarse_k,
                &mut state,
                LevelParams {
                    max_iters: config.coarse_iterations,
                    huber_delta: huber_delta_px * 0.75,
                    max_residual: max_residual_px * 0.75,
                    min_inliers: config.min_inliers,
                    use_cauchy: false,
                },
            );
        }
    }

    // Fine full-resolution pass for sub-millimeter precision.
    let fine_edges =
        workspace
            .fine_dt
            .compute_from_gray(gray_image, width, height, config.sobel_threshold);
    if fine_edges == 0 {
        return Err(PoseError::NoVisibleEdges);
    }
    let fine = LevelParams {
        max_iters: config.fine_iterations,
        huber_delta: huber_delta_px * 0.6,
        max_residual: max_residual_px,
        min_inliers: config.min_inliers,
        use_cauchy: true,
    };
    let dt = &workspace.fine_dt;

    let initial_robust_cost = aligner.cost(dt, intrinsics, &initial, &fine)?;
    let coarse_robust_cost = aligner.cost(dt, intrinsics, &state, &fine)?;
    if coarse_robust_cost > initial_robust_cost {
        state = initial.clone();
    }

    let mut stats = aligner.run_level(dt, intrinsics, &mut state, fine)?;

    let mut final_robust_cost = aligner.cost(dt, intrinsics, &state, &fine)?;
    if final_robust_cost > initial_robust_cost {
        state = initial;
        stats = aligner.stats(dt, intrinsics, &state, max_residual_px)?;
        final_robust_cost = initial_robust_cost;
    }

    let refined = RefinedPose {
        pose: A::pose(&state),
        mean_residual_px: stats.mean_residual_px,
        inlier_ratio: stats.inlier_ratio,
        inliers: stats.inliers,
        converged: stats.inliers >= config.min_inliers
            && stats.mean_residual_px < huber_delta_px * 2.0,
        initial_robust_cost,
        final_robust_cost,
    };
    Ok((state, refined))
}

/// Inlier statistics of one state at one level.
pub(crate) struct LevelStats {
    pub(crate) mean_residual_px: f32,
    pub(crate) inlier_ratio: f32,
    pub(crate) inliers: usize,
}

/// Robust-loss settings of one pyramid level of the Edge-ICP solver.
#[derive(Clone, Copy)]
pub(crate) struct LevelParams {
    pub(crate) max_iters: usize,
    pub(crate) huber_delta: f32,
    pub(crate) max_residual: f32,
    pub(crate) min_inliers: usize,
    pub(crate) use_cauchy: bool,
}

/// Points closer to the camera plane than this (in metres, camera frame) are not matched.
pub(crate) const MIN_DEPTH: f32 = 0.02;

/// Gauss-Newton steps shorter than this end a level.
pub(crate) const STEP_TOLERANCE: f32 = 1e-5;

/// The distance-field sample `(dist, du, dv)` under the camera-frame point `pc`, or `None` when
/// `pc` is within [`MIN_DEPTH`] of the camera plane or projects outside the distance field.
#[inline]
pub(crate) fn sample_at(
    dt: &DistanceFieldWorkspace,
    intrinsics: &PinholeIntrinsics,
    pc: [f32; 3],
) -> Option<(f32, f32, f32)> {
    if pc[2] <= MIN_DEPTH {
        return None;
    }
    let uv = intrinsics.project(pc)?;
    dt.sample_dist_and_grad(uv[0], uv[1])
}

/// What one model point contributes to a Gauss-Newton iteration.
pub(crate) enum Contribution {
    /// Too close to the camera plane, or outside the image: not counted at all.
    Hidden,
    /// Visible, but farther than `max_residual` from any image edge: counted as visible only.
    Outlier,
    /// An inlier on a flat stretch of the distance field (gradient below `1e-4`): counted, but
    /// it adds no row.
    Flat,
    /// An inlier that adds one row: residual `dist`, its derivative `jacobian` with respect to a
    /// left-multiplied twist `[wx, wy, wz, vx, vy, vz]` of the pose, and IRLS weight `weight`.
    Row {
        dist: f32,
        jacobian: Vector6<f32>,
        weight: f32,
    },
}

impl Contribution {
    /// `true` unless the point is [`Contribution::Hidden`].
    pub(crate) fn is_visible(&self) -> bool {
        !matches!(self, Self::Hidden)
    }

    /// `true` for [`Contribution::Flat`] and [`Contribution::Row`].
    pub(crate) fn is_inlier(&self) -> bool {
        matches!(self, Self::Flat | Self::Row { .. })
    }
}

/// The contribution of the object-frame point `pt` (weight scale `scale`) at `pose`: the
/// distance-field residual, its pose Jacobian and its robust and orientation weight.
pub(crate) fn contribution(
    dt: &DistanceFieldWorkspace,
    intrinsics: &PinholeIntrinsics,
    pose: &Pose6D,
    pt: &EdgePoint,
    scale: f32,
    params: &LevelParams,
) -> Contribution {
    let pc = pose.transform_point(pt.pos);
    let Some((dist, du, dv)) = sample_at(dt, intrinsics, pc) else {
        return Contribution::Hidden;
    };
    if dist > params.max_residual {
        return Contribution::Outlier;
    }

    // Skip flat stationary points in the distance field (exact ridge or zero-grad plateau).
    let g_norm = grad_norm(du, dv);
    if g_norm < 1e-4 {
        return Contribution::Flat;
    }

    let dir_c = pose.transform_vector(pt.dir);
    let Some([j_u, j_v]) = intrinsics.projection_jacobian(pc) else {
        return Contribution::Outlier;
    };
    let tangent = projected_tangent(&j_u, &j_v, dir_c);
    let weight = robust_weight(dist, params.huber_delta, params.use_cauchy)
        * orientation_weight([du, dv], g_norm, tangent)
        * scale;

    // Chain rule: J_d = du * J_u + dv * J_v (1x6).
    Contribution::Row {
        dist,
        jacobian: j_u * du + j_v * dv,
        weight,
    }
}

/// Levenberg-Marquardt damping schedule shared by the Edge-ICP solvers.
pub(crate) struct Damping {
    lambda: f32,
}

impl Damping {
    /// The starting damping of every level.
    pub(crate) fn new() -> Self {
        Self { lambda: 1e-2 }
    }

    /// What is added to the diagonal entry `h` of the normal matrix.
    pub(crate) fn increment(&self, h: f32) -> f32 {
        self.lambda * h.max(1e-4) + 1e-5
    }

    /// The damped matrix could not be factorized.
    pub(crate) fn failed(&mut self) {
        self.lambda *= 10.0;
    }

    /// A step was accepted.
    pub(crate) fn accepted(&mut self) {
        self.lambda = (self.lambda * 0.4).max(1e-5);
    }

    /// A step was rejected.
    pub(crate) fn rejected(&mut self) {
        self.lambda = (self.lambda * 5.0).min(1e5);
    }
}

fn run_level(
    source: PointSource<'_>,
    dt: &DistanceFieldWorkspace,
    intrinsics: &PinholeIntrinsics,
    pose: &mut Pose6D,
    params: LevelParams,
) -> Result<LevelStats, PoseError> {
    let mut damping = Damping::new();
    for _ in 0..params.max_iters {
        let cam_obj = pose.camera_origin_in_object();
        let mut h = Matrix6::<f32>::zeros();
        let mut g = Vector6::<f32>::zeros();
        let mut total_visible = 0usize;
        let mut inliers = 0usize;
        let cur_cost = eval_robust_cost(source, dt, intrinsics, pose, &params);

        for (pt, scale) in source.facing(cam_obj) {
            let c = contribution(dt, intrinsics, pose, &pt, scale, &params);
            total_visible += usize::from(c.is_visible());
            inliers += usize::from(c.is_inlier());
            if let Contribution::Row {
                dist,
                jacobian: j,
                weight: w,
            } = c
            {
                h += (j * j.transpose()) * w;
                g += j * (w * dist);
            }
        }

        if total_visible == 0 {
            return Err(PoseError::NoVisibleEdges);
        }

        if inliers < params.min_inliers {
            break;
        }

        let mut damped = h;
        for d in 0..6 {
            damped[(d, d)] += damping.increment(h[(d, d)]);
        }
        let Some(chol) = damped.cholesky() else {
            damping.failed();
            continue;
        };
        let step = -chol.solve(&g);
        if step.norm() < STEP_TOLERANCE {
            break;
        }

        let candidate = pose.apply_left_twist(&step);
        let cand_cost = eval_robust_cost(source, dt, intrinsics, &candidate, &params);
        if cand_cost <= cur_cost {
            *pose = candidate;
            damping.accepted();
        } else {
            damping.rejected();
        }
    }

    // Always describe the pose actually returned, also when this level was given no iterations.
    Ok(measure_level_stats(
        source,
        dt,
        intrinsics,
        pose,
        params.max_residual,
    ))
}

pub(crate) fn measure_level_stats(
    source: PointSource<'_>,
    dt: &DistanceFieldWorkspace,
    intrinsics: &PinholeIntrinsics,
    pose: &Pose6D,
    max_residual: f32,
) -> LevelStats {
    let cam_obj = pose.camera_origin_in_object();
    let mut total_visible = 0usize;
    let mut inliers = 0usize;
    let mut sum_res = 0.0_f32;
    for (point, _) in source.facing(cam_obj) {
        let Some((distance, _, _)) = sample_at(dt, intrinsics, pose.transform_point(point.pos))
        else {
            continue;
        };
        total_visible += 1;
        if distance <= max_residual {
            inliers += 1;
            sum_res += distance;
        }
    }
    LevelStats {
        mean_residual_px: if inliers > 0 {
            sum_res / inliers as f32
        } else if total_visible > 0 {
            max_residual
        } else {
            f32::INFINITY
        },
        inlier_ratio: if total_visible > 0 {
            inliers as f32 / total_visible as f32
        } else {
            0.0
        },
        inliers,
    }
}

/// Length of the distance-field gradient `(du, dv)`.
#[inline]
fn grad_norm(du: f32, dv: f32) -> f32 {
    (du * du + dv * dv).sqrt()
}

/// Image-space direction `(tu, tv)` of a model edge with camera-frame direction `dir_c`: the
/// rotational part (columns 3..6) of the projection Jacobian rows applied to `dir_c`.
#[inline]
fn projected_tangent(j_u: &Vector6<f32>, j_v: &Vector6<f32>, dir_c: [f32; 3]) -> [f32; 2] {
    [
        j_u[3] * dir_c[0] + j_u[4] * dir_c[1] + j_u[5] * dir_c[2],
        j_v[3] * dir_c[0] + j_v[4] * dir_c[1] + j_v[5] * dir_c[2],
    ]
}

/// Soft orientation consistency: the distance-field gradient points across the image edge, so a
/// match whose projected model tangent runs along the gradient is down-weighted to
/// `max(1 - 0.65 |cos|, 0.15)`. A tangent shorter than `1e-4` px carries no direction (weight 1).
#[inline]
fn orientation_weight(grad: [f32; 2], g_norm: f32, tangent: [f32; 2]) -> f32 {
    let [tu, tv] = tangent;
    let t_norm = (tu * tu + tv * tv).sqrt();
    if t_norm > 1e-4 {
        let cos_align = ((grad[0] * tu + grad[1] * tv) / (g_norm * t_norm)).abs();
        (1.0 - 0.65 * cos_align).max(0.15)
    } else {
        1.0
    }
}

/// IRLS weight of a residual `dist`: Cauchy `1 / (1 + (dist / delta)^2)`, or Huber (1 inside
/// `delta`, `delta / dist` beyond).
#[inline]
fn robust_weight(dist: f32, huber_delta: f32, use_cauchy: bool) -> f32 {
    if use_cauchy {
        let r = dist / huber_delta;
        1.0 / (1.0 + r * r)
    } else if dist <= huber_delta {
        1.0
    } else {
        huber_delta / dist
    }
}

#[inline]
fn robust_cost(r: f32, delta: f32, use_cauchy: bool) -> f32 {
    if use_cauchy {
        let q = r / delta;
        0.5 * delta * delta * (1.0 + q * q).ln()
    } else if r <= delta {
        0.5 * r * r
    } else {
        delta * (r - 0.5 * delta)
    }
}

/// Robust cost of `source` at `pose`: over the points [`PointSource::facing`] yields, the
/// robust loss of each one's distance (clamped to `max_residual`) times its weight scale.
pub(crate) fn eval_robust_cost(
    source: PointSource<'_>,
    dt: &DistanceFieldWorkspace,
    intrinsics: &PinholeIntrinsics,
    pose: &Pose6D,
    params: &LevelParams,
) -> f32 {
    let cam_obj = pose.camera_origin_in_object();
    let mut cost = 0.0_f32;
    for (pt, scale) in source.facing(cam_obj) {
        let Some((dist, _, _)) = sample_at(dt, intrinsics, pose.transform_point(pt.pos)) else {
            continue;
        };
        let clamped = dist.min(params.max_residual);
        cost += robust_cost(clamped, params.huber_delta, params.use_cauchy) * scale;
    }
    cost
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]

    use super::*;

    fn level(max_iters: usize, use_cauchy: bool) -> LevelParams {
        LevelParams {
            max_iters,
            huber_delta: 3.0,
            max_residual: 40.0,
            min_inliers: 1,
            use_cauchy,
        }
    }
    use crate::{EdgeConfig, EdgePoint};

    fn point(pos: [f32; 3], normal_a: [f32; 3], normal_b: Option<[f32; 3]>, tag: u32) -> EdgePoint {
        EdgePoint {
            pos,
            dir: [1.0, 0.0, 0.0],
            normal_a,
            normal_b,
            tag,
        }
    }

    #[test]
    fn point_source_yields_facing_edges_then_the_outline_with_their_scales() {
        // Camera on +Z. Edge 0 faces it, edge 1 does not (both normals point away).
        let edges = EdgeModel {
            points: vec![
                point([0.0; 3], [0.0, 0.0, 1.0], None, 0),
                point([0.0; 3], [0.0, 0.0, -1.0], Some([1.0, 0.0, -0.5]), 1),
                point([0.0; 3], [0.0, 0.0, -1.0], Some([0.0, 0.0, 1.0]), 2),
            ],
        };
        // Contour: 10 is an outline point, 11 has both faces towards the camera, 12 none.
        let contour = ContourModel {
            points: vec![
                point([0.0; 3], [0.0, 0.0, 1.0], Some([0.0, 0.0, -1.0]), 10),
                point([0.0; 3], [0.0, 0.0, 1.0], Some([0.0, 0.6, 0.8]), 11),
                point([0.0; 3], [0.0, 0.0, -1.0], Some([0.0, -0.6, -0.8]), 12),
                point([0.0; 3], [1.0, 0.0, 0.0], Some([-1.0, 0.0, 0.0]), 13),
            ],
        };
        let camera = [0.0, 0.0, 2.0];
        let tags = |source: PointSource<'_>| -> Vec<(u32, f32)> {
            source
                .facing(camera)
                .map(|(pt, scale)| (pt.tag, scale))
                .collect()
        };
        assert_eq!(tags(PointSource::Edges(&edges)), [(0, 1.0), (2, 1.0)]);
        assert_eq!(
            tags(PointSource::EdgesAndContour(&edges, &contour)),
            [(0, 1.0), (2, 1.0), (10, OUTLINE_WEIGHT)]
        );
        let empty = ContourModel::default();
        assert_eq!(
            tags(PointSource::EdgesAndContour(&edges, &empty)),
            [(0, 1.0), (2, 1.0)]
        );
        assert_eq!(
            tags(PointSource::EdgesAndContour(
                &EdgeModel::default(),
                &contour
            )),
            [(10, OUTLINE_WEIGHT)]
        );
    }

    #[test]
    fn point_source_is_empty_only_without_any_point() {
        let edges = EdgeModel {
            points: vec![point([0.0; 3], [0.0, 0.0, 1.0], None, 0)],
        };
        let contour = ContourModel {
            points: vec![point([0.0; 3], [0.0, 0.0, 1.0], Some([0.0, 0.0, -1.0]), 0)],
        };
        let none_e = EdgeModel::default();
        let none_c = ContourModel::default();
        assert!(PointSource::Edges(&none_e).is_empty());
        assert!(!PointSource::Edges(&edges).is_empty());
        assert!(PointSource::EdgesAndContour(&none_e, &none_c).is_empty());
        assert!(!PointSource::EdgesAndContour(&edges, &none_c).is_empty());
        assert!(!PointSource::EdgesAndContour(&none_e, &contour).is_empty());
        assert!(!PointSource::EdgesAndContour(&edges, &contour).is_empty());
    }

    #[test]
    fn gradient_length_and_projected_tangent_are_exact() {
        assert_eq!(grad_norm(3.0, 4.0), 5.0);
        assert_eq!(grad_norm(0.0, 2.0), 2.0);
        assert_eq!(grad_norm(-2.0, 0.0), 2.0);
        // Only the rotational columns 3..6 of each Jacobian row are used.
        let j_u = Vector6::new(1.0, 2.0, 3.0, 5.0, 7.0, 11.0);
        let j_v = Vector6::new(13.0, 17.0, 19.0, 23.0, 29.0, 31.0);
        assert_eq!(
            projected_tangent(&j_u, &j_v, [2.0, 3.0, 5.0]),
            [
                5.0 * 2.0 + 7.0 * 3.0 + 11.0 * 5.0,
                23.0 * 2.0 + 29.0 * 3.0 + 31.0 * 5.0
            ]
        );
    }

    #[test]
    fn orientation_weight_follows_the_cosine_between_gradient_and_tangent() {
        // Perpendicular: full weight.
        assert_eq!(orientation_weight([1.0, 0.0], 1.0, [0.0, 2.0]), 1.0);
        // Aligned (cos = 50 / (5 * 10) = 1, either sign): 1 - 0.65.
        let aligned = 1.0 - 0.65_f32;
        assert_eq!(orientation_weight([3.0, 4.0], 5.0, [6.0, 8.0]), aligned);
        assert_eq!(orientation_weight([-3.0, -4.0], 5.0, [6.0, 8.0]), aligned);
        // cos = (2 * 3) / (2 * 5) = 0.6, with a gradient that is not of unit length.
        assert_eq!(
            orientation_weight([2.0, 0.0], 2.0, [3.0, 4.0]),
            1.0 - 0.65_f32 * 0.6
        );
        // A tangent of exactly 1e-4 px carries no direction; just above, it does.
        assert_eq!(orientation_weight([1.0, 0.0], 1.0, [1.0e-4, 0.0]), 1.0);
        assert_eq!(orientation_weight([1.0, 0.0], 1.0, [2.0e-4, 0.0]), aligned);
    }

    #[test]
    fn robust_weights_are_exact_on_both_sides_of_the_scale() {
        // Cauchy: 1 / (1 + (dist / delta)^2).
        assert_eq!(robust_weight(3.0, 1.5, true), 0.2);
        assert_eq!(robust_weight(0.75, 1.5, true), 0.8);
        // Huber: 1 up to and including delta, delta / dist beyond.
        assert_eq!(robust_weight(1.0, 2.0, false), 1.0);
        assert_eq!(robust_weight(2.0, 2.0, false), 1.0);
        assert_eq!(robust_weight(8.0, 2.0, false), 0.25);
        assert_eq!(robust_weight(3.0, 2.0, false), 2.0 / 3.0);
    }

    #[test]
    fn robust_losses_cover_cauchy_huber_transition_and_huber_tail() {
        let delta = 3.0;
        assert!((robust_cost(1.0, delta, true) - 4.5 * (10.0_f32 / 9.0).ln()).abs() < 1e-5);
        assert_eq!(robust_cost(1.0, delta, false), 0.5);
        assert_eq!(robust_cost(5.0, delta, false), 10.5);
    }

    #[test]
    fn zero_iteration_level_measures_and_leaves_the_pose_untouched() {
        let model = EdgeModel::from_triangles(
            &[[-0.04, -0.04, 0.0], [0.04, -0.04, 0.0], [0.0, 0.04, 0.0]],
            &[[0, 1, 2]],
            EdgeConfig::default(),
        );
        let workspace = DistanceFieldWorkspace::new(64, 48);
        let camera = PinholeIntrinsics::new(500.0, 500.0, 32.0, 24.0, 64, 48);
        let mut pose = Pose6D::from_parts(
            nalgebra::UnitQuaternion::identity(),
            nalgebra::Vector3::new(0.0, 0.0, 0.5),
        );
        let stats = run_level(
            PointSource::Edges(&model),
            &workspace,
            &camera,
            &mut pose,
            level(0, true),
        )
        .expect("zero iterations still reports statistics");
        let measured =
            measure_level_stats(PointSource::Edges(&model), &workspace, &camera, &pose, 40.0);
        assert_eq!(stats.inliers, measured.inliers);
        assert_eq!(stats.inlier_ratio, measured.inlier_ratio);
        assert_eq!(stats.mean_residual_px, measured.mean_residual_px);
        assert_eq!(pose.translation.z, 0.5, "no iteration, no movement");
    }

    #[test]
    fn level_rejects_models_that_project_nowhere() {
        let model = EdgeModel {
            points: vec![EdgePoint {
                pos: [0.0, 0.0, -1.0],
                dir: [1.0, 0.0, 0.0],
                normal_a: [0.0, 0.0, 1.0],
                normal_b: None,
                tag: 0,
            }],
        };
        let workspace = DistanceFieldWorkspace::new(64, 48);
        let camera = PinholeIntrinsics::new(500.0, 500.0, 32.0, 24.0, 64, 48);
        let mut pose = Pose6D::identity();
        assert!(matches!(
            run_level(
                PointSource::Edges(&model),
                &workspace,
                &camera,
                &mut pose,
                level(1, false)
            ),
            Err(PoseError::NoVisibleEdges)
        ));
    }
}
