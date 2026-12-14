//! Real-time Huber-weighted SE(3) Edge-ICP pose refinement against live grayscale frames.

use crate::camera::{PinholeIntrinsics, Pose6D};
use crate::contour::ContourModel;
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
    refine_with_source(
        PointSource::Edges(model),
        gray_image,
        width,
        height,
        intrinsics,
        initial_pose,
        config,
        workspace,
    )
}

/// Scale of the robust weight and robust cost of an outline point from a [`ContourModel`],
/// relative to a crease or boundary point of the [`EdgeModel`] (which has scale `1.0`).
///
/// An outline point is matched exactly like an edge point (same distance field, same Cauchy or
/// Huber weight, same orientation weight); this constant only sets how much it counts. At `1.0`
/// every visible point, crease or outline, counts the same.
pub const OUTLINE_WEIGHT: f32 = 1.0;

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
    refine_with_source(
        PointSource::EdgesAndContour(model, contour),
        gray_image,
        width,
        height,
        intrinsics,
        initial_pose,
        config,
        workspace,
    )
}

/// The 3D points the solver matches against the image.
#[derive(Clone, Copy)]
enum PointSource<'a> {
    /// Crease and boundary points only (the plain solver).
    Edges(&'a EdgeModel),
    /// Crease and boundary points plus the view-dependent outline of a [`ContourModel`].
    EdgesAndContour(&'a EdgeModel, &'a ContourModel),
}

impl<'a> PointSource<'a> {
    /// `true` when there is no point to match at all.
    fn is_empty(self) -> bool {
        match self {
            Self::Edges(model) => model.is_empty(),
            Self::EdgesAndContour(model, contour) => model.is_empty() && contour.is_empty(),
        }
    }

    /// The points to match seen from `camera_origin_obj`, each with its weight scale: the edge
    /// points that face the camera (scale `1.0`) in model order, then the outline points (scale
    /// [`OUTLINE_WEIGHT`]) in contour order. Allocation-free.
    fn facing(
        self,
        camera_origin_obj: [f32; 3],
    ) -> impl Iterator<Item = (&'a EdgePoint, f32)> + 'a {
        let (model, contour) = match self {
            Self::Edges(model) => (model, None),
            Self::EdgesAndContour(model, contour) => (model, Some(contour)),
        };
        let edges = model
            .points
            .iter()
            .filter(move |pt| pt.is_facing_camera(camera_origin_obj))
            .map(|pt| (pt, 1.0));
        let outline = contour
            .into_iter()
            .flat_map(move |contour| contour.silhouette_points(camera_origin_obj))
            .map(|pt| (pt, OUTLINE_WEIGHT));
        edges.chain(outline)
    }
}

/// Shared body of the Edge-ICP entry points; validates the inputs, then runs the pyramid.
#[expect(
    clippy::too_many_arguments,
    reason = "internal mirror of the public entry points' parameter lists"
)]
fn refine_with_source(
    source: PointSource<'_>,
    gray_image: &[u8],
    width: usize,
    height: usize,
    intrinsics: &PinholeIntrinsics,
    initial_pose: Pose6D,
    config: &IcpConfig,
    workspace: &mut AlignerWorkspace,
) -> Result<RefinedPose, PoseError> {
    if !intrinsics.is_valid() {
        return Err(PoseError::InvalidIntrinsics);
    }
    if source.is_empty() {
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
    let mut pose = initial_pose;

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
            let _ = run_level(
                source,
                &workspace.coarse_dt,
                &coarse_k,
                &mut pose,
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

    let initial_robust_cost = eval_robust_cost(
        source,
        &workspace.fine_dt,
        intrinsics,
        &initial_pose,
        huber_delta_px * 0.6,
        max_residual_px,
        true,
    );
    let coarse_robust_cost = eval_robust_cost(
        source,
        &workspace.fine_dt,
        intrinsics,
        &pose,
        huber_delta_px * 0.6,
        max_residual_px,
        true,
    );
    if coarse_robust_cost > initial_robust_cost {
        pose = initial_pose;
    }

    let mut stats = run_level(
        source,
        &workspace.fine_dt,
        intrinsics,
        &mut pose,
        LevelParams {
            max_iters: config.fine_iterations,
            huber_delta: huber_delta_px * 0.6,
            max_residual: max_residual_px,
            min_inliers: config.min_inliers,
            use_cauchy: true,
        },
    )?;

    let mut final_robust_cost = eval_robust_cost(
        source,
        &workspace.fine_dt,
        intrinsics,
        &pose,
        huber_delta_px * 0.6,
        max_residual_px,
        true,
    );
    if final_robust_cost > initial_robust_cost {
        pose = initial_pose;
        stats = measure_level_stats(
            source,
            &workspace.fine_dt,
            intrinsics,
            &pose,
            max_residual_px,
        );
        final_robust_cost = initial_robust_cost;
    }

    Ok(RefinedPose {
        pose,
        mean_residual_px: stats.mean_residual_px,
        inlier_ratio: stats.inlier_ratio,
        inliers: stats.inliers,
        converged: stats.inliers >= config.min_inliers
            && stats.mean_residual_px < huber_delta_px * 2.0,
        initial_robust_cost,
        final_robust_cost,
    })
}

struct LevelStats {
    mean_residual_px: f32,
    inlier_ratio: f32,
    inliers: usize,
}

/// Robust-loss settings of one pyramid level of the Edge-ICP solver.
#[derive(Clone, Copy)]
struct LevelParams {
    max_iters: usize,
    huber_delta: f32,
    max_residual: f32,
    min_inliers: usize,
    use_cauchy: bool,
}

fn run_level(
    source: PointSource<'_>,
    dt: &DistanceFieldWorkspace,
    intrinsics: &PinholeIntrinsics,
    pose: &mut Pose6D,
    params: LevelParams,
) -> Result<LevelStats, PoseError> {
    let LevelParams {
        max_iters,
        huber_delta,
        max_residual,
        min_inliers,
        use_cauchy,
    } = params;
    let mut lambda = 1e-2_f32;
    for _ in 0..max_iters {
        let cam_obj = pose.camera_origin_in_object();
        let mut h = Matrix6::<f32>::zeros();
        let mut g = Vector6::<f32>::zeros();
        let mut total_visible = 0usize;
        let mut inliers = 0usize;
        let cur_cost = eval_robust_cost(
            source,
            dt,
            intrinsics,
            pose,
            huber_delta,
            max_residual,
            use_cauchy,
        );

        for (pt, scale) in source.facing(cam_obj) {
            let pc = pose.transform_point(pt.pos);
            if pc[2] <= 0.02 {
                continue;
            }
            let Some(uv) = intrinsics.project(pc) else {
                continue;
            };
            let Some((dist, du, dv)) = dt.sample_dist_and_grad(uv[0], uv[1]) else {
                continue;
            };
            total_visible += 1;
            if dist > max_residual {
                continue;
            }

            // Skip flat stationary points in the distance field (exact ridge or zero-grad plateau).
            let g_norm = grad_norm(du, dv);
            if g_norm < 1e-4 {
                inliers += 1;
                continue;
            }

            let dir_c = pose.transform_vector(pt.dir);
            let Some([j_u, j_v]) = intrinsics.projection_jacobian(pc) else {
                continue;
            };
            let tangent = projected_tangent(&j_u, &j_v, dir_c);
            let w = robust_weight(dist, huber_delta, use_cauchy)
                * orientation_weight([du, dv], g_norm, tangent)
                * scale;

            // Chain rule: J_d = du * J_u + dv * J_v (1x6).
            let j = j_u * du + j_v * dv;

            h += (j * j.transpose()) * w;
            g += j * (w * dist);
            inliers += 1;
        }

        if total_visible == 0 {
            return Err(PoseError::NoVisibleEdges);
        }

        if inliers < min_inliers {
            break;
        }

        let mut damped = h;
        for d in 0..6 {
            damped[(d, d)] += lambda * h[(d, d)].max(1e-4) + 1e-5;
        }
        let Some(chol) = damped.cholesky() else {
            lambda *= 10.0;
            continue;
        };
        let step = -chol.solve(&g);
        if step.norm() < 1e-5 {
            break;
        }

        let candidate = pose.apply_left_twist(&step);
        let cand_cost = eval_robust_cost(
            source,
            dt,
            intrinsics,
            &candidate,
            huber_delta,
            max_residual,
            use_cauchy,
        );
        if cand_cost <= cur_cost {
            *pose = candidate;
            lambda = (lambda * 0.4).max(1e-5);
        } else {
            lambda = (lambda * 5.0).min(1e5);
        }
    }

    // Always describe the pose actually returned, also when this level was given no iterations.
    Ok(measure_level_stats(
        source,
        dt,
        intrinsics,
        pose,
        max_residual,
    ))
}

fn measure_level_stats(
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
        let pc = pose.transform_point(point.pos);
        if pc[2] <= 0.02 {
            continue;
        }
        let Some(uv) = intrinsics.project(pc) else {
            continue;
        };
        let Some((distance, _, _)) = dt.sample_dist_and_grad(uv[0], uv[1]) else {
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

fn eval_robust_cost(
    source: PointSource<'_>,
    dt: &DistanceFieldWorkspace,
    intrinsics: &PinholeIntrinsics,
    pose: &Pose6D,
    huber_delta: f32,
    max_residual: f32,
    use_cauchy: bool,
) -> f32 {
    let cam_obj = pose.camera_origin_in_object();
    let mut cost = 0.0_f32;
    for (pt, scale) in source.facing(cam_obj) {
        let pc = pose.transform_point(pt.pos);
        if pc[2] <= 0.02 {
            continue;
        }
        let Some(uv) = intrinsics.project(pc) else {
            continue;
        };
        let Some((dist, _, _)) = dt.sample_dist_and_grad(uv[0], uv[1]) else {
            continue;
        };
        let clamped = dist.min(max_residual);
        cost += robust_cost(clamped, huber_delta, use_cauchy) * scale;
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
