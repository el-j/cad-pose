//! Depth point-cloud registration against sampled CAD surfaces.

use crate::camera::Pose6D;
use crate::edge_model::TaggedSubmesh;
use crate::error::PoseError;
use crate::pnp::nearest_rotation;
use nalgebra::{Matrix3, Vector3};

const MAX_MODEL_POINTS: usize = 1 << 20;
const MAX_SVD_ITERS: usize = 500;

/// A surface sample in CAD object coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SurfacePoint {
    /// 3D sample position in object coordinates.
    pub position: [f32; 3],
    /// Unit triangle normal in object coordinates.
    pub normal: [f32; 3],
    /// Optional application-defined part or assembly tag.
    pub tag: u32,
}

/// Deterministically sampled CAD surface suitable for depth point-cloud registration.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PointModel {
    /// Surface samples in object coordinates.
    pub points: Vec<SurfacePoint>,
}

impl PointModel {
    /// Builds a point model from pre-sampled CAD positions. Surface normals are zero and the tag is
    /// zero; use this for adapters whose models already provide uniformly sampled points.
    #[must_use]
    pub fn from_points(points: &[[f32; 3]]) -> Self {
        let points = points
            .iter()
            .take(MAX_MODEL_POINTS)
            .filter(|position| {
                position
                    .iter()
                    .all(|value| value.is_finite() && value.abs() <= 1e15)
            })
            .map(|&position| SurfacePoint {
                position,
                normal: [0.0, 0.0, 0.0],
                tag: 0,
            })
            .collect();
        Self { points }
    }

    /// Uniformly samples every valid triangle in input order.
    ///
    /// The requested point spacing is measured along the longest triangle edge. Shared edges are
    /// sampled independently, favoring deterministic surface coverage over deduplication. The
    /// result is capped at one million points.
    #[must_use]
    pub fn from_triangles(
        vertices: &[[f32; 3]],
        indices: &[[u32; 3]],
        sample_spacing: f32,
        max_points: usize,
    ) -> Self {
        Self::from_tagged_submeshes(
            &[TaggedSubmesh {
                vertices,
                indices,
                tag: 0,
            }],
            sample_spacing,
            max_points,
        )
    }

    /// Uniformly samples multiple CAD sub-meshes while preserving each assembly/part tag.
    #[must_use]
    pub fn from_tagged_submeshes(
        submeshes: &[TaggedSubmesh<'_>],
        sample_spacing: f32,
        max_points: usize,
    ) -> Self {
        let spacing = if sample_spacing.is_finite() && sample_spacing > 0.0 {
            sample_spacing
        } else {
            0.01
        };
        let point_limit = max_points.min(MAX_MODEL_POINTS);
        if point_limit == 0 {
            return Self::default();
        }

        let mut points = Vec::new();
        let max_subdivisions = ((2.0 * point_limit as f64).sqrt() as usize).max(1);
        for submesh in submeshes {
            for triangle in submesh.indices {
                let point_indices = [
                    triangle[0] as usize,
                    triangle[1] as usize,
                    triangle[2] as usize,
                ];
                if point_indices
                    .iter()
                    .any(|&index| index >= submesh.vertices.len())
                {
                    continue;
                }
                let [a, b, c] = point_indices.map(|index| submesh.vertices[index]);
                if !a
                    .iter()
                    .chain(&b)
                    .chain(&c)
                    .all(|value| value.is_finite() && value.abs() <= 1e15)
                {
                    continue;
                }
                let a3 = Vector3::from(a);
                let b3 = Vector3::from(b);
                let c3 = Vector3::from(c);
                let cross = (b3 - a3).cross(&(c3 - a3));
                let area2 = cross.norm();
                if !area2.is_finite() || area2 <= 1e-9 {
                    continue;
                }
                let normal = cross / area2;
                let longest_edge = (b3 - a3).norm().max((c3 - b3).norm()).max((a3 - c3).norm());
                let subdivisions = ((longest_edge / spacing).ceil() as usize)
                    .max(1)
                    .min(max_subdivisions);

                'triangle: for i in 0..=subdivisions {
                    for j in 0..=(subdivisions - i) {
                        let u = i as f32 / subdivisions as f32;
                        let v = j as f32 / subdivisions as f32;
                        let position = a3 * (1.0 - u - v) + b3 * u + c3 * v;
                        points.push(SurfacePoint {
                            position: [position.x, position.y, position.z],
                            normal: [normal.x, normal.y, normal.z],
                            tag: submesh.tag,
                        });
                        if points.len() == point_limit {
                            break 'triangle;
                        }
                    }
                }
                if points.len() == point_limit {
                    break;
                }
            }
            if points.len() == point_limit {
                break;
            }
        }
        Self { points }
    }

    /// Returns `true` when no usable samples are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Number of sampled CAD points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }
}

/// Robust settings for point-cloud to CAD ICP.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DepthIcpConfig {
    /// Maximum nearest-neighbor correspondence distance in pose units. Default: `0.05`.
    ///
    /// NaN is rejected with [`PoseError::NonFiniteInput`]. A zero, negative or infinite value
    /// falls back to the default.
    pub max_correspondence_distance: f32,
    /// Huber transition distance in pose units. Default: `0.01`.
    /// A zero, negative, infinite or NaN value falls back to the default.
    pub robust_delta: f32,
    /// Maximum ICP iterations. Default: `30`.
    pub max_iterations: usize,
    /// Maximum `model_points * depth_points` comparisons allowed per correspondence pass.
    /// Default: `16_000_000`; downsample larger clouds before registration.
    pub max_correspondence_checks: usize,
    /// Minimum matched model points required to solve and accept a fit. Default: `8`.
    pub min_inliers: usize,
    /// Stop when translation change is below this value. Default: `1e-5`.
    /// A zero, negative, infinite or NaN value falls back to the default.
    pub translation_tolerance: f32,
    /// Stop when rotation change is below this many radians. Default: `1e-4`.
    /// A zero, negative, infinite or NaN value falls back to the default.
    pub rotation_tolerance_rad: f32,
}

impl Default for DepthIcpConfig {
    fn default() -> Self {
        Self {
            max_correspondence_distance: 0.05,
            robust_delta: 0.01,
            max_iterations: 30,
            max_correspondence_checks: 16_000_000,
            min_inliers: 8,
            translation_tolerance: 1e-5,
            rotation_tolerance_rad: 1e-4,
        }
    }
}

/// Unit-independent diagnostics for a 3D alignment fit.
///
/// Produced by [`refine_depth_icp`]. The struct is `#[non_exhaustive]`, so a later release can add
/// a diagnostic without breaking callers; its fields stay public and writable.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct AlignmentQuality {
    /// Number of accepted source/target correspondences.
    pub inliers: usize,
    /// Number of model points considered.
    pub model_points: usize,
    /// Fraction of model points accepted as correspondences.
    pub inlier_fraction: f32,
    /// Fraction of distinct target points represented by the fit.
    pub target_coverage: f32,
    /// Root-mean-square correspondence residual in pose units.
    pub rmse: f32,
    /// Largest accepted correspondence residual in pose units.
    pub max_residual: f32,
    /// Ratio of the second to first centered-geometry singular value.
    ///
    /// Values near one indicate isotropic coverage; values near zero indicate a thin or ambiguous
    /// geometry. This is an observability diagnostic, not a guarantee of global uniqueness.
    pub observability: f32,
}

impl AlignmentQuality {
    /// Returns a bounded score combining support, target coverage, fit precision, and geometry.
    #[must_use]
    pub fn score(&self, distance_scale: f32) -> f32 {
        if self.inliers == 0
            || !self.inlier_fraction.is_finite()
            || !self.target_coverage.is_finite()
            || !self.rmse.is_finite()
            || !self.max_residual.is_finite()
            || !self.observability.is_finite()
            || !distance_scale.is_finite()
            || distance_scale <= 0.0
        {
            return 0.0;
        }
        let accuracy = (-self.rmse / distance_scale).exp().clamp(0.0, 1.0);
        (self.inlier_fraction * self.target_coverage)
            .sqrt()
            .mul_add(0.7, self.observability.mul_add(0.2, accuracy * 0.1))
            .clamp(0.0, 1.0)
    }
}

/// Result of [`refine_depth_icp`].
///
/// The struct is `#[non_exhaustive]`, so a later release can add a field without breaking
/// callers.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct DepthIcpResult {
    /// Refined model-to-depth-coordinate rigid pose.
    pub pose: Pose6D,
    /// Final alignment diagnostics.
    pub quality: AlignmentQuality,
    /// Number of accepted ICP iterations.
    pub iterations: usize,
    /// Whether the configured convergence tolerance was reached.
    pub converged: bool,
    /// Final robust objective, no greater than the accepted initial objective.
    pub final_cost: f32,
    /// Initial robust objective evaluated with the first correspondence set.
    pub initial_cost: f32,
}

/// Aligns a sampled CAD surface to 3D depth points using nearest-neighbor robust ICP.
///
/// Depth points and model coordinates must use the same unit system, and the initial pose must be
/// close enough for nearest-neighbor correspondence. For a broad initialization basin, call this
/// method from several application-provided seeds and select the best quality.
///
/// # Errors
///
/// - [`PoseError::EmptyPointModel`] or [`PoseError::EmptyDepthPoints`] for an empty input.
/// - [`PoseError::NonFiniteInput`] for a non-finite or larger than `1e15` model or depth
///   coordinate, a non-finite initial pose, or a NaN
///   [`max_correspondence_distance`](DepthIcpConfig::max_correspondence_distance).
/// - [`PoseError::TooManyPointComparisons`] when `model points * depth points` exceeds
///   [`max_correspondence_checks`](DepthIcpConfig::max_correspondence_checks).
/// - [`PoseError::InsufficientInliers`] when fewer than `max(min_inliers, 3)` model points have
///   a depth point within the correspondence distance, at the start or during the fit.
/// - [`PoseError::DegenerateGeometry`] when the matched points cannot fix a rotation (for
///   example, all on one line).
pub fn refine_depth_icp(
    model: &PointModel,
    depth_points: &[[f32; 3]],
    initial_pose: Pose6D,
    config: &DepthIcpConfig,
) -> Result<DepthIcpResult, PoseError> {
    if model.is_empty() {
        return Err(PoseError::EmptyPointModel);
    }
    if depth_points.is_empty() {
        return Err(PoseError::EmptyDepthPoints);
    }
    if !model.points.iter().all(|point| {
        point
            .position
            .iter()
            .all(|value| value.is_finite() && value.abs() <= 1e15)
    }) || !depth_points.iter().all(|point| {
        point
            .iter()
            .all(|value| value.is_finite() && value.abs() <= 1e15)
    }) {
        return Err(PoseError::NonFiniteInput);
    }
    if !initial_pose
        .translation
        .iter()
        .all(|value| value.is_finite())
        || !initial_pose
            .rotation
            .coords
            .iter()
            .all(|value| value.is_finite())
    {
        return Err(PoseError::NonFiniteInput);
    }
    if config.max_correspondence_distance.is_nan() {
        return Err(PoseError::NonFiniteInput);
    }

    let max_iterations = config.max_iterations.min(256);
    let max_checks = if config.max_correspondence_checks == 0 {
        DepthIcpConfig::default().max_correspondence_checks
    } else {
        config.max_correspondence_checks
    };
    let checks = model.len().saturating_mul(depth_points.len());
    if checks > max_checks {
        return Err(PoseError::TooManyPointComparisons {
            limit: max_checks,
            got: checks,
        });
    }
    let max_distance = finite_positive(
        config.max_correspondence_distance,
        DepthIcpConfig::default().max_correspondence_distance,
    );
    let robust_delta = finite_positive(config.robust_delta, DepthIcpConfig::default().robust_delta);
    let translation_tolerance = finite_positive(
        config.translation_tolerance,
        DepthIcpConfig::default().translation_tolerance,
    );
    let rotation_tolerance = finite_positive(
        config.rotation_tolerance_rad,
        DepthIcpConfig::default().rotation_tolerance_rad,
    );
    let mut pose = initial_pose;
    let initial_matches = find_correspondences(model, depth_points, &pose, max_distance);
    let initial_cost = correspondence_cost(&initial_matches, robust_delta);
    if initial_matches.len() < config.min_inliers.max(3) {
        return Err(PoseError::InsufficientInliers {
            needed: config.min_inliers.max(3),
            got: initial_matches.len(),
        });
    }
    let mut iterations = 0;
    let mut converged = false;

    for iteration in 0..max_iterations {
        iterations = iteration + 1;
        let matches = find_correspondences(model, depth_points, &pose, max_distance);
        if matches.len() < config.min_inliers.max(3) {
            return Err(PoseError::InsufficientInliers {
                needed: config.min_inliers.max(3),
                got: matches.len(),
            });
        }
        let candidate = fit_rigid(&model.points, depth_points, &matches, robust_delta)
            .ok_or(PoseError::DegenerateGeometry)?;
        let candidate_matches = find_correspondences(model, depth_points, &candidate, max_distance);
        let candidate_cost = correspondence_cost(&candidate_matches, robust_delta);
        let current_cost = correspondence_cost(&matches, robust_delta);
        let translation_delta = (candidate.translation - pose.translation).norm();
        let rotation_delta = (candidate.rotation.inverse() * pose.rotation).angle();
        if translation_delta <= translation_tolerance && rotation_delta <= rotation_tolerance {
            pose = candidate;
            converged = true;
            break;
        }
        if candidate_cost > current_cost * (1.0 + 1e-5) {
            break;
        }
        pose = candidate;
    }

    let final_matches = find_correspondences(model, depth_points, &pose, max_distance);
    if final_matches.len() < config.min_inliers.max(3) {
        return Err(PoseError::InsufficientInliers {
            needed: config.min_inliers.max(3),
            got: final_matches.len(),
        });
    }
    let final_cost = correspondence_cost(&final_matches, robust_delta);
    if final_cost > initial_cost {
        pose = initial_pose;
        converged = false;
    }
    let accepted_matches = find_correspondences(model, depth_points, &pose, max_distance);
    let final_cost = correspondence_cost(&accepted_matches, robust_delta);
    let quality = measure_quality(model, depth_points, &accepted_matches)?;

    Ok(DepthIcpResult {
        pose,
        quality,
        iterations,
        converged,
        final_cost,
        initial_cost,
    })
}

#[derive(Clone, Copy)]
struct Correspondence {
    model_index: usize,
    target_index: usize,
    distance: f32,
}

fn finite_positive(value: f32, fallback: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        fallback
    }
}

fn find_correspondences(
    model: &PointModel,
    depth_points: &[[f32; 3]],
    pose: &Pose6D,
    max_distance: f32,
) -> Vec<Correspondence> {
    let max_squared = max_distance * max_distance;
    let mut matches = Vec::with_capacity(model.len());
    for (model_index, point) in model.points.iter().enumerate() {
        let transformed = pose.transform_point(point.position);
        let mut best_index = 0;
        let mut best_squared = f32::INFINITY;
        for (target_index, target) in depth_points.iter().enumerate() {
            let dx = transformed[0] - target[0];
            let dy = transformed[1] - target[1];
            let dz = transformed[2] - target[2];
            let squared = dx * dx + dy * dy + dz * dz;
            if squared < best_squared {
                best_squared = squared;
                best_index = target_index;
            }
        }
        if best_squared <= max_squared {
            matches.push(Correspondence {
                model_index,
                target_index: best_index,
                distance: best_squared.sqrt(),
            });
        }
    }
    matches
}

fn robust_weight(distance: f32, delta: f32) -> f32 {
    if distance <= delta {
        1.0
    } else {
        delta / distance
    }
}

fn fit_rigid(
    model_points: &[SurfacePoint],
    depth_points: &[[f32; 3]],
    matches: &[Correspondence],
    robust_delta: f32,
) -> Option<Pose6D> {
    let mut source_centroid = Vector3::zeros();
    let mut target_centroid = Vector3::zeros();
    let mut total_weight = 0.0_f32;
    let weighted_points = matches
        .iter()
        .map(|correspondence| robust_weight(correspondence.distance, robust_delta))
        .collect::<Vec<_>>();
    for (correspondence, &weight) in matches.iter().zip(&weighted_points) {
        source_centroid +=
            Vector3::from(model_points[correspondence.model_index].position) * weight;
        target_centroid += Vector3::from(depth_points[correspondence.target_index]) * weight;
        total_weight += weight;
    }
    if !total_weight.is_finite() || total_weight <= 0.0 {
        return None;
    }
    source_centroid /= total_weight;
    target_centroid /= total_weight;

    let mut covariance = Matrix3::<f32>::zeros();
    for (correspondence, &weight) in matches.iter().zip(&weighted_points) {
        let source =
            Vector3::from(model_points[correspondence.model_index].position) - source_centroid;
        let target = Vector3::from(depth_points[correspondence.target_index]) - target_centroid;
        covariance += target * source.transpose() * weight;
    }
    let svd = covariance.try_svd(true, true, f32::EPSILON, MAX_SVD_ITERS)?;
    let primary_spread = svd.singular_values[0];
    if !primary_spread.is_finite()
        || primary_spread <= 0.0
        || svd.singular_values[1] <= primary_spread * 1e-6
    {
        return None;
    }
    let rotation = nearest_rotation(&covariance)?;
    let translation = target_centroid - rotation * source_centroid;
    Some(Pose6D::from_matrix_translation(
        rotation,
        [translation.x, translation.y, translation.z],
    ))
}

fn correspondence_cost(matches: &[Correspondence], robust_delta: f32) -> f32 {
    matches.iter().fold(0.0, |cost, correspondence| {
        let distance = correspondence.distance;
        if distance <= robust_delta {
            cost + 0.5 * distance * distance
        } else {
            cost + robust_delta * (distance - 0.5 * robust_delta)
        }
    })
}

fn measure_quality(
    model: &PointModel,
    depth_points: &[[f32; 3]],
    matches: &[Correspondence],
) -> Result<AlignmentQuality, PoseError> {
    if matches.len() < 3 {
        return Err(PoseError::InsufficientInliers {
            needed: 3,
            got: matches.len(),
        });
    }
    let sum_sq = matches
        .iter()
        .map(|item| item.distance * item.distance)
        .sum::<f32>();
    let mut target_seen = vec![false; depth_points.len()];
    let mut covariance = Matrix3::<f32>::zeros();
    let mut centroid = Vector3::zeros();
    for correspondence in matches {
        target_seen[correspondence.target_index] = true;
        centroid += Vector3::from(model.points[correspondence.model_index].position);
    }
    centroid /= matches.len() as f32;
    for correspondence in matches {
        let centered = Vector3::from(model.points[correspondence.model_index].position) - centroid;
        covariance += centered * centered.transpose();
    }
    let svd = covariance
        .try_svd(false, false, f32::EPSILON, MAX_SVD_ITERS)
        .ok_or(PoseError::DegenerateGeometry)?;
    let singular_values = svd.singular_values;
    let first = singular_values[0].max(1e-12);
    let observability = (singular_values[1] / first).sqrt().clamp(0.0, 1.0);
    Ok(AlignmentQuality {
        inliers: matches.len(),
        model_points: model.len(),
        inlier_fraction: matches.len() as f32 / model.len() as f32,
        target_coverage: target_seen.iter().filter(|&&seen| seen).count() as f32
            / depth_points.len() as f32,
        rmse: (sum_sq / matches.len() as f32).sqrt(),
        max_residual: matches
            .iter()
            .map(|item| item.distance)
            .fold(0.0_f32, f32::max),
        observability,
    })
}
