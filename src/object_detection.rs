//! Runtime-independent object-detection results and markerless CAD-pose initialization.
//!
//! A detector identifies an instance and returns stable semantic keypoints in image coordinates.
//! The caller maps those keypoint IDs to corresponding 3D points on the CAD model. This module
//! then solves a robust PnP pose which can be refined by Edge-ICP.

use crate::pnp::effective_reprojection_threshold;
use crate::{
    PinholeIntrinsics, PnpSolution, Pose6D, PoseError, RansacConfig, solve_pnp, solve_pnp_ransac,
};
use std::collections::HashMap;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// A model-frame 3D point with a stable semantic keypoint ID.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ModelKeypoint {
    /// Stable ID shared by the detector output and CAD definition.
    pub id: u32,
    /// Keypoint position in model coordinates.
    pub point: [f32; 3],
}

/// One detector-predicted 2D semantic keypoint.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DetectedKeypoint {
    /// Stable ID defined by the trained model.
    pub id: u32,
    /// Keypoint image coordinate in pixels.
    pub pixel: [f32; 2],
    /// Detector confidence or visibility probability in `0.0..=1.0`.
    pub confidence: f32,
}

/// Backend-independent detected object instance.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ObjectDetection {
    /// Class label or class ID represented as text.
    pub label: String,
    /// Instance detection confidence in `0.0..=1.0`.
    pub confidence: f32,
    /// Axis-aligned bounding box `[left, top, right, bottom]` in pixels.
    pub bbox: [f32; 4],
    /// Optional detector/tracker instance ID.
    pub track_id: Option<u64>,
    /// Stable semantic keypoints belonging to this instance.
    pub keypoints: Vec<DetectedKeypoint>,
}

/// Controls markerless detector-to-CAD pose initialization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkerlessConfig {
    /// Minimum object confidence accepted by [`solve_markerless_pose`].
    pub min_object_confidence: f32,
    /// Minimum keypoint confidence accepted.
    pub min_keypoint_confidence: f32,
    /// Minimum number of matched correspondences. Values below four are raised to four.
    pub min_correspondences: usize,
    /// RANSAC parameters for outlier-contaminated detector outputs.
    pub ransac: RansacConfig,
}

impl Default for MarkerlessConfig {
    fn default() -> Self {
        Self {
            min_object_confidence: 0.25,
            min_keypoint_confidence: 0.35,
            min_correspondences: 4,
            ransac: RansacConfig {
                min_inliers: 4,
                ..RansacConfig::default()
            },
        }
    }
}

/// Solves markerless 6DoF pose by joining detector keypoints to stable CAD keypoint IDs.
///
/// Duplicate detector IDs use the highest-confidence occurrence. A plain bounding box without
/// keypoints is intentionally insufficient: add pose keypoints, segmentation-to-edge matching, or
/// a custom initializer for that detector.
pub fn solve_markerless_pose(
    detection: &ObjectDetection,
    model_keypoints: &[ModelKeypoint],
    intrinsics: &PinholeIntrinsics,
    config: MarkerlessConfig,
) -> Result<PnpSolution, PoseError> {
    solve_markerless_pose_detailed(detection, model_keypoints, intrinsics, config).map(|s| s.pnp)
}

/// A markerless pose together with how many correspondences it was fitted from.
///
/// `PnpSolution::rmse_px` is measured over inliers only, and a fit from exactly four points is
/// exact, so a near-zero RMSE alone does not mean a good fit. Use [`Self::inlier_fraction`] too.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkerlessSolution {
    /// The PnP solution.
    pub pnp: PnpSolution,
    /// Detector/CAD keypoint pairs offered to the solver (after id join, confidence filter and
    /// duplicate resolution).
    pub correspondences: usize,
    /// Quality diagnostics derived from the final pose and the matched correspondences.
    pub fit_quality: FitQuality,
}

impl MarkerlessSolution {
    /// Fraction of the offered correspondences that were inliers, in `0.0..=1.0`.
    #[must_use]
    pub fn inlier_fraction(&self) -> f32 {
        if self.correspondences == 0 {
            0.0
        } else {
            self.pnp.inliers as f32 / self.correspondences as f32
        }
    }

    /// Fit-quality diagnostics suitable for deciding whether to accept this lock candidate.
    #[must_use]
    pub const fn quality(&self) -> FitQuality {
        self.fit_quality
    }
}

/// Per-detection diagnostics for accepting or rejecting a markerless pose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitQuality {
    /// Number of PnP inliers used in the final polish.
    pub inliers: usize,
    /// Number of valid detector/CAD correspondences offered to PnP.
    pub correspondences: usize,
    /// Fraction of offered correspondences accepted by RANSAC.
    pub inlier_fraction: f32,
    /// Root-mean-square reprojection error over the selected inliers, in pixels.
    pub rmse_px: f32,
    /// Worst reprojection error among the selected inliers, in pixels.
    pub max_reprojection_px: f32,
    /// Minimum camera-space depth among the selected inlier points, in meters.
    pub min_depth_m: f32,
}

impl FitQuality {
    /// Normalized `0.0..=1.0` acceptance score for the given policy.
    ///
    /// The score is the geometric mean of inlier-count/fraction, reprojection, and depth margins,
    /// so one failed dimension cannot be hidden by excellent values in the others. A NaN
    /// `min_inlier_fraction` (which [`MarkerlessAcceptance::accepts`] treats as "accept nothing")
    /// scores `0.0` rather than NaN.
    #[must_use]
    pub fn score(&self, acceptance: MarkerlessAcceptance) -> f32 {
        if !self.inliers_above_zero()
            || acceptance.min_inlier_fraction.is_nan()
            || !self.inlier_fraction.is_finite()
            || !self.rmse_px.is_finite()
            || !self.max_reprojection_px.is_finite()
            || !self.min_depth_m.is_finite()
        {
            return 0.0;
        }

        let count_ratio = self.inliers as f32 / acceptance.min_inliers.max(1) as f32;
        let fraction_ratio =
            self.inlier_fraction / acceptance.min_inlier_fraction.clamp(f32::EPSILON, 1.0);
        let rmse_ratio = 1.0 - self.rmse_px / acceptance.max_rmse_px.max(f32::EPSILON);
        let reprojection_ratio =
            1.0 - self.max_reprojection_px / acceptance.max_reprojection_px.max(f32::EPSILON);
        let depth_ratio = self.min_depth_m / acceptance.min_depth_m.max(f32::EPSILON);
        let product = count_ratio.clamp(0.0, 1.0)
            * fraction_ratio.clamp(0.0, 1.0)
            * rmse_ratio.clamp(0.0, 1.0)
            * reprojection_ratio.clamp(0.0, 1.0)
            * depth_ratio.clamp(0.0, 1.0);
        product.powf(0.2)
    }

    fn inliers_above_zero(&self) -> bool {
        self.inliers > 0 && self.correspondences > 0
    }
}

/// Conservative markerless pose acceptance policy.
///
/// The defaults deliberately reject an exact four-point-only fit because its near-zero RMSE
/// does not prove that the detector produced a trustworthy pose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkerlessAcceptance {
    /// Minimum accepted inlier count.
    pub min_inliers: usize,
    /// Minimum accepted inlier fraction.
    pub min_inlier_fraction: f32,
    /// Maximum accepted inlier RMSE in pixels.
    pub max_rmse_px: f32,
    /// Maximum accepted reprojection error in pixels.
    pub max_reprojection_px: f32,
    /// Minimum accepted camera-space depth in meters.
    pub min_depth_m: f32,
}

impl Default for MarkerlessAcceptance {
    fn default() -> Self {
        Self {
            min_inliers: 5,
            min_inlier_fraction: 0.6,
            max_rmse_px: 4.0,
            max_reprojection_px: 6.0,
            min_depth_m: 0.05,
        }
    }
}

impl MarkerlessAcceptance {
    /// Returns `true` when every finite quality dimension passes the configured thresholds.
    #[must_use]
    pub fn accepts(&self, quality: &FitQuality) -> bool {
        quality.inliers >= self.min_inliers.max(1)
            && quality.inlier_fraction.is_finite()
            && quality.inlier_fraction >= self.min_inlier_fraction.clamp(0.0, 1.0)
            && quality.rmse_px.is_finite()
            && quality.rmse_px <= self.max_rmse_px.max(0.0)
            && quality.max_reprojection_px.is_finite()
            && quality.max_reprojection_px <= self.max_reprojection_px.max(0.0)
            && quality.min_depth_m.is_finite()
            && quality.min_depth_m >= self.min_depth_m.max(0.0)
    }
}

/// Temporal stability policy for repeated markerless pose locks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoseGateConfig {
    /// Consecutive stable observations required before acceptance. Values below one become one.
    pub required_stable_frames: usize,
    /// Maximum translation change from the previous accepted observation, in meters.
    pub max_translation_step_m: f32,
    /// Maximum rotation change from the previous accepted observation, in radians.
    pub max_rotation_step_rad: f32,
}

impl Default for PoseGateConfig {
    fn default() -> Self {
        Self {
            required_stable_frames: 3,
            max_translation_step_m: 0.10,
            max_rotation_step_rad: 10.0_f32.to_radians(),
        }
    }
}

/// Stateful temporal gate for rejecting one-frame detector jumps.
#[derive(Debug, Clone, PartialEq)]
pub struct PoseGate {
    config: PoseGateConfig,
    stable_frames: usize,
    last_pose: Option<Pose6D>,
}

impl Default for PoseGate {
    fn default() -> Self {
        Self::new(PoseGateConfig::default())
    }
}

impl PoseGate {
    /// Creates a gate with the supplied temporal stability policy.
    #[must_use]
    pub const fn new(config: PoseGateConfig) -> Self {
        Self {
            config,
            stable_frames: 0,
            last_pose: None,
        }
    }

    /// Observes a pose and returns `true` after the required consecutive stable observations.
    ///
    /// A non-finite pose or an excessive translation/rotation step resets the observation count.
    pub fn update(&mut self, pose: Pose6D) -> bool {
        if !pose.translation.iter().all(|value| value.is_finite())
            || !pose.rotation.coords.iter().all(|value| value.is_finite())
        {
            self.reset();
            return false;
        }

        let stable = self.last_pose.is_none_or(|previous| {
            pose.translation_error(&previous) <= self.config.max_translation_step_m.max(0.0)
                && pose.rotation_error_rad(&previous) <= self.config.max_rotation_step_rad.max(0.0)
        });
        self.stable_frames = if stable { self.stable_frames + 1 } else { 1 };
        self.last_pose = Some(pose);
        self.stable_frames >= self.config.required_stable_frames.max(1)
    }

    /// Number of consecutive stable observations, including the latest pose.
    #[must_use]
    pub const fn stable_frames(&self) -> usize {
        self.stable_frames
    }

    /// Resets all temporal state.
    pub fn reset(&mut self) {
        self.stable_frames = 0;
        self.last_pose = None;
    }
}

/// Like [`solve_markerless_pose`], but also reports the number of correspondences used.
pub fn solve_markerless_pose_detailed(
    detection: &ObjectDetection,
    model_keypoints: &[ModelKeypoint],
    intrinsics: &PinholeIntrinsics,
    config: MarkerlessConfig,
) -> Result<MarkerlessSolution, PoseError> {
    let min_object_confidence = config.min_object_confidence.clamp(0.0, 1.0);
    // `!(a >= b)` so a NaN confidence is rejected rather than slipping through.
    if detection.confidence.is_nan() || detection.confidence < min_object_confidence {
        return Err(PoseError::LowObjectConfidence {
            got: detection.confidence,
            min: min_object_confidence,
        });
    }

    let mut model_by_id = HashMap::<u32, [f32; 3]>::new();
    for point in model_keypoints {
        if let Some(previous) = model_by_id.insert(point.id, point.point)
            && previous != point.point
        {
            return Err(PoseError::DuplicateModelKeypoint { id: point.id });
        }
    }
    let mut detected_by_id: HashMap<u32, DetectedKeypoint> = HashMap::new();
    for keypoint in &detection.keypoints {
        if keypoint.confidence.is_nan()
            || keypoint.confidence < config.min_keypoint_confidence.clamp(0.0, 1.0)
            || !keypoint.pixel.iter().all(|value| value.is_finite())
        {
            continue;
        }
        detected_by_id
            .entry(keypoint.id)
            .and_modify(|current| {
                if keypoint.confidence > current.confidence {
                    *current = *keypoint;
                }
            })
            .or_insert(*keypoint);
    }

    // Fixed order (by keypoint id): HashMap iteration is random per instance and would make the
    // solve (RANSAC sampling, float summation) differ between identical calls.
    let mut detected_sorted: Vec<(u32, DetectedKeypoint)> = detected_by_id.into_iter().collect();
    detected_sorted.sort_unstable_by_key(|(id, _)| *id);

    let mut points_3d = Vec::new();
    let mut points_2d = Vec::new();
    for (id, point_2d) in detected_sorted {
        if let Some(point_3d) = model_by_id.get(&id) {
            points_3d.push(*point_3d);
            points_2d.push(point_2d.pixel);
        }
    }

    let needed = config.min_correspondences.max(4);
    if points_3d.len() < needed {
        return Err(PoseError::InsufficientMarkerlessCorrespondences {
            needed,
            got: points_3d.len(),
        });
    }
    let correspondences = points_3d.len();
    let pnp = if correspondences == 4 {
        solve_pnp(&points_3d, &points_2d, intrinsics)?
    } else {
        solve_pnp_ransac(&points_3d, &points_2d, intrinsics, config.ransac)?
    };
    let threshold = (correspondences > 4).then(|| effective_reprojection_threshold(config.ransac));
    let fit_quality = fit_quality(&points_3d, &points_2d, intrinsics, &pnp, threshold);
    Ok(MarkerlessSolution {
        pnp,
        correspondences,
        fit_quality,
    })
}

fn fit_quality(
    points_3d: &[[f32; 3]],
    points_2d: &[[f32; 2]],
    intrinsics: &PinholeIntrinsics,
    solution: &PnpSolution,
    threshold_px: Option<f32>,
) -> FitQuality {
    let mut residuals: Vec<(f32, f32)> = points_3d
        .iter()
        .zip(points_2d)
        .filter_map(|(point_3d, point_2d)| {
            let point_cam = solution.pose.transform_point(*point_3d);
            let projected = intrinsics.project(point_cam)?;
            let error = (projected[0] - point_2d[0]).hypot(projected[1] - point_2d[1]);
            Some((error, point_cam[2]))
        })
        .collect();
    residuals.retain(|(error, _)| threshold_px.is_none_or(|threshold| *error <= threshold));
    debug_assert_eq!(residuals.len(), solution.inliers);
    let rmse_px = if residuals.is_empty() {
        f32::INFINITY
    } else {
        (residuals
            .iter()
            .map(|(error, _)| error * error)
            .sum::<f32>()
            / residuals.len() as f32)
            .sqrt()
    };
    FitQuality {
        inliers: residuals.len(),
        correspondences: points_3d.len(),
        inlier_fraction: if points_3d.is_empty() {
            0.0
        } else {
            residuals.len() as f32 / points_3d.len() as f32
        },
        rmse_px,
        max_reprojection_px: residuals
            .iter()
            .map(|(error, _)| *error)
            .fold(0.0_f32, f32::max),
        min_depth_m: residuals
            .iter()
            .map(|(_, depth)| *depth)
            .fold(f32::INFINITY, f32::min),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::unwrap_used)]

    use super::*;
    use crate::Pose6D;
    use nalgebra::{UnitQuaternion, Vector3};

    #[test]
    fn markerless_pose_matches_model_keypoint_ids_and_rejects_bad_inputs() {
        let camera = PinholeIntrinsics::new(600.0, 500.0, 320.0, 240.0, 640, 480);
        let pose = Pose6D::from_parts(
            UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1),
            Vector3::new(0.03, -0.02, 0.9),
        );
        let model = [
            ModelKeypoint {
                id: 10,
                point: [-0.1, -0.1, 0.0],
            },
            ModelKeypoint {
                id: 20,
                point: [0.1, -0.1, 0.0],
            },
            ModelKeypoint {
                id: 30,
                point: [0.1, 0.1, 0.0],
            },
            ModelKeypoint {
                id: 40,
                point: [-0.1, 0.1, 0.0],
            },
            ModelKeypoint {
                id: 50,
                point: [0.0, 0.0, 0.1],
            },
        ];
        let keypoints = model
            .iter()
            .map(|keypoint| DetectedKeypoint {
                id: keypoint.id,
                pixel: camera
                    .project(pose.transform_point(keypoint.point))
                    .unwrap(),
                confidence: 0.9,
            })
            .collect::<Vec<_>>();
        let mut with_duplicate = keypoints;
        with_duplicate.push(DetectedKeypoint {
            id: 10,
            pixel: [1.0, 1.0],
            confidence: 0.1,
        });
        let detection = ObjectDetection {
            label: "cad-part".into(),
            confidence: 0.8,
            bbox: [100.0, 100.0, 500.0, 400.0],
            track_id: Some(1),
            keypoints: with_duplicate,
        };
        let solved =
            solve_markerless_pose(&detection, &model, &camera, MarkerlessConfig::default())
                .unwrap();
        assert!(solved.pose.translation_error(&pose) < 1e-3);

        let low_confidence = ObjectDetection {
            confidence: 0.1,
            ..detection.clone()
        };
        assert!(
            solve_markerless_pose(
                &low_confidence,
                &model,
                &camera,
                MarkerlessConfig::default(),
            )
            .is_err()
        );
        let no_keypoints = ObjectDetection {
            keypoints: Vec::new(),
            ..detection
        };
        assert!(
            solve_markerless_pose(&no_keypoints, &model, &camera, MarkerlessConfig::default(),)
                .is_err()
        );
    }
}
