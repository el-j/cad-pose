//! Runtime-independent object-detection results and markerless CAD-pose initialization.
//!
//! A detector identifies an instance and returns stable semantic keypoints in image coordinates.
//! The caller maps those keypoint IDs to corresponding 3D points on the CAD model. This module
//! then solves a robust PnP pose which can be refined by Edge-ICP.

use crate::{PinholeIntrinsics, PnpSolution, PoseError, RansacConfig, solve_pnp, solve_pnp_ransac};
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
        if let Some(previous) = model_by_id.insert(point.id, point.point) {
            if previous != point.point {
                return Err(PoseError::DuplicateModelKeypoint { id: point.id });
            }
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
    let pnp = if correspondences == needed {
        solve_pnp(&points_3d, &points_2d, intrinsics)?
    } else {
        solve_pnp_ransac(&points_3d, &points_2d, intrinsics, config.ransac)?
    };
    Ok(MarkerlessSolution {
        pnp,
        correspondences,
    })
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
