//! Error types for `cad-pose`.

use thiserror::Error;

/// Errors returned by pose estimation and edge-ICP refinement routines.
#[derive(Debug, Error, Clone, PartialEq)]
#[non_exhaustive]
pub enum PoseError {
    /// Fewer 2D–3D correspondences were provided than the solver requires.
    #[error("insufficient correspondences: need at least {needed}, got {got}")]
    InsufficientCorrespondences {
        /// Minimum number of point pairs required.
        needed: usize,
        /// Number of point pairs supplied.
        got: usize,
    },

    /// Input 2D and 3D slice lengths did not match.
    #[error("mismatched correspondence lengths: {len_3d} 3D points vs {len_2d} 2D points")]
    LengthMismatch {
        /// Number of 3D points.
        len_3d: usize,
        /// Number of 2D points.
        len_2d: usize,
    },

    /// The supplied geometry or correspondences are degenerate (e.g., collinear or behind camera).
    #[error("degenerate geometry or ill-conditioned pose configuration")]
    DegenerateGeometry,

    /// The grayscale image buffer length does not match `width * height`.
    #[error("image buffer size mismatch: expected at least {expected} bytes, got {got}")]
    ImageSizeMismatch {
        /// Minimum required byte length (`width * height`).
        expected: usize,
        /// Actual slice length.
        got: usize,
    },

    /// The [`crate::EdgeModel`] contains no edge points to track.
    #[error("edge model is empty")]
    EmptyEdgeModel,

    /// The sampled CAD point model contains no usable points.
    #[error("point model is empty")]
    EmptyPointModel,

    /// No depth points were supplied for 3D registration.
    #[error("depth point cloud is empty")]
    EmptyDepthPoints,

    /// The requested brute-force nearest-neighbor pass exceeds the configured work bound.
    #[error(
        "depth registration needs {got} correspondence checks, above the configured limit {limit}"
    )]
    TooManyPointComparisons {
        /// Configured maximum model-times-depth comparisons.
        limit: usize,
        /// Requested model-times-depth comparisons.
        got: usize,
    },

    /// No visible edge points projected inside the image frame.
    #[error("no visible edge points projected inside the camera image")]
    NoVisibleEdges,

    /// Markerless initialization found too few valid detector/CAD correspondences.
    #[error("insufficient markerless correspondences: need at least {needed}, got {got}")]
    InsufficientMarkerlessCorrespondences {
        /// Minimum number of correspondences required.
        needed: usize,
        /// Number of valid detector/CAD keypoint pairs found.
        got: usize,
    },

    /// The detected object's confidence is below [`MarkerlessConfig::min_object_confidence`](crate::MarkerlessConfig::min_object_confidence).
    #[error("object confidence {got} is below the minimum {min}")]
    LowObjectConfidence {
        /// Confidence reported by the detector.
        got: f32,
        /// Minimum required confidence.
        min: f32,
    },

    /// RANSAC did not find enough mutually consistent correspondences for a trustworthy pose.
    #[error("insufficient RANSAC inliers: need at least {needed}, got {got}")]
    InsufficientInliers {
        /// Minimum consensus size required by the RANSAC configuration.
        needed: usize,
        /// Largest consensus found.
        got: usize,
    },

    /// A model keypoint ID occurred more than once with different 3D coordinates.
    #[error("duplicate model keypoint id {id} has conflicting 3D coordinates")]
    DuplicateModelKeypoint {
        /// Conflicting semantic keypoint ID.
        id: u32,
    },

    /// An externally decoded marker ID did not match the selected physical marker definition.
    #[error("marker id mismatch: definition expects {expected}, observation has {got}")]
    MarkerIdMismatch {
        /// Marker ID in the physical definition.
        expected: u64,
        /// Marker ID in the detector observation.
        got: u64,
    },

    /// An identified-marker batch contains an ID with no matching physical definition.
    #[error("no marker definition exists for id {id}")]
    UnknownMarkerDefinition {
        /// Unknown marker ID.
        id: u64,
    },

    /// More than one physical definition or observation used the same marker ID.
    #[error("duplicate marker id {id}")]
    DuplicateMarkerId {
        /// Duplicated stable marker ID.
        id: u64,
    },

    /// An input coordinate was NaN, infinite or implausibly large (above 1e15).
    #[error("input contains a non-finite or out-of-range coordinate")]
    NonFiniteInput,

    /// The camera intrinsics are unusable (non-finite values, or a non-positive focal length).
    #[error("invalid camera intrinsics")]
    InvalidIntrinsics,

    /// An [`ArticulatedModel`](crate::ArticulatedModel) was given an invalid part tree or joint,
    /// or a joint-angle vector of the wrong length.
    ///
    /// ```
    /// use cad_pose::PoseError;
    ///
    /// let error = PoseError::InvalidJoint { reason: "joint axis is zero" };
    /// assert_eq!(error.to_string(), "invalid joint: joint axis is zero");
    /// ```
    #[error("invalid joint: {reason}")]
    InvalidJoint {
        /// Which rule was broken; every rule has its own fixed text.
        reason: &'static str,
    },
}
