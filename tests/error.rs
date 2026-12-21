//! Public pose error contract tests.

use cad_pose::PoseError;

#[test]
fn all_pose_errors_have_stable_debug_clone_and_display_forms() {
    let errors = [
        PoseError::InsufficientCorrespondences { needed: 4, got: 3 },
        PoseError::LengthMismatch {
            len_3d: 5,
            len_2d: 4,
        },
        PoseError::DegenerateGeometry,
        PoseError::ImageSizeMismatch {
            expected: 10,
            got: 8,
        },
        PoseError::EmptyEdgeModel,
        PoseError::EmptyPointModel,
        PoseError::EmptyDepthPoints,
        PoseError::TooManyPointComparisons { limit: 10, got: 20 },
        PoseError::NoVisibleEdges,
        PoseError::InsufficientMarkerlessCorrespondences { needed: 4, got: 3 },
        PoseError::LowObjectConfidence {
            got: 0.1,
            min: 0.25,
        },
        PoseError::InsufficientInliers { needed: 5, got: 4 },
        PoseError::DuplicateModelKeypoint { id: 7 },
        PoseError::MarkerIdMismatch {
            expected: 42,
            got: 7,
        },
        PoseError::UnknownMarkerDefinition { id: 8 },
        PoseError::DuplicateMarkerId { id: 9 },
        PoseError::NonFiniteInput,
        PoseError::InvalidIntrinsics,
        PoseError::InvalidJoint {
            reason: "joint axis is zero",
        },
    ];
    for error in errors {
        let cloned = error.clone();
        assert_eq!(error, cloned);
        assert!(!error.to_string().is_empty());
        assert!(!format!("{error:?}").is_empty());
    }
}
