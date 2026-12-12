//! Compile-time smoke tests for the crate's public re-exports.

use cad_pose::{
    Anchor, AnchorId, ArCamera, ArFrame, ArSession, DetectedPlane, DetectedQuad, EdgeConfig,
    EdgeModel, IcpConfig, ImuAttitudeTracker, PinholeIntrinsics, Pose6D, PoseError, PoseSmoother,
    QuadDetectorConfig, RansacConfig, RefinedPose, SessionConfig, TrackingFailureReason,
    TrackingState, VioConfig, VisualInertialTracker,
};

#[test]
fn public_api_reexports_remain_available() {
    let _: fn() -> Pose6D = Pose6D::identity;
    let _: fn() -> PoseError = || PoseError::EmptyEdgeModel;
    let _: fn() -> PoseSmoother = PoseSmoother::default;
    let _: fn() -> EdgeModel = EdgeModel::default;
    let _: fn() -> PinholeIntrinsics = || PinholeIntrinsics::new(1.0, 1.0, 0.0, 0.0, 1, 1);
    let _: fn() -> ArSession = ArSession::default;
    let _ = core::any::type_name::<Anchor>();
    let _ = core::any::type_name::<AnchorId>();
    let _ = core::any::type_name::<ArCamera>();
    let _ = core::any::type_name::<ArFrame>();
    let _ = core::any::type_name::<DetectedPlane>();
    let _ = core::any::type_name::<DetectedQuad>();
    let _ = core::any::type_name::<EdgeConfig>();
    let _ = core::any::type_name::<IcpConfig>();
    let _ = core::any::type_name::<ImuAttitudeTracker>();
    let _ = core::any::type_name::<QuadDetectorConfig>();
    let _ = core::any::type_name::<RansacConfig>();
    let _ = core::any::type_name::<RefinedPose>();
    let _ = core::any::type_name::<SessionConfig>();
    let _ = core::any::type_name::<TrackingFailureReason>();
    let _ = core::any::type_name::<TrackingState>();
    let _ = core::any::type_name::<VioConfig>();
    let _ = core::any::type_name::<VisualInertialTracker>();
}
