//! Pure-Rust 3D CAD model-based 6DoF pose tracking.
//!
//! `cad-pose` aligns known 3D triangle meshes to live grayscale camera frames with zero C/C++
//! dependencies and `#![forbid(unsafe_code)]`:
//!
//! 1. Extract sharp crease and boundary edges once on load with [`EdgeModel::from_triangles`].
//! 2. Initialize a coarse 6DoF pose via [`solve_pnp`], [`solve_pnp_ransac`], or [`solve_planar_quad`].
//! 3. Refine the pose in real time against live grayscale frames with [`refine_edge_icp`] using
//!    zero-allocation Sobel edge detection, an $O(N)$ Felzenszwalb Euclidean Distance Transform,
//!    and Huber-weighted $\mathrm{SE}(3)$ Gauss–Newton / Levenberg–Marquardt optimization.
//! 4. For depth sensors, sample a [`PointModel`] from the CAD mesh and align depth points with
//!    [`refine_depth_icp`].
//! 5. Smooth frame-to-frame output with [`PoseSmoother`].
//!
//! Objects made of several rigid parts joined by fixed or revolute joints are described by an
//! [`ArticulatedModel`], which places every part from a root pose and a vector of joint angles.
//!
//! Camera initialization can also use anonymous quads, externally identified markers of different
//! physical shapes, or any external detector that supplies stable CAD keypoints. Multi-target
//! consumers can solve every identified object independently with `solve_identified_shapes`.
//! Anonymous marker candidates use continuity/ambiguity state in [`ArSession`]; they are not given
//! a persistent identity or decoded payload.

pub mod articulated;
pub mod camera;
mod contour;
pub mod depth_icp;
pub mod distance_transform;
pub mod edge_model;
pub mod error;
pub mod filter;
pub mod icp;
pub mod object_detection;
pub mod pnp;
pub mod quad;
pub mod session;
mod session_camera;
mod session_config;
mod session_geometry;
pub mod vio;

pub use articulated::{
    ArticulatedModel, ArticulatedPart, ArticulatedSolution, Joint, JointKind, Mount,
    MountObservation, refine_articulated, refine_articulated_with_mounts,
};
pub use camera::{PinholeIntrinsics, Pose6D};
pub use contour::{ContourConfig, ContourModel};
pub use depth_icp::{
    AlignmentQuality, DepthIcpConfig, DepthIcpResult, PointModel, SurfacePoint, refine_depth_icp,
};
pub use distance_transform::DistanceFieldWorkspace;
pub use edge_model::{EdgeConfig, EdgeModel, EdgePoint, TaggedSubmesh};
pub use error::PoseError;
pub use filter::PoseSmoother;
pub use icp::{
    AlignerWorkspace, IcpConfig, RefinedPose, refine_edge_icp, refine_edge_icp_with_config,
    refine_edge_icp_with_contour,
};
pub use object_detection::{
    DetectedKeypoint, FitQuality, MarkerlessAcceptance, MarkerlessConfig, MarkerlessSolution,
    ModelKeypoint, ObjectDetection, PoseGate, PoseGateConfig, solve_markerless_pose,
    solve_markerless_pose_detailed,
};
pub use pnp::{PnpSolution, RansacConfig, solve_planar_quad, solve_pnp, solve_pnp_ransac};
pub use quad::{
    DetectedQuad, IdentifiedMarkerObservation, IdentifiedMarkerSolution, IdentifiedShapeDefinition,
    IdentifiedShapeObservation, IdentifiedShapeSolution, MarkerDefinition, MarkerModelDefinition,
    QuadDetectorConfig, detect_and_solve_quads, detect_quads, solve_identified_marker,
    solve_identified_marker_model, solve_identified_markers, solve_identified_shape,
    solve_identified_shapes,
};
pub use session::{
    Anchor, AnchorId, ArCamera, ArFrame, ArSession, DetectedPlane, HitResult, LightEstimate,
    LightEstimateState, PlaneType, PointCloud, SessionConfig, TrackableKind, TrackingFailureReason,
    TrackingState,
};
pub use vio::{ImuAttitudeTracker, ImuSample, VioConfig, VioUpdate, VisualInertialTracker};

/// Makes `cargo test` compile and run the code blocks of the articulated-model guide.
#[cfg(doctest)]
#[doc = include_str!("../docs/ARTICULATED.md")]
struct ArticulatedGuide;
