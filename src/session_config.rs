//! Configuration for the high-level AR session.

use crate::icp::IcpConfig;
use crate::quad::QuadDetectorConfig;
use crate::vio::VioConfig;

/// Configuration for [`crate::ArSession`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SessionConfig {
    /// Enable 6DoF KLT + IMU Visual-Inertial Odometry between frames. Default: `true`.
    pub enable_vio: bool,
    /// Enable CAD Edge-ICP refinement when an [`crate::EdgeModel`] is attached. Default: `true`.
    pub enable_edge_icp: bool,
    /// Enable automatic fiducial quad detection for cold-start lock. Default: `false`.
    pub enable_quad_detection: bool,
    /// Physical `[width, height]` of the fiducial quad in meters (used when
    /// `enable_quad_detection` is `true`). Default: `[0.08, 0.08]` (80 mm square).
    pub quad_size_xy: [f32; 2],
    /// Smooth final camera poses via [`crate::PoseSmoother`]. Default: `true`.
    pub smooth_pose: bool,
    /// Enable RANSAC 3D plane detection on the sparse point cloud. Default: `true`.
    pub enable_plane_detection: bool,
    /// Edge-ICP solver parameters.
    pub icp: IcpConfig,
    /// 6DoF VIO parameters.
    pub vio: VioConfig,
    /// Fiducial quad detector parameters.
    pub quad: QuadDetectorConfig,
    /// Maximum visual-fallback duration after the last validated marker, in nanoseconds.
    /// `0` disables the timeout. Default: `2_000_000_000` (2 seconds).
    pub visual_fallback_timeout_ns: u64,
    /// Maximum screen-space center movement used to match a candidate to the previous marker.
    /// Default: `120.0`.
    pub marker_match_max_px: f32,
    /// A cold-start requires the largest candidate to exceed the next candidate by this ratio.
    /// Values at or below one disable ambiguity rejection. Default: `1.35`.
    pub marker_switch_area_gain: f32,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            enable_vio: true,
            enable_edge_icp: true,
            enable_quad_detection: false,
            quad_size_xy: [0.08, 0.08],
            smooth_pose: true,
            enable_plane_detection: true,
            icp: IcpConfig::default(),
            vio: VioConfig::default(),
            quad: QuadDetectorConfig::default(),
            visual_fallback_timeout_ns: 2_000_000_000,
            marker_match_max_px: 120.0,
            marker_switch_area_gain: 1.35,
        }
    }
}
