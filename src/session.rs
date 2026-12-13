//! High-level ARCore-style session API (`ArSession`, `ArFrame`, `ArCamera`, `Anchor`, `HitResult`).
//!
//! Provides the familiar `Session → update() → Frame → Camera / Anchors / HitTest` workflow in
//! 100% pure safe Rust — backed by [`crate::VisualInertialTracker`] (6DoF KLT + IMU VIO),
//! [`crate::refine_edge_icp_with_config`] (CAD Edge-ICP), [`crate::detect_and_solve_quads`]
//! (fiducial auto-lock), and [`crate::PoseSmoother`].

use crate::camera::{PinholeIntrinsics, Pose6D};
use crate::edge_model::EdgeModel;
use crate::error::PoseError;
use crate::filter::PoseSmoother;
use crate::icp::{AlignerWorkspace, IcpConfig, RefinedPose, refine_edge_icp_with_config};
use crate::object_detection::{
    MarkerlessConfig, MarkerlessSolution, ModelKeypoint, ObjectDetection,
    solve_markerless_pose_detailed,
};
use crate::pnp::{PnpSolution, solve_pnp};
use crate::quad::{
    DetectedQuad, IdentifiedMarkerObservation, MarkerDefinition, QuadDetectorConfig,
    detect_and_solve_quads, solve_identified_marker,
};
use crate::session_geometry::{detect_planes_ransac, estimate_lighting, point_in_convex_polygon};
use crate::vio::{ImuSample, VioConfig, VioUpdate, VisualInertialTracker};
use nalgebra::Vector3;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Current tracking state of an [`ArCamera`] or [`Anchor`], mirroring ARCore's `TrackingState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum TrackingState {
    /// Actively tracking 6DoF pose.
    Tracking,
    /// Tracking is temporarily paused or lost; pose should not be assumed accurate.
    Paused,
}

/// Diagnostic reason when [`TrackingState`] is [`TrackingState::Paused`], mirroring ARCore's
/// `TrackingFailureReason`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum TrackingFailureReason {
    /// Tracking is healthy (or intentionally paused by the caller).
    None,
    /// Session has not been initialized with a pose, PnP solve, or fiducial lock yet.
    BadState,
    /// Camera image is too dark to extract reliable edges or KLT corners.
    InsufficientLight,
    /// Too few visual features or CAD edges matched in the current view.
    InsufficientFeatures,
    /// Several credible marker candidates were visible without a stable selected target.
    AmbiguousMarkers,
    /// Visual fallback exceeded the configured validated-marker age.
    MarkerTimeout,
}

/// Configuration for [`ArSession`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SessionConfig {
    /// Enable 6DoF KLT + IMU Visual-Inertial Odometry between frames. Default: `true`.
    pub enable_vio: bool,
    /// Enable CAD Edge-ICP refinement when an [`EdgeModel`] is attached. Default: `true`.
    pub enable_edge_icp: bool,
    /// Enable automatic fiducial quad detection for cold-start lock. Default: `false`.
    pub enable_quad_detection: bool,
    /// Physical `[width, height]` of the fiducial quad in meters (used when
    /// `enable_quad_detection` is `true`). Default: `[0.08, 0.08]` (80 mm square).
    pub quad_size_xy: [f32; 2],
    /// Smooth final camera poses via [`PoseSmoother`]. Default: `true`.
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

/// Unique identifier for an [`Anchor`] managed by [`ArSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct AnchorId(pub u64);

/// A world-locked 3D anchor in object/world coordinates, mirroring ARCore's `Anchor`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Anchor {
    /// Unique identifier.
    pub id: AnchorId,
    /// Pose of the anchor in object/world coordinates.
    pub pose: Pose6D,
    /// Current tracking state of this anchor.
    pub tracking_state: TrackingState,
}

/// Validity state of a [`LightEstimate`], mirroring ARCore's `LightEstimate.State`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum LightEstimateState {
    /// Estimate is valid for the current frame.
    Valid,
    /// Estimate is not yet available (e.g., session paused or invalid image).
    NotValid,
}

/// Real-time ambient scene lighting estimate derived from the camera luminance plane, mirroring
/// ARCore's `LightEstimate`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LightEstimate {
    /// Validity of this estimate.
    pub state: LightEstimateState,
    /// Average normalized pixel intensity in `0.0..=1.0` (`0.5` approximately neutral lighting).
    pub pixel_intensity: f32,
    /// Recommended ambient light multiplier (`0.35..=1.6`) for matching 3D overlay brightness.
    pub ambient_scale: f32,
}

impl Default for LightEstimate {
    fn default() -> Self {
        Self {
            state: LightEstimateState::NotValid,
            pixel_intensity: 0.5,
            ambient_scale: 1.0,
        }
    }
}

/// Sparse 3D feature point cloud in object/world space, mirroring ARCore's `PointCloud`.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct PointCloud {
    /// 3D feature coordinates `[x, y, z]` in object/world units.
    pub points: Vec<[f32; 3]>,
    /// Per-point tracking confidence in `0.0..=1.0`.
    pub confidences: Vec<f32>,
    /// Capture timestamp in nanoseconds.
    pub timestamp_ns: u64,
}

/// Orientation classification of a [`DetectedPlane`], mirroring ARCore's `Plane.Type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum PlaneType {
    /// Horizontal surface facing upward (e.g., a floor or tabletop).
    HorizontalUpwardFacing,
    /// Horizontal surface facing downward (e.g., a ceiling or underside).
    HorizontalDownwardFacing,
    /// Vertical surface (e.g., a wall or upright panel).
    Vertical,
}

/// A planar surface fitted via RANSAC to the session's sparse 3D point cloud, mirroring ARCore's
/// `Plane`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct DetectedPlane {
    /// Stable plane identifier.
    pub id: u64,
    /// Horizontal or vertical orientation relative to gravity.
    pub plane_type: PlaneType,
    /// Center pose of the plane in object/world coordinates.
    pub center_pose: Pose6D,
    /// Unit surface normal in object/world coordinates.
    pub normal: [f32; 3],
    /// Approximate width along the plane's local X axis.
    pub extent_x: f32,
    /// Approximate depth along the plane's local Z axis.
    pub extent_z: f32,
}

/// What kind of trackable geometry a [`HitResult`] intersected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackableKind {
    /// Intersected a detected planar fiducial quad.
    FiducialQuad,
    /// Intersected a RANSAC-detected horizontal or vertical [`DetectedPlane`].
    Plane,
    /// Intersected near the tracked 3D CAD [`EdgeModel`].
    CadModel,
    /// Intersected the estimated reference depth plane.
    EstimatedSurface,
}

/// A 3D ray-intersection hit returned by [`ArFrame::hit_test`], mirroring ARCore's `HitResult`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HitResult {
    /// 3D hit pose in object/world coordinates.
    pub hit_pose: Pose6D,
    /// Distance from the camera origin to the hit point (in pose units, typically meters).
    pub distance: f32,
    /// Trackable surface kind that produced this hit.
    pub trackable: TrackableKind,
}

/// Immutable snapshot of the camera pose, intrinsics, and tracking diagnostics for one frame,
/// mirroring ARCore's `Camera`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArCamera {
    object_to_camera: Pose6D,
    intrinsics: PinholeIntrinsics,
    tracking_state: TrackingState,
    failure_reason: TrackingFailureReason,
}

impl ArCamera {
    /// Object-to-camera 6DoF pose (`p_cam = R * p_obj + t`) in optical frame (`+X` right, `+Y` down, `+Z` forward).
    #[must_use]
    pub const fn object_to_camera(&self) -> Pose6D {
        self.object_to_camera
    }

    /// Camera-to-object (world) 6DoF pose, matching ARCore's `Camera.getPose()`.
    #[must_use]
    pub fn pose(&self) -> Pose6D {
        self.object_to_camera.inverse()
    }

    /// Calibrated pinhole intrinsics for this frame.
    #[must_use]
    pub const fn intrinsics(&self) -> PinholeIntrinsics {
        self.intrinsics
    }

    /// Current tracking state.
    #[must_use]
    pub const fn tracking_state(&self) -> TrackingState {
        self.tracking_state
    }

    /// Diagnostic failure reason when [`Self::tracking_state`] is [`TrackingState::Paused`].
    #[must_use]
    pub const fn tracking_failure_reason(&self) -> TrackingFailureReason {
        self.failure_reason
    }

    /// Column-major 4×4 right-handed view matrix (`+X` right, `+Y` up, `-Z` forward), matching
    /// ARCore's `Camera.getViewMatrix()` for OpenGL / wgpu / Vulkan rendering.
    #[must_use]
    pub fn view_matrix(&self) -> [[f32; 4]; 4] {
        let iso = self.object_to_camera.to_isometry().to_homogeneous();
        // Flip Y and Z to convert optical (+Y down, +Z forward) -> RH clip view (+Y up, -Z forward).
        let mut out = [[0.0_f32; 4]; 4];
        for col in 0..4 {
            out[col][0] = iso[(0, col)];
            out[col][1] = -iso[(1, col)];
            out[col][2] = -iso[(2, col)];
            out[col][3] = iso[(3, col)];
        }
        out
    }

    /// Column-major 4×4 right-handed perspective projection matrix (`[0, 1]` NDC depth for wgpu /
    /// Vulkan / DirectX), matching ARCore's `Camera.getProjectionMatrix(near, far)`.
    #[must_use]
    pub fn projection_matrix(&self, near: f32, far: f32) -> [[f32; 4]; 4] {
        let w = self.intrinsics.width.max(1) as f32;
        let h = self.intrinsics.height.max(1) as f32;
        let n = near.max(1e-4);
        let f = far.max(n + 1e-2);

        let sx = -(2.0 * self.intrinsics.fx / w);
        let sy = 2.0 * self.intrinsics.fy / h;
        let ox = 1.0 - 2.0 * self.intrinsics.cx / w;
        let oy = 2.0 * self.intrinsics.cy / h - 1.0;
        let a = f / (n - f);
        let b = (f * n) / (n - f);

        [
            [sx, 0.0, 0.0, 0.0],
            [0.0, sy, 0.0, 0.0],
            [ox, oy, a, -1.0],
            [0.0, 0.0, b, 0.0],
        ]
    }
}

/// Immutable per-frame AR state returned by [`ArSession::update`], mirroring ARCore's `Frame`.
#[derive(Debug, Clone)]
pub struct ArFrame {
    timestamp_ns: u64,
    camera: ArCamera,
    light_estimate: LightEstimate,
    point_cloud: PointCloud,
    detected_planes: Vec<DetectedPlane>,
    anchors: Vec<Anchor>,
    detected_quads: Vec<DetectedQuad>,
    icp_result: Option<RefinedPose>,
    vio_update: Option<VioUpdate>,
    cad_center: Option<[f32; 3]>,
    selected_quad: Option<DetectedQuad>,
    quad_candidate_count: usize,
    marker_ambiguous: bool,
    marker_age_ns: Option<u64>,
}

impl ArFrame {
    /// Capture timestamp of this frame in nanoseconds.
    #[must_use]
    pub const fn timestamp_ns(&self) -> u64 {
        self.timestamp_ns
    }

    /// Camera pose, intrinsics, and tracking state for this frame.
    #[must_use]
    pub const fn camera(&self) -> &ArCamera {
        &self.camera
    }

    /// Ambient scene lighting estimate for matching 3D overlay brightness (ARCore `getLightEstimate`).
    #[must_use]
    pub const fn light_estimate(&self) -> LightEstimate {
        self.light_estimate
    }

    /// Sparse 3D feature point cloud for this frame (ARCore `acquirePointCloud`).
    #[must_use]
    pub const fn point_cloud(&self) -> &PointCloud {
        &self.point_cloud
    }

    /// Planar surfaces detected in this frame (ARCore `getUpdatedTrackables(Plane)`).
    #[must_use]
    pub fn detected_planes(&self) -> &[DetectedPlane] {
        &self.detected_planes
    }

    /// All active anchors attached to the session.
    #[must_use]
    pub fn anchors(&self) -> &[Anchor] {
        &self.anchors
    }

    /// Fiducial quads detected in this frame (when `SessionConfig::enable_quad_detection` is on).
    #[must_use]
    pub fn detected_quads(&self) -> &[DetectedQuad] {
        &self.detected_quads
    }

    /// Quad currently selected for continuity-aware marker tracking.
    #[must_use]
    pub const fn selected_quad(&self) -> Option<DetectedQuad> {
        self.selected_quad
    }

    /// Number of credible marker candidates in this frame.
    #[must_use]
    pub const fn quad_candidate_count(&self) -> usize {
        self.quad_candidate_count
    }

    /// `true` when multiple candidates are credible but no stable target can be selected.
    #[must_use]
    pub const fn marker_ambiguous(&self) -> bool {
        self.marker_ambiguous
    }

    /// Nanoseconds since the last directly validated marker observation.
    #[must_use]
    pub const fn marker_age_ns(&self) -> Option<u64> {
        self.marker_age_ns
    }

    /// Edge-ICP telemetry if CAD alignment ran on this frame.
    #[must_use]
    pub const fn icp_result(&self) -> Option<RefinedPose> {
        self.icp_result
    }

    /// 6DoF VIO telemetry if optical-flow + IMU tracking ran on this frame.
    #[must_use]
    pub const fn vio_update(&self) -> Option<VioUpdate> {
        self.vio_update
    }

    /// Performs a raycast from screen pixel `(u, v)` against detected fiducial quad planes and
    /// the tracked CAD model reference plane, mirroring ARCore's `Frame.hitTest(x, y)`.
    #[must_use]
    pub fn hit_test(&self, u: f32, v: f32) -> Vec<HitResult> {
        let mut hits = Vec::new();
        if self.camera.tracking_state != TrackingState::Tracking
            || !self.camera.intrinsics.is_valid()
            || !u.is_finite()
            || !v.is_finite()
        {
            return hits;
        }
        let ray_cam = Vector3::from(self.camera.intrinsics.unproject([u, v])).normalize();
        let cam_to_obj = self.camera.pose();
        let ray_origin_obj = cam_to_obj.translation;
        let ray_dir_obj = (cam_to_obj.rotation * ray_cam).normalize();

        // 1. Intersect detected fiducial quad planes (Z = 0 in quad frame).
        for q in &self.detected_quads {
            if !point_in_convex_polygon([u, v], &q.corners) {
                continue;
            }
            let inv_q = q.pose.inverse();
            let o = inv_q.translation;
            let d = inv_q.rotation * ray_cam;
            if d.z.abs() > 1e-5 {
                let t = -o.z / d.z;
                if t > 0.02 {
                    let hit_cam = ray_cam * t;
                    let hit_obj = cam_to_obj.transform_point([hit_cam.x, hit_cam.y, hit_cam.z]);
                    hits.push(HitResult {
                        hit_pose: Pose6D::from_parts(
                            nalgebra::UnitQuaternion::identity(),
                            Vector3::from(hit_obj),
                        ),
                        distance: t,
                        trackable: TrackableKind::FiducialQuad,
                    });
                }
            }
        }

        // 1b. Intersect detected RANSAC planes.
        for pl in &self.detected_planes {
            let n = Vector3::from(pl.normal);
            let denom = ray_dir_obj.dot(&n);
            if denom.abs() > 1e-5 {
                let c = pl.center_pose.translation;
                let t = (c - ray_origin_obj).dot(&n) / denom;
                if t > 0.02 {
                    let hit_obj = ray_origin_obj + ray_dir_obj * t;
                    let radius = pl.extent_x.hypot(pl.extent_z) * 0.6 + 0.05;
                    if (hit_obj - c).norm() <= radius {
                        hits.push(HitResult {
                            hit_pose: Pose6D::from_parts(pl.center_pose.rotation, hit_obj),
                            distance: t,
                            trackable: TrackableKind::Plane,
                        });
                    }
                }
            }
        }

        // 2. Intersect the plane passing through the tracked CAD model center facing the camera.
        if let Some(c) = self.cad_center {
            let center_obj = Vector3::from(c);
            let plane_n = (ray_origin_obj - center_obj).normalize();
            let denom = ray_dir_obj.dot(&plane_n);
            if denom.abs() > 1e-5 {
                let t = (center_obj - ray_origin_obj).dot(&plane_n) / denom;
                if t > 0.02 {
                    let hit_obj = ray_origin_obj + ray_dir_obj * t;
                    hits.push(HitResult {
                        hit_pose: Pose6D::from_parts(nalgebra::UnitQuaternion::identity(), hit_obj),
                        distance: t,
                        trackable: TrackableKind::CadModel,
                    });
                }
            }
        }

        // 3. Fall back to an estimated reference surface at the tracked object origin. This
        // keeps hit testing useful for fiducial-only sessions and reports that it is an estimate.
        if hits.is_empty() {
            let center_obj = Vector3::zeros();
            let plane_n = (ray_origin_obj - center_obj).normalize();
            let denom = ray_dir_obj.dot(&plane_n);
            if denom.abs() > 1e-5 {
                let t = (center_obj - ray_origin_obj).dot(&plane_n) / denom;
                if t > 0.02 {
                    let hit_obj = ray_origin_obj + ray_dir_obj * t;
                    hits.push(HitResult {
                        hit_pose: Pose6D::from_parts(nalgebra::UnitQuaternion::identity(), hit_obj),
                        distance: t,
                        trackable: TrackableKind::EstimatedSurface,
                    });
                }
            }
        }

        hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        hits
    }
}

/// Top-level pure-Rust AR tracking session, designed as an ergonomic Rust counterpart to Google
/// ARCore's `Session`.
pub struct ArSession {
    config: SessionConfig,
    running: bool,
    locked: bool,
    pose: Pose6D,
    last_intrinsics: PinholeIntrinsics,
    failure_reason: TrackingFailureReason,
    cad_model: Option<EdgeModel>,
    cad_center: Option<[f32; 3]>,
    workspace: AlignerWorkspace,
    vio: VisualInertialTracker,
    smoother: PoseSmoother,
    anchors: Vec<Anchor>,
    next_anchor_id: u64,
    selected_marker_center_px: Option<[f32; 2]>,
    last_marker_validation_ns: Option<u64>,
}

impl Default for ArSession {
    fn default() -> Self {
        Self::new(SessionConfig::default())
    }
}

impl ArSession {
    /// Creates a new paused [`ArSession`] with the given [`SessionConfig`].
    #[must_use]
    pub fn new(config: SessionConfig) -> Self {
        Self {
            config,
            running: false,
            locked: false,
            pose: Pose6D::identity(),
            last_intrinsics: PinholeIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480),
            failure_reason: TrackingFailureReason::BadState,
            cad_model: None,
            cad_center: None,
            workspace: AlignerWorkspace::new(640, 480),
            vio: VisualInertialTracker::new(config.vio),
            smoother: PoseSmoother::default(),
            anchors: Vec::new(),
            next_anchor_id: 1,
            selected_marker_center_px: None,
            last_marker_validation_ns: None,
        }
    }

    /// Updates session configuration at runtime.
    pub fn configure(&mut self, config: SessionConfig) {
        let vio_config_changed = self.config.vio != config.vio;
        self.config = config;
        if vio_config_changed {
            self.vio = VisualInertialTracker::new(config.vio);
            if self.locked {
                self.vio.set_pose(self.pose);
            }
        }
    }

    /// Attaches or replaces the 3D CAD [`EdgeModel`] used for Edge-ICP refinement and hit testing.
    pub fn set_cad_model(&mut self, model: EdgeModel) {
        self.cad_center = if model.is_empty() {
            None
        } else {
            let mut sum = Vector3::zeros();
            for p in &model.points {
                sum += Vector3::from(p.pos);
            }
            let c = sum / (model.points.len() as f32);
            Some([c.x, c.y, c.z])
        };
        self.cad_model = Some(model);
    }

    /// Resumes tracking (analogous to `Session.resume()`).
    pub fn resume(&mut self) {
        self.running = true;
    }

    /// Pauses tracking without discarding anchors or the loaded CAD model.
    pub fn pause(&mut self) {
        self.running = false;
        self.failure_reason = TrackingFailureReason::None;
    }

    /// Feeds high-rate IMU samples (100–200 Hz) into the internal 6DoF VIO tracker.
    pub fn push_imu(&mut self, sample: ImuSample) {
        if self.config.enable_vio {
            self.vio.push_imu(sample);
        }
    }

    /// Manually initializes/locks tracking to `initial_pose` (e.g., from Ghost-Match alignment).
    ///
    /// A pose with any non-finite component is ignored (the session keeps its previous state): a
    /// NaN pose would otherwise propagate into every rendered matrix and never recover.
    /// This method deliberately does not update the camera intrinsics. Use
    /// [`Self::lock_from_solution`] when the pose was solved from a known camera.
    pub fn lock_pose(&mut self, initial_pose: Pose6D) {
        let finite = initial_pose.translation.iter().all(|v| v.is_finite())
            && initial_pose.rotation.coords.iter().all(|v| v.is_finite());
        if !finite {
            return;
        }
        self.selected_marker_center_px = None;
        self.last_marker_validation_ns = None;
        self.pose = initial_pose;
        self.locked = true;
        self.failure_reason = TrackingFailureReason::None;
        self.vio.set_pose(initial_pose);
        self.smoother.reset();
    }

    /// Initializes/locks tracking from 2D–3D landmark correspondences via pure-Rust EPnP + LM.
    pub fn lock_from_pnp(
        &mut self,
        points_3d: &[[f32; 3]],
        points_2d: &[[f32; 2]],
        intrinsics: &PinholeIntrinsics,
    ) -> Result<PnpSolution, PoseError> {
        let sol = solve_pnp(points_3d, points_2d, intrinsics)?;
        self.lock_from_solution(sol.pose, intrinsics)?;
        Ok(sol)
    }

    /// Locks an already-computed pose and atomically updates the camera intrinsics.
    ///
    /// This is the solve-once path for consumers that first inspect
    /// [`MarkerlessSolution::quality`](crate::MarkerlessSolution::quality) or apply a
    /// temporal gate, then commit the exact accepted pose without running PnP again.
    pub fn lock_from_solution(
        &mut self,
        pose: Pose6D,
        intrinsics: &PinholeIntrinsics,
    ) -> Result<(), PoseError> {
        if !intrinsics.is_valid() {
            return Err(PoseError::InvalidIntrinsics);
        }
        if !pose.translation.iter().all(|value| value.is_finite())
            || !pose.rotation.coords.iter().all(|value| value.is_finite())
        {
            return Err(PoseError::NonFiniteInput);
        }
        self.last_intrinsics = *intrinsics;
        self.lock_pose(pose);
        Ok(())
    }

    /// Initializes/locks tracking from a markerless detector result and stable CAD keypoint IDs.
    ///
    /// This API intentionally accepts decoded detector output rather than depending on a
    /// particular ML framework or duplicating object-detection runtimes. Use a dedicated pure-Rust
    /// detector crate to produce [`ObjectDetection`] values, then let this crate solve pose.
    pub fn lock_from_object_detection(
        &mut self,
        detection: &ObjectDetection,
        model_keypoints: &[ModelKeypoint],
        intrinsics: &PinholeIntrinsics,
        config: MarkerlessConfig,
    ) -> Result<MarkerlessSolution, PoseError> {
        let solution =
            solve_markerless_pose_detailed(detection, model_keypoints, intrinsics, config)?;
        self.lock_from_solution(solution.pnp.pose, intrinsics)?;
        Ok(solution)
    }

    /// Solves and locks an externally decoded, identified marker.
    ///
    /// The marker ID and per-marker physical dimensions are supplied by the consumer, so this API
    /// does not implement or depend on a specific AprilTag, ArUco, barcode, or ML codec.
    pub fn lock_from_identified_marker(
        &mut self,
        observation: IdentifiedMarkerObservation,
        definition: MarkerDefinition,
        intrinsics: &PinholeIntrinsics,
    ) -> Result<DetectedQuad, PoseError> {
        let quad = solve_identified_marker(observation, definition, intrinsics)?;
        self.lock_from_solution(quad.pose, intrinsics)?;
        Ok(quad)
    }

    /// Creates a new world-locked [`Anchor`] at `pose`, mirroring `Session.createAnchor(pose)`.
    ///
    /// Returns [`PoseError::NonFiniteInput`] instead of storing a permanently invalid anchor.
    pub fn create_anchor(&mut self, pose: Pose6D) -> Result<AnchorId, PoseError> {
        if !pose.translation.iter().all(|value| value.is_finite())
            || !pose.rotation.coords.iter().all(|value| value.is_finite())
        {
            return Err(PoseError::NonFiniteInput);
        }
        let id = AnchorId(self.next_anchor_id);
        self.next_anchor_id += 1;
        self.anchors.push(Anchor {
            id,
            pose,
            tracking_state: if self.running && self.locked {
                TrackingState::Tracking
            } else {
                TrackingState::Paused
            },
        });
        Ok(id)
    }

    /// Detaches and removes an [`Anchor`] by its [`AnchorId`].
    pub fn remove_anchor(&mut self, id: AnchorId) -> bool {
        let before = self.anchors.len();
        self.anchors.retain(|a| a.id != id);
        self.anchors.len() != before
    }

    /// Returns an instantaneous IMU-predicted [`ArCamera`] for 60–120 FPS rendering between video frames.
    #[must_use]
    pub fn predict_camera(&self) -> ArCamera {
        let state =
            if self.running && self.locked && self.failure_reason == TrackingFailureReason::None {
                TrackingState::Tracking
            } else {
                TrackingState::Paused
            };
        let pose = if self.running && self.locked && self.config.enable_vio {
            self.vio.predict_current_pose()
        } else {
            self.pose
        };
        ArCamera {
            object_to_camera: pose,
            intrinsics: self.last_intrinsics,
            tracking_state: state,
            failure_reason: if state == TrackingState::Tracking {
                TrackingFailureReason::None
            } else {
                self.failure_reason
            },
        }
    }

    /// Processes a new grayscale camera frame (`Y` plane) and returns an immutable [`ArFrame`],
    /// mirroring ARCore's `Session.update()`.
    pub fn update(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        timestamp_ns: u64,
        intrinsics: &PinholeIntrinsics,
    ) -> ArFrame {
        if !intrinsics.is_valid() {
            self.failure_reason = TrackingFailureReason::BadState;
            return self.make_frame(
                timestamp_ns,
                LightEstimate::default(),
                Vec::new(),
                None,
                None,
                None,
                false,
            );
        }
        self.last_intrinsics = *intrinsics;

        if !self.running {
            return self.make_frame(
                timestamp_ns,
                LightEstimate::default(),
                Vec::new(),
                None,
                None,
                None,
                false,
            );
        }

        // 1. Lighting estimation & darkness check (strided mean luma).
        let light_estimate = estimate_lighting(gray, width, height);
        if light_estimate.state != LightEstimateState::Valid
            || light_estimate.pixel_intensity < 0.04
        {
            self.failure_reason = TrackingFailureReason::InsufficientLight;
            let marker_timed_out = self.last_marker_validation_ns.is_some_and(|last| {
                self.config.visual_fallback_timeout_ns > 0
                    && timestamp_ns.saturating_sub(last) > self.config.visual_fallback_timeout_ns
            });
            if marker_timed_out {
                self.failure_reason = TrackingFailureReason::MarkerTimeout;
                self.selected_marker_center_px = None;
            }
            return self.make_frame(
                timestamp_ns,
                light_estimate,
                Vec::new(),
                None,
                None,
                None,
                false,
            );
        }

        // 2. Optional fiducial quad auto-detection for instant cold-start lock.
        let detected_quads = if self.config.enable_quad_detection {
            detect_and_solve_quads(
                gray,
                width,
                height,
                self.config.quad_size_xy,
                intrinsics,
                &self.config.quad,
            )
        } else {
            Vec::new()
        };
        let (selected_quad, marker_ambiguous) =
            self.select_quad(&detected_quads, self.config.marker_match_max_px.max(0.0));
        if let Some(selected) = selected_quad {
            self.lock_pose(selected.pose);
            self.selected_marker_center_px = Some(selected.center_px());
            self.last_marker_validation_ns = Some(timestamp_ns);
        }
        if marker_ambiguous {
            self.failure_reason = TrackingFailureReason::AmbiguousMarkers;
        }

        if !self.locked {
            if !marker_ambiguous {
                self.failure_reason = TrackingFailureReason::BadState;
            }
            return self.make_frame(
                timestamp_ns,
                light_estimate,
                detected_quads,
                None,
                None,
                selected_quad,
                marker_ambiguous,
            );
        }

        // 3. 6DoF KLT + IMU VIO frame update.
        let vio_update = if self.config.enable_vio {
            let upd = self.vio.process_frame(gray, width, height, intrinsics);
            self.pose = upd.pose;
            Some(upd)
        } else {
            None
        };

        // 4. Optional CAD Edge-ICP refinement to eliminate long-term drift.
        let mut icp_result = None;
        let model = self
            .cad_model
            .as_ref()
            .filter(|model| self.config.enable_edge_icp && !model.is_empty());
        if let Some(model) = model {
            match refine_edge_icp_with_config(
                model,
                gray,
                width,
                height,
                intrinsics,
                self.pose,
                &self.config.icp,
                &mut self.workspace,
            ) {
                Ok(refined) => {
                    if refined.converged {
                        self.pose = if self.config.smooth_pose {
                            self.smoother.update(refined.pose)
                        } else {
                            refined.pose
                        };
                        if self.config.enable_vio {
                            self.vio.set_pose(self.pose);
                        }
                        self.failure_reason = TrackingFailureReason::None;
                    } else {
                        self.failure_reason = TrackingFailureReason::InsufficientFeatures;
                    }
                    icp_result = Some(refined);
                }
                Err(_) => {
                    self.failure_reason = TrackingFailureReason::InsufficientFeatures;
                }
            }
        } else {
            let visual_consensus = vio_update
                .map(|update| update.tracked_features >= self.config.vio.min_tracked_features)
                .unwrap_or(false);
            let has_validated_marker_state = self.last_marker_validation_ns.is_some();
            let vio_has_consensus = if has_validated_marker_state {
                visual_consensus || selected_quad.is_some()
            } else {
                !self.config.enable_vio || visual_consensus
            };
            self.failure_reason = if vio_has_consensus {
                TrackingFailureReason::None
            } else {
                TrackingFailureReason::InsufficientFeatures
            };
        }

        let marker_age_ns = self
            .last_marker_validation_ns
            .map(|last| timestamp_ns.saturating_sub(last));
        if selected_quad.is_none()
            && self.config.visual_fallback_timeout_ns > 0
            && marker_age_ns.is_some_and(|age| age > self.config.visual_fallback_timeout_ns)
        {
            self.failure_reason = TrackingFailureReason::MarkerTimeout;
            self.selected_marker_center_px = None;
        }
        if marker_ambiguous && selected_quad.is_none() {
            self.failure_reason = TrackingFailureReason::AmbiguousMarkers;
        }

        self.make_frame(
            timestamp_ns,
            light_estimate,
            detected_quads,
            icp_result,
            vio_update,
            selected_quad,
            marker_ambiguous,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn make_frame(
        &mut self,
        timestamp_ns: u64,
        light_estimate: LightEstimate,
        detected_quads: Vec<DetectedQuad>,
        icp_result: Option<RefinedPose>,
        vio_update: Option<VioUpdate>,
        selected_quad: Option<DetectedQuad>,
        marker_ambiguous: bool,
    ) -> ArFrame {
        let state =
            if self.running && self.locked && self.failure_reason == TrackingFailureReason::None {
                TrackingState::Tracking
            } else {
                TrackingState::Paused
            };
        for a in &mut self.anchors {
            a.tracking_state = state;
        }
        let point_cloud = if state == TrackingState::Tracking {
            self.build_point_cloud(timestamp_ns, &detected_quads)
        } else {
            PointCloud {
                timestamp_ns,
                ..Default::default()
            }
        };
        let detected_planes =
            if state == TrackingState::Tracking && self.config.enable_plane_detection {
                let up_cam = Vector3::from(self.vio.up_in_camera());
                let up_obj = (self.pose.rotation.inverse() * up_cam).normalize();
                detect_planes_ransac(
                    &point_cloud.points,
                    up_obj,
                    Vector3::from(self.pose.camera_origin_in_object()),
                )
            } else {
                Vec::new()
            };
        let quad_candidate_count = detected_quads.len();
        ArFrame {
            timestamp_ns,
            camera: ArCamera {
                object_to_camera: self.pose,
                intrinsics: self.last_intrinsics,
                tracking_state: state,
                failure_reason: self.failure_reason,
            },
            light_estimate,
            point_cloud,
            detected_planes,
            anchors: self.anchors.clone(),
            detected_quads,
            icp_result,
            vio_update,
            cad_center: self.cad_center,
            selected_quad,
            quad_candidate_count,
            marker_ambiguous,
            marker_age_ns: self
                .last_marker_validation_ns
                .map(|last| timestamp_ns.saturating_sub(last)),
        }
    }

    fn select_quad(
        &self,
        quads: &[DetectedQuad],
        max_match_px: f32,
    ) -> (Option<DetectedQuad>, bool) {
        let Some(previous_center) = self.selected_marker_center_px else {
            if quads.is_empty() {
                return (None, false);
            }
            if quads.len() > 1 {
                let largest = quads[0].area_px;
                let runner_up = quads[1].area_px;
                let area_gain = self.config.marker_switch_area_gain;
                if area_gain > 1.0 && largest < runner_up * area_gain {
                    return (None, true);
                }
            }
            return (quads.first().copied(), false);
        };

        let matched = quads.iter().min_by(|left, right| {
            Self::center_distance(left.center_px(), previous_center)
                .total_cmp(&Self::center_distance(right.center_px(), previous_center))
        });
        match matched {
            Some(marker)
                if Self::center_distance(marker.center_px(), previous_center) <= max_match_px =>
            {
                (Some(*marker), false)
            }
            None => (None, false),
            Some(_) if quads.len() == 1 => (None, false),
            _ => (None, quads.len() > 1),
        }
    }

    fn build_point_cloud(&self, timestamp_ns: u64, quads: &[DetectedQuad]) -> PointCloud {
        let mut points = Vec::new();
        let mut confidences = Vec::new();
        let cam_to_obj = self.pose.inverse();
        let z_ref = self.pose.translation.z.abs().max(0.2);

        for &uv in self.vio.tracked_features_2d() {
            let ray = self.last_intrinsics.unproject(uv);
            let p_cam = [ray[0] * z_ref, ray[1] * z_ref, z_ref];
            points.push(cam_to_obj.transform_point(p_cam));
            confidences.push(0.8);
        }
        // Sample planar points on any detected fiducial quad so plane detection locks immediately.
        let hx = self.config.quad_size_xy[0] * 0.5;
        let hy = self.config.quad_size_xy[1] * 0.5;
        for q in quads {
            for &sy in &[-1.0_f32, 0.0, 1.0] {
                for &sx in &[-1.0_f32, 0.0, 1.0] {
                    let p_cam = q.pose.transform_point([sx * hx, sy * hy, 0.0]);
                    points.push(cam_to_obj.transform_point(p_cam));
                    confidences.push(0.95);
                }
            }
        }
        if let Some(model) = &self.cad_model {
            let step = (model.points.len() / 64).max(1);
            for pt in model.points.iter().step_by(step) {
                points.push(pt.pos);
                confidences.push(1.0);
            }
        }

        PointCloud {
            points,
            confidences,
            timestamp_ns,
        }
    }

    fn center_distance(a: [f32; 2], b: [f32; 2]) -> f32 {
        (a[0] - b[0]).hypot(a[1] - b[1])
    }
}
