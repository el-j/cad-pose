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
use crate::pnp::{PnpSolution, solve_pnp};
use crate::quad::{DetectedQuad, QuadDetectorConfig, detect_and_solve_quads};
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
        if self.camera.tracking_state != TrackingState::Tracking {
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

fn point_in_convex_polygon(point: [f32; 2], polygon: &[[f32; 2]; 4]) -> bool {
    let mut sign = 0.0_f32;
    for index in 0..polygon.len() {
        let a = polygon[index];
        let b = polygon[(index + 1) % polygon.len()];
        let cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]);
        if cross.abs() <= 1e-6 {
            continue;
        }
        if sign == 0.0 {
            sign = cross.signum();
        } else if cross.signum() != sign {
            return false;
        }
    }
    true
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
    }

    /// Feeds high-rate IMU samples (100–200 Hz) into the internal 6DoF VIO tracker.
    pub fn push_imu(&mut self, sample: ImuSample) {
        if self.config.enable_vio {
            self.vio.push_imu(sample);
        }
    }

    /// Manually initializes/locks tracking to `initial_pose` (e.g., from Ghost-Match alignment).
    pub fn lock_pose(&mut self, initial_pose: Pose6D) {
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
        self.last_intrinsics = *intrinsics;
        self.lock_pose(sol.pose);
        Ok(sol)
    }

    /// Creates a new world-locked [`Anchor`] at `pose`, mirroring `Session.createAnchor(pose)`.
    pub fn create_anchor(&mut self, pose: Pose6D) -> AnchorId {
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
        id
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
        let state = if self.running && self.locked {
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
        self.last_intrinsics = *intrinsics;

        if !self.running {
            return self.make_frame(
                timestamp_ns,
                LightEstimate::default(),
                Vec::new(),
                None,
                None,
            );
        }

        // 1. Lighting estimation & darkness check (strided mean luma).
        let light_estimate = estimate_lighting(gray, width, height);
        if light_estimate.state != LightEstimateState::Valid
            || light_estimate.pixel_intensity < 0.04
        {
            self.failure_reason = TrackingFailureReason::InsufficientLight;
            return self.make_frame(timestamp_ns, light_estimate, Vec::new(), None, None);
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
        if !self.locked {
            if let Some(first) = detected_quads.first() {
                self.lock_pose(first.pose);
            }
        }

        if !self.locked {
            self.failure_reason = TrackingFailureReason::BadState;
            return self.make_frame(timestamp_ns, light_estimate, detected_quads, None, None);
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
            self.failure_reason = TrackingFailureReason::None;
        }

        self.make_frame(
            timestamp_ns,
            light_estimate,
            detected_quads,
            icp_result,
            vio_update,
        )
    }

    fn make_frame(
        &mut self,
        timestamp_ns: u64,
        light_estimate: LightEstimate,
        detected_quads: Vec<DetectedQuad>,
        icp_result: Option<RefinedPose>,
        vio_update: Option<VioUpdate>,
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
                detect_planes_ransac(&point_cloud.points, up_obj)
            } else {
                Vec::new()
            };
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
}

fn estimate_lighting(gray: &[u8], width: usize, height: usize) -> LightEstimate {
    let n = width.saturating_mul(height);
    if n == 0 || gray.len() < n {
        return LightEstimate::default();
    }
    let step = (n / 256).max(1);
    let mut sum = 0u64;
    let mut count = 0u64;
    let mut i = 0usize;
    while i < n {
        sum += u64::from(gray[i]);
        count += 1;
        i += step;
    }
    let mean = (sum as f32) / ((count.max(1) as f32) * 255.0);
    let ambient_scale = (mean * 2.0).clamp(0.35, 1.6);
    LightEstimate {
        state: LightEstimateState::Valid,
        pixel_intensity: mean,
        ambient_scale,
    }
}

/// Fits the dominant 3D plane from `points` via deterministic RANSAC and classifies it relative
/// to `up_obj` (horizontal upward/downward vs. vertical).
fn detect_planes_ransac(points: &[[f32; 3]], up_obj: Vector3<f32>) -> Vec<DetectedPlane> {
    let n = points.len();
    if n < 8 {
        return Vec::new();
    }
    let thresh = 0.015_f32;
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_normal = Vector3::new(0.0, 1.0, 0.0);

    let mut seed: u64 = 0xA11C_E000_5EED_1234;
    let mut next_idx = |m: usize| -> usize {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) as usize) % m
    };

    for _ in 0..24 {
        let i0 = next_idx(n);
        let i1 = next_idx(n);
        let i2 = next_idx(n);
        if i0 == i1 || i1 == i2 || i0 == i2 {
            continue;
        }
        let p0 = Vector3::from(points[i0]);
        let p1 = Vector3::from(points[i1]);
        let p2 = Vector3::from(points[i2]);
        let cross = (p1 - p0).cross(&(p2 - p0));
        let len = cross.norm();
        if len < 1e-5 {
            continue;
        }
        let normal = cross / len;
        let d = -normal.dot(&p0);

        let mut inliers = Vec::new();
        for (idx, &pt) in points.iter().enumerate() {
            let dist = (normal.dot(&Vector3::from(pt)) + d).abs();
            if dist <= thresh {
                inliers.push(idx);
            }
        }
        if inliers.len() > best_inliers.len() {
            best_inliers = inliers;
            best_normal = normal;
        }
    }

    if best_inliers.len() < 6 {
        return Vec::new();
    }

    let mut center = Vector3::zeros();
    for &i in &best_inliers {
        center += Vector3::from(points[i]);
    }
    center /= best_inliers.len() as f32;

    let dot_up = best_normal.dot(&up_obj);
    let plane_type = if dot_up > 0.75 {
        PlaneType::HorizontalUpwardFacing
    } else if dot_up < -0.75 {
        PlaneType::HorizontalDownwardFacing
    } else {
        PlaneType::Vertical
    };

    let ref_axis = if best_normal.x.abs() < 0.9 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    let tx = best_normal.cross(&ref_axis).normalize();
    let tz = best_normal.cross(&tx).normalize();
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_z, mut max_z) = (f32::INFINITY, f32::NEG_INFINITY);
    for &i in &best_inliers {
        let rel = Vector3::from(points[i]) - center;
        let px = rel.dot(&tx);
        let pz = rel.dot(&tz);
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_z = min_z.min(pz);
        max_z = max_z.max(pz);
    }

    let rot = nalgebra::UnitQuaternion::rotation_between(&Vector3::y(), &best_normal)
        .unwrap_or_else(nalgebra::UnitQuaternion::identity);

    vec![DetectedPlane {
        id: 1,
        plane_type,
        center_pose: Pose6D::from_parts(rot, center),
        normal: [best_normal.x, best_normal.y, best_normal.z],
        extent_x: (max_x - min_x).max(0.05),
        extent_z: (max_z - min_z).max(0.05),
    }]
}
