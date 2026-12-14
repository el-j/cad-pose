//! Pure-Rust 6DoF Visual-Inertial Odometry (VIO):
//! - 200 Hz IMU complementary gyroscope + accelerometer attitude tracker (`ImuAttitudeTracker`).
//! - Grid-bucketed Shi-Tomasi corner detector + 2-level pyramidal Lucas–Kanade (KLT) sparse
//!   optical flow with forward-backward outlier rejection.
//! - IMU-derotated Huber-weighted 3D translation solver (`VisualInertialTracker`) producing full
//!   6DoF camera motion between [`crate::refine_edge_icp`] keyframes.

use crate::camera::{PinholeIntrinsics, Pose6D};
use crate::distance_transform::downsample_2x;
use nalgebra::{Matrix3, UnitQuaternion, Vector3};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// A single IMU sensor sample in the camera optical frame (`+X` right, `+Y` down, `+Z` forward).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ImuSample {
    /// Monotonic capture timestamp in nanoseconds.
    pub timestamp_ns: u64,
    /// Angular velocity `[wx, wy, wz]` in rad/s in camera optical frame.
    pub gyro_rad_s: [f32; 3],
    /// Linear acceleration `[ax, ay, az]` in m/s² (including upward gravity reaction `-Y` at rest).
    pub accel_m_s2: [f32; 3],
}

/// Complementary gyroscope + accelerometer attitude tracker on SO(3).
#[derive(Debug, Clone)]
pub struct ImuAttitudeTracker {
    orientation: UnitQuaternion<f32>,
    anchor_orientation: UnitQuaternion<f32>,
    last_timestamp_ns: Option<u64>,
    gyro_weight: f32,
}

impl Default for ImuAttitudeTracker {
    fn default() -> Self {
        Self {
            orientation: UnitQuaternion::identity(),
            anchor_orientation: UnitQuaternion::identity(),
            last_timestamp_ns: None,
            gyro_weight: 0.98,
        }
    }
}

impl ImuAttitudeTracker {
    /// Resets the attitude tracker state.
    pub fn reset(&mut self) {
        self.orientation = UnitQuaternion::identity();
        self.anchor_orientation = UnitQuaternion::identity();
        self.last_timestamp_ns = None;
    }

    /// Integrates one IMU sample into the orientation estimate.
    pub fn push(&mut self, sample: ImuSample) {
        let Some(prev_ns) = self.last_timestamp_ns else {
            self.last_timestamp_ns = Some(sample.timestamp_ns);
            return;
        };
        if sample.timestamp_ns <= prev_ns {
            return;
        }
        let dt = ((sample.timestamp_ns - prev_ns) as f64 * 1e-9).clamp(0.0, 0.1) as f32;
        self.last_timestamp_ns = Some(sample.timestamp_ns);
        // A non-finite sample would turn the orientation into NaN for good: skip it.
        if !sample
            .gyro_rad_s
            .iter()
            .chain(&sample.accel_m_s2)
            .all(|v| v.is_finite())
        {
            return;
        }

        let w = Vector3::from(sample.gyro_rad_s);
        let dq = UnitQuaternion::from_scaled_axis(w * dt);
        let mut q_gyro = self.orientation * dq;
        q_gyro.renormalize();

        // Gentle gravity tilt correction when acceleration magnitude is near 1g.
        let accel = Vector3::from(sample.accel_m_s2);
        let mag = accel.norm();
        if (7.5..=12.5).contains(&mag) {
            let accel_world = (q_gyro * (accel / mag)).normalize();
            let target_up = Vector3::new(0.0, -1.0, 0.0);
            if let Some(tilt_corr) = UnitQuaternion::rotation_between(&accel_world, &target_up) {
                let small_corr =
                    UnitQuaternion::identity().slerp(&tilt_corr, 1.0 - self.gyro_weight);
                let mut fused = small_corr * q_gyro;
                fused.renormalize();
                self.orientation = fused;
                return;
            }
        }
        self.orientation = q_gyro;
    }

    /// Marks the current IMU orientation as the reference anchor.
    pub fn anchor_now(&mut self) {
        self.anchor_orientation = self.orientation;
    }

    /// Relative camera rotation since [`Self::anchor_now`].
    #[must_use]
    pub fn delta_rotation_since_anchor(&self) -> UnitQuaternion<f32> {
        let mut dq = self.anchor_orientation.inverse() * self.orientation;
        dq.renormalize();
        dq
    }

    /// Returns the estimated upward gravity direction expressed in the current camera optical frame.
    #[must_use]
    pub fn up_in_camera(&self) -> [f32; 3] {
        let up = self.orientation.inverse() * Vector3::new(0.0, -1.0, 0.0);
        [up.x, up.y, up.z]
    }

    /// Predicts an updated `Pose6D` (`object -> camera`) by applying the inverse IMU camera
    /// rotation delta around the camera origin.
    #[must_use]
    pub fn predict_pose(&self, anchor_pose: Pose6D) -> Pose6D {
        let r_delta = self.delta_rotation_since_anchor().inverse();
        let mut rot = r_delta * anchor_pose.rotation;
        rot.renormalize();
        Pose6D::from_parts(rot, r_delta * anchor_pose.translation)
    }
}

/// Configuration for [`VisualInertialTracker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VioConfig {
    /// Target number of tracked KLT features distributed across the image grid. Default: `64`.
    pub max_features: usize,
    /// Minimum Shi-Tomasi corner response to accept a new feature. Default: `120.0`.
    pub min_corner_score: f32,
    /// Maximum forward-backward KLT round-trip error (pixels) to keep a track. Default: `1.5`.
    pub max_fb_error_px: f32,
    /// Huber delta (normalized image units) for 3D translation IRLS. Default: `0.015`.
    pub huber_delta_norm: f32,
    /// Minimum successfully tracked features required for a VIO-only tracking state. Default: `6`.
    pub min_tracked_features: usize,
}

impl Default for VioConfig {
    fn default() -> Self {
        Self {
            max_features: 64,
            min_corner_score: 120.0,
            max_fb_error_px: 1.5,
            huber_delta_norm: 0.015,
            min_tracked_features: 6,
        }
    }
}

/// Telemetry returned by [`VisualInertialTracker::process_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VioUpdate {
    /// Updated 6DoF `object -> camera` pose.
    pub pose: Pose6D,
    /// Number of KLT features successfully tracked across this frame pair.
    pub tracked_features: usize,
    /// Estimated inter-frame translation delta `[tx, ty, tz]` in camera frame.
    pub delta_translation: [f32; 3],
}

/// Pure-Rust 6DoF Visual-Inertial Odometry tracker combining 200 Hz IMU attitude tracking with
/// 2-level pyramidal KLT optical flow and IMU-derotated 3D translation estimation.
#[derive(Debug, Clone)]
pub struct VisualInertialTracker {
    config: VioConfig,
    imu: ImuAttitudeTracker,
    pose: Pose6D,
    prev_gray: Vec<u8>,
    prev_half: Vec<u8>,
    curr_half: Vec<u8>,
    width: usize,
    height: usize,
    features: Vec<[f32; 2]>,
    initialized: bool,
}

impl Default for VisualInertialTracker {
    fn default() -> Self {
        Self::new(VioConfig::default())
    }
}

impl VisualInertialTracker {
    /// Creates a new 6DoF VIO tracker with `config`.
    #[must_use]
    pub fn new(config: VioConfig) -> Self {
        Self {
            config,
            imu: ImuAttitudeTracker::default(),
            pose: Pose6D::identity(),
            prev_gray: Vec::new(),
            prev_half: Vec::new(),
            curr_half: Vec::new(),
            width: 0,
            height: 0,
            features: Vec::new(),
            initialized: false,
        }
    }

    /// Resets the tracker and anchors it to an externally solved pose (e.g., from PnP or Edge-ICP).
    pub fn set_pose(&mut self, pose: Pose6D) {
        self.pose = pose;
        self.imu.anchor_now();
    }

    /// Full reset (clears tracked features, previous frame, and IMU state).
    pub fn reset(&mut self) {
        self.imu.reset();
        self.features.clear();
        self.initialized = false;
    }

    /// Feeds raw IMU samples between camera frames (call at 100–200 Hz or in batches).
    pub fn push_imu(&mut self, sample: ImuSample) {
        self.imu.push(sample);
    }

    /// Returns the instantaneous IMU-predicted pose at render rate (60–120 FPS) without waiting
    /// for a new camera frame.
    #[must_use]
    pub fn predict_current_pose(&self) -> Pose6D {
        self.imu.predict_pose(self.pose)
    }

    /// Currently tracked 2D KLT feature coordinates in the latest camera frame.
    #[must_use]
    pub fn tracked_features_2d(&self) -> &[[f32; 2]] {
        &self.features
    }

    /// Estimated upward direction (opposite gravity) in the current camera optical frame.
    #[must_use]
    pub fn up_in_camera(&self) -> [f32; 3] {
        self.imu.up_in_camera()
    }

    /// Processes a new grayscale camera frame (`width × height`) together with accumulated IMU
    /// rotation, tracks sparse features via 2-level pyramidal KLT, solves the IMU-derotated 3D
    /// translation, and updates the 6DoF pose.
    pub fn process_frame(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        intrinsics: &PinholeIntrinsics,
    ) -> VioUpdate {
        if !intrinsics.is_valid() {
            return VioUpdate {
                pose: self.predict_current_pose(),
                tracked_features: 0,
                delta_translation: [0.0; 3],
            };
        }
        let n = width.saturating_mul(height);
        if width < 32 || height < 32 || gray.len() < n {
            return VioUpdate {
                pose: self.predict_current_pose(),
                tracked_features: 0,
                delta_translation: [0.0; 3],
            };
        }

        let (hw, hh) = downsample_2x(gray, width, height, &mut self.curr_half);

        if !self.initialized || self.width != width || self.height != height {
            self.width = width;
            self.height = height;
            self.prev_gray.resize(n, 0);
            self.prev_gray.copy_from_slice(&gray[..n]);
            self.prev_half.resize(hw * hh, 0);
            self.prev_half.copy_from_slice(&self.curr_half[..hw * hh]);
            self.features = detect_corners_grid(
                gray,
                width,
                height,
                self.config.max_features,
                self.config.min_corner_score,
                &[],
            );
            self.imu.anchor_now();
            self.initialized = true;
            return VioUpdate {
                pose: self.pose,
                tracked_features: self.features.len(),
                delta_translation: [0.0; 3],
            };
        }

        // 1. Inter-frame IMU rotation delta (`prev_cam -> curr_cam`).
        let r_delta = self.imu.delta_rotation_since_anchor().inverse();
        self.imu.anchor_now();

        // 2. Track features prev -> curr with 2-level pyramidal KLT + forward-backward check.
        let mut pairs: Vec<([f32; 2], [f32; 2])> = Vec::with_capacity(self.features.len());
        let mut kept: Vec<[f32; 2]> = Vec::with_capacity(self.features.len());
        let fb_sq = self.config.max_fb_error_px * self.config.max_fb_error_px;

        let prev_pyramid = Pyramid {
            fine: &self.prev_gray,
            coarse: &self.prev_half,
            width,
            height,
            coarse_width: hw,
            coarse_height: hh,
        };
        let curr_pyramid = Pyramid {
            fine: gray,
            coarse: &self.curr_half,
            ..prev_pyramid
        };
        for &pt in &self.features {
            // Predict initial KLT position using IMU rotation so fast turns stay inside the patch!
            let ray = intrinsics.unproject(pt);
            let rot_ray = r_delta * Vector3::from(ray);
            let init_guess = intrinsics
                .project([rot_ray.x, rot_ray.y, rot_ray.z])
                .unwrap_or(pt);

            if let Some(curr_pt) = track_klt_pyramid(&prev_pyramid, &curr_pyramid, pt, init_guess)
                && let Some(back_pt) = track_klt_pyramid(&curr_pyramid, &prev_pyramid, curr_pt, pt)
            {
                let err_sq = (back_pt[0] - pt[0]).powi(2) + (back_pt[1] - pt[1]).powi(2);
                if err_sq <= fb_sq {
                    pairs.push((pt, curr_pt));
                    kept.push(curr_pt);
                }
            }
        }

        // 3. Solve IMU-derotated 3D camera translation via Huber-weighted IRLS.
        let z_ref = self.pose.translation.z.abs().max(0.15);
        let delta_t = if pairs.len() >= 6 {
            solve_derotated_translation(
                &pairs,
                r_delta,
                intrinsics,
                z_ref,
                self.config.huber_delta_norm,
            )
        } else {
            Vector3::zeros()
        };

        // 4. Apply full 6DoF update `T_curr = (R_delta, delta_t) * T_prev`.
        let mut new_rot = r_delta * self.pose.rotation;
        new_rot.renormalize();
        let new_trans = r_delta * self.pose.translation + delta_t;
        self.pose = Pose6D::from_parts(new_rot, new_trans);

        // 5. Replenish lost features across empty grid cells and swap pyramid buffers.
        if kept.len() < self.config.max_features * 3 / 4 {
            let extra = detect_corners_grid(
                gray,
                width,
                height,
                self.config.max_features,
                self.config.min_corner_score,
                &kept,
            );
            kept.extend(extra);
        }
        self.features = kept;
        self.prev_gray.copy_from_slice(&gray[..n]);
        self.prev_half.copy_from_slice(&self.curr_half[..hw * hh]);

        VioUpdate {
            pose: self.pose,
            tracked_features: pairs.len(),
            delta_translation: [delta_t.x, delta_t.y, delta_t.z],
        }
    }
}

/// Solves `t = [tx, ty, tz]` from IMU-derotated optical flow pairs using Huber-weighted IRLS:
/// `x1 - x_r = (tx - x1 * tz) / z_ref`, `y1 - y_r = (ty - y1 * tz) / z_ref`.
fn solve_derotated_translation(
    pairs: &[([f32; 2], [f32; 2])],
    r_delta: UnitQuaternion<f32>,
    intrinsics: &PinholeIntrinsics,
    z_ref: f32,
    huber_delta: f32,
) -> Vector3<f32> {
    let mut t = Vector3::<f32>::zeros();
    let inv_z = 1.0 / z_ref.max(0.05);

    for _ in 0..4 {
        let mut h = Matrix3::<f32>::zeros();
        let mut g = Vector3::<f32>::zeros();
        for &(p0, p1) in pairs {
            let r0 = intrinsics.unproject(p0);
            let rr = r_delta * Vector3::from(r0);
            if rr.z <= 1e-4 {
                continue;
            }
            let xr = rr.x / rr.z;
            let yr = rr.y / rr.z;

            let r1 = intrinsics.unproject(p1);
            let x1 = r1[0];
            let y1 = r1[1];

            let bx = x1 - xr;
            let by = y1 - yr;

            let jx = Vector3::new(inv_z, 0.0, -x1 * inv_z);
            let jy = Vector3::new(0.0, inv_z, -y1 * inv_z);

            let rx = jx.dot(&t) - bx;
            let ry = jy.dot(&t) - by;
            let r_mag = (rx * rx + ry * ry).sqrt();
            let w = if r_mag <= huber_delta {
                1.0
            } else {
                huber_delta / r_mag
            };

            h += (jx * jx.transpose() + jy * jy.transpose()) * w;
            g += (jx * rx + jy * ry) * w;
        }
        // Small Tikhonov regularization stabilizes depth (`tz`) when motion is purely lateral.
        h[(0, 0)] += 1e-4;
        h[(1, 1)] += 1e-4;
        h[(2, 2)] += 5e-4;
        let Some(chol) = h.cholesky() else {
            break;
        };
        let step = -chol.solve(&g);
        t += step;
        if step.norm() < 1e-5 {
            break;
        }
    }
    t
}

/// A grayscale image and its 2x downsampled copy, with both sizes.
#[derive(Clone, Copy)]
struct Pyramid<'a> {
    fine: &'a [u8],
    coarse: &'a [u8],
    width: usize,
    height: usize,
    coarse_width: usize,
    coarse_height: usize,
}

/// 2-level pyramidal Lucas–Kanade (KLT) sparse feature tracker (`7 × 7` patch, inverse-compositional).
fn track_klt_pyramid(
    prev: &Pyramid<'_>,
    curr: &Pyramid<'_>,
    pt_prev: [f32; 2],
    init_curr: [f32; 2],
) -> Option<[f32; 2]> {
    let coarse = track_klt_level(
        prev.coarse,
        curr.coarse,
        prev.coarse_width,
        prev.coarse_height,
        [pt_prev[0] * 0.5, pt_prev[1] * 0.5],
        [init_curr[0] * 0.5, init_curr[1] * 0.5],
        6,
    )?;
    track_klt_level(
        prev.fine,
        curr.fine,
        prev.width,
        prev.height,
        pt_prev,
        [coarse[0] * 2.0, coarse[1] * 2.0],
        8,
    )
}

fn track_klt_level(
    prev: &[u8],
    curr: &[u8],
    w: usize,
    h: usize,
    p0: [f32; 2],
    mut p1: [f32; 2],
    max_iters: usize,
) -> Option<[f32; 2]> {
    const R: i32 = 3; // 7x7 patch
    let margin = (R + 2) as f32;
    if p0[0] < margin
        || p0[1] < margin
        || p0[0] >= (w as f32 - margin)
        || p0[1] >= (h as f32 - margin)
    {
        return None;
    }

    // Precompute template patch intensities & spatial gradients in `prev`.
    let mut t_val = [0.0_f32; 49];
    let mut t_gx = [0.0_f32; 49];
    let mut t_gy = [0.0_f32; 49];
    let mut h00 = 0.0_f32;
    let mut h01 = 0.0_f32;
    let mut h11 = 0.0_f32;

    let mut k = 0usize;
    for dy in -R..=R {
        for dx in -R..=R {
            let x = p0[0] + dx as f32;
            let y = p0[1] + dy as f32;
            let v = sample_gray(prev, w, x, y);
            let gx = 0.5 * (sample_gray(prev, w, x + 1.0, y) - sample_gray(prev, w, x - 1.0, y));
            let gy = 0.5 * (sample_gray(prev, w, x, y + 1.0) - sample_gray(prev, w, x, y - 1.0));
            t_val[k] = v;
            t_gx[k] = gx;
            t_gy[k] = gy;
            h00 += gx * gx;
            h01 += gx * gy;
            h11 += gy * gy;
            k += 1;
        }
    }

    let det = h00 * h11 - h01 * h01;
    if det < 1e-2 {
        return None;
    }
    let inv_det = 1.0 / det;

    for _ in 0..max_iters {
        if p1[0] < margin
            || p1[1] < margin
            || p1[0] >= (w as f32 - margin)
            || p1[1] >= (h as f32 - margin)
        {
            return None;
        }
        let mut b0 = 0.0_f32;
        let mut b1 = 0.0_f32;
        let mut idx = 0usize;
        for dy in -R..=R {
            for dx in -R..=R {
                let c = sample_gray(curr, w, p1[0] + dx as f32, p1[1] + dy as f32);
                let err = t_val[idx] - c;
                b0 += t_gx[idx] * err;
                b1 += t_gy[idx] * err;
                idx += 1;
            }
        }
        let du = (h11 * b0 - h01 * b1) * inv_det;
        let dv = (-h01 * b0 + h00 * b1) * inv_det;
        p1[0] += du;
        p1[1] += dv;
        if du * du + dv * dv < 1e-4 {
            break;
        }
    }

    if p1[0] < margin
        || p1[1] < margin
        || p1[0] >= (w as f32 - margin)
        || p1[1] >= (h as f32 - margin)
    {
        return None;
    }
    Some(p1)
}

#[inline]
fn sample_gray(img: &[u8], w: usize, x: f32, y: f32) -> f32 {
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let i = y0 * w + x0;
    let v00 = f32::from(img[i]);
    let v10 = f32::from(img[i + 1]);
    let v01 = f32::from(img[i + w]);
    let v11 = f32::from(img[i + w + 1]);
    let top = v00 + (v10 - v00) * fx;
    let bot = v01 + (v11 - v01) * fx;
    top + (bot - top) * fy
}

/// Grid-bucketed Shi-Tomasi corner detector returning new corners in cells without existing tracks.
fn detect_corners_grid(
    gray: &[u8],
    w: usize,
    h: usize,
    max_total: usize,
    min_score: f32,
    existing: &[[f32; 2]],
) -> Vec<[f32; 2]> {
    const GX: usize = 8;
    const GY: usize = 6;
    if existing.len() >= max_total || w < 24 || h < 24 {
        return Vec::new();
    }

    let mut occupied = [false; GX * GY];
    let cell_w = (w as f32) / (GX as f32);
    let cell_h = (h as f32) / (GY as f32);
    for p in existing {
        let cx = ((p[0] / cell_w) as usize).min(GX - 1);
        let cy = ((p[1] / cell_h) as usize).min(GY - 1);
        occupied[cy * GX + cx] = true;
    }

    let mut best_score = [min_score; GX * GY];
    let mut best_pt: [Option<[f32; 2]>; GX * GY] = [None; GX * GY];

    // Stride-2 scan over interior for fast Shi-Tomasi minimum-eigenvalue response.
    for y in (6..(h - 6)).step_by(2) {
        let cy = ((y as f32 / cell_h) as usize).min(GY - 1);
        for x in (6..(w - 6)).step_by(2) {
            let cx = ((x as f32 / cell_w) as usize).min(GX - 1);
            let cell = cy * GX + cx;
            if occupied[cell] {
                continue;
            }
            let mut sxx = 0.0_f32;
            let mut sxy = 0.0_f32;
            let mut syy = 0.0_f32;
            for dy in -1..=1_i32 {
                let row = (y as i32 + dy) as usize * w;
                for dx in -1..=1_i32 {
                    let px = (x as i32 + dx) as usize;
                    let gx = 0.5 * (f32::from(gray[row + px + 1]) - f32::from(gray[row + px - 1]));
                    let gy = 0.5 * (f32::from(gray[row + w + px]) - f32::from(gray[row - w + px]));
                    sxx += gx * gx;
                    sxy += gx * gy;
                    syy += gy * gy;
                }
            }
            let trace = sxx + syy;
            let diff = sxx - syy;
            let disc = (diff * diff + 4.0 * sxy * sxy).sqrt();
            let lambda_min = 0.5 * (trace - disc);
            if lambda_min > best_score[cell] {
                best_score[cell] = lambda_min;
                best_pt[cell] = Some([x as f32, y as f32]);
            }
        }
    }

    let mut out = Vec::new();
    let limit = max_total.saturating_sub(existing.len());
    for pt in best_pt.into_iter().flatten() {
        if out.len() >= limit {
            break;
        }
        out.push(pt);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optical_flow_rejects_flat_patches_and_tracks_a_shifted_corner() {
        let width = 64_usize;
        let height = 48_usize;
        let blank = vec![128_u8; width * height];
        assert!(
            track_klt_level(&blank, &blank, width, height, [32.0, 24.0], [32.0, 24.0], 1).is_none()
        );
        assert!(
            track_klt_level(&blank, &blank, width, height, [1.0, 1.0], [1.0, 1.0], 1).is_none()
        );

        let mut previous = vec![20_u8; width * height];
        for y in 0..height {
            for x in 0..width {
                previous[y * width + x] = if ((x / 8) + (y / 8)) % 2 == 0 {
                    230
                } else {
                    20
                };
            }
        }
        let mut current = vec![20_u8; width * height];
        for y in 0..height {
            for x in 2..width {
                current[y * width + x] = previous[y * width + x - 2];
            }
        }
        let tracked = track_klt_level(
            &previous,
            &current,
            width,
            height,
            [24.0, 24.0],
            [25.0, 24.0],
            8,
        );
        assert!(tracked.is_some());
    }

    #[test]
    fn translation_solver_and_feature_grid_handle_degenerate_inputs() {
        let camera = PinholeIntrinsics::new(300.0, 300.0, 80.0, 60.0, 160, 120);
        let pairs = [
            ([70.0, 50.0], [72.0, 50.0]),
            ([90.0, 50.0], [92.0, 50.0]),
            ([70.0, 70.0], [72.0, 70.0]),
            ([90.0, 70.0], [92.0, 70.0]),
            ([60.0, 40.0], [62.0, 40.0]),
            ([100.0, 80.0], [102.0, 80.0]),
        ];
        let solved =
            solve_derotated_translation(&pairs, UnitQuaternion::identity(), &camera, 0.6, 0.015);
        assert!(solved.x.is_finite() && solved.x.abs() > 0.0);

        let blank = vec![0_u8; 160 * 120];
        assert!(detect_corners_grid(&blank, 160, 120, 0, 1.0, &[]).is_empty());
        assert!(detect_corners_grid(&blank, 8, 8, 64, 1.0, &[]).is_empty());
        let occupied = [[20.0, 20.0]];
        assert!(detect_corners_grid(&blank, 160, 120, 1, 1.0, &occupied).is_empty());
    }

    #[test]
    fn translation_solver_is_a_huber_m_estimate() {
        // Every current point lies on the principal column (x1 = 0), so only tx is excited and
        // the problem is one-dimensional: ten matches moved 2 px (a = 2 / 300) and one moved
        // 60 px. The Huber M-estimate puts tx where the inliers' pull n (tx - a) balances the
        // outlier's capped pull delta: tx = a + delta / n (z_ref = 1).
        let camera = PinholeIntrinsics::new(300.0, 300.0, 80.0, 60.0, 160, 120);
        let mut pairs: Vec<([f32; 2], [f32; 2])> = (0..10)
            .map(|i| {
                let v = 20.0 + 8.0 * i as f32;
                ([78.0, v], [80.0, v])
            })
            .collect();
        pairs.push(([20.0, 60.0], [80.0, 60.0]));
        let delta = 0.015;
        let t =
            solve_derotated_translation(&pairs, UnitQuaternion::identity(), &camera, 1.0, delta);
        let expected = 2.0 / 300.0 + delta / 10.0;
        assert!((t.x - expected).abs() < 1e-4, "{} vs {expected}", t.x);
        assert!(t.y.abs() < 1e-6 && t.z.abs() < 1e-6, "{t:?}");
    }

    #[test]
    fn depth_regularization_keeps_the_solver_defined_when_no_match_constrains_tz() {
        // All current points sit on the principal point (x1 = y1 = 0), so the data says nothing
        // about tz. The small positive tz regularization keeps the normal matrix positive
        // definite: tx is still solved (2 px at f = 300 and z_ref = 1) and tz stays 0.
        let camera = PinholeIntrinsics::new(300.0, 300.0, 80.0, 60.0, 160, 120);
        let pairs = [([78.0, 60.0], [80.0, 60.0]); 6];
        let t =
            solve_derotated_translation(&pairs, UnitQuaternion::identity(), &camera, 1.0, 0.015);
        assert!((t.x - 2.0 / 300.0).abs() < 1e-5, "{t:?}");
        assert_eq!((t.y, t.z), (0.0, 0.0));
    }

    /// Smooth, anisotropic texture whose gradients are correlated in x and y.
    fn waves(width: usize, height: usize, shift: [f32; 2]) -> Vec<u8> {
        let mut image = vec![0_u8; width * height];
        for y in 0..height {
            for x in 0..width {
                let (u, v) = (x as f32 - shift[0], y as f32 - shift[1]);
                let value =
                    128.0 + 60.0 * (0.3 * u + 0.2 * v).sin() + 40.0 * (0.15 * u - 0.25 * v).sin();
                image[y * width + x] = value.round() as u8;
            }
        }
        image
    }

    #[test]
    fn one_gauss_newton_step_recovers_a_sub_pixel_shift_of_a_smooth_patch() {
        // The patch moves by (0.75, -0.5) px. On a smooth texture with correlated x/y gradients
        // a single inverse-compositional step (central-difference gradients, the full 2 x 2
        // normal matrix including its off-diagonal term) lands within 0.05 px of the truth, and
        // iterating converges to within 0.01 px.
        let (w, h) = (64_usize, 48_usize);
        let prev = waves(w, h, [0.0, 0.0]);
        let curr = waves(w, h, [0.75, -0.5]);
        let truth = [30.75, 23.5];
        for (iterations, tolerance) in [(1, 0.05), (8, 0.01)] {
            let start = [30.0, 24.0];
            let found = track_klt_level(&prev, &curr, w, h, start, start, iterations);
            assert!(
                found.is_some_and(|f| {
                    (f[0] - truth[0]).abs() < tolerance && (f[1] - truth[1]).abs() < tolerance
                }),
                "{iterations}: {found:?}"
            );
        }
    }

    #[test]
    fn bilinear_sampling_is_exact() {
        // 3 x 2 image: rows [0, 100, 40] and [50, 150, 90].
        let img = [0_u8, 100, 40, 50, 150, 90];
        assert_eq!(sample_gray(&img, 3, 0.0, 0.0), 0.0);
        assert_eq!(sample_gray(&img, 3, 0.5, 0.0), 50.0);
        assert_eq!(sample_gray(&img, 3, 0.0, 0.5), 25.0);
        assert_eq!(sample_gray(&img, 3, 0.5, 0.5), 75.0);
        assert_eq!(sample_gray(&img, 3, 1.25, 0.0), 85.0);
    }

    #[test]
    fn a_track_that_converges_into_the_margin_is_refused() {
        // The template starts 2 px inside the 5 px margin limit and the patch really moved 3.5 px
        // towards the border. A single Gauss-Newton step starts inside and lands in the margin,
        // so only the check after the loop can refuse it. Moving 1 px instead stays inside.
        let (w, h) = (64_usize, 48_usize);
        let prev = waves(w, h, [0.0, 0.0]);
        let (right, bottom) = (w as f32 - 7.0, h as f32 - 7.0);
        for (p0, shift) in [
            ([right, 20.0], [1.0, 0.0]),
            ([7.0, 20.0], [-1.0, 0.0]),
            ([20.0, bottom], [0.0, 1.0]),
            ([20.0, 7.0], [0.0, -1.0]),
        ] {
            let kept = track_klt_level(&prev, &waves(w, h, shift), w, h, p0, p0, 1);
            assert!(kept.is_some(), "{p0:?} {shift:?}");
            let far = [shift[0] * 3.5, shift[1] * 3.5];
            let refused = track_klt_level(&prev, &waves(w, h, far), w, h, p0, p0, 1);
            assert_eq!(refused, None, "{p0:?} {far:?}");
        }
    }

    /// Reference for [`detect_corners_grid`]: the Shi-Tomasi minimum eigenvalue of the 3 x 3
    /// structure tensor at every even interior pixel (6 px from the border), best per free cell of
    /// the 8 x 6 grid (first maximum in scan order), cells in row-major order, truncated to the
    /// remaining budget.
    fn corners_reference(
        gray: &[u8],
        w: usize,
        h: usize,
        max_total: usize,
        min_score: f32,
        existing: &[[f32; 2]],
    ) -> Vec<[f32; 2]> {
        let at = |x: usize, y: usize| f32::from(gray[y * w + x]);
        let cell_of = |x: f32, y: f32| {
            let cx = ((x * 8.0 / w as f32) as usize).min(7);
            let cy = ((y * 6.0 / h as f32) as usize).min(5);
            cy * 8 + cx
        };
        let occupied: Vec<usize> = existing.iter().map(|p| cell_of(p[0], p[1])).collect();
        let mut best: Vec<(f32, Option<[f32; 2]>)> = vec![(min_score, None); 48];
        let mut y = 6;
        while y < h - 6 {
            let mut x = 6;
            while x < w - 6 {
                let cell = cell_of(x as f32, y as f32);
                if !occupied.contains(&cell) {
                    let (mut a, mut b, mut c) = (0.0_f32, 0.0_f32, 0.0_f32);
                    for yy in y - 1..=y + 1 {
                        for xx in x - 1..=x + 1 {
                            let gx = 0.5 * (at(xx + 1, yy) - at(xx - 1, yy));
                            let gy = 0.5 * (at(xx, yy + 1) - at(xx, yy - 1));
                            a += gx * gx;
                            b += gx * gy;
                            c += gy * gy;
                        }
                    }
                    let score = 0.5 * ((a + c) - ((a - c) * (a - c) + 4.0 * b * b).sqrt());
                    if score > best[cell].0 {
                        best[cell] = (score, Some([x as f32, y as f32]));
                    }
                }
                x += 2;
            }
            y += 2;
        }
        best.iter()
            .filter_map(|(_, p)| *p)
            .take(max_total.saturating_sub(existing.len()))
            .collect()
    }

    #[test]
    fn corner_grid_matches_a_direct_structure_tensor_reference() {
        // Smooth waves (distinct scores) and a checkerboard (many exactly tied scores, where the
        // first maximum in scan order must win).
        for (w, h, checker) in [
            (160_usize, 120_usize, false),
            (64, 48, false),
            (100, 70, false),
            (160, 120, true),
        ] {
            let image = if checker {
                checkerboard(w, h)
            } else {
                waves(w, h, [0.3, -0.7])
            };
            for (budget, min_score, existing) in [
                (64, 1.0, vec![]),
                (64, 50.0, vec![]),
                (10, 1.0, vec![]),
                (64, 1.0, vec![[w as f32 * 0.4, h as f32 * 0.5], [1.0, 1.0]]),
                // Points on the right and bottom image border belong to the last column / row.
                (
                    64,
                    1.0,
                    vec![[w as f32, h as f32 * 0.5], [w as f32 * 0.5, h as f32]],
                ),
            ] {
                assert_eq!(
                    detect_corners_grid(&image, w, h, budget, min_score, &existing),
                    corners_reference(&image, w, h, budget, min_score, &existing),
                    "{w}x{h} budget {budget} min {min_score} existing {existing:?}"
                );
            }
        }
    }

    #[test]
    fn lateral_regularization_damps_a_heavily_down_weighted_match() {
        // One match moved by one focal length (f = 30 px) with a Huber scale of 1e-4: the first
        // Huber weight is exactly 1e-4, the same size as the lateral regularization, so each IRLS
        // step covers only 1/2, then 2/3, 6/7 and 42/43 of the remaining distance. Four steps end
        // at 1 - 1/1806 = 0.99945 (closed form), on x and on y alike.
        let camera = PinholeIntrinsics::new(30.0, 30.0, 80.0, 60.0, 160, 120);
        let along_x = [([50.0, 60.0], [80.0, 60.0])];
        let along_y = [([80.0, 30.0], [80.0, 60.0])];
        let tx =
            solve_derotated_translation(&along_x, UnitQuaternion::identity(), &camera, 1.0, 1e-4);
        let ty =
            solve_derotated_translation(&along_y, UnitQuaternion::identity(), &camera, 1.0, 1e-4);
        for (moved, other) in [(tx.x, tx.y), (ty.y, ty.x)] {
            assert!(moved > 0.999 && moved < 0.9996, "{tx:?} {ty:?}");
            assert_eq!(other, 0.0);
        }
        assert_eq!((tx.z, ty.z), (0.0, 0.0));
    }

    /// Checkerboard of 8 px squares: strong corners everywhere.
    fn checkerboard(width: usize, height: usize) -> Vec<u8> {
        (0..width * height)
            .map(|i| {
                if ((i % width) / 8 + (i / width) / 8).is_multiple_of(2) {
                    230
                } else {
                    20
                }
            })
            .collect()
    }

    #[test]
    fn optical_flow_needs_a_5_pixel_margin_at_the_start_and_the_end() {
        let (w, h) = (64_usize, 48_usize);
        let image = checkerboard(w, h);
        let track = |p0: [f32; 2], p1: [f32; 2]| track_klt_level(&image, &image, w, h, p0, p1, 8);
        // Identical frames: a start exactly on the 5 px margin stays put and is kept.
        assert_eq!(track([5.0, 20.0], [5.0, 20.0]), Some([5.0, 20.0]));
        assert_eq!(track([20.0, 5.0], [20.0, 5.0]), Some([20.0, 5.0]));
        // A template inside the margin on any one side is refused, even with a good guess.
        assert_eq!(track([4.5, 20.0], [12.0, 20.0]), None);
        assert_eq!(track([20.0, 4.5], [20.0, 12.0]), None);
        assert_eq!(track([w as f32 - 5.0, 20.0], [40.0, 20.0]), None);
        assert_eq!(track([20.0, h as f32 - 5.0], [20.0, 30.0]), None);
        // A template well inside the image whose first guess lies in the margin is refused at
        // once, although a few iterations would bring the guess back to the template position.
        assert_eq!(track([6.0, 22.0], [6.0, 22.0]), Some([6.0, 22.0]));
        assert_eq!(track([6.0, 22.0], [4.0, 22.0]), None);
        let right = w as f32 - 7.0;
        assert_eq!(track([right, 22.0], [right, 22.0]), Some([right, 22.0]));
        assert_eq!(track([right, 22.0], [right + 3.0, 22.0]), None);
        // On a smooth texture a guess 2 px inside the right or bottom margin would be pulled
        // back to the template position within a few iterations; it is refused before that.
        let smooth = waves(w, h, [0.0, 0.0]);
        let track_smooth =
            |p0: [f32; 2], p1: [f32; 2]| track_klt_level(&smooth, &smooth, w, h, p0, p1, 8);
        let (x_edge, y_edge) = (w as f32 - 7.0, h as f32 - 7.0);
        assert!(track_smooth([x_edge, 20.0], [x_edge, 20.0]).is_some());
        assert_eq!(track_smooth([x_edge, 20.0], [x_edge + 4.0, 20.0]), None);
        assert!(track_smooth([20.0, y_edge], [20.0, y_edge]).is_some());
        assert_eq!(track_smooth([20.0, y_edge], [20.0, y_edge + 4.0]), None);
    }

    #[test]
    fn corner_grid_respects_its_size_floor_and_occupied_cells() {
        // Width 24 is the smallest accepted, 23 is refused (height likewise).
        assert!(!detect_corners_grid(&checkerboard(24, 40), 24, 40, 64, 1.0, &[]).is_empty());
        assert!(detect_corners_grid(&checkerboard(23, 40), 23, 40, 64, 1.0, &[]).is_empty());
        assert!(!detect_corners_grid(&checkerboard(40, 24), 40, 24, 64, 1.0, &[]).is_empty());
        assert!(detect_corners_grid(&checkerboard(40, 23), 40, 23, 64, 1.0, &[]).is_empty());

        // 160 x 120 in an 8 x 6 grid of 20 x 20 cells. An existing track at (70, 50) occupies
        // cell (3, 2) only: exactly that cell gets no new corner.
        let image = checkerboard(160, 120);
        let cell = |p: &[f32; 2]| ((p[0] / 20.0) as usize, (p[1] / 20.0) as usize);
        let all: Vec<_> = detect_corners_grid(&image, 160, 120, 64, 1.0, &[])
            .iter()
            .map(cell)
            .collect();
        assert!(all.contains(&(3, 2)) && all.contains(&(0, 2)), "{all:?}");
        let rest: Vec<_> = detect_corners_grid(&image, 160, 120, 64, 1.0, &[[70.0, 50.0]])
            .iter()
            .map(cell)
            .collect();
        let mut expected = all.clone();
        expected.retain(|c| *c != (3, 2));
        assert_eq!(rest, expected);
    }

    #[test]
    fn a_straight_diagonal_edge_is_not_a_corner() {
        // Along a 45 degree step, gx == gy at every pixel, so the structure tensor is singular
        // and its smaller eigenvalue is 0 (up to rounding, far below 0.1): no corner, whatever
        // the edge contrast. Any bias in one gradient component (gy = 0.5 + d instead of 0.5 d)
        // makes the tensor regular with a smaller eigenvalue of about 0.2 on the edge.
        let (w, h) = (64_usize, 48_usize);
        let image: Vec<u8> = (0..w * h)
            .map(|i| if i % w + i / w < 50 { 20 } else { 230 })
            .collect();
        assert!(detect_corners_grid(&image, w, h, 64, 0.1, &[]).is_empty());
    }
}
