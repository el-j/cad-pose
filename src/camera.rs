//! Pinhole camera intrinsics and rigid 6DoF poses in SE(3).

use nalgebra::{Isometry3, Matrix3, SVector, Translation3, UnitQuaternion, Vector3};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Pinhole camera intrinsics in pixel units.
///
/// Uses the standard right-handed optical camera frame:
/// `+X` right, `+Y` down, `+Z` forward into the scene.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct PinholeIntrinsics {
    /// Focal length along X in pixels.
    pub fx: f32,
    /// Focal length along Y in pixels.
    pub fy: f32,
    /// Principal point X coordinate in pixels.
    pub cx: f32,
    /// Principal point Y coordinate in pixels.
    pub cy: f32,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Optional first radial distortion coefficient (`k1`). Zero for undistorted pinhole.
    pub k1: f32,
    /// Optional second radial distortion coefficient (`k2`). Zero for undistorted pinhole.
    pub k2: f32,
}

impl PinholeIntrinsics {
    /// Returns whether the camera model contains usable finite intrinsics.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.fx.is_finite()
            && self.fy.is_finite()
            && self.fx > 0.0
            && self.fy > 0.0
            && self.cx.is_finite()
            && self.cy.is_finite()
            && self.width > 0
            && self.height > 0
            && self.k1.is_finite()
            && self.k2.is_finite()
    }

    /// Creates an undistorted pinhole camera model.
    #[must_use]
    pub const fn new(fx: f32, fy: f32, cx: f32, cy: f32, width: u32, height: u32) -> Self {
        Self {
            fx,
            fy,
            cx,
            cy,
            width,
            height,
            k1: 0.0,
            k2: 0.0,
        }
    }

    /// Creates an undistorted pinhole camera from a vertical field of view in radians.
    #[must_use]
    pub fn from_fov_y(fov_y_rad: f32, width: u32, height: u32) -> Self {
        let fy = (height as f32) / (2.0 * (fov_y_rad * 0.5).tan());
        Self::new(
            fy,
            fy,
            (width as f32) * 0.5,
            (height as f32) * 0.5,
            width,
            height,
        )
    }

    /// Returns a copy of the intrinsics scaled to a new image resolution (e.g., pyramid level).
    #[must_use]
    pub fn scaled(&self, new_width: u32, new_height: u32) -> Self {
        let sx = (new_width as f32) / (self.width.max(1) as f32);
        let sy = (new_height as f32) / (self.height.max(1) as f32);
        Self {
            fx: self.fx * sx,
            fy: self.fy * sy,
            cx: self.cx * sx,
            cy: self.cy * sy,
            width: new_width,
            height: new_height,
            k1: self.k1,
            k2: self.k2,
        }
    }

    /// Projects a 3D point in camera optical coordinates (`+Z` forward) into 2D pixel coordinates.
    ///
    /// Returns `None` if the point lies behind or on the camera plane (`z <= 1e-6`), or if any
    /// coordinate, or the result, is not finite.
    #[must_use]
    pub fn project(&self, p_cam: [f32; 3]) -> Option<[f32; 2]> {
        if !self.is_valid() {
            return None;
        }
        // Written so NaN fails the comparison; also rejects an infinite `z` (which would silently
        // project to the principal point).
        if p_cam[2].is_nan() || p_cam[2] <= 1e-6 || !p_cam.iter().all(|v| v.is_finite()) {
            return None;
        }
        let inv_z = 1.0 / p_cam[2];
        let mut x = p_cam[0] * inv_z;
        let mut y = p_cam[1] * inv_z;
        if self.k1 != 0.0 || self.k2 != 0.0 {
            let r2 = x * x + y * y;
            let radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
            x *= radial;
            y *= radial;
        }
        let uv = [self.fx * x + self.cx, self.fy * y + self.cy];
        (uv[0].is_finite() && uv[1].is_finite()).then_some(uv)
    }

    /// Unprojects a 2D pixel coordinate into an approximately distortion-free normalized
    /// camera-frame ray `[x, y, 1.0]`.
    ///
    /// Nonzero `k1`/`k2` values are inverted with fixed-count Newton iterations. Ambiguous
    /// distortion models can have multiple inverse roots; callers should calibrate coefficients
    /// whose forward mapping is monotonic over the camera field of view. Invalid intrinsics return
    /// a ray containing NaN values rather than a misleading ray through a clamped focal length.
    #[must_use]
    pub fn unproject(&self, uv: [f32; 2]) -> [f32; 3] {
        if !self.is_valid() || !uv.iter().all(|value| value.is_finite()) {
            return [f32::NAN; 3];
        }
        let mut x = (uv[0] - self.cx) / self.fx;
        let mut y = (uv[1] - self.cy) / self.fy;
        let distorted_radius = x.hypot(y);
        if distorted_radius > 1e-9 && (self.k1 != 0.0 || self.k2 != 0.0) {
            let mut radius = distorted_radius;
            for _ in 0..8 {
                let r2 = radius * radius;
                let r4 = r2 * r2;
                let radial = 1.0 + self.k1 * r2 + self.k2 * r4;
                let derivative = radial + 2.0 * r2 * (self.k1 + 2.0 * self.k2 * r2);
                if derivative.abs() < 1e-7 {
                    break;
                }
                radius -= (radius * radial - distorted_radius) / derivative;
            }
            if radius.is_finite() && radius > 0.0 {
                let correction = radius / distorted_radius;
                x *= correction;
                y *= correction;
            }
        }
        [x, y, 1.0]
    }

    /// Derivatives of pixel projection with respect to a left-multiplied SE(3) twist
    /// `[wx, wy, wz, vx, vy, vz]`.
    pub(crate) fn projection_jacobian(&self, p_cam: [f32; 3]) -> Option<[SVector<f32, 6>; 2]> {
        if p_cam[2] <= 1e-6 {
            return None;
        }
        let x = p_cam[0];
        let y = p_cam[1];
        let inv_z = 1.0 / p_cam[2];
        let inv_z2 = inv_z * inv_z;
        let mut du = SVector::<f32, 6>::new(
            -x * y * inv_z2,
            1.0 + x * x * inv_z2,
            -y * inv_z,
            inv_z,
            0.0,
            -x * inv_z2,
        );
        let mut dv = SVector::<f32, 6>::new(
            -(1.0 + y * y * inv_z2),
            x * y * inv_z2,
            x * inv_z,
            0.0,
            inv_z,
            -y * inv_z2,
        );

        if self.k1 != 0.0 || self.k2 != 0.0 {
            let xn = x * inv_z;
            let yn = y * inv_z;
            let r2 = xn * xn + yn * yn;
            let radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
            let common = 2.0 * (self.k1 + 2.0 * self.k2 * r2);
            let d_xd_d_xn = radial + common * xn * xn;
            let cross = common * xn * yn;
            let d_yd_d_yn = radial + common * yn * yn;
            let undistorted_du = du;
            let undistorted_dv = dv;
            du = undistorted_du * d_xd_d_xn + undistorted_dv * cross;
            dv = undistorted_du * cross + undistorted_dv * d_yd_d_yn;
        }

        Some([du * self.fx, dv * self.fy])
    }
}

/// Rigid 6DoF object-to-camera transformation (`SE(3)`).
///
/// Maps points from object space to camera optical space: `p_cam = R * p_obj + t`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Pose6D {
    /// Unit quaternion rotation from object space to camera optical space.
    pub rotation: UnitQuaternion<f32>,
    /// Translation vector in camera optical space.
    pub translation: Vector3<f32>,
}

impl Default for Pose6D {
    fn default() -> Self {
        Self::identity()
    }
}

impl Pose6D {
    /// Identity pose (no rotation, zero translation).
    #[must_use]
    pub fn identity() -> Self {
        Self {
            rotation: UnitQuaternion::identity(),
            translation: Vector3::zeros(),
        }
    }

    /// Constructs a pose from a unit quaternion and translation vector.
    #[must_use]
    pub const fn from_parts(rotation: UnitQuaternion<f32>, translation: Vector3<f32>) -> Self {
        Self {
            rotation,
            translation,
        }
    }

    /// Constructs a pose from a 3×3 rotation matrix and translation array.
    #[must_use]
    pub fn from_matrix_translation(rot: Matrix3<f32>, translation: [f32; 3]) -> Self {
        let rotation = UnitQuaternion::from_matrix(&rot);
        Self {
            rotation,
            translation: Vector3::from(translation),
        }
    }

    /// Converts to a `nalgebra::Isometry3<f32>`.
    #[must_use]
    pub fn to_isometry(&self) -> Isometry3<f32> {
        Isometry3::from_parts(Translation3::from(self.translation), self.rotation)
    }

    /// Constructs from a `nalgebra::Isometry3<f32>`.
    #[must_use]
    pub fn from_isometry(iso: Isometry3<f32>) -> Self {
        Self {
            rotation: iso.rotation,
            translation: iso.translation.vector,
        }
    }

    /// Transforms a 3D point from object space to camera space.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, p: [f32; 3]) -> [f32; 3] {
        let v = self.rotation * Vector3::from(p) + self.translation;
        [v.x, v.y, v.z]
    }

    /// Rotates a 3D direction/normal vector from object space to camera space.
    #[inline]
    #[must_use]
    pub fn transform_vector(&self, v: [f32; 3]) -> [f32; 3] {
        let r = self.rotation * Vector3::from(v);
        [r.x, r.y, r.z]
    }

    /// Returns the inverse transformation (`camera -> object`).
    #[must_use]
    pub fn inverse(&self) -> Self {
        let inv_r = self.rotation.inverse();
        let inv_t = -(inv_r * self.translation);
        Self {
            rotation: inv_r,
            translation: inv_t,
        }
    }

    /// Camera origin expressed in object coordinates (`-R^T * t`).
    #[must_use]
    pub fn camera_origin_in_object(&self) -> [f32; 3] {
        let o = -(self.rotation.inverse() * self.translation);
        [o.x, o.y, o.z]
    }

    /// Composes `self * other`.
    #[must_use]
    pub fn compose(&self, other: &Self) -> Self {
        Self {
            rotation: self.rotation * other.rotation,
            translation: self.rotation * other.translation + self.translation,
        }
    }

    /// Applies a left-multiplied incremental twist `xi = [wx, wy, wz, vx, vy, vz]` in camera space:
    /// `T_new = exp(xi^) * T`.
    #[must_use]
    pub fn apply_left_twist(&self, xi: &SVector<f32, 6>) -> Self {
        let w = Vector3::new(xi[0], xi[1], xi[2]);
        let v = Vector3::new(xi[3], xi[4], xi[5]);
        let delta_r = UnitQuaternion::from_scaled_axis(w);
        let delta_t = v;
        let mut rotation = delta_r * self.rotation;
        rotation.renormalize();
        Self {
            rotation,
            translation: delta_r * self.translation + delta_t,
        }
    }

    /// Euclidean translation error between `self` and `other`.
    #[must_use]
    pub fn translation_error(&self, other: &Self) -> f32 {
        (self.translation - other.translation).norm()
    }

    /// Geodesic angular error in radians between `self` and `other`.
    #[must_use]
    pub fn rotation_error_rad(&self, other: &Self) -> f32 {
        self.rotation.angle_to(&other.rotation)
    }

    /// Converts to a `glam::Mat4` (column-major 4×4 rigid transform).
    #[cfg(feature = "glam")]
    #[must_use]
    pub fn to_glam_mat4(&self) -> glam::Mat4 {
        let q = self.rotation.coords;
        let gq = glam::Quat::from_xyzw(q.x, q.y, q.z, q.w);
        let gt = glam::Vec3::new(self.translation.x, self.translation.y, self.translation.z);
        glam::Mat4::from_rotation_translation(gq, gt)
    }

    /// Constructs a `Pose6D` from a rigid `glam::Mat4` (extracting rotation and translation).
    #[cfg(feature = "glam")]
    #[must_use]
    pub fn from_glam_mat4(mat: glam::Mat4) -> Self {
        let (_scale, gq, gt) = mat.to_scale_rotation_translation();
        let q = UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(gq.w, gq.x, gq.y, gq.z));
        Self {
            rotation: q,
            translation: Vector3::new(gt.x, gt.y, gt.z),
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used)]

    use super::{PinholeIntrinsics, Pose6D};
    use nalgebra::SVector;

    #[test]
    fn projection_jacobian_matches_finite_difference_for_every_distortion_mix() {
        let points = [
            [0.23, -0.17, 1.8],
            [-0.4, 0.3, 0.9],
            [0.0, 0.55, 1.2],
            [0.6, 0.0, 2.5],
            [-0.15, -0.45, 0.7],
            [0.05, 0.02, 0.4],
        ];
        for (k1, k2) in [
            (0.0, 0.0),
            (0.04, 0.006),
            (0.08, 0.0),
            (0.0, 0.03),
            (-0.06, 0.01),
        ] {
            let mut camera = PinholeIntrinsics::new(520.0, 460.0, 301.0, 219.0, 640, 480);
            camera.k1 = k1;
            camera.k2 = k2;
            for point in points {
                let jacobian = camera
                    .projection_jacobian(point)
                    .expect("point should be in front of the camera");
                // Large enough that f32 rounding of pixel values (~3e-5) is negligible.
                let epsilon = 2e-3;
                for column in 0..6 {
                    let mut positive = SVector::<f32, 6>::zeros();
                    let mut negative = SVector::<f32, 6>::zeros();
                    positive[column] = epsilon;
                    negative[column] = -epsilon;
                    let positive_pose = Pose6D::identity().apply_left_twist(&positive);
                    let negative_pose = Pose6D::identity().apply_left_twist(&negative);
                    let positive_uv = camera
                        .project(positive_pose.transform_point(point))
                        .expect("positive perturbation stays visible");
                    let negative_uv = camera
                        .project(negative_pose.transform_point(point))
                        .expect("negative perturbation stays visible");
                    for row in 0..2 {
                        let numerical = (positive_uv[row] - negative_uv[row]) / (2.0 * epsilon);
                        let tolerance = 0.05 + jacobian[row][column].abs() * 0.01;
                        assert!(
                            (numerical - jacobian[row][column]).abs() < tolerance,
                            "k=({k1},{k2}) point={point:?} row={row} column={column} \
                             numerical={numerical} analytical={}",
                            jacobian[row][column]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn projection_jacobian_requires_positive_depth() {
        let camera = PinholeIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
        assert!(camera.projection_jacobian([0.0, 0.0, 0.0]).is_none());
        assert!(camera.projection_jacobian([0.0, 0.0, 1.0e-6]).is_none());
        assert!(camera.projection_jacobian([0.0, 0.0, -1.0]).is_none());
        assert!(camera.projection_jacobian([0.0, 0.0, 2.0e-6]).is_some());
        // On the optical axis the translation block is just the focal length over depth.
        let jacobian = camera
            .projection_jacobian([0.0, 0.0, 2.0])
            .expect("in front");
        assert_eq!(jacobian[0][3], 250.0);
        assert_eq!(jacobian[1][4], 250.0);
        assert_eq!(jacobian[0][4], 0.0);
        assert_eq!(jacobian[1][3], 0.0);
        assert_eq!(jacobian[0][5], 0.0);
        // Anisotropic focal lengths scale each row independently.
        let wide = PinholeIntrinsics::new(500.0, 250.0, 320.0, 240.0, 640, 480);
        let jacobian = wide.projection_jacobian([0.0, 0.0, 2.0]).expect("in front");
        assert_eq!((jacobian[0][3], jacobian[1][4]), (250.0, 125.0));
    }
}
