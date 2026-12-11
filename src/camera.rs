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
    /// Returns `None` if the point lies behind or on the camera plane (`z <= 1e-6`).
    #[must_use]
    pub fn project(&self, p_cam: [f32; 3]) -> Option<[f32; 2]> {
        if p_cam[2] <= 1e-6 {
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
        Some([self.fx * x + self.cx, self.fy * y + self.cy])
    }

    /// Unprojects a 2D pixel coordinate into a normalized camera-frame ray `[x, y, 1.0]`.
    #[must_use]
    pub fn unproject(&self, uv: [f32; 2]) -> [f32; 3] {
        let x = (uv[0] - self.cx) / self.fx.max(1e-6);
        let y = (uv[1] - self.cy) / self.fy.max(1e-6);
        [x, y, 1.0]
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
