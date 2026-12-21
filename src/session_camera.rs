//! Camera snapshot and rendering-matrix helpers.

use crate::camera::{PinholeIntrinsics, Pose6D};

use super::{TrackingFailureReason, TrackingState};

/// Immutable snapshot of the camera pose, intrinsics, and tracking diagnostics for one frame,
/// mirroring ARCore's `Camera`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArCamera {
    pub(crate) object_to_camera: Pose6D,
    pub(crate) intrinsics: PinholeIntrinsics,
    pub(crate) tracking_state: TrackingState,
    pub(crate) failure_reason: TrackingFailureReason,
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
