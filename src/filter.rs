//! Adaptive SE(3) pose smoothing to eliminate micro-jitter in live AR overlays.

use crate::camera::Pose6D;

/// Adaptive exponential filter on SE(3) (`SLERP` for rotation, `LERP` for translation).
///
/// Uses a low smoothing factor when the pose is nearly stationary (eliminating jitter) and ramps
/// smoothly toward `max_alpha` during fast camera motion (eliminating lag).
#[derive(Debug, Clone, Copy)]
pub struct PoseSmoother {
    current: Option<Pose6D>,
    min_alpha: f32,
    max_alpha: f32,
    motion_scale_trans: f32,
    motion_scale_rot_rad: f32,
}

impl Default for PoseSmoother {
    fn default() -> Self {
        Self::new(0.2, 0.85, 0.015, 0.08)
    }
}

impl PoseSmoother {
    /// Creates a new adaptive SE(3) pose smoother.
    ///
    /// - `min_alpha`: smoothing factor at rest (`0.0..=1.0`, smaller = smoother).
    /// - `max_alpha`: smoothing factor during rapid motion (`min_alpha..=1.0`).
    /// - `motion_scale_trans`: translation delta that reaches `max_alpha` (e.g., `0.015` = 15 mm).
    /// - `motion_scale_rot_rad`: rotation delta in radians that reaches `max_alpha`.
    #[must_use]
    pub fn new(
        min_alpha: f32,
        max_alpha: f32,
        motion_scale_trans: f32,
        motion_scale_rot_rad: f32,
    ) -> Self {
        let lo = min_alpha.clamp(0.01, 1.0);
        let hi = max_alpha.clamp(lo, 1.0);
        Self {
            current: None,
            min_alpha: lo,
            max_alpha: hi,
            motion_scale_trans: motion_scale_trans.max(1e-5),
            motion_scale_rot_rad: motion_scale_rot_rad.max(1e-5),
        }
    }

    /// Resets the filter state (e.g., after tracking is lost and re-initialized).
    pub fn reset(&mut self) {
        self.current = None;
    }

    /// Feeds a new pose measurement and returns the smoothed pose.
    ///
    /// A non-finite measurement is ignored and the last smoothed pose (identity if none) is returned.
    #[must_use]
    pub fn update(&mut self, measured: Pose6D) -> Pose6D {
        // A single NaN would otherwise poison the state forever (every later blend stays NaN):
        // hold the last good pose instead.
        let finite = measured.translation.iter().all(|v| v.is_finite())
            && measured.rotation.coords.iter().all(|v| v.is_finite());
        if !finite {
            return self.current.unwrap_or_else(Pose6D::identity);
        }
        let Some(prev) = self.current else {
            self.current = Some(measured);
            return measured;
        };

        let trans_ratio = prev.translation_error(&measured) / self.motion_scale_trans;
        let rot_ratio = prev.rotation_error_rad(&measured) / self.motion_scale_rot_rad;
        let motion = trans_ratio.max(rot_ratio).clamp(0.0, 1.0);
        let alpha = self.min_alpha + (self.max_alpha - self.min_alpha) * motion;

        let smoothed = Pose6D {
            rotation: prev.rotation.slerp(&measured.rotation, alpha),
            translation: prev.translation.lerp(&measured.translation, alpha),
        };
        self.current = Some(smoothed);
        smoothed
    }

    /// Returns the last smoothed pose, if any.
    #[must_use]
    pub const fn current(&self) -> Option<Pose6D> {
        self.current
    }
}
