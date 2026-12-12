//! Public pose smoother lifecycle and adaptation tests.

use cad_pose::{Pose6D, PoseSmoother};
use nalgebra::{UnitQuaternion, Vector3};

#[test]
fn smoother_is_stationary_at_first_sample_then_adapts_to_motion_and_resets() {
    let mut smoother = PoseSmoother::new(-1.0, 0.8, 0.0, 0.0);
    let first = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 0.5));
    assert_eq!(smoother.current(), None);
    assert_eq!(smoother.update(first), first);
    assert_eq!(smoother.current(), Some(first));

    let moving = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.0, 0.2, 0.0),
        Vector3::new(0.2, 0.0, 0.5),
    );
    let smoothed = smoother.update(moving);
    assert!(smoothed.translation_error(&moving) < moving.translation_error(&first));
    smoother.reset();
    assert_eq!(smoother.current(), None);
}

#[test]
fn default_smoother_does_not_cross_large_rotation_jump() {
    let mut smoother = PoseSmoother::default();
    let first = Pose6D::identity();
    let _ = smoother.update(first);
    let second = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(std::f32::consts::PI * 0.75, 0.0, 0.0),
        Vector3::new(0.0, 0.0, 1.0),
    );
    let result = smoother.update(second);
    assert!(result.rotation_error_rad(&first) > 0.0);
    assert!(result.rotation_error_rad(&second) > 0.0);
}
