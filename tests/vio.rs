//! Public IMU and visual-inertial tracker lifecycle tests.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{
    ImuAttitudeTracker, ImuSample, PinholeIntrinsics, Pose6D, VioConfig, VisualInertialTracker,
};
use nalgebra::{UnitQuaternion, Vector3};

#[test]
fn imu_tracker_handles_first_nonmonotonic_and_bad_gravity_samples() {
    let mut imu = ImuAttitudeTracker::default();
    imu.push(ImuSample {
        timestamp_ns: 10,
        gyro_rad_s: [0.0, 0.1, 0.0],
        accel_m_s2: [0.0, -9.81, 0.0],
    });
    imu.push(ImuSample {
        timestamp_ns: 10,
        gyro_rad_s: [2.0, 2.0, 2.0],
        accel_m_s2: [0.0; 3],
    });
    imu.push(ImuSample {
        timestamp_ns: 1_000_000_010,
        gyro_rad_s: [0.0, 0.1, 0.0],
        accel_m_s2: [0.0, 0.1, 0.0],
    });
    assert!(
        imu.delta_rotation_since_anchor()
            .angle_to(&UnitQuaternion::identity())
            > 0.0
    );
    assert!(imu.up_in_camera().iter().all(|value| value.is_finite()));

    let anchor = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 1.0));
    imu.anchor_now();
    let predicted = imu.predict_pose(anchor);
    assert!(predicted.translation_error(&anchor) < 1e-5);
    imu.reset();
    assert!(
        imu.delta_rotation_since_anchor()
            .angle_to(&UnitQuaternion::identity())
            < 1e-5
    );
    imu.push(ImuSample {
        timestamp_ns: 2_000_000_000,
        gyro_rad_s: [0.0, 0.2, 0.0],
        accel_m_s2: [-9.81, 0.0, 0.0],
    });
    imu.push(ImuSample {
        timestamp_ns: 3_000_000_000,
        gyro_rad_s: [0.0; 3],
        accel_m_s2: [0.0, -9.81, 0.0],
    });
    assert!(imu.up_in_camera().iter().all(|value| value.is_finite()));
}

#[test]
fn visual_tracker_rejects_invalid_frames_initializes_and_resets() {
    let camera = PinholeIntrinsics::new(300.0, 300.0, 80.0, 60.0, 160, 120);
    let mut tracker = VisualInertialTracker::new(VioConfig {
        max_features: 32,
        ..VioConfig::default()
    });
    let invalid = tracker.process_frame(&[0_u8; 4], 8, 8, &camera);
    assert_eq!(invalid.tracked_features, 0);
    assert_eq!(invalid.delta_translation, [0.0; 3]);

    let mut frame = vec![40_u8; 160 * 120];
    for y in 8..112 {
        for x in 8..152 {
            frame[y * 160 + x] = if ((x / 8) + (y / 8)) % 2 == 0 {
                230
            } else {
                20
            };
        }
    }
    let first = tracker.process_frame(&frame, 160, 120, &camera);
    assert!(first.tracked_features > 0);
    assert!(!tracker.tracked_features_2d().is_empty());
    assert!(tracker.up_in_camera().iter().all(|value| value.is_finite()));

    tracker.set_pose(Pose6D::from_parts(
        UnitQuaternion::identity(),
        Vector3::new(0.01, 0.0, 0.8),
    ));
    let _ = tracker.process_frame(&frame, 160, 120, &camera);
    tracker.reset();
    assert!(tracker.tracked_features_2d().is_empty());
    let invalid_after_reset = tracker.process_frame(&[0_u8; 3], 160, 120, &camera);
    assert_eq!(invalid_after_reset.tracked_features, 0);
}

#[test]
fn default_visual_tracker_is_available_and_imu_samples_are_accepted() {
    let mut tracker = VisualInertialTracker::default();
    tracker.push_imu(ImuSample {
        timestamp_ns: 0,
        gyro_rad_s: [0.0; 3],
        accel_m_s2: [0.0, -9.81, 0.0],
    });
    assert_eq!(tracker.predict_current_pose(), Pose6D::identity());
}
