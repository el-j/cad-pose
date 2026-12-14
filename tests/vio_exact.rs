//! Exact-value tests for the visual-inertial tracker.
//!
//! IMU integration is checked against closed-form rotations, and the optical-flow path is fed a
//! synthetic texture translated by a known sub-pixel amount so tracked positions and the solved
//! translation can be compared with the ground truth.
#![allow(clippy::unwrap_used, clippy::float_cmp)]

use cad_pose::{
    ImuAttitudeTracker, ImuSample, PinholeIntrinsics, Pose6D, VioConfig, VisualInertialTracker,
};
use nalgebra::{UnitQuaternion, Vector3};

const MS: u64 = 1_000_000;

fn sample(t_ms: u64, gyro: [f32; 3], accel: [f32; 3]) -> ImuSample {
    ImuSample {
        timestamp_ns: t_ms * MS,
        gyro_rad_s: gyro,
        accel_m_s2: accel,
    }
}

/// Feeds `steps` samples 5 ms apart after a first, timestamp-only sample.
fn spin(tracker: &mut ImuAttitudeTracker, steps: u64, gyro: [f32; 3], accel: [f32; 3]) {
    for i in 0..=steps {
        tracker.push(sample(i * 5, gyro, accel));
    }
}

#[test]
fn gyroscope_integration_matches_the_closed_form_rotation() {
    let mut imu = ImuAttitudeTracker::default();
    // Acceleration of zero is outside the gravity gate, so this is pure gyro integration.
    spin(&mut imu, 100, [0.0, 0.0, 1.0], [0.0; 3]);
    let q = imu.delta_rotation_since_anchor();
    // 100 steps of 5 ms at 1 rad/s = 0.5 rad about +Z (the very first sample only starts the clock).
    assert!((q.angle() - 0.5).abs() < 1e-4, "{}", q.angle());
    let axis = q.axis().unwrap();
    assert!((axis.z - 1.0).abs() < 1e-5);

    imu.anchor_now();
    assert!(imu.delta_rotation_since_anchor().angle() < 1e-6);
    for i in 101..=150 {
        imu.push(sample(i * 5, [1.0, 0.0, 0.0], [0.0; 3]));
    }
    let q = imu.delta_rotation_since_anchor();
    assert!((q.angle() - 0.25).abs() < 1e-4, "{}", q.angle());
    assert!((q.axis().unwrap().x - 1.0).abs() < 1e-4);

    // reset() returns to the identity and forgets the clock, so the next sample only restarts it.
    imu.reset();
    assert!(imu.delta_rotation_since_anchor().angle() < 1e-7);
    imu.push(sample(10_000, [0.0, 5.0, 0.0], [0.0; 3]));
    imu.push(sample(10_005, [0.0, 5.0, 0.0], [0.0; 3]));
    assert!((imu.delta_rotation_since_anchor().angle() - 0.025).abs() < 1e-5);
}

#[test]
fn imu_ignores_stale_timestamps_clamps_gaps_and_skips_non_finite_samples() {
    let mut imu = ImuAttitudeTracker::default();
    imu.push(sample(1000, [0.0, 0.0, 1.0], [0.0; 3]));
    imu.push(sample(1010, [0.0, 0.0, 1.0], [0.0; 3]));
    let after_one = imu.delta_rotation_since_anchor().angle();
    assert!((after_one - 0.01).abs() < 1e-6);
    // Same or earlier timestamps change nothing.
    imu.push(sample(1010, [0.0, 0.0, 9.0], [0.0; 3]));
    imu.push(sample(900, [0.0, 0.0, 9.0], [0.0; 3]));
    assert_eq!(imu.delta_rotation_since_anchor().angle(), after_one);
    // A one-second gap integrates at most 0.1 s.
    imu.push(sample(2010, [0.0, 0.0, 1.0], [0.0; 3]));
    assert!((imu.delta_rotation_since_anchor().angle() - (after_one + 0.1)).abs() < 1e-5);
    // Non-finite samples are skipped but still advance the clock.
    let before = imu.delta_rotation_since_anchor();
    imu.push(sample(2020, [f32::NAN, 0.0, 0.0], [0.0; 3]));
    imu.push(sample(2030, [0.0, 0.0, 0.0], [f32::INFINITY, 0.0, 0.0]));
    assert_eq!(imu.delta_rotation_since_anchor(), before);
    imu.push(sample(2040, [0.0, 0.0, 1.0], [0.0; 3]));
    assert!((imu.delta_rotation_since_anchor().angle() - (before.angle() + 0.01)).abs() < 1e-5);
}

/// Angle between "camera up" implied by the tracker and the direction `[0, -1, 0]`.
fn tilt_error(imu: &ImuAttitudeTracker, accel_dir: Vector3<f32>) -> f32 {
    // `up_in_camera` is world-up seen from the camera; accel (reaction to gravity) must align.
    let up = Vector3::from(imu.up_in_camera());
    up.angle(&accel_dir)
}

#[test]
fn gravity_correction_pulls_a_fixed_fraction_of_the_tilt_and_only_near_one_g() {
    let theta = 0.3_f32;
    let direction = Vector3::new(theta.sin(), -theta.cos(), 0.0);
    let run = |magnitude: f32| {
        let mut imu = ImuAttitudeTracker::default();
        imu.push(sample(0, [0.0; 3], [0.0; 3]));
        imu.push(sample(5, [0.0; 3], (direction * magnitude).into()));
        tilt_error(&imu, direction)
    };
    // Inside the 7.5..=12.5 m/s^2 gate the tilt shrinks by exactly 2 %; outside it is untouched.
    let corrected = run(9.81);
    assert!((corrected - theta * 0.98).abs() < 2e-3, "{corrected}");
    assert!((run(7.6) - theta * 0.98).abs() < 2e-3);
    assert!((run(12.4) - theta * 0.98).abs() < 2e-3);
    assert!((run(7.3) - theta).abs() < 2e-3, "below the gate");
    assert!((run(12.7) - theta).abs() < 2e-3, "above the gate");
    assert!((run(0.0) - theta).abs() < 2e-3, "free fall");

    // Repeated samples keep converging, geometrically.
    let mut imu = ImuAttitudeTracker::default();
    imu.push(sample(0, [0.0; 3], [0.0; 3]));
    let mut previous = theta;
    for i in 1..=200 {
        imu.push(sample(i * 5, [0.0; 3], (direction * 9.81).into()));
        let now = tilt_error(&imu, direction);
        assert!(now <= previous + 1e-6);
        previous = now;
    }
    assert!(previous < theta * 0.98_f32.powi(200) + 5e-3, "{previous}");
    assert!(previous < 0.01);
}

#[test]
fn up_in_camera_follows_the_orientation() {
    let imu = ImuAttitudeTracker::default();
    let up = imu.up_in_camera();
    assert!((up[0]).abs() < 1e-6 && (up[1] + 1.0).abs() < 1e-6 && (up[2]).abs() < 1e-6);
    // Rolled by 90 degrees about +Z (no gravity gate): "up" moves from -Y to the camera X axis.
    let mut imu = ImuAttitudeTracker::default();
    spin(&mut imu, 314, [0.0, 0.0, 1.0], [0.0; 3]);
    let angle: f32 = 314.0 * 0.005;
    let up = imu.up_in_camera();
    // Rotating the camera by +angle about Z carries world-up to (-sin, -cos, 0) in camera axes.
    assert!((up[0] + angle.sin()).abs() < 2e-3, "{up:?}");
    assert!((up[1] + angle.cos()).abs() < 2e-3, "{up:?}");
    assert!(up[2].abs() < 1e-5);
    let norm = (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt();
    assert!((norm - 1.0).abs() < 1e-5);
}

#[test]
fn predicted_pose_counter_rotates_the_object_by_the_camera_motion() {
    let mut tracker = VisualInertialTracker::default();
    let anchor = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3),
        Vector3::new(0.1, -0.05, 1.0),
    );
    tracker.set_pose(anchor);
    assert_eq!(tracker.predict_current_pose(), anchor);
    // The camera turns +0.5 rad about Z: the object seen from it turns by -0.5 rad.
    for i in 0..=100 {
        tracker.push_imu(sample(i * 5, [0.0, 0.0, 1.0], [0.0; 3]));
    }
    let predicted = tracker.predict_current_pose();
    let expected_rotation =
        UnitQuaternion::from_axis_angle(&Vector3::z_axis(), -0.5) * anchor.rotation;
    assert!(predicted.rotation.angle_to(&expected_rotation) < 1e-3);
    let expected_translation =
        UnitQuaternion::from_axis_angle(&Vector3::z_axis(), -0.5) * anchor.translation;
    assert!((predicted.translation - expected_translation).norm() < 1e-3);
    // Distance from the camera origin is preserved by a pure rotation.
    assert!((predicted.translation.norm() - anchor.translation.norm()).abs() < 1e-5);

    // set_pose re-anchors: the motion so far is now baked into the reference.
    tracker.set_pose(predicted);
    assert!(tracker.predict_current_pose().translation_error(&predicted) < 1e-5);
    assert!(
        tracker
            .predict_current_pose()
            .rotation_error_rad(&predicted)
            < 1e-4
    );
    tracker.reset();
    assert!(tracker.tracked_features_2d().is_empty());
    let up = tracker.up_in_camera();
    assert!((up[1] + 1.0).abs() < 1e-6);
    assert!(up[0].abs() < 1e-6 && up[2].abs() < 1e-6, "{up:?}");
}

const W: usize = 160;
const H: usize = 120;

/// Smooth value-noise texture, defined everywhere so it can be sampled at sub-pixel shifts.
fn texture(x: f32, y: f32) -> u8 {
    let lattice = |ix: i32, iy: i32| -> f32 {
        let mut h = (ix as u32).wrapping_mul(0x9E37_79B1) ^ (iy as u32).wrapping_mul(0x85EB_CA6B);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 12;
        (h % 256) as f32
    };
    let cell = 6.0;
    let (gx, gy) = (x / cell, y / cell);
    let (ix, iy) = (gx.floor() as i32, gy.floor() as i32);
    let (fx, fy) = (gx - ix as f32, gy - iy as f32);
    let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (smooth(fx), smooth(fy));
    let top = lattice(ix, iy) * (1.0 - sx) + lattice(ix + 1, iy) * sx;
    let bottom = lattice(ix, iy + 1) * (1.0 - sx) + lattice(ix + 1, iy + 1) * sx;
    (top * (1.0 - sy) + bottom * sy).clamp(0.0, 255.0) as u8
}

fn frame(shift: [f32; 2]) -> Vec<u8> {
    let mut image = vec![0_u8; W * H];
    for y in 0..H {
        for x in 0..W {
            image[y * W + x] = texture(x as f32 - shift[0], y as f32 - shift[1]);
        }
    }
    image
}

fn camera() -> PinholeIntrinsics {
    PinholeIntrinsics::new(200.0, 200.0, 80.0, 60.0, W as u32, H as u32)
}

fn tracker_at(z: f32) -> VisualInertialTracker {
    let mut tracker = VisualInertialTracker::new(VioConfig {
        min_corner_score: 20.0,
        ..VioConfig::default()
    });
    tracker.set_pose(Pose6D::from_parts(
        UnitQuaternion::identity(),
        Vector3::new(0.0, 0.0, z),
    ));
    tracker
}

#[test]
fn optical_flow_recovers_the_known_translation_of_the_scene() {
    let camera = camera();
    let mut tracker = tracker_at(1.0);
    let first = tracker.process_frame(&frame([0.0, 0.0]), W, H, &camera);
    assert!(first.tracked_features >= 20, "{}", first.tracked_features);
    assert_eq!(first.delta_translation, [0.0; 3]);
    assert_eq!(first.pose, tracker.predict_current_pose());
    let before: Vec<[f32; 2]> = tracker.tracked_features_2d().to_vec();

    // The scene moves 3.0 px right and 1.5 px down.
    let second = tracker.process_frame(&frame([3.0, 1.5]), W, H, &camera);
    assert!(second.tracked_features >= 20, "{}", second.tracked_features);
    // Each surviving feature moved by the same amount.
    let after = tracker.tracked_features_2d();
    let mut matched = 0;
    for old in &before {
        let expected = [old[0] + 3.0, old[1] + 1.5];
        if after
            .iter()
            .any(|p| (p[0] - expected[0]).hypot(p[1] - expected[1]) < 0.3)
        {
            matched += 1;
        }
    }
    assert!(
        matched >= second.tracked_features.min(before.len()) * 3 / 4,
        "{matched}"
    );

    // x1 - x_r = (tx - x1 * tz) / z_ref, so a uniform shift of dx px means tx = dx / fx * z_ref.
    let [tx, ty, tz] = second.delta_translation;
    assert!((tx - 3.0 / 200.0).abs() < 0.0025, "tx {tx}");
    assert!((ty - 1.5 / 200.0).abs() < 0.0025, "ty {ty}");
    assert!(tz.abs() < 0.02, "tz {tz}");
    // The update is applied to the pose: translation moved by exactly the reported delta.
    assert!((second.pose.translation.x - tx).abs() < 1e-6);
    assert!((second.pose.translation.y - ty).abs() < 1e-6);
    assert!((second.pose.translation.z - (1.0 + tz)).abs() < 1e-6);

    // Depth scaling: the same pixel shift at 2 m means twice the metric translation.
    let mut far = tracker_at(2.0);
    far.process_frame(&frame([0.0, 0.0]), W, H, &camera);
    let moved = far.process_frame(&frame([3.0, 1.5]), W, H, &camera);
    assert!(
        (moved.delta_translation[0] - 2.0 * 3.0 / 200.0).abs() < 0.004,
        "{:?}",
        moved.delta_translation
    );
    // Depth below 0.15 m is clamped to 0.15 m so the solver never blows up near the camera.
    let mut near = tracker_at(0.01);
    near.process_frame(&frame([0.0, 0.0]), W, H, &camera);
    let moved = near.process_frame(&frame([3.0, 1.5]), W, H, &camera);
    assert!(
        (moved.delta_translation[0] - 0.15 * 3.0 / 200.0).abs() < 0.0015,
        "{:?}",
        moved.delta_translation
    );
}

#[test]
fn imu_rotation_between_frames_is_removed_before_solving_translation() {
    let camera = camera();
    let mut tracker = tracker_at(1.0);
    tracker.process_frame(&frame([0.0, 0.0]), W, H, &camera);
    // A pure camera yaw of 0.02 rad about +Y shifts the scene by about -f * 0.02 = -4 px in x.
    for i in 0..=4 {
        tracker.push_imu(sample(i * 5, [0.0, 1.0, 0.0], [0.0; 3]));
    }
    // 4 intervals of 5 ms at 1 rad/s = 0.02 rad.
    let update = tracker.process_frame(&frame([-4.0, 0.0]), W, H, &camera);
    assert!(update.tracked_features >= 15, "{}", update.tracked_features);
    // The rotation explains the flow, so almost no translation is left over.
    assert!(
        update.delta_translation[0].abs() < 0.004,
        "{:?}",
        update.delta_translation
    );
    assert!(update.delta_translation[1].abs() < 0.004);
    let angle = update.pose.rotation.angle();
    assert!((angle - 0.02).abs() < 2e-3, "{angle}");
}

#[test]
fn frames_that_cannot_be_used_leave_the_tracker_in_a_defined_state() {
    let camera = camera();
    let mut tracker = tracker_at(1.0);
    let expected = tracker.predict_current_pose();
    for (gray, w, h) in [
        (vec![0_u8; 31 * 40], 31, 40),
        (vec![0_u8; 40 * 31], 40, 31),
        (vec![0_u8; 10], W, H),
        (vec![], 0, 0),
    ] {
        let update = tracker.process_frame(&gray, w, h, &camera);
        assert_eq!(update.tracked_features, 0);
        assert_eq!(update.delta_translation, [0.0; 3]);
        assert_eq!(update.pose, expected);
    }
    let invalid = PinholeIntrinsics::new(0.0, 200.0, 80.0, 60.0, W as u32, H as u32);
    let update = tracker.process_frame(&frame([0.0, 0.0]), W, H, &invalid);
    assert_eq!(
        (update.tracked_features, update.delta_translation),
        (0, [0.0; 3])
    );
    assert!(
        tracker.tracked_features_2d().is_empty(),
        "nothing was initialized"
    );

    // Flat images have no corners; the tracker stays initialized but empty.
    let flat = vec![128_u8; W * H];
    let update = tracker.process_frame(&flat, W, H, &camera);
    assert_eq!(update.tracked_features, 0);
    let update = tracker.process_frame(&flat, W, H, &camera);
    assert_eq!(update.tracked_features, 0);
    assert_eq!(update.delta_translation, [0.0; 3]);

    // A resolution change restarts tracking instead of mixing frame sizes.
    let mut tracker = tracker_at(1.0);
    tracker.process_frame(&frame([0.0, 0.0]), W, H, &camera);
    let small_camera = PinholeIntrinsics::new(100.0, 100.0, 40.0, 30.0, 80, 60);
    let small: Vec<u8> = (0..60)
        .flat_map(|y| (0..80).map(move |x| texture(x as f32, y as f32)))
        .collect();
    let restart = tracker.process_frame(&small, 80, 60, &small_camera);
    assert_eq!(restart.delta_translation, [0.0; 3]);

    // reset() clears the features and forces re-initialization on the next frame.
    let mut tracker = tracker_at(1.0);
    tracker.process_frame(&frame([0.0, 0.0]), W, H, &camera);
    assert!(!tracker.tracked_features_2d().is_empty());
    tracker.reset();
    assert!(tracker.tracked_features_2d().is_empty());
    let again = tracker.process_frame(&frame([5.0, 5.0]), W, H, &camera);
    assert_eq!(
        again.delta_translation, [0.0; 3],
        "first frame after reset only initializes"
    );
}

#[test]
fn feature_budget_and_corner_threshold_are_respected() {
    let camera = camera();
    let count = |config: VioConfig| {
        let mut tracker = VisualInertialTracker::new(config);
        tracker
            .process_frame(&frame([0.0, 0.0]), W, H, &camera)
            .tracked_features
    };
    let base = VioConfig {
        min_corner_score: 20.0,
        ..VioConfig::default()
    };
    let some = count(base);
    assert!(some > 8 && some <= 64, "{some}");
    assert!(
        count(VioConfig {
            max_features: 16,
            ..base
        }) <= 16
    );
    assert!(
        count(VioConfig {
            max_features: 16,
            ..base
        }) >= 8
    );
    let many = count(VioConfig {
        max_features: 200,
        ..base
    });
    assert!((some..=200).contains(&many), "{some} {many}");
    assert_eq!(
        count(VioConfig {
            min_corner_score: 1.0e12,
            ..base
        }),
        0
    );
    assert_eq!(
        count(VioConfig {
            max_features: 0,
            ..base
        }),
        0
    );
    assert!(
        count(VioConfig {
            min_corner_score: 1.0,
            ..base
        }) >= some
    );
}

#[test]
fn a_change_of_width_or_height_alone_restarts_tracking() {
    let camera = camera();
    for (w, h) in [(W, H - 8), (W - 8, H)] {
        let mut tracker = tracker_at(1.0);
        tracker.process_frame(&frame([0.0, 0.0]), W, H, &camera);
        let resized: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).map(move |x| texture(x as f32 + 1.0, y as f32)))
            .collect();
        let restart = tracker.process_frame(&resized, w, h, &camera);
        assert_eq!(restart.delta_translation, [0.0; 3], "{w}x{h}");
        assert_eq!(
            restart.tracked_features,
            tracker.tracked_features_2d().len(),
            "a restart reports the freshly detected corners"
        );
        assert!(restart.tracked_features > 0);
    }
}

#[test]
fn lost_features_are_replenished_in_their_now_empty_cells() {
    // The right half of the second frame shows unrelated texture: tracks there are lost, and
    // new corners are detected in those cells, so more features are kept than were tracked.
    let camera = camera();
    let mut tracker = tracker_at(1.0);
    tracker.process_frame(&frame([0.0, 0.0]), W, H, &camera);
    let mut second = frame([0.0, 0.0]);
    for y in 0..H {
        for x in W / 2..W {
            second[y * W + x] = texture(x as f32 + 501.0, y as f32 + 307.0);
        }
    }
    let update = tracker.process_frame(&second, W, H, &camera);
    assert!(update.tracked_features > 0);
    assert!(
        tracker.tracked_features_2d().len() > update.tracked_features,
        "{} kept vs {} tracked",
        tracker.tracked_features_2d().len(),
        update.tracked_features
    );
}

/// The texture scaled by `scale` about the principal point (80, 60): a camera moving forward.
fn zoomed(scale: f32) -> Vec<u8> {
    let mut image = vec![0_u8; W * H];
    for y in 0..H {
        for x in 0..W {
            let (u, v) = (x as f32 + 0.5 - 80.0, y as f32 + 0.5 - 60.0);
            image[y * W + x] = texture(u / scale + 80.0 - 0.5, v / scale + 60.0 - 0.5);
        }
    }
    image
}

#[test]
fn forward_motion_is_recovered_as_depth_change_at_the_reference_depth() {
    // Zooming by 1 + k means x1 = (1 + k) x_r, and x1 - x_r = -x1 tz / z_ref gives
    // tz = -z_ref k / (1 + k): at 2 m a 2 % zoom is about 3.9 cm towards the object.
    let camera = camera();
    let mut tracker = tracker_at(2.0);
    tracker.process_frame(&zoomed(1.0), W, H, &camera);
    let update = tracker.process_frame(&zoomed(1.02), W, H, &camera);
    assert!(update.tracked_features >= 15, "{}", update.tracked_features);
    let [tx, ty, tz] = update.delta_translation;
    let expected = -2.0 * 0.02 / 1.02;
    assert!((tz - expected).abs() < 0.008, "tz {tz} vs {expected}");
    assert!(tx.abs() < 0.004 && ty.abs() < 0.004, "{tx} {ty}");
}

#[test]
fn an_8_pixel_shift_is_found_through_the_half_resolution_level() {
    // 8 px is beyond what the 7 x 7 fine patch follows on its own (without the coarse level only
    // about a dozen tracks survive and tx comes out near 6.4 px); with it, most tracks survive
    // and the solved translation is dx / fx at 1 m.
    let camera = camera();
    let mut tracker = tracker_at(1.0);
    tracker.process_frame(&frame([0.0, 0.0]), W, H, &camera);
    let update = tracker.process_frame(&frame([8.0, 0.0]), W, H, &camera);
    assert!(update.tracked_features >= 20, "{}", update.tracked_features);
    let tx = update.delta_translation[0];
    assert!((tx - 8.0 / 200.0).abs() < 0.0025, "tx {tx}");
}

#[test]
fn a_tight_forward_backward_tolerance_still_keeps_consistent_tracks() {
    // On a clean sub-pixel shift the forward and backward tracks agree to far below 0.5 px in
    // both x and y, so even a 0.5 px tolerance keeps most of them.
    let camera = camera();
    let mut tracker = VisualInertialTracker::new(VioConfig {
        min_corner_score: 20.0,
        max_fb_error_px: 0.5,
        ..VioConfig::default()
    });
    tracker.set_pose(Pose6D::from_parts(
        UnitQuaternion::identity(),
        Vector3::new(0.0, 0.0, 1.0),
    ));
    tracker.process_frame(&frame([0.0, 0.0]), W, H, &camera);
    let update = tracker.process_frame(&frame([3.0, 1.5]), W, H, &camera);
    assert!(update.tracked_features >= 20, "{}", update.tracked_features);
}

#[test]
fn gravity_correction_turns_towards_the_measurement_by_2_percent() {
    // Starting level, a measured tilt of 0.3 rad turns the estimate by 2 % of it (0.006 rad)
    // towards the measurement: not past it, and not by 98 %.
    let theta = 0.3_f32;
    let direction = Vector3::new(theta.sin(), -theta.cos(), 0.0);
    let mut imu = ImuAttitudeTracker::default();
    imu.push(sample(0, [0.0; 3], [0.0; 3]));
    imu.push(sample(5, [0.0; 3], (direction * 9.81).into()));
    let up = Vector3::from(imu.up_in_camera());
    let turned = up.angle(&Vector3::new(0.0, -1.0, 0.0));
    assert!((turned - 0.02 * theta).abs() < 1e-4, "{turned}");
    assert!(
        up.angle(&direction) < theta,
        "turned towards the measurement"
    );
}

#[test]
fn frames_need_at_least_32_pixels_in_each_direction() {
    let camera = camera();
    let textured = |w: usize, h: usize| -> Vec<u8> {
        (0..h)
            .flat_map(|y| (0..w).map(move |x| texture(x as f32, y as f32)))
            .collect()
    };
    let first = |w: usize, h: usize| {
        let mut tracker = tracker_at(1.0);
        let update = tracker.process_frame(&textured(w, h), w, h, &camera);
        (update.tracked_features, tracker.tracked_features_2d().len())
    };
    // 32 is accepted in either direction (corners are found), 31 is refused outright.
    assert!(first(32, 64).0 > 0);
    assert!(first(64, 32).0 > 0);
    assert_eq!(first(31, 64), (0, 0));
    assert_eq!(first(64, 31), (0, 0));
}

#[test]
fn the_forward_backward_check_compares_the_squared_round_trip_error() {
    // Round trips on this shift are accurate to about 1e-3 px: a 1e-4 px tolerance keeps almost
    // no track, 1e-3 px keeps most. (A tolerance that is added instead of squared, or a product
    // of the x and y errors instead of their sum, would keep nearly all at 1e-4.)
    let camera = camera();
    let tracked = |tolerance: f32| {
        let mut tracker = VisualInertialTracker::new(VioConfig {
            min_corner_score: 20.0,
            max_fb_error_px: tolerance,
            ..VioConfig::default()
        });
        tracker.set_pose(Pose6D::from_parts(
            UnitQuaternion::identity(),
            Vector3::new(0.0, 0.0, 1.0),
        ));
        tracker.process_frame(&frame([0.0, 0.0]), W, H, &camera);
        tracker
            .process_frame(&frame([3.0, 1.5]), W, H, &camera)
            .tracked_features
    };
    assert!(tracked(1.0e-4) <= 5, "{}", tracked(1.0e-4));
    assert!(tracked(1.0e-3) >= 20, "{}", tracked(1.0e-3));
}

/// The scene seen after the camera yaws by `angle` about +Y (a pure rotation, rendered exactly
/// through the pinhole model rather than approximated by a shift).
fn yawed(angle: f32) -> Vec<u8> {
    let (s, c) = angle.sin_cos();
    let mut image = vec![0_u8; W * H];
    for y in 0..H {
        for x in 0..W {
            let (rx, ry) = (
                (x as f32 + 0.5 - 80.0) / 200.0,
                (y as f32 + 0.5 - 60.0) / 200.0,
            );
            let (ox, oz) = (c * rx + s, -s * rx + c);
            image[y * W + x] = texture(200.0 * ox / oz + 79.5, 200.0 * ry / oz + 59.5);
        }
    }
    image
}

#[test]
fn a_large_pure_rotation_leaves_no_translation_after_derotation() {
    // 0.1 rad of yaw moves the image by about 20 px and changes each ray's depth component, so
    // the derotated rays must be divided by their z to land on the normalized image plane.
    let camera = camera();
    let mut tracker = tracker_at(1.0);
    tracker.process_frame(&frame([0.0, 0.0]), W, H, &camera);
    for i in 0..=20 {
        tracker.push_imu(sample(i * 5, [0.0, 1.0, 0.0], [0.0; 3]));
    }
    let update = tracker.process_frame(&yawed(0.1), W, H, &camera);
    assert!(update.tracked_features >= 20, "{}", update.tracked_features);
    let [tx, ty, tz] = update.delta_translation;
    assert!(
        tx.abs() < 1e-3 && ty.abs() < 1e-3 && tz.abs() < 1e-3,
        "{tx} {ty} {tz}"
    );
}

#[test]
fn features_are_replenished_only_below_three_quarters_of_the_budget() {
    // On an unchanged second frame the tracks near the top border are lost (the coarse level
    // needs a margin), so a budget of 9 keeps exactly 6 = 9 * 3 / 4 tracks: not below the
    // threshold, so nothing is added. With a budget of 8, 5 tracks are below 6 and the budget
    // is filled up again.
    let camera = camera();
    let after_two_frames = |budget: usize| {
        let mut tracker = VisualInertialTracker::new(VioConfig {
            min_corner_score: 20.0,
            max_features: budget,
            ..VioConfig::default()
        });
        tracker.set_pose(Pose6D::from_parts(
            UnitQuaternion::identity(),
            Vector3::new(0.0, 0.0, 1.0),
        ));
        tracker.process_frame(&frame([0.0, 0.0]), W, H, &camera);
        let update = tracker.process_frame(&frame([0.0, 0.0]), W, H, &camera);
        (update.tracked_features, tracker.tracked_features_2d().len())
    };
    assert_eq!(after_two_frames(9), (6, 6));
    assert_eq!(after_two_frames(8), (5, 8));
}
