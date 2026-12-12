//! Hostile-input regression tests: non-finite values, degenerate geometry and absurd sizes must
//! produce an error (or be ignored), never a hang, a panic or a NaN pose that sticks.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use cad_pose::{
    AlignerWorkspace, ArSession, EdgeConfig, EdgeModel, ImuAttitudeTracker, ImuSample,
    PinholeIntrinsics, Pose6D, PoseError, PoseSmoother, RansacConfig, SessionConfig,
    refine_edge_icp, solve_pnp, solve_pnp_ransac,
};
use nalgebra::{UnitQuaternion, Vector3};
use std::sync::mpsc;
use std::time::Duration;

fn cam() -> PinholeIntrinsics {
    PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480)
}

fn finite(p: &Pose6D) -> bool {
    p.translation.iter().all(|v| v.is_finite()) && p.rotation.coords.iter().all(|v| v.is_finite())
}

/// Runs `f` on a thread and fails (instead of hanging CI) if it takes longer than 20 s.
fn within_timeout<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(Duration::from_secs(20))
        .expect("call hung (no result within 20 s)")
}

const SQUARE: [[f32; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
];
const PIXELS: [[f32; 2]; 4] = [
    [300.0, 200.0],
    [400.0, 200.0],
    [300.0, 300.0],
    [400.0, 300.0],
];

#[test]
fn pnp_rejects_non_finite_and_huge_input_instead_of_hanging() {
    let mut bad_2d = PIXELS;
    bad_2d[0][0] = f32::NAN;
    let mut inf_2d = PIXELS;
    inf_2d[1][1] = f32::INFINITY;
    let mut bad_3d = SQUARE;
    bad_3d[2][2] = f32::NAN;
    let huge_3d = [
        [1e30, 0.0, 0.0],
        [0.0, 1e30, 0.0],
        [0.0, 0.0, 1e30],
        [1e30, 1e30, 1e30],
    ];

    for (p3, p2) in [
        (SQUARE, bad_2d),
        (SQUARE, inf_2d),
        (bad_3d, PIXELS),
        (huge_3d, PIXELS),
    ] {
        let (a, b) = within_timeout(move || {
            (
                solve_pnp(&p3, &p2, &cam()),
                solve_pnp_ransac(&p3, &p2, &cam(), RansacConfig::default()),
            )
        });
        assert_eq!(a.unwrap_err(), PoseError::NonFiniteInput);
        assert_eq!(b.unwrap_err(), PoseError::NonFiniteInput);
    }
}

#[test]
fn pnp_rejects_degenerate_geometry() {
    let line: Vec<[f32; 3]> = (0..5).map(|i| [i as f32 * 0.1, 0.0, 0.0]).collect();
    let line_px: Vec<[f32; 2]> = (0..5).map(|i| [100.0 + i as f32 * 20.0, 240.0]).collect();
    assert_eq!(
        solve_pnp(&line, &line_px, &cam()).unwrap_err(),
        PoseError::DegenerateGeometry
    );

    let point = vec![[0.0_f32; 3]; 5];
    let point_px = vec![[10.0_f32, 10.0]; 5];
    assert_eq!(
        solve_pnp(&point, &point_px, &cam()).unwrap_err(),
        PoseError::DegenerateGeometry
    );
    assert_eq!(
        solve_pnp_ransac(&point, &point_px, &cam(), RansacConfig::default()).unwrap_err(),
        PoseError::DegenerateGeometry
    );

    let same_pixel = [[5.0_f32, 5.0]; 4];
    assert_eq!(
        solve_pnp(&SQUARE, &same_pixel, &cam()).unwrap_err(),
        PoseError::DegenerateGeometry
    );
}

#[test]
fn pnp_rejects_unusable_intrinsics() {
    for k in [
        PinholeIntrinsics::new(0.0, 0.0, 0.0, 0.0, 0, 0),
        PinholeIntrinsics::new(-600.0, -600.0, 320.0, 240.0, 640, 480),
        PinholeIntrinsics::new(f32::NAN, 600.0, 320.0, 240.0, 640, 480),
    ] {
        assert_eq!(
            solve_pnp(&SQUARE, &PIXELS, &k).unwrap_err(),
            PoseError::InvalidIntrinsics
        );
    }
}

#[test]
fn project_rejects_non_finite_points() {
    let k = cam();
    assert_eq!(k.project([0.1, 0.1, f32::NAN]), None);
    assert_eq!(k.project([0.1, 0.1, f32::INFINITY]), None);
    assert_eq!(k.project([f32::NAN, 0.0, 1.0]), None);
    assert!(k.project([0.1, 0.1, 1.0]).is_some());
}

#[test]
fn smoother_ignores_non_finite_measurements() {
    let mut s = PoseSmoother::default();
    let good = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(0.0, 0.0, 1.0));
    let _ = s.update(good);
    let nan = Pose6D::from_parts(UnitQuaternion::identity(), Vector3::new(f32::NAN, 0.0, 0.0));
    let held = s.update(nan);
    assert!(finite(&held));
    assert!(finite(&s.update(good)), "state must not stay poisoned");
    // No history yet: still finite.
    assert!(finite(&PoseSmoother::default().update(nan)));
    // 180 degrees apart must not panic.
    let flipped = Pose6D::from_parts(
        UnitQuaternion::from_axis_angle(&Vector3::z_axis(), std::f32::consts::PI),
        Vector3::zeros(),
    );
    assert!(finite(&s.update(flipped)));
}

#[test]
fn imu_tracker_ignores_non_finite_samples() {
    let mut t = ImuAttitudeTracker::default();
    let s = |ns, gyro| ImuSample {
        timestamp_ns: ns,
        gyro_rad_s: gyro,
        accel_m_s2: [0.0, -9.81, 0.0],
    };
    t.push(s(1, [0.0; 3]));
    t.push(s(10_000_001, [f32::NAN, 0.0, 0.0]));
    t.push(s(20_000_001, [0.1, 0.0, 0.0]));
    assert!(t.up_in_camera().iter().all(|v| v.is_finite()));
}

#[test]
fn session_ignores_non_finite_lock_pose() {
    let mut s = ArSession::new(SessionConfig::default());
    s.resume();
    s.lock_pose(Pose6D::from_parts(
        UnitQuaternion::identity(),
        Vector3::new(f32::NAN, 0.0, 1.0),
    ));
    assert!(finite(&s.predict_camera().pose()));
    let img = vec![128u8; 640 * 480];
    let frame = s.update(&img, 640, 480, 1, &cam());
    assert!(finite(&frame.camera().pose()));
}

#[test]
fn icp_with_overflowing_dimensions_errors_instead_of_overflowing() {
    let m = EdgeModel::from_triangles(
        &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        &[[0, 1, 2]],
        EdgeConfig::default(),
    );
    let mut ws = AlignerWorkspace::new(0, 0);
    let r = refine_edge_icp(
        &m,
        &[0u8; 10],
        usize::MAX,
        usize::MAX,
        &cam(),
        Pose6D::identity(),
        &mut ws,
    );
    assert!(
        matches!(r, Err(PoseError::ImageSizeMismatch { .. })),
        "{r:?}"
    );
}
