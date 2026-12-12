//! Session integration tests for extracted lighting and plane behavior.

use cad_pose::{ArSession, PinholeIntrinsics, SessionConfig, TrackingState};

#[test]
fn invalid_light_input_stays_paused_with_default_light_estimate() {
    let mut session = ArSession::new(SessionConfig::default());
    session.resume();
    let frame = session.update(
        &[0_u8; 4],
        2,
        2,
        1,
        &PinholeIntrinsics::new(1.0, 1.0, 1.0, 1.0, 2, 2),
    );
    assert_eq!(frame.camera().tracking_state(), TrackingState::Paused);
    assert_eq!(frame.light_estimate().pixel_intensity, 0.0);
}
