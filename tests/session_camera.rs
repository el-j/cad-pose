//! Public camera snapshot and rendering-matrix tests.

use cad_pose::ArSession;

#[test]
fn camera_snapshot_exposes_finite_rendering_matrices_before_lock() {
    let camera = ArSession::new(Default::default()).predict_camera();

    let pose = camera.pose();
    assert!(pose.translation.iter().all(|value| value.is_finite()));
    assert!(pose.rotation.coords.iter().all(|value| value.is_finite()));
    assert!(
        camera
            .view_matrix()
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );
    assert!(
        camera
            .projection_matrix(0.01, 100.0)
            .iter()
            .flatten()
            .all(|value| value.is_finite())
    );
}
