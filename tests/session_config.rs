//! Public session-configuration tests.

use cad_pose::SessionConfig;

#[test]
fn session_defaults_enable_safe_tracking_paths_and_bounded_fallback() {
    let config = SessionConfig::default();

    assert!(config.enable_vio);
    assert!(config.enable_edge_icp);
    assert!(config.smooth_pose);
    assert!(config.visual_fallback_timeout_ns > 0);
    assert!(config.marker_match_max_px > 0.0);
    assert!(config.marker_switch_area_gain > 1.0);
}
