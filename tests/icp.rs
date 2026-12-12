//! Public Edge-ICP input-contract and failure-path tests.
#![allow(clippy::unwrap_used)]

use cad_pose::{
    AlignerWorkspace, EdgeConfig, EdgeModel, IcpConfig, PinholeIntrinsics, Pose6D, PoseError,
    refine_edge_icp, refine_edge_icp_with_config,
};

fn line_model() -> EdgeModel {
    let vertices = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
    EdgeModel::from_triangles(
        &vertices,
        &[[0, 1, 2]],
        EdgeConfig {
            sample_spacing: 0.01,
            ..EdgeConfig::default()
        },
    )
}

#[test]
fn edge_icp_reports_input_contract_errors() {
    let camera = PinholeIntrinsics::new(500.0, 500.0, 16.0, 16.0, 32, 32);
    let mut workspace = AlignerWorkspace::new(32, 32);
    let error = refine_edge_icp(
        &EdgeModel::default(),
        &[0_u8; 32 * 32],
        32,
        32,
        &camera,
        Pose6D::identity(),
        &mut workspace,
    )
    .unwrap_err();
    assert_eq!(error, PoseError::EmptyEdgeModel);

    let error = refine_edge_icp(
        &line_model(),
        &[0_u8; 8],
        32,
        32,
        &camera,
        Pose6D::identity(),
        &mut workspace,
    )
    .unwrap_err();
    assert!(matches!(error, PoseError::ImageSizeMismatch { .. }));
}

#[test]
fn edge_icp_rejects_blank_images_and_accepts_disabled_coarse_level() {
    let model = line_model();
    let camera = PinholeIntrinsics::new(500.0, 500.0, 32.0, 24.0, 64, 48);
    let pose = Pose6D {
        translation: nalgebra::Vector3::new(0.0, 0.0, 0.5),
        ..Pose6D::identity()
    };
    let mut workspace = AlignerWorkspace::new(64, 48);
    let blank = vec![100_u8; 64 * 48];
    let error = refine_edge_icp_with_config(
        &model,
        &blank,
        64,
        48,
        &camera,
        pose,
        &IcpConfig {
            coarse_iterations: 0,
            fine_iterations: 1,
            ..IcpConfig::default()
        },
        &mut workspace,
    )
    .unwrap_err();
    assert_eq!(error, PoseError::NoVisibleEdges);
}
