//! Public camera, pose, radial distortion, and feature-interoperability tests.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use cad_pose::{PinholeIntrinsics, Pose6D};
use nalgebra::{Matrix3, SVector, UnitQuaternion, Vector3};

#[test]
fn intrinsics_build_scale_project_and_unproject() {
    let fov = 60.0_f32.to_radians();
    let camera = PinholeIntrinsics::from_fov_y(fov, 800, 400);
    let expected_focal = 200.0 / (fov * 0.5).tan();
    assert!((camera.fy - expected_focal).abs() < 1e-4);
    assert_eq!((camera.cx, camera.cy), (400.0, 200.0));

    let scaled = camera.scaled(400, 200);
    assert_eq!(
        (scaled.fx, scaled.fy, scaled.cx, scaled.cy),
        (expected_focal * 0.5, expected_focal * 0.5, 200.0, 100.0)
    );
    assert_eq!(scaled.width, 400);
    assert_eq!(scaled.height, 200);

    let point = [0.25, -0.5, 2.0];
    let pixel = camera
        .project(point)
        .expect("point is in front of the camera");
    let ray = camera.unproject(pixel);
    for i in 0..2 {
        assert!((ray[i] - point[i] / point[2]).abs() < 1e-5);
    }
    assert_eq!(ray[2], 1.0);
    assert!(camera.project([0.0, 0.0, 0.0]).is_none());
    assert!(camera.project([0.0, 0.0, -1.0]).is_none());
}

#[test]
fn distortion_round_trips_and_scales_with_resolution() {
    let mut camera = PinholeIntrinsics::new(500.0, 450.0, 320.0, 240.0, 640, 480);
    camera.k1 = 0.08;
    camera.k2 = 0.015;

    let point = [0.4, -0.25, 1.8];
    let pixel = camera.project(point).unwrap();
    let ray = camera.unproject(pixel);
    assert!((ray[0] - point[0] / point[2]).abs() < 1e-5);
    assert!((ray[1] - point[1] / point[2]).abs() < 1e-5);

    let scaled = camera.scaled(320, 240);
    assert_eq!((scaled.k1, scaled.k2), (camera.k1, camera.k2));

    camera.k2 = 0.0;
    let only_k1 = camera.project(point).unwrap();
    let only_k1_ray = camera.unproject(only_k1);
    assert!((only_k1_ray[0] - point[0] / point[2]).abs() < 1e-5);
    camera.k1 = 0.0;
    camera.k2 = 0.02;
    let only_k2 = camera.project(point).unwrap();
    let only_k2_ray = camera.unproject(only_k2);
    assert!((only_k2_ray[1] - point[1] / point[2]).abs() < 1e-5);
    assert_eq!(camera.unproject([camera.cx, camera.cy]), [0.0, 0.0, 1.0]);
}

#[test]
fn pose_conversions_composition_inverse_and_errors_are_consistent() {
    let rotation = UnitQuaternion::from_euler_angles(0.2, -0.1, 0.3);
    let pose = Pose6D::from_parts(rotation, Vector3::new(0.1, -0.2, 0.8));
    assert_eq!(Pose6D::default(), Pose6D::identity());

    let point = [0.2, 0.1, -0.3];
    let transformed = pose.transform_point(point);
    let restored = pose.inverse().transform_point(transformed);
    for i in 0..3 {
        assert!((restored[i] - point[i]).abs() < 1e-5);
    }
    let camera_origin: [f32; 3] = pose.inverse().translation.into();
    assert_eq!(pose.camera_origin_in_object(), camera_origin);

    let from_iso = Pose6D::from_isometry(pose.to_isometry());
    assert!(pose.rotation_error_rad(&from_iso) < 1e-5);
    assert!(pose.translation_error(&from_iso) < 1e-5);

    let other = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(-0.15, 0.1, 0.05),
        Vector3::new(-0.03, 0.05, 0.1),
    );
    let composed = pose.compose(&other);
    let twice = pose.transform_point(other.transform_point(point));
    assert!(
        composed
            .transform_point(point)
            .iter()
            .zip(twice)
            .all(|(actual, expected)| (actual - expected).abs() < 1e-5)
    );

    let matrix = pose.rotation.to_rotation_matrix().into_inner();
    let from_matrix = Pose6D::from_matrix_translation(matrix, pose.translation.into());
    assert!(pose.rotation_error_rad(&from_matrix) < 1e-5);

    let twist = SVector::<f32, 6>::new(0.01, -0.02, 0.03, 0.001, 0.002, -0.003);
    let adjusted = pose.apply_left_twist(&twist);
    assert!(adjusted.translation_error(&pose) > 0.0);
    assert!(adjusted.rotation_error_rad(&pose) > 0.0);
    let expected_vector = pose.rotation * Vector3::x();
    let vector = pose.transform_vector([1.0, 0.0, 0.0]);
    assert!((Vector3::from(vector) - expected_vector).norm() < 1e-5);
}

#[cfg(feature = "glam")]
#[test]
fn glam_conversion_preserves_rigid_pose() {
    let pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.1, 0.2, -0.3),
        Vector3::new(0.01, -0.02, 0.4),
    );
    let restored = Pose6D::from_glam_mat4(pose.to_glam_mat4());
    assert!(pose.translation_error(&restored) < 1e-5);
    assert!(pose.rotation_error_rad(&restored) < 1e-5);
}

#[test]
fn zero_intrinsics_are_guarded_during_unprojection() {
    let camera = PinholeIntrinsics::new(0.0, 0.0, 10.0, 20.0, 20, 40);
    let ray = camera.unproject([10.0, 20.0]);
    assert!(!camera.is_valid());
    assert!(ray.iter().all(|value| value.is_nan()));
    assert_eq!(camera.project([0.0, 0.0, 1.0]), None);
    assert!(Matrix3::<f32>::identity().determinant() > 0.0);

    let degenerate_distortion = PinholeIntrinsics {
        k1: -4.0 / 3.0,
        ..PinholeIntrinsics::new(1.0, 1.0, 0.0, 0.0, 1, 1)
    };
    assert!(
        degenerate_distortion
            .unproject([0.5, 0.0])
            .iter()
            .all(|value| value.is_finite())
    );
    let mut invalid = camera;
    invalid.k1 = 1.0;
    assert!(invalid.unproject([f32::INFINITY, 0.0])[0].is_nan());
}

#[test]
fn intrinsic_validity_rejects_every_degenerate_axis_and_dimension() {
    assert!(!PinholeIntrinsics::new(0.0, 500.0, 0.0, 0.0, 640, 480).is_valid());
    assert!(!PinholeIntrinsics::new(-1.0, 500.0, 0.0, 0.0, 640, 480).is_valid());
    assert!(!PinholeIntrinsics::new(500.0, 0.0, 0.0, 0.0, 640, 480).is_valid());
    assert!(!PinholeIntrinsics::new(500.0, -1.0, 0.0, 0.0, 640, 480).is_valid());
    assert!(!PinholeIntrinsics::new(500.0, 500.0, 0.0, 0.0, 0, 480).is_valid());
    assert!(!PinholeIntrinsics::new(500.0, 500.0, 0.0, 0.0, 640, 0).is_valid());
    assert!(!PinholeIntrinsics::new(f32::INFINITY, 500.0, 0.0, 0.0, 640, 480).is_valid());
    assert!(!PinholeIntrinsics::new(500.0, 500.0, f32::NAN, 0.0, 640, 480).is_valid());
    assert!(PinholeIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480).is_valid());
}

#[cfg(feature = "serde")]
#[test]
fn serde_feature_round_trips_supported_public_types() {
    use cad_pose::{EdgeModel, ImuSample, PointCloud};

    let camera = PinholeIntrinsics::new(500.0, 500.0, 320.0, 240.0, 640, 480);
    let pose = Pose6D::identity();
    let model = EdgeModel::default();
    let imu = ImuSample {
        timestamp_ns: 7,
        gyro_rad_s: [0.1, 0.2, 0.3],
        accel_m_s2: [0.0, -9.81, 0.0],
    };
    let point_cloud = PointCloud {
        points: vec![[1.0, 2.0, 3.0]],
        confidences: vec![0.5],
        timestamp_ns: 7,
    };

    assert_eq!(
        serde_json::from_str::<PinholeIntrinsics>(&serde_json::to_string(&camera).unwrap())
            .unwrap(),
        camera
    );
    assert_eq!(
        serde_json::from_str::<Pose6D>(&serde_json::to_string(&pose).unwrap()).unwrap(),
        pose
    );
    assert_eq!(
        serde_json::from_str::<EdgeModel>(&serde_json::to_string(&model).unwrap()).unwrap(),
        model
    );
    assert_eq!(
        serde_json::from_str::<ImuSample>(&serde_json::to_string(&imu).unwrap()).unwrap(),
        imu
    );
    assert_eq!(
        serde_json::from_str::<PointCloud>(&serde_json::to_string(&point_cloud).unwrap()).unwrap(),
        point_cloud
    );
}
