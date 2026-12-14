//! Reproducible release benchmarks for the main pose-tracking paths.
#![allow(clippy::unwrap_used, missing_docs)]

use cad_pose::{
    AlignerWorkspace, ArSession, DepthIcpConfig, DistanceFieldWorkspace, EdgeConfig, EdgeModel,
    IcpConfig, PinholeIntrinsics, PointModel, Pose6D, QuadDetectorConfig, RansacConfig,
    SessionConfig, detect_and_solve_quads, refine_depth_icp, refine_edge_icp_with_config,
    solve_pnp, solve_pnp_ransac,
};
use criterion::{Criterion, criterion_group, criterion_main};
use nalgebra::{UnitQuaternion, Vector3};
use std::hint::black_box;

fn benchmark_pnp(criterion: &mut Criterion) {
    let camera = PinholeIntrinsics::new(600.0, 600.0, 320.0, 240.0, 640, 480);
    let pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.25, -0.3, 0.15),
        Vector3::new(0.04, -0.02, 0.9),
    );
    let points = [
        [-0.15, -0.10, -0.05],
        [0.15, -0.10, 0.02],
        [0.14, 0.12, -0.04],
        [-0.12, 0.11, 0.06],
        [0.0, -0.02, 0.12],
        [0.08, 0.05, -0.10],
        [-0.07, -0.06, 0.09],
        [0.11, -0.09, 0.08],
    ];
    let pixels: Vec<[f32; 2]> = points
        .iter()
        .map(|point| camera.project(pose.transform_point(*point)).unwrap())
        .collect();
    let mut ransac_pixels = pixels.clone();
    ransac_pixels[1] = [20.0, 470.0];

    let mut group = criterion.benchmark_group("pnp");
    group.bench_function("epnp_four_points", |bencher| {
        bencher.iter(|| solve_pnp(black_box(&points[..4]), black_box(&pixels[..4]), &camera))
    });
    group.bench_function("ransac_eight_points_one_outlier", |bencher| {
        bencher.iter(|| {
            solve_pnp_ransac(
                black_box(&points),
                black_box(&ransac_pixels),
                &camera,
                RansacConfig::default(),
            )
        })
    });
    group.finish();
}

fn benchmark_distance_field(criterion: &mut Criterion) {
    let width = 640_usize;
    let height = 480_usize;
    let mut image = vec![20_u8; width * height];
    for row in 0..height {
        for pixel in &mut image[row * width + width / 2..row * width + width] {
            *pixel = 220;
        }
    }
    let mut workspace = DistanceFieldWorkspace::new(width, height);
    criterion.bench_function("distance_field_step_640x480", |bencher| {
        bencher.iter(|| {
            workspace.compute_from_gray(black_box(&image), width, height, black_box(65_u32))
        })
    });
}

fn benchmark_quad_and_session(criterion: &mut Criterion) {
    let width = 320_usize;
    let height = 240_usize;
    let camera = PinholeIntrinsics::new(360.0, 360.0, 160.0, 120.0, 320, 240);
    let pose = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.18, -0.24, 0.15),
        Vector3::new(0.02, -0.01, 0.48),
    );
    let corners = [
        [-0.04, -0.04, 0.0],
        [0.04, -0.04, 0.0],
        [0.04, 0.04, 0.0],
        [-0.04, 0.04, 0.0],
    ];
    let pixels = corners.map(|point| camera.project(pose.transform_point(point)).unwrap());
    let mut image = vec![210_u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let px = x as f32 + 0.5;
            let py = y as f32 + 0.5;
            let inside = (0..4).all(|index| {
                let a = pixels[index];
                let b = pixels[(index + 1) % 4];
                (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]) >= 0.0
            });
            if inside {
                image[y * width + x] = 20;
            }
        }
    }

    let mut group = criterion.benchmark_group("fiducial");
    group.bench_function("detect_and_solve_quad_320x240", |bencher| {
        bencher.iter(|| {
            detect_and_solve_quads(
                black_box(&image),
                width,
                height,
                [0.08, 0.08],
                &camera,
                &QuadDetectorConfig::default(),
            )
        })
    });
    let mut session = ArSession::new(SessionConfig {
        enable_quad_detection: true,
        enable_edge_icp: false,
        enable_plane_detection: true,
        ..SessionConfig::default()
    });
    session.resume();
    let _ = session.update(&image, width, height, 0, &camera);
    group.bench_function("ar_session_update_320x240", |bencher| {
        bencher.iter(|| session.update(black_box(&image), width, height, 1, &camera))
    });
    group.finish();
}

fn benchmark_edge_icp(criterion: &mut Criterion) {
    let camera = PinholeIntrinsics::new(520.0, 520.0, 240.0, 135.0, 480, 270);
    let ground_truth = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1),
        Vector3::new(0.0, 0.0, 0.7),
    );
    let vertices = [[-0.1, -0.08, 0.0], [0.1, -0.08, 0.0], [0.0, 0.12, 0.0]];
    let model = EdgeModel::from_triangles(
        &vertices,
        &[[0, 1, 2]],
        EdgeConfig {
            sample_spacing: 0.003,
            ..EdgeConfig::default()
        },
    );
    let projected =
        vertices.map(|point| camera.project(ground_truth.transform_point(point)).unwrap());
    let mut image = vec![225_u8; 480 * 270];
    for y in 0..270 {
        for x in 0..480 {
            let point = [x as f32 + 0.5, y as f32 + 0.5];
            let inside = (0..3).all(|index| {
                let a = projected[index];
                let b = projected[(index + 1) % 3];
                (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]) >= 0.0
            });
            if inside {
                image[y * 480 + x] = 24;
            }
        }
    }
    let perturbation = UnitQuaternion::from_scaled_axis(
        Vector3::new(0.5, -0.3, 0.2).normalize() * 4.0_f32.to_radians(),
    );
    let initial = Pose6D::from_parts(
        perturbation * ground_truth.rotation,
        ground_truth.translation + Vector3::new(0.008, -0.006, 0.006),
    );
    let mut workspace = AlignerWorkspace::new(480, 270);
    let config = IcpConfig {
        fine_iterations: 8,
        coarse_iterations: 8,
        ..IcpConfig::default()
    };
    criterion.bench_function("edge_icp_480x270_triangle", |bencher| {
        bencher.iter(|| {
            refine_edge_icp_with_config(
                &model,
                black_box(&image),
                480,
                270,
                &camera,
                black_box(initial),
                &config,
                &mut workspace,
            )
        })
    });
}

fn benchmark_depth_icp(criterion: &mut Criterion) {
    let model = PointModel::from_points(&[
        [-0.13, -0.09, -0.03],
        [-0.08, 0.11, 0.02],
        [0.14, -0.10, 0.05],
        [0.12, 0.08, -0.07],
        [-0.02, -0.15, 0.09],
        [0.03, 0.14, 0.08],
        [-0.15, 0.03, 0.00],
        [0.16, 0.01, 0.02],
        [0.00, -0.03, 0.13],
        [0.05, 0.05, -0.11],
        [-0.07, 0.06, 0.10],
        [0.08, -0.07, -0.08],
    ]);
    let truth = Pose6D::from_parts(
        UnitQuaternion::from_euler_angles(0.22, -0.18, 0.12),
        Vector3::new(0.14, -0.06, 0.82),
    );
    let depth_points = model
        .points
        .iter()
        .map(|point| truth.transform_point(point.position))
        .collect::<Vec<_>>();
    let initial = Pose6D::from_parts(
        truth.rotation * UnitQuaternion::from_euler_angles(0.01, -0.008, 0.006),
        truth.translation + Vector3::new(0.004, -0.003, 0.005),
    );
    criterion.bench_function("depth_icp_twelve_points", |bencher| {
        bencher.iter(|| {
            refine_depth_icp(
                &model,
                black_box(&depth_points),
                black_box(initial),
                &DepthIcpConfig::default(),
            )
        })
    });
}

criterion_group!(
    core_benches,
    benchmark_pnp,
    benchmark_distance_field,
    benchmark_quad_and_session,
    benchmark_edge_icp,
    benchmark_depth_icp
);
criterion_main!(core_benches);
