//! Internal geometry and lighting helpers for the high-level AR session.

use crate::Pose6D;
use crate::session::{DetectedPlane, LightEstimate, LightEstimateState, PlaneType};
use nalgebra::Vector3;

pub(crate) fn point_in_convex_polygon(point: [f32; 2], polygon: &[[f32; 2]; 4]) -> bool {
    let mut sign = 0.0_f32;
    for index in 0..polygon.len() {
        let a = polygon[index];
        let b = polygon[(index + 1) % polygon.len()];
        let cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0]);
        if cross.abs() <= 1e-6 {
            continue;
        }
        if sign == 0.0 {
            sign = cross.signum();
        } else if cross.signum() != sign {
            return false;
        }
    }
    true
}

pub(crate) fn estimate_lighting(gray: &[u8], width: usize, height: usize) -> LightEstimate {
    let n = width.saturating_mul(height);
    if n == 0 || gray.len() < n {
        return LightEstimate::default();
    }
    let step = (n / 256).max(1);
    let mut sum = 0u64;
    let mut count = 0u64;
    let mut index = 0usize;
    while index < n {
        sum += u64::from(gray[index]);
        count += 1;
        index += step;
    }
    let mean = (sum as f32) / ((count.max(1) as f32) * 255.0);
    LightEstimate {
        state: LightEstimateState::Valid,
        pixel_intensity: mean,
        ambient_scale: (mean * 2.0).clamp(0.35, 1.6),
    }
}

pub(crate) fn detect_planes_ransac(
    points: &[[f32; 3]],
    up_obj: Vector3<f32>,
    observer_obj: Vector3<f32>,
) -> Vec<DetectedPlane> {
    let n = points.len();
    if n < 8 {
        return Vec::new();
    }
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_normal = Vector3::new(0.0, 1.0, 0.0);
    let mut seed = 0xA11C_E000_5EED_1234_u64;
    let mut next_idx = |m: usize| -> usize {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) as usize) % m
    };

    for _ in 0..24 {
        let indices = [next_idx(n), next_idx(n), next_idx(n)];
        if indices[0] == indices[1] || indices[1] == indices[2] || indices[0] == indices[2] {
            continue;
        }
        let p0 = Vector3::from(points[indices[0]]);
        let p1 = Vector3::from(points[indices[1]]);
        let p2 = Vector3::from(points[indices[2]]);
        let cross = (p1 - p0).cross(&(p2 - p0));
        let len = cross.norm();
        if len < 1e-5 {
            continue;
        }
        let normal = cross / len;
        let offset = -normal.dot(&p0);
        let inliers: Vec<usize> = points
            .iter()
            .enumerate()
            .filter_map(|(index, &point)| {
                ((normal.dot(&Vector3::from(point)) + offset).abs() <= 0.015).then_some(index)
            })
            .collect();
        if inliers.len() > best_inliers.len() {
            best_inliers = inliers;
            best_normal = normal;
        }
    }
    if best_inliers.len() < 6 {
        return Vec::new();
    }

    let center = best_inliers
        .iter()
        .map(|&index| Vector3::from(points[index]))
        .sum::<Vector3<f32>>()
        / best_inliers.len() as f32;
    if best_normal.dot(&(observer_obj - center)) < 0.0 {
        best_normal = -best_normal;
    }
    let dot_up = best_normal.dot(&up_obj);
    let plane_type = if dot_up > 0.75 {
        PlaneType::HorizontalUpwardFacing
    } else if dot_up < -0.75 {
        PlaneType::HorizontalDownwardFacing
    } else {
        PlaneType::Vertical
    };
    let ref_axis = if best_normal.x.abs() < 0.9 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    let tangent_x = best_normal.cross(&ref_axis).normalize();
    let tangent_z = best_normal.cross(&tangent_x).normalize();
    let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut min_z, mut max_z) = (f32::INFINITY, f32::NEG_INFINITY);
    for &index in &best_inliers {
        let relative = Vector3::from(points[index]) - center;
        let x = relative.dot(&tangent_x);
        let z = relative.dot(&tangent_z);
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_z = min_z.min(z);
        max_z = max_z.max(z);
    }
    let rotation = nalgebra::UnitQuaternion::rotation_between(&Vector3::y(), &best_normal)
        .unwrap_or_else(nalgebra::UnitQuaternion::identity);
    vec![DetectedPlane {
        id: 1,
        plane_type,
        center_pose: Pose6D::from_parts(rotation, center),
        normal: [best_normal.x, best_normal.y, best_normal.z],
        extent_x: (max_x - min_x).max(0.05),
        extent_z: (max_z - min_z).max(0.05),
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polygon_and_lighting_helpers_cover_edges_and_invalid_input() {
        let square = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        assert!(point_in_convex_polygon([5.0, 5.0], &square));
        assert!(point_in_convex_polygon([0.0, 5.0], &square));
        assert!(!point_in_convex_polygon([11.0, 5.0], &square));
        assert_eq!(
            estimate_lighting(&[0_u8; 2], 2, 2).state,
            LightEstimateState::NotValid
        );
        let light = estimate_lighting(&[128_u8; 1024], 32, 32);
        assert!((light.pixel_intensity - 128.0 / 255.0).abs() < 1e-5);
        assert_eq!(light.state, LightEstimateState::Valid);
    }

    #[test]
    fn plane_detection_covers_both_horizontal_orientations_and_vertical() {
        let horizontal = plane_points(|x, z| [x, 0.0, z]);
        assert_eq!(
            detect_planes_ransac(&horizontal, Vector3::y(), Vector3::new(0.15, 1.0, 0.15))[0]
                .plane_type,
            PlaneType::HorizontalUpwardFacing
        );
        assert_eq!(
            detect_planes_ransac(&horizontal, Vector3::y(), Vector3::new(0.15, -1.0, 0.15))[0]
                .plane_type,
            PlaneType::HorizontalDownwardFacing
        );
        let vertical = plane_points(|x, y| [x, y, 0.0]);
        assert_eq!(
            detect_planes_ransac(&vertical, Vector3::y(), Vector3::new(0.15, 0.15, 1.0))[0]
                .plane_type,
            PlaneType::Vertical
        );
        assert!(
            detect_planes_ransac(
                &horizontal[..7],
                Vector3::y(),
                Vector3::new(0.15, 1.0, 0.15)
            )
            .is_empty()
        );
        assert!(
            detect_planes_ransac(&[[0.0; 3]; 8], Vector3::y(), Vector3::new(0.0, 1.0, 0.0))
                .is_empty()
        );
    }

    fn plane_points<F>(point: F) -> Vec<[f32; 3]>
    where
        F: Fn(f32, f32) -> [f32; 3],
    {
        let mut points = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                points.push(point(x as f32 * 0.1, y as f32 * 0.1));
            }
        }
        points
    }
}
