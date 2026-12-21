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

    #[test]
    fn point_in_polygon_is_inclusive_and_independent_of_winding() {
        let ccw = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let cw = [ccw[3], ccw[2], ccw[1], ccw[0]];
        for polygon in [ccw, cw] {
            for inside in [
                [5.0, 5.0],
                [0.1, 0.1],
                [9.9, 9.9],
                [0.0, 0.0],
                [10.0, 10.0],
                [5.0, 0.0],
                [10.0, 5.0],
            ] {
                assert!(point_in_convex_polygon(inside, &polygon), "{inside:?}");
            }
            // Outside across each of the four edges, and diagonally past a corner.
            for outside in [
                [-0.1, 5.0],
                [10.1, 5.0],
                [5.0, -0.1],
                [5.0, 10.1],
                [11.0, 11.0],
                [-1.0, -1.0],
                [-1.0, 11.0],
            ] {
                assert!(!point_in_convex_polygon(outside, &polygon), "{outside:?}");
            }
        }
        // A point on the extension of an edge is outside the polygon, not "collinear and fine".
        assert!(!point_in_convex_polygon([15.0, 0.0], &ccw));
        // A degenerate polygon (all corners equal) contains only that point's neighbourhood.
        assert!(point_in_convex_polygon([1.0, 1.0], &[[1.0, 1.0]; 4]));
    }

    #[test]
    fn lighting_estimate_is_the_scaled_mean_with_clamped_ambient_scale() {
        for (value, ambient) in [
            (0_u8, 0.35),
            (25, 0.35),
            (51, 0.4),
            (128, 1.0),
            (179, 1.4),
            (230, 1.6),
            (255, 1.6),
        ] {
            let light = estimate_lighting(&vec![value; 64 * 64], 64, 64);
            assert_eq!(light.state, LightEstimateState::Valid);
            assert!(
                (light.pixel_intensity - f32::from(value) / 255.0).abs() < 1e-6,
                "{value}"
            );
            let expected = (f32::from(value) / 255.0 * 2.0).clamp(0.35, 1.6);
            assert!((light.ambient_scale - expected).abs() < 1e-6, "{value}");
            assert!(
                (light.ambient_scale - ambient).abs() < 0.01,
                "{value}: {}",
                light.ambient_scale
            );
        }
        // Sampling is strided over the whole frame: half black, half white averages to 0.5.
        let mut half = vec![0_u8; 1024];
        half[512..].fill(255);
        assert!((estimate_lighting(&half, 32, 32).pixel_intensity - 0.5).abs() < 1e-6);
        // Frames below 256 pixels are sampled pixel by pixel.
        let mut tiny = vec![0_u8; 4 * 4];
        tiny[0] = 255;
        assert!((estimate_lighting(&tiny, 4, 4).pixel_intensity - 1.0 / 16.0).abs() < 1e-6);
        // Empty or short buffers give the "not valid" default instead of reading out of bounds.
        assert_eq!(estimate_lighting(&[], 0, 0), LightEstimate::default());
        assert_eq!(
            estimate_lighting(&[1, 2, 3], 2, 2),
            LightEstimate::default()
        );
        assert_eq!(
            estimate_lighting(&[1; 4], usize::MAX, 2),
            LightEstimate::default()
        );
    }

    #[test]
    fn plane_fit_reports_exact_geometry_and_respects_its_tolerances() {
        let observer = Vector3::new(0.15, 1.0, 0.15);
        let flat = plane_points(|x, z| [x, 0.5, z]);
        let plane = detect_planes_ransac(&flat, Vector3::y(), observer).remove(0);
        assert_eq!(plane.id, 1);
        assert_eq!(plane.plane_type, PlaneType::HorizontalUpwardFacing);
        assert!((plane.normal[1] - 1.0).abs() < 1e-5, "{:?}", plane.normal);
        let c = plane.center_pose.translation;
        assert!((c - Vector3::new(0.15, 0.5, 0.15)).norm() < 1e-5, "{c:?}");
        // A 4 x 4 grid with 0.1 spacing spans 0.3 in both in-plane directions.
        assert!((plane.extent_x - 0.3).abs() < 1e-4, "{}", plane.extent_x);
        assert!((plane.extent_z - 0.3).abs() < 1e-4, "{}", plane.extent_z);
        // The pose rotation carries +Y onto the normal.
        let carried = plane.center_pose.rotation * Vector3::y();
        assert!((carried - Vector3::from(plane.normal)).norm() < 1e-5);

        // The normal always faces the observer, whichever side they are on.
        let below =
            detect_planes_ransac(&flat, Vector3::y(), Vector3::new(0.15, -1.0, 0.15)).remove(0);
        assert!((below.normal[1] + 1.0).abs() < 1e-5);
        // A 1x1 patch is widened to the 5 cm minimum extent.
        let mut small = Vec::new();
        for i in 0..9 {
            small.push([(i % 3) as f32 * 0.01, 0.0, (i / 3) as f32 * 0.01]);
        }
        let plane = detect_planes_ransac(&small, Vector3::y(), observer).remove(0);
        assert!((plane.extent_x - 0.05).abs() < 1e-6 && (plane.extent_z - 0.05).abs() < 1e-6);

        // Orientation thresholds: a plane tilted 30 degrees from horizontal is still "horizontal"
        // (|dot up| = 0.866 > 0.75), at 60 degrees it is "vertical" (0.5).
        for (degrees, expected) in [
            (30.0_f32, PlaneType::HorizontalUpwardFacing),
            (60.0, PlaneType::Vertical),
            (80.0, PlaneType::Vertical),
        ] {
            let (s, c) = degrees.to_radians().sin_cos();
            let tilted = plane_points(|x, z| [x * c, x * s, z]);
            let up_side = Vector3::new(-s, c, 0.0) * 2.0 + Vector3::new(0.15, 0.0, 0.15);
            let found = detect_planes_ransac(&tilted, Vector3::y(), up_side).remove(0);
            assert_eq!(found.plane_type, expected, "{degrees}");
        }

        // Inlier tolerance is 1.5 cm: points 1 cm off the plane stay in, 3 cm off fall out.
        let mut noisy = plane_points(|x, z| [x, 0.0, z]);
        for point in noisy.iter_mut().step_by(2) {
            point[1] = 0.01;
        }
        assert!(!detect_planes_ransac(&noisy, Vector3::y(), observer).is_empty());
        let mut scattered = plane_points(|x, z| [x, 0.0, z]);
        for (i, point) in scattered.iter_mut().enumerate() {
            point[1] = if i % 2 == 0 {
                0.0
            } else {
                0.03 * (1 + i % 4) as f32
            };
        }
        // Only the 8 even points are coplanar; fewer than 6 inliers would be rejected, 8 pass.
        assert_eq!(
            detect_planes_ransac(&scattered, Vector3::y(), observer).len(),
            1
        );
        // Minimum evidence: eight points but only five coplanar -> no plane.
        let mut weak = plane_points(|x, z| [x, 0.0, z])[..8].to_vec();
        for (i, point) in weak.iter_mut().enumerate().skip(5) {
            point[1] = 0.05 * (i as f32 - 3.0) * if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        assert!(detect_planes_ransac(&weak, Vector3::y(), observer).is_empty());
        // Exactly seven points are too few to try.
        assert!(detect_planes_ransac(&flat[..7], Vector3::y(), observer).is_empty());
        assert_eq!(
            detect_planes_ransac(&flat[..8], Vector3::y(), observer).len(),
            1
        );
    }

    #[test]
    fn plane_detection_boundaries_are_exact() {
        // Ten points 0.1 apart along a line, wiggling by 1e-7: every sampled triple spans a
        // cross product far below 1e-5, so no plane hypothesis is ever formed.
        let line: Vec<[f32; 3]> = (0..10)
            .map(|i| [i as f32 * 0.1, if i % 2 == 0 { 0.0 } else { 1.0e-7 }, 0.0])
            .collect();
        assert!(detect_planes_ransac(&line, Vector3::y(), Vector3::new(0.0, 1.0, 0.0)).is_empty());

        // Exactly six coplanar points (plus two far off the plane) are enough evidence.
        let mut six: Vec<[f32; 3]> = plane_points(|x, z| [x, 0.0, z])[..6].to_vec();
        six.push([0.05, 0.5, 0.05]);
        six.push([0.25, -0.7, 0.15]);
        let found = detect_planes_ransac(&six, Vector3::y(), Vector3::new(0.1, 1.0, 0.1));
        assert_eq!(found.len(), 1);
        assert!(
            (found[0].normal[1] - 1.0).abs() < 1e-6,
            "{:?}",
            found[0].normal
        );

        // Two planes with eight scattered points each (no three of them collinear, so a mixed
        // hypothesis gets 3 inliers) tie on inlier count; the first hypothesis that reached the
        // count is kept and a later equal one does not replace it.
        let scatter = [
            (0.0, 0.0),
            (1.0, 0.3),
            (2.2, 1.1),
            (0.4, 2.0),
            (3.0, 2.6),
            (1.7, 3.4),
            (2.9, 0.7),
            (0.9, 1.3),
        ];
        let mut two: Vec<[f32; 3]> = scatter.iter().map(|&(a, b)| [a, 0.0, b]).collect();
        two.extend(scatter.iter().map(|&(a, b)| [10.0, a + 0.5, b]));
        // With this order the fixed sampling sequence draws a pure x = 10 triple first and a
        // pure y = 0 triple last.
        two.swap(6, 8);
        let first = detect_planes_ransac(&two, Vector3::y(), Vector3::new(5.0, 1.0, 1.0));
        assert_eq!(first[0].normal, [-1.0, 0.0, 0.0]);

        // The normal is turned toward the observer: for a plane below the origin seen from the
        // origin it points up (+y), not toward `observer + center`.
        let low = plane_points(|x, z| [x, -3.0, z]);
        let seen_from_origin = detect_planes_ransac(&low, Vector3::y(), Vector3::zeros());
        assert_eq!(seen_from_origin[0].normal, [0.0, 1.0, 0.0]);
        // An observer exactly in the plane (dot product 0) leaves RANSAC's own sign alone; both
        // signs are then equally valid, but the choice is deterministic.
        let in_plane = detect_planes_ransac(&low, Vector3::y(), Vector3::new(9.0, -3.0, 9.0));
        assert_eq!(in_plane[0].normal, [0.0, -1.0, 0.0]);

        // |normal . up| = 0.75 exactly is "vertical" on both sides (the rules are `> 0.75` and
        // `< -0.75`). The plane z = 1 has the exact normal (0, 0, +-1).
        let wall = plane_points(|x, y| [x, y, 1.0]);
        let up = Vector3::new(0.0, 0.661_437_8, 0.75);
        for observer_z in [2.0, 0.0] {
            let plane = detect_planes_ransac(&wall, up, Vector3::new(0.1, 0.1, observer_z));
            assert_eq!(plane[0].normal[2], observer_z - 1.0);
            assert_eq!(plane[0].plane_type, PlaneType::Vertical, "{observer_z}");
        }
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
