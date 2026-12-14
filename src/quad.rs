//! Pure-Rust adaptive fiducial quad detector and 6DoF planar pose estimator.
//!
//! Detects dark rectangular/square calibration targets on light backgrounds (including
//! AprilTag-style borders) under uneven lighting using an integral-image local
//! threshold, connected-component analysis, convex hull quad fitting, and [`crate::solve_planar_quad`].

use crate::camera::{PinholeIntrinsics, Pose6D};
use crate::pnp::solve_planar_quad;
use crate::{PnpSolution, PoseError, solve_pnp};
use std::collections::HashMap;

/// Configuration for [`detect_quads`] and [`detect_and_solve_quads`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadDetectorConfig {
    /// Half-window radius (pixels) for local adaptive thresholding. Default: `15`.
    pub window_radius: usize,
    /// Minimum darkness delta below local mean to classify a pixel as dark foreground. Default: `18`.
    pub threshold_offset: i32,
    /// Minimum quad area in pixels². Default: `250.0`.
    pub min_area_px: f32,
    /// Maximum fraction of image area a single quad may occupy. Default: `0.6`.
    pub max_area_fraction: f32,
    /// Minimum ratio `quad_area / convex_hull_area` to reject circles and non-quad blobs
    /// (works for both solid squares and hollow AprilTag/ArUco borders). Default: `0.85`.
    pub min_fill_ratio: f32,
}

impl Default for QuadDetectorConfig {
    fn default() -> Self {
        Self {
            window_radius: 15,
            threshold_offset: 18,
            min_area_px: 250.0,
            max_area_fraction: 0.6,
            min_fill_ratio: 0.85,
        }
    }
}

/// A detected 2D quadrilateral target with its solved 6DoF pose.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectedQuad {
    /// Sub-pixel corners ordered clockwise starting from top-left: `[TL, TR, BR, BL]`.
    pub corners: [[f32; 2]; 4],
    /// Solved 6DoF target-to-camera pose (`Z = 0` plane centered on the quad).
    pub pose: Pose6D,
    /// Reprojection RMSE in pixels from [`solve_planar_quad`].
    pub rmse_px: f32,
    /// Projected screen area in pixels².
    pub area_px: f32,
}

/// A physical marker definition supplied by an external fiducial decoder or application.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkerDefinition {
    /// Stable marker ID supplied by the external decoder.
    pub id: u64,
    /// Physical marker width and height in model units, usually meters.
    pub size_xy: [f32; 2],
}

/// Four semantic 3D corners for a non-rectangular or application-defined marker.
///
/// Corner order must match [`IdentifiedMarkerObservation::corners`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkerModelDefinition {
    /// Stable marker ID supplied by the external decoder.
    pub id: u64,
    /// Four 3D marker corners in marker/model coordinates.
    pub corners_3d: [[f32; 3]; 4],
}

/// Corner observation for a marker already identified by an external decoder.
///
/// Decoding AprilTag, ArUco, barcode, or custom payloads remains outside `cad-pose`; this type
/// carries the resulting stable identity and ordered image corners into the pose solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdentifiedMarkerObservation {
    /// Stable marker ID matching a [`MarkerDefinition`].
    pub id: u64,
    /// Corners ordered `[TL, TR, BR, BL]` in image pixels.
    pub corners: [[f32; 2]; 4],
}

/// Independent 6DoF solution for one member of a multi-marker observation batch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdentifiedMarkerSolution {
    /// Stable ID shared by the detector observation and physical definition.
    pub id: u64,
    /// PnP solution, including reprojection RMSE and inliers.
    pub pnp: PnpSolution,
    /// Observed ordered image corners.
    pub corners: [[f32; 2]; 4],
    /// Projected image area.
    pub area_px: f32,
}

/// Variable-length 2D detector keypoints for an identified marker or complex object.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdentifiedShapeObservation<'a> {
    /// Stable ID supplied by the external object or marker detector.
    pub id: u64,
    /// Detector image points, matched by index to model points.
    pub points_2d: &'a [[f32; 2]],
}

/// Variable-length 3D CAD/keypoint layout for an identified marker or complex object.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdentifiedShapeDefinition<'a> {
    /// Stable object/marker ID shared with the detector.
    pub id: u64,
    /// Model-frame points, matched by index to detector image points.
    pub points_3d: &'a [[f32; 3]],
}

/// Pose result for a variable-length identified shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdentifiedShapeSolution {
    /// Stable object/marker ID.
    pub id: u64,
    /// PnP solution from all matched correspondences.
    pub pnp: PnpSolution,
    /// Number of offered 2D–3D correspondences.
    pub correspondences: usize,
}

impl DetectedQuad {
    /// Center of the detected screen quad.
    #[must_use]
    pub fn center_px(&self) -> [f32; 2] {
        [
            self.corners.iter().map(|point| point[0]).sum::<f32>() * 0.25,
            self.corners.iter().map(|point| point[1]).sum::<f32>() * 0.25,
        ]
    }
}

/// Detects dark convex quadrilaterals in a grayscale frame and returns their ordered 2D corners
/// `[TL, TR, BR, BL]`.
#[must_use]
pub fn detect_quads(
    gray: &[u8],
    width: usize,
    height: usize,
    config: &QuadDetectorConfig,
) -> Vec<[[f32; 2]; 4]> {
    let n = width.saturating_mul(height);
    if width < 16 || height < 16 || gray.len() < n {
        return Vec::new();
    }
    let min_area_px = config.min_area_px.max(0.0);
    let max_area_fraction = config.max_area_fraction.clamp(0.0, 1.0);
    let min_fill_ratio = config.min_fill_ratio.clamp(0.0, 1.0);

    // 1. Local-mean thresholding, then 2. connected components of the dark pixels.
    let binary = adaptive_binarize(
        gray,
        width,
        height,
        config.window_radius.max(3),
        config.threshold_offset,
    );
    let mut visited = vec![0u8; n];
    let mut queue: Vec<(usize, usize)> = Vec::new();
    let max_area = (n as f32) * max_area_fraction;
    let mut quads = Vec::new();

    for sy in 2..(height - 2) {
        for sx in 2..(width - 2) {
            let sidx = sy * width + sx;
            if binary[sidx] == 0 || visited[sidx] != 0 {
                continue;
            }
            let blob = flood_blob(&binary, &mut visited, &mut queue, width, height, (sx, sy));
            let comp_area = blob.area as f32;
            if blob.touches_border
                || comp_area < min_area_px
                || comp_area > max_area
                || blob.boundary.len() < 12
            {
                continue;
            }

            if let Some(corners) = fit_quad_to_boundary(&blob.boundary, min_fill_ratio) {
                quads.push(corners);
            }
        }
    }

    quads
}

/// Marks pixel `(x, y)` with `1` when `gray + offset` is below the mean of the
/// `(2 radius + 1)^2` window around it, clipped to the image. The mean is the integer floor of
/// the window sum over the clipped window area, read from an integral image in O(1). The one-pixel
/// frame of the image is never marked. Requires `width, height >= 2` and `gray.len() >= width *
/// height`.
fn adaptive_binarize(
    gray: &[u8],
    width: usize,
    height: usize,
    radius: usize,
    offset: i32,
) -> Vec<u8> {
    // Integral image `(width + 1) x (height + 1)`: entry (x, y) sums the pixels above-left of it.
    let iw = width + 1;
    let mut integral = vec![0u32; iw * (height + 1)];
    for y in 0..height {
        let mut row_sum = 0u32;
        let g_row = y * width;
        let i_row = (y + 1) * iw;
        let i_prev = y * iw;
        for x in 0..width {
            row_sum += u32::from(gray[g_row + x]);
            integral[i_row + x + 1] = integral[i_prev + x + 1] + row_sum;
        }
    }

    let mut binary = vec![0u8; width * height];
    for y in 1..(height - 1) {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(height);
        for x in 1..(width - 1) {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(width);
            let area = ((x1 - x0) * (y1 - y0)) as u32;
            let sum = integral[y1 * iw + x1] + integral[y0 * iw + x0]
                - integral[y0 * iw + x1]
                - integral[y1 * iw + x0];
            let mean = (sum / area.max(1)) as i32;
            if i32::from(gray[y * width + x]) + offset < mean {
                binary[y * width + x] = 1;
            }
        }
    }
    binary
}

/// One 4-connected component of dark pixels.
struct Blob {
    /// Number of pixels in the component.
    area: usize,
    /// `true` when any pixel lies in the outer two rows or columns of the image.
    touches_border: bool,
    /// One sample per border pixel (a pixel with at least one background 4-neighbour), placed
    /// half a pixel from the pixel centre along the unit vector toward its background neighbours
    /// (opposite neighbours cancel; a pixel whose neighbours all cancel keeps its centre).
    boundary: Vec<[f32; 2]>,
}

/// Breadth-first flood fill of the dark component that contains `seed`, marking it in `visited`.
///
/// `seed` must be dark, unvisited and at least one pixel inside the frame; `binary` must never
/// mark the one-pixel frame (as [`adaptive_binarize`] guarantees), so no neighbour lookup leaves
/// the image.
fn flood_blob(
    binary: &[u8],
    visited: &mut [u8],
    queue: &mut Vec<(usize, usize)>,
    width: usize,
    height: usize,
    seed: (usize, usize),
) -> Blob {
    visited[seed.1 * width + seed.0] = 1;
    queue.clear();
    queue.push(seed);
    let mut head = 0usize;
    let mut touches_border = false;
    let mut boundary: Vec<[f32; 2]> = Vec::new();

    while head < queue.len() {
        let (x, y) = queue[head];
        head += 1;
        if x <= 1 || y <= 1 || x >= width - 2 || y >= height - 2 {
            touches_border = true;
        }
        let mut is_border = false;
        let mut ox = 0.0_f32;
        let mut oy = 0.0_f32;
        for (nx, ny, dx, dy) in [
            (x - 1, y, -1.0_f32, 0.0_f32),
            (x + 1, y, 1.0_f32, 0.0_f32),
            (x, y - 1, 0.0_f32, -1.0_f32),
            (x, y + 1, 0.0_f32, 1.0_f32),
        ] {
            let nidx = ny * width + nx;
            if binary[nidx] == 0 {
                is_border = true;
                ox += dx;
                oy += dy;
            } else if visited[nidx] == 0 {
                visited[nidx] = 1;
                queue.push((nx, ny));
            }
        }
        if is_border {
            // `ox` and `oy` are each -1, 0 or 1 (opposite background neighbours cancel), so the
            // offset direction has length sqrt(2) for a corner pixel and 1 (or 0) otherwise.
            let norm = if ox != 0.0 && oy != 0.0 {
                std::f32::consts::SQRT_2
            } else {
                1.0
            };
            boundary.push([
                x as f32 + 0.5 + 0.5 * (ox / norm),
                y as f32 + 0.5 + 0.5 * (oy / norm),
            ]);
        }
    }

    Blob {
        area: queue.len(),
        touches_border,
        boundary,
    }
}

/// Detects dark fiducial quads and immediately solves their 6DoF pose via [`solve_planar_quad`],
/// sorted largest projected area first.
#[must_use]
pub fn detect_and_solve_quads(
    gray: &[u8],
    width: usize,
    height: usize,
    quad_size_xy: [f32; 2],
    intrinsics: &PinholeIntrinsics,
    config: &QuadDetectorConfig,
) -> Vec<DetectedQuad> {
    let mut results = Vec::new();
    for corners in detect_quads(gray, width, height, config) {
        if let Ok(sol) = solve_planar_quad(quad_size_xy, &corners, intrinsics)
            && sol.rmse_px < 4.0
        {
            results.push(DetectedQuad {
                corners,
                pose: sol.pose,
                rmse_px: sol.rmse_px,
                area_px: quad_area(&corners),
            });
        }
    }
    results.sort_by(|a, b| b.area_px.total_cmp(&a.area_px));
    results
}

/// Solves an externally identified marker observation using its physical definition.
pub fn solve_identified_marker(
    observation: IdentifiedMarkerObservation,
    definition: MarkerDefinition,
    intrinsics: &PinholeIntrinsics,
) -> Result<DetectedQuad, crate::PoseError> {
    if definition.size_xy[0] <= 0.0 || definition.size_xy[1] <= 0.0 {
        return Err(crate::PoseError::DegenerateGeometry);
    }
    let hx = definition.size_xy[0] * 0.5;
    let hy = definition.size_xy[1] * 0.5;
    let model_points = [
        [-hx, -hy, 0.0],
        [hx, -hy, 0.0],
        [hx, hy, 0.0],
        [-hx, hy, 0.0],
    ];
    let solution = solve_identified_shape(
        IdentifiedShapeObservation {
            id: observation.id,
            points_2d: &observation.corners,
        },
        IdentifiedShapeDefinition {
            id: definition.id,
            points_3d: &model_points,
        },
        intrinsics,
        crate::RansacConfig::default(),
    )?;
    Ok(DetectedQuad {
        corners: observation.corners,
        pose: solution.pnp.pose,
        rmse_px: solution.pnp.rmse_px,
        area_px: quad_area(&observation.corners),
    })
}

/// Solves an identified marker whose physical corner layout is not necessarily rectangular.
pub fn solve_identified_marker_model(
    observation: IdentifiedMarkerObservation,
    definition: MarkerModelDefinition,
    intrinsics: &PinholeIntrinsics,
) -> Result<IdentifiedMarkerSolution, PoseError> {
    let solution = solve_identified_shape(
        IdentifiedShapeObservation {
            id: observation.id,
            points_2d: &observation.corners,
        },
        IdentifiedShapeDefinition {
            id: definition.id,
            points_3d: &definition.corners_3d,
        },
        intrinsics,
        crate::RansacConfig::default(),
    )?;
    Ok(IdentifiedMarkerSolution {
        id: observation.id,
        pnp: solution.pnp,
        corners: observation.corners,
        area_px: quad_area(&observation.corners),
    })
}

/// Solves every uniquely identified marker in a batch.
///
/// Definitions may have different shapes, sizes, and units. Their poses are independent
/// object-to-camera poses; consumers decide whether those object frames share a world transform.
pub fn solve_identified_markers(
    observations: &[IdentifiedMarkerObservation],
    definitions: &[MarkerModelDefinition],
    intrinsics: &PinholeIntrinsics,
) -> Result<Vec<IdentifiedMarkerSolution>, PoseError> {
    let shapes: Vec<_> = observations
        .iter()
        .map(|observation| IdentifiedShapeObservation {
            id: observation.id,
            points_2d: observation.corners.as_slice(),
        })
        .collect();
    let models: Vec<_> = definitions
        .iter()
        .map(|definition| IdentifiedShapeDefinition {
            id: definition.id,
            points_3d: definition.corners_3d.as_slice(),
        })
        .collect();
    let solved =
        solve_identified_shapes(&shapes, &models, intrinsics, crate::RansacConfig::default())?;
    let observed_corners: HashMap<_, _> = observations
        .iter()
        .map(|observation| (observation.id, observation.corners))
        .collect();
    let mut ordered = Vec::with_capacity(solved.len());
    for solution in solved {
        let corners = observed_corners
            .get(&solution.id)
            .ok_or(PoseError::UnknownMarkerDefinition { id: solution.id })?;
        ordered.push(IdentifiedMarkerSolution {
            id: solution.id,
            pnp: solution.pnp,
            corners: *corners,
            area_px: quad_area(corners),
        });
    }
    ordered.sort_unstable_by_key(|solution| solution.id);
    Ok(ordered)
}

/// Solves one externally identified shape with any number of 2D–3D correspondences.
///
/// Four points use exact PnP; larger sets use RANSAC and final inlier polishing. This supports
/// complex CAD keypoint layouts after an external detector has found and indexed the observations.
pub fn solve_identified_shape(
    observation: IdentifiedShapeObservation<'_>,
    definition: IdentifiedShapeDefinition<'_>,
    intrinsics: &PinholeIntrinsics,
    ransac: crate::RansacConfig,
) -> Result<IdentifiedShapeSolution, PoseError> {
    if observation.id != definition.id {
        return Err(PoseError::MarkerIdMismatch {
            expected: definition.id,
            got: observation.id,
        });
    }
    if observation.points_2d.len() != definition.points_3d.len() {
        return Err(PoseError::LengthMismatch {
            len_3d: definition.points_3d.len(),
            len_2d: observation.points_2d.len(),
        });
    }
    let pnp = if definition.points_3d.len() == 4 {
        solve_pnp(definition.points_3d, observation.points_2d, intrinsics)?
    } else {
        crate::solve_pnp_ransac(
            definition.points_3d,
            observation.points_2d,
            intrinsics,
            ransac,
        )?
    };
    Ok(IdentifiedShapeSolution {
        id: observation.id,
        pnp,
        correspondences: definition.points_3d.len(),
    })
}

/// Solves multiple externally identified variable-length shapes in one deterministic batch.
pub fn solve_identified_shapes(
    observations: &[IdentifiedShapeObservation<'_>],
    definitions: &[IdentifiedShapeDefinition<'_>],
    intrinsics: &PinholeIntrinsics,
    ransac: crate::RansacConfig,
) -> Result<Vec<IdentifiedShapeSolution>, PoseError> {
    let mut definitions_by_id = HashMap::new();
    for definition in definitions {
        if definitions_by_id
            .insert(definition.id, *definition)
            .is_some()
        {
            return Err(PoseError::DuplicateMarkerId { id: definition.id });
        }
    }
    let mut seen_observations = HashMap::new();
    let mut solved = Vec::with_capacity(observations.len());
    for observation in observations {
        if seen_observations.insert(observation.id, ()).is_some() {
            return Err(PoseError::DuplicateMarkerId { id: observation.id });
        }
        let definition = definitions_by_id
            .get(&observation.id)
            .ok_or(PoseError::UnknownMarkerDefinition { id: observation.id })?;
        solved.push(solve_identified_shape(
            *observation,
            *definition,
            intrinsics,
            ransac,
        )?);
    }
    solved.sort_unstable_by_key(|solution| solution.id);
    Ok(solved)
}

/// Smallest share of the quad area that each corner's triangle (corner plus its two neighbours)
/// must hold; below it the "corner" lies on an edge and the shape is a triangle, not a quad.
const MIN_CORNER_TRIANGLE_FRACTION: f32 = 0.03;

fn fit_quad_to_boundary(boundary: &[[f32; 2]], min_quad_hull_ratio: f32) -> Option<[[f32; 2]; 4]> {
    let hull = convex_hull(boundary);
    if hull.len() < 4 {
        return None;
    }

    // Find the 4 corners that maximize the inscribed quadrilateral area.
    let raw_quad = max_area_quad(&hull)?;
    let area = quad_area(&raw_quad);
    let h_area = polygon_area(&hull);
    if area < 100.0 || h_area < 100.0 {
        return None;
    }
    // Every corner must be a real corner. A triangle still yields four hull vertices (one of them
    // sits on an edge), but the triangle formed by that vertex and its neighbours is degenerate.
    // In a real quad, each corner triangle holds a sizeable share of the quad area (half for a
    // rectangle, still far above this floor under strong perspective).
    let twice_area = 2.0 * area;
    let flattest = (0..4)
        .map(|i| {
            let (p, c, n) = (raw_quad[(i + 3) % 4], raw_quad[i], raw_quad[(i + 1) % 4]);
            ((c[0] - p[0]) * (n[1] - p[1]) - (c[1] - p[1]) * (n[0] - p[0])).abs() / twice_area
        })
        .fold(f32::INFINITY, f32::min);
    if flattest < MIN_CORNER_TRIANGLE_FRACTION {
        return None;
    }
    // A true quad covers ~100% of its convex hull; circles cover at most 2/pi ≈ 63.6%.
    if (area / h_area) < min_quad_hull_ratio {
        return None;
    }

    // Refine each of the 4 corners by fitting lines to the boundary pixels along each edge and
    // intersecting adjacent lines for sub-pixel accuracy!
    let refined = refine_quad_edges(boundary, &raw_quad).unwrap_or(raw_quad);
    Some(order_corners_cw(refined))
}

fn polygon_area(poly: &[[f32; 2]]) -> f32 {
    let m = poly.len();
    if m < 3 {
        return 0.0;
    }
    let mut s = 0.0_f32;
    for i in 0..m {
        let j = (i + 1) % m;
        s += poly[i][0] * poly[j][1] - poly[j][0] * poly[i][1];
    }
    (s * 0.5).abs()
}

/// Andrew's monotone chain convex hull (returns vertices in CCW order).
fn convex_hull(pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut sorted = pts.to_vec();
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    sorted.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4);
    if sorted.len() < 3 {
        return sorted;
    }

    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };

    let mut lower = Vec::new();
    for &p in &sorted {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::new();
    for &p in sorted.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Finds 4 vertices on a convex polygon maximizing quadrilateral area.
fn max_area_quad(hull: &[[f32; 2]]) -> Option<[[f32; 2]; 4]> {
    let m = hull.len();
    if m < 4 {
        return None;
    }
    if m == 4 {
        return Some([hull[0], hull[1], hull[2], hull[3]]);
    }

    // 1. Find the farthest pair (i0, i2) on the hull (diagonal 1).
    let mut i0 = 0usize;
    let mut i2 = 2usize;
    let mut best_d2 = -1.0_f32;
    for a in 0..m {
        for b in (a + 1)..m {
            let dx = hull[b][0] - hull[a][0];
            let dy = hull[b][1] - hull[a][1];
            let d2 = dx * dx + dy * dy;
            if d2 > best_d2 {
                best_d2 = d2;
                i0 = a;
                i2 = b;
            }
        }
    }

    // 2. Find the farthest vertices on each side of diagonal (i0, i2).
    let tri_area = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
        ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) * 0.5
    };
    let mut i1 = (i0 + 1) % m;
    let mut best1 = -1.0_f32;
    let mut i3 = (i2 + 1) % m;
    let mut best3 = -1.0_f32;

    for k in 0..m {
        let a = tri_area(hull[i0], hull[i2], hull[k]);
        if a > best1 {
            best1 = a;
            i1 = k;
        }
        if -a > best3 {
            best3 = -a;
            i3 = k;
        }
    }
    if best1 <= 1.0 || best3 <= 1.0 {
        return None;
    }

    // 3. Coordinate ascent: refine each vertex while keeping it on its own side of the diagonal.
    let mut idx = [i0, i1, i2, i3];
    for _ in 0..3 {
        for slot in 0..4 {
            let prev = hull[idx[(slot + 3) % 4]];
            let next = hull[idx[(slot + 1) % 4]];
            let cur_signed = tri_area(prev, hull[idx[slot]], next);
            let sign = if cur_signed >= 0.0 { 1.0 } else { -1.0 };
            let mut best_k = idx[slot];
            let mut best_a = cur_signed * sign;
            for (k, &pt) in hull.iter().enumerate() {
                let a = tri_area(prev, pt, next) * sign;
                if a > best_a {
                    best_a = a;
                    best_k = k;
                }
            }
            idx[slot] = best_k;
        }
    }

    Some([hull[idx[0]], hull[idx[1]], hull[idx[2]], hull[idx[3]]])
}

/// Refines quad corners to sub-pixel precision by fitting lines to the interior of each edge.
fn refine_quad_edges(boundary: &[[f32; 2]], quad: &[[f32; 2]; 4]) -> Option<[[f32; 2]; 4]> {
    let mut lines = [[0.0_f32; 3]; 4]; // ax + by + c = 0
    for e in 0..4 {
        let a = quad[e];
        let b = quad[(e + 1) % 4];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = (dx * dx + dy * dy).sqrt();
        if len < 6.0 {
            return None;
        }
        let ux = dx / len;
        let uy = dy / len;

        // Collect boundary points close to the middle 70% of segment (a, b).
        let mut pts = Vec::new();
        for &p in boundary {
            let rx = p[0] - a[0];
            let ry = p[1] - a[1];
            let proj = rx * ux + ry * uy;
            if proj > len * 0.15 && proj < len * 0.85 {
                let perp = (rx * (-uy) + ry * ux).abs();
                if perp < 2.5 {
                    pts.push(p);
                }
            }
        }
        lines[e] = fit_line_2d(&pts)?;
    }

    let mut out = [[0.0_f32; 2]; 4];
    for i in 0..4 {
        let l1 = lines[(i + 3) % 4];
        let l2 = lines[i];
        let det = l1[0] * l2[1] - l2[0] * l1[1];
        if det.abs() < 1e-6 {
            return None;
        }
        out[i] = [
            (l1[1] * l2[2] - l2[1] * l1[2]) / det,
            (l2[0] * l1[2] - l1[0] * l2[2]) / det,
        ];
    }
    Some(out)
}

fn fit_line_2d(pts: &[[f32; 2]]) -> Option<[f32; 3]> {
    if pts.len() < 3 {
        return None;
    }
    let n = pts.len() as f32;
    let mx = pts.iter().map(|p| p[0]).sum::<f32>() / n;
    let my = pts.iter().map(|p| p[1]).sum::<f32>() / n;
    let mut sxx = 0.0_f32;
    let mut sxy = 0.0_f32;
    let mut syy = 0.0_f32;
    for p in pts {
        let dx = p[0] - mx;
        let dy = p[1] - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    // Normal is the eigenvector of the smallest eigenvalue of the 2x2 covariance matrix.
    let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let (st, ct) = theta.sin_cos();
    let nx = -st;
    let ny = ct;
    let c = -(nx * mx + ny * my);
    Some([nx, ny, c])
}

/// Orders 4 corners clockwise in image coordinates (`+X` right, `+Y` down) starting at top-left.
fn order_corners_cw(mut c: [[f32; 2]; 4]) -> [[f32; 2]; 4] {
    let cx = (c[0][0] + c[1][0] + c[2][0] + c[3][0]) * 0.25;
    let cy = (c[0][1] + c[1][1] + c[2][1] + c[3][1]) * 0.25;
    // Sort by angle around centroid in image space (clockwise from -X/-Y).
    c.sort_by(|a, b| {
        let aa = (a[1] - cy).atan2(a[0] - cx);
        let ba = (b[1] - cy).atan2(b[0] - cx);
        aa.total_cmp(&ba)
    });
    // Rotate array so the corner with minimum (x + y) (top-left) is index 0.
    let mut tl = 0usize;
    let mut best = f32::INFINITY;
    for (i, p) in c.iter().enumerate() {
        let s = p[0] + p[1];
        if s < best {
            best = s;
            tl = i;
        }
    }
    [c[tl], c[(tl + 1) % 4], c[(tl + 2) % 4], c[(tl + 3) % 4]]
}

fn quad_area(c: &[[f32; 2]; 4]) -> f32 {
    let mut s = 0.0_f32;
    for i in 0..4 {
        let j = (i + 1) % 4;
        s += c[i][0] * c[j][1] - c[j][0] * c[i][1];
    }
    (s * 0.5).abs()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn geometry_helpers_cover_degenerate_and_regular_shapes() {
        assert_eq!(polygon_area(&[]), 0.0);
        assert_eq!(polygon_area(&[[0.0, 0.0], [1.0, 0.0]]), 0.0);
        assert_eq!(
            polygon_area(&[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]]),
            4.0
        );
        assert_eq!(convex_hull(&[[0.0, 0.0], [1.0, 1.0]]).len(), 2);

        let square = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        assert_eq!(quad_area(&square), 4.0);
        assert!(max_area_quad(&square).is_some());
        assert!(max_area_quad(&square[..3]).is_none());
        assert_eq!(
            order_corners_cw([square[2], square[0], square[3], square[1]]),
            square
        );

        let mut raw_boundary = Vec::new();
        for index in 0..20 {
            let value = 10.0 + index as f32;
            raw_boundary.push([value, 10.0]);
            raw_boundary.push([30.0, value]);
            raw_boundary.push([30.0 - (index as f32), 30.0]);
            raw_boundary.push([10.0, 30.0 - (index as f32)]);
        }
        let boundary = convex_hull(&raw_boundary);
        assert!(max_area_quad(&boundary).is_some());
        assert!(fit_quad_to_boundary(&boundary, 0.85).is_some());
        assert!(fit_quad_to_boundary(&[[0.0; 2]; 3], 0.85).is_none());
        assert!(fit_quad_to_boundary(&[[0.0; 2]; 20], 0.85).is_none());
    }

    #[test]
    fn edge_refinement_reports_bad_lines_and_recovers_axis_aligned_square() {
        assert!(fit_line_2d(&[]).is_none());
        assert!(fit_line_2d(&[[0.0, 0.0], [1.0, 1.0]]).is_none());
        let line = fit_line_2d(&[[0.0, 2.0], [1.0, 2.0], [2.0, 2.0]]).unwrap();
        assert!((line[0] * 1.0 + line[1] * 2.0 + line[2]).abs() < 1e-3);

        let quad = [[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]];
        let mut boundary = Vec::new();
        for i in 0..20 {
            let v = 10.0 + i as f32;
            boundary.push([v, 10.0]);
            boundary.push([v, 30.0]);
            boundary.push([10.0, v]);
            boundary.push([30.0, v]);
        }
        let refined = refine_quad_edges(&boundary, &quad).unwrap();
        for expected in quad {
            assert!(refined.iter().any(|corner| {
                (corner[0] - expected[0]).abs() < 0.1 && (corner[1] - expected[1]).abs() < 0.1
            }));
        }

        let tiny = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        assert!(refine_quad_edges(&boundary, &tiny).is_none());
        assert!(refine_quad_edges(&[], &quad).is_none());
    }

    fn pts(raw: &[(f32, f32)]) -> Vec<[f32; 2]> {
        raw.iter().map(|&(x, y)| [x, y]).collect()
    }

    #[test]
    fn polygon_area_and_hull_handle_triangles_and_near_duplicates_exactly() {
        // Three vertices are already a polygon (the `< 3` guard is not `<= 3`).
        assert_eq!(polygon_area(&[[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]]), 6.0);

        // A single point is its own hull; three points come back in hull (not sorted) order.
        assert_eq!(convex_hull(&[[3.0, 4.0]]), vec![[3.0, 4.0]]);
        assert_eq!(
            convex_hull(&pts(&[(0.0, 0.0), (5.0, 5.0), (10.0, 0.0)])),
            pts(&[(0.0, 0.0), (10.0, 0.0), (5.0, 5.0)])
        );
        // Points closer than 1e-4 in both coordinates are merged before the hull is built, so a
        // near-duplicate pair plus one point is two points, not a sliver triangle.
        assert_eq!(
            convex_hull(&pts(&[(10.0, 10.0), (10.000_05, 10.0), (15.0, 20.0)])),
            pts(&[(10.0, 10.0), (15.0, 20.0)])
        );
        assert_eq!(
            convex_hull(&pts(&[(10.0, 10.0), (10.0, 10.000_05), (15.0, 20.0)])),
            pts(&[(10.0, 10.0), (15.0, 20.0)])
        );
        // Exactly 1e-4 apart is not a duplicate (strict comparison) in either coordinate.
        assert_eq!(
            convex_hull(&pts(&[(0.0, 0.0), (1.0e-4, 0.0), (5.0, 10.0)])),
            pts(&[(0.0, 0.0), (1.0e-4, 0.0), (5.0, 10.0)])
        );
        assert_eq!(
            convex_hull(&pts(&[(0.0, 0.0), (0.0, 1.0e-4), (5.0, 10.0)])).len(),
            3
        );
    }

    #[test]
    fn max_area_quad_returns_the_exact_vertices_of_hand_checked_hulls() {
        // Hulls in `convex_hull` order. Integer coordinates keep every area exact in f32, so the
        // diagonal search, both side searches and the coordinate ascent are pinned vertex by vertex.
        let a = pts(&[
            (28.0, 200.0),
            (29.0, 199.0),
            (32.0, 199.0),
            (32.0, 200.0),
            (29.0, 202.0),
        ]);
        assert_eq!(convex_hull(&a), a);
        assert_eq!(
            max_area_quad(&a),
            Some([[32.0, 199.0], [28.0, 200.0], [29.0, 202.0], [32.0, 200.0]])
        );
        let c = pts(&[
            (-3.0, -3.0),
            (3.0, -4.0),
            (5.0, 0.0),
            (4.0, 2.0),
            (-1.0, 4.0),
        ]);
        assert_eq!(convex_hull(&c), c);
        assert_eq!(
            max_area_quad(&c),
            Some([[3.0, -4.0], [-3.0, -3.0], [-1.0, 4.0], [5.0, 0.0]])
        );
        // Every vertex lies within one unit of area of the longest diagonal on one side, so there
        // is no quad: the ">1 on both sides" rule rejects it.
        let thin = pts(&[
            (28.0, 200.0),
            (30.0, 199.0),
            (32.0, 199.0),
            (32.0, 201.0),
            (30.0, 202.0),
        ]);
        assert_eq!(convex_hull(&thin), thin);
        assert_eq!(max_area_quad(&thin), None);
    }

    #[test]
    fn fit_quad_applies_each_floor_on_the_documented_side() {
        // A 10 x 10 square sampled at every pixel: quad and hull areas are exactly 100 px^2, which
        // is accepted (`< 100` rejects), also with the strictest fill ratio of 1.0.
        let mut square = Vec::new();
        for i in 0..10 {
            let v = i as f32;
            square.push([20.0 + v, 20.0]);
            square.push([30.0, 20.0 + v]);
            square.push([30.0 - v, 30.0]);
            square.push([20.0, 30.0 - v]);
        }
        let expected = [[20.0, 20.0], [30.0, 20.0], [30.0, 30.0], [20.0, 30.0]];
        for ratio in [0.85, 1.0] {
            let found = fit_quad_to_boundary(&square, ratio).unwrap();
            for (f, e) in found.iter().zip(&expected) {
                assert!(
                    (f[0] - e[0]).abs() < 1e-4 && (f[1] - e[1]).abs() < 1e-4,
                    "{found:?}"
                );
            }
        }
        // A pentagon whose best quad covers 98.5 px^2 of a 114.5 px^2 hull: the quad-area floor
        // rejects it even when the fill-ratio check is switched off.
        let pentagon = pts(&[
            (33.0, 41.0),
            (34.0, 36.0),
            (41.0, 33.0),
            (47.0, 42.0),
            (40.0, 47.0),
        ]);
        assert_eq!(polygon_area(&pentagon), 114.5);
        assert_eq!(quad_area(&max_area_quad(&pentagon).unwrap()), 98.5);
        assert_eq!(fit_quad_to_boundary(&pentagon, 0.0), None);
        // Kites of area exactly 100 whose flattest corner triangle holds 3 % (kept: the rule is
        // `< 3 %`) and 2 % (rejected) of the quad area.
        let kept = pts(&[(10.0, 10.0), (11.0, 7.0), (12.0, 10.0), (11.0, 107.0)]);
        assert!(fit_quad_to_boundary(&kept, 0.85).is_some());
        let flat = pts(&[(10.0, 10.0), (11.0, 8.0), (12.0, 10.0), (11.0, 108.0)]);
        assert_eq!(quad_area(&[flat[0], flat[1], flat[2], flat[3]]), 100.0);
        assert_eq!(fit_quad_to_boundary(&flat, 0.0), None);
    }

    #[test]
    fn corners_are_ordered_clockwise_from_the_smallest_x_plus_y() {
        // Image coordinates (+y down): TL, TR, BR, BL.
        assert_eq!(
            order_corners_cw([[21.0, 33.0], [7.0, 54.0], [15.0, 69.0], [31.0, 58.0]]),
            [[21.0, 33.0], [31.0, 58.0], [15.0, 69.0], [7.0, 54.0]]
        );
        assert_eq!(
            order_corners_cw([[12.0, 2.0], [20.0, 8.0], [14.0, 18.0], [2.0, 10.0]]),
            [[2.0, 10.0], [12.0, 2.0], [20.0, 8.0], [14.0, 18.0]]
        );
        // A diamond ties (4, 0) and (0, 4) on x + y = 4; the first in angle order wins.
        assert_eq!(
            order_corners_cw([[4.0, 8.0], [0.0, 4.0], [4.0, 0.0], [8.0, 4.0]]),
            [[4.0, 0.0], [8.0, 4.0], [4.0, 8.0], [0.0, 4.0]]
        );
    }

    #[test]
    fn edge_refinement_uses_a_strict_band_and_refuses_parallel_neighbours() {
        let quad = [[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]];
        let mut boundary = Vec::new();
        for i in 0..=20 {
            let v = 10.0 + i as f32;
            boundary.extend([[v, 10.0], [v, 30.0], [10.0, v], [30.0, v]]);
        }
        // A stray sample exactly 2.5 px from the top edge is outside the `< 2.5` band, so the
        // corners stay exact; inside the band it would pull the top line down.
        boundary.push([20.0, 12.5]);
        let refined = refine_quad_edges(&boundary, &quad).unwrap();
        for (found, expected) in refined.iter().zip(&quad) {
            assert!(
                (found[0] - expected[0]).abs() < 1e-3 && (found[1] - expected[1]).abs() < 1e-3,
                "{refined:?}"
            );
        }

        // Corner 0 of this quad sits in the middle of a straight run (edges 3 and 0 both lie on
        // y = 10), so the two lines are parallel (det = 0) and there is no corner to refine.
        let straight = [[20.0, 10.0], [40.0, 10.0], [40.0, 50.0], [0.0, 10.0]];
        let mut run = Vec::new();
        for i in 0..=40 {
            let t = i as f32;
            run.push([t, 10.0]);
            run.push([t, 10.0 + t]);
        }
        for i in 0..=40 {
            run.push([40.0, 10.0 + i as f32]);
        }
        assert_eq!(refine_quad_edges(&run, &straight), None);
    }

    #[test]
    fn edge_refinement_refuses_edges_shorter_than_6_pixels() {
        // Densely sampled w x 40 rectangles: every edge has enough samples for a line fit, so
        // only the length floor decides. 6 px is accepted, 5.75 px is not.
        let rectangle = |w: f32| {
            let quad = [[0.0, 0.0], [w, 0.0], [w, 40.0], [0.0, 40.0]];
            let mut boundary = Vec::new();
            for i in 0..=160 {
                let t = i as f32 * 0.25;
                boundary.extend([[0.0, t], [w, t]]);
                if t <= w {
                    boundary.extend([[t, 0.0], [t, 40.0]]);
                }
            }
            refine_quad_edges(&boundary, &quad)
        };
        let accepted = rectangle(6.0).unwrap();
        assert!((accepted[1][0] - 6.0).abs() < 1e-3, "{accepted:?}");
        assert_eq!(rectangle(5.75), None);
    }

    #[test]
    fn edge_refinement_uses_only_samples_strictly_inside_the_middle_70_percent() {
        // Top edge (10, 10) -> (30, 10): 20 * 0.15 and 20 * 0.85 round to exactly 3 and 17 in
        // f32, so a stray sample 1 px off the edge at x = 13 or x = 27 sits exactly on the window
        // limit. It must be ignored: the corners stay exact.
        let quad = [[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]];
        for stray in [[13.0, 11.0], [27.0, 11.0]] {
            let mut boundary = Vec::new();
            for i in 0..=20 {
                let v = 10.0 + i as f32;
                boundary.extend([[v, 10.0], [v, 30.0], [10.0, v], [30.0, v]]);
            }
            boundary.push(stray);
            let refined = refine_quad_edges(&boundary, &quad).unwrap();
            for (found, expected) in refined.iter().zip(&quad) {
                assert!(
                    (found[0] - expected[0]).abs() < 1e-4 && (found[1] - expected[1]).abs() < 1e-4,
                    "{stray:?}: {refined:?}"
                );
            }
            // Just inside the window the same sample does move the corners.
            let inside = [stray[0] + if stray[0] < 20.0 { 0.25 } else { -0.25 }, 11.0];
            *boundary.last_mut().unwrap() = inside;
            let moved = refine_quad_edges(&boundary, &quad).unwrap();
            assert!((moved[0][1] - 10.0).abs() > 1e-3, "{inside:?}: {moved:?}");
        }
    }

    /// Reference implementation of [`adaptive_binarize`]: sums every window pixel directly.
    fn brute_force_binary(gray: &[u8], w: usize, h: usize, r: usize, offset: i32) -> Vec<u8> {
        let mut out = vec![0u8; w * h];
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let (mut sum, mut count) = (0u32, 0u32);
                for wy in y.saturating_sub(r)..=(y + r).min(h - 1) {
                    for wx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                        sum += u32::from(gray[wy * w + wx]);
                        count += 1;
                    }
                }
                let mean = (sum / count) as i32;
                out[y * w + x] = u8::from(i32::from(gray[y * w + x]) + offset < mean);
            }
        }
        out
    }

    #[test]
    fn adaptive_threshold_matches_a_direct_window_mean_and_is_strict() {
        // Pseudo-random image, so every window position, clipping case and size is exercised.
        let (w, h) = (17, 13);
        let mut state = 0x2545_f491_u32;
        let gray: Vec<u8> = (0..w * h)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (state >> 16) as u8
            })
            .collect();
        for radius in [3, 4, 7] {
            for offset in [-20, 0, 18, 40] {
                assert_eq!(
                    adaptive_binarize(&gray, w, h, radius, offset),
                    brute_force_binary(&gray, w, h, radius, offset),
                    "radius {radius} offset {offset}"
                );
            }
        }

        // 5 x 5 of 100 with a 50 in the middle and two 0s; radius 3 covers the whole image from
        // every interior pixel, so each mean is (22 * 100 + 50) / 25 = 90. 50 + 39 < 90 marks the
        // centre, 50 + 40 = 90 does not (strict). The frame is never marked, however dark.
        let mut small = vec![100_u8; 25];
        small[12] = 50;
        small[10] = 0;
        small[6] = 0;
        let marked = adaptive_binarize(&small, 5, 5, 3, 39);
        assert_eq!(marked[12], 1);
        assert_eq!(marked[6], 1);
        assert_eq!(marked[10], 0, "frame pixel");
        assert_eq!(marked.iter().map(|&v| usize::from(v)).sum::<usize>(), 2);
        assert_eq!(adaptive_binarize(&small, 5, 5, 3, 40)[12], 0);
    }

    #[test]
    fn flood_fill_reports_area_border_contact_and_exact_boundary_samples() {
        let (w, h) = (9, 8);
        let mut binary = vec![0u8; w * h];
        // A 3 x 2 block at x = 3..=5, y = 3..=4.
        for y in 3..=4 {
            for x in 3..=5 {
                binary[y * w + x] = 1;
            }
        }
        let mut visited = vec![0u8; w * h];
        let mut queue = Vec::new();
        let blob = flood_blob(&binary, &mut visited, &mut queue, w, h, (3, 3));
        assert_eq!(blob.area, 6);
        assert!(!blob.touches_border);
        assert_eq!(visited, binary);
        // Breadth-first order; corner pixels move half a pixel along the diagonal.
        let d = 0.5 * std::f32::consts::FRAC_1_SQRT_2;
        let expected = [
            [3.5 - d, 3.5 - d],
            [4.5, 3.0],
            [3.5 - d, 4.5 + d],
            [5.5 + d, 3.5 - d],
            [4.5, 5.0],
            [5.5 + d, 4.5 + d],
        ];
        assert_eq!(blob.boundary.len(), expected.len());
        for (found, want) in blob.boundary.iter().zip(&expected) {
            assert!(
                (found[0] - want[0]).abs() < 1e-6 && (found[1] - want[1]).abs() < 1e-6,
                "{:?}",
                blob.boundary
            );
        }

        // A vertical bar one pixel wide: its end pixels step half a pixel straight out, its middle
        // pixel has background left and right (cancelling), so it keeps its centre.
        let mut bar = vec![0u8; w * h];
        for y in 2..=4 {
            bar[y * w + 6] = 1;
        }
        let mut visited = vec![0u8; w * h];
        let blob = flood_blob(&bar, &mut visited, &mut queue, w, h, (6, 2));
        assert_eq!(blob.area, 3);
        assert_eq!(blob.boundary, vec![[6.5, 2.0], [6.5, 3.5], [6.5, 5.0]]);

        // Touching the two outer rows or columns on any side counts as touching the border.
        for (x, y) in [(1, 4), (4, 1), (w - 2, 4), (4, h - 2), (2, 4), (4, 2)] {
            let mut single = vec![0u8; w * h];
            single[y * w + x] = 1;
            let mut visited = vec![0u8; w * h];
            let blob = flood_blob(&single, &mut visited, &mut queue, w, h, (x, y));
            let expected = x <= 1 || y <= 1 || x >= w - 2 || y >= h - 2;
            assert_eq!(blob.touches_border, expected, "({x}, {y})");
            assert_eq!(blob.area, 1);
            assert_eq!(blob.boundary, vec![[x as f32 + 0.5, y as f32 + 0.5]]);
        }
    }
}
