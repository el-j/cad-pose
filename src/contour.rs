//! View-dependent outline (silhouette) points of a CAD mesh.
//!
//! [`EdgeModel`](crate::EdgeModel) keeps only sharp creases and open boundaries, which is all a
//! boxy part shows. The outline of a rounded part runs along *smooth* edges whose position on the
//! mesh depends on where the camera is. [`ContourModel`] therefore samples every interior
//! (two-triangle) edge once and picks, per viewpoint, the points whose two adjacent faces point to
//! opposite sides of the camera.

use crate::edge_model::{
    EdgePoint, KeptSegment, adapted_spacing, cap_max_points, collect_edge_records, kept_segment,
    sample_count, sanitize_sample_spacing, segment_sample,
};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Configuration for sampling the interior edges of a mesh into a [`ContourModel`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ContourConfig {
    /// Target spacing between sampled points along edges (in mesh units, e.g., `0.01` = 10 mm).
    /// Non-positive and non-finite values use the default. Default: `0.01`.
    pub sample_spacing: f32,
    /// Maximum number of sampled points to retain. Values above `1 << 20` are capped.
    /// Default: `4000`.
    ///
    /// The budget is spread over the whole mesh, never spent on a prefix of it; see
    /// [`ContourModel::from_triangles`] for the exact rule.
    pub max_points: usize,
}

impl Default for ContourConfig {
    fn default() -> Self {
        Self {
            sample_spacing: 0.01,
            max_points: 4000,
        }
    }
}

/// Sampled interior edges of a CAD mesh, from which the outline for a given viewpoint is selected.
///
/// Every point has `normal_b == Some(..)`: only edges shared by exactly two valid triangles are
/// sampled. Open boundary edges belong to [`EdgeModel`](crate::EdgeModel), and non-manifold
/// edges (three or more triangles) have no well-defined outline and are skipped. An edge whose
/// two sides use different vertex indices (for example vertices duplicated along a hard edge for
/// split normals) is two boundary edges to the mesh, so it is not part of this model either.
/// While `max_points` is not reached, points are sampled with the same midpoint rule and spacing
/// adaptation as `EdgeModel`, so both models agree on shared edges.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ContourModel {
    /// Sampled 3D points on interior edges, in object coordinates.
    pub points: Vec<EdgePoint>,
}

impl ContourModel {
    /// Samples every interior edge of an indexed triangle mesh.
    ///
    /// Triangles with an out-of-range index or a (near-)zero area are ignored. Interior edges are
    /// taken in order of their vertex indices `(a, b)`, `a < b`, and each is sampled at evenly
    /// spaced midpoints, so the result is deterministic.
    ///
    /// Point budget (`max_points`, after capping), with `E` interior edges:
    /// - If sampling every edge as `EdgeModel` does (spacing widened to total length /
    ///   `max_points`, at least one point per edge) fits the budget, that is the result.
    /// - Otherwise, if `E <= max_points`, every edge keeps at least one point and the remaining
    ///   `max_points - E` points are shared out in proportion to edge length (largest remainders
    ///   first, ties to the earlier edge). Exactly `max_points` points result.
    /// - Otherwise (`E > max_points`, a dense mesh), the edges at sorted positions
    ///   `floor(k * E / max_points)` for `k` in `0..max_points` get one midpoint each: an even
    ///   stride over the whole edge list, not a prefix of it. Exactly `max_points` points result.
    #[must_use]
    pub fn from_triangles(
        vertices: &[[f32; 3]],
        indices: &[[u32; 3]],
        config: ContourConfig,
    ) -> Self {
        let sample_spacing = sanitize_sample_spacing(config.sample_spacing);
        let max_points = cap_max_points(config.max_points);
        // Only edges shared by exactly two triangles have a well-defined outline.
        let segments: Vec<KeptSegment> = collect_edge_records(vertices, indices)
            .iter()
            .filter(|rec| rec.faces == 2)
            .filter_map(|rec| kept_segment(vertices, rec, 0))
            .collect();
        Self {
            points: sample_within_budget(&segments, sample_spacing, max_points),
        }
    }

    /// Returns the points on the outline seen from `camera_origin_obj` (camera centre in object
    /// coordinates).
    ///
    /// A point is on the outline when exactly one of its two face normals faces the camera:
    /// `dot(n, camera - pos)` is positive for one normal and not positive for the other. A face
    /// seen exactly edge-on (dot product zero) does not face the camera. Points without a second
    /// normal are never returned.
    ///
    /// The face normals are the stored ones, oriented by triangle winding, so the mesh is assumed
    /// to be consistently wound. There is no occlusion test: an outline edge hidden behind another
    /// part of the mesh is still returned.
    pub fn silhouette_points(
        &self,
        camera_origin_obj: [f32; 3],
    ) -> impl Iterator<Item = &EdgePoint> {
        self.points
            .iter()
            .filter(move |p| is_silhouette(p, camera_origin_obj))
    }

    /// Number of sampled points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns `true` if the model has no sampled points.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

/// `true` when exactly one of the two face normals of `p` faces `camera`.
pub(crate) fn is_silhouette(p: &EdgePoint, camera: [f32; 3]) -> bool {
    let Some(normal_b) = p.normal_b else {
        return false;
    };
    let view = [
        camera[0] - p.pos[0],
        camera[1] - p.pos[1],
        camera[2] - p.pos[2],
    ];
    let faces = |n: [f32; 3]| n[0] * view[0] + n[1] * view[1] + n[2] * view[2] > 0.0;
    faces(p.normal_a) != faces(normal_b)
}

/// Samples `segments` within `max_points` (see [`ContourModel::from_triangles`] for the rule).
fn sample_within_budget(
    segments: &[KeptSegment],
    sample_spacing: f32,
    max_points: usize,
) -> Vec<EdgePoint> {
    // No guard for empty input or a zero budget is needed: with no segments nothing is sampled,
    // and with `max_points == 0` any segment takes the stride branch over an empty range.
    let edges = segments.len();
    if edges > max_points {
        return (0..max_points)
            .map(|k| segment_sample(&segments[stride_index(k, edges, max_points)], 0, 1))
            .collect();
    }
    let spacing = adapted_spacing(segments, sample_spacing, max_points);
    let mut steps: Vec<usize> = segments
        .iter()
        .map(|seg| sample_count(seg.len, spacing))
        .collect();
    if steps.iter().sum::<usize>() > max_points {
        steps = share_out(segments, max_points);
    }
    let mut points = Vec::with_capacity(steps.iter().sum());
    for (seg, &n) in segments.iter().zip(&steps) {
        points.extend((0..n).map(|s| segment_sample(seg, s, n)));
    }
    points
}

/// Position `floor(k * edges / budget)` of the `k`-th of `budget` evenly strided edges.
fn stride_index(k: usize, edges: usize, budget: usize) -> usize {
    // u128 so the product cannot overflow; the quotient is below `edges`.
    (k as u128 * edges as u128 / budget as u128) as usize
}

/// Points per segment when every segment gets one and the other `budget - segments.len()` are
/// shared out by length with the largest-remainder method. Requires
/// `segments.len() <= budget`; the counts add up to exactly `budget`.
fn share_out(segments: &[KeptSegment], budget: usize) -> Vec<usize> {
    let extra = (budget - segments.len()) as f64;
    let total: f64 = segments.iter().map(|seg| f64::from(seg.len)).sum();
    let shares: Vec<f64> = segments
        .iter()
        .map(|seg| f64::from(seg.len) * extra / total)
        .collect();
    // In f64 the shares add up to `extra` within a relative error of about n * 2^-52 with
    // n, extra <= 2^20, far below 1, so the floors never add up to more than `extra` and the
    // remaining count is at most the number of segments.
    let mut steps: Vec<usize> = shares.iter().map(|s| 1 + s.floor() as usize).collect();
    let used: usize = steps.iter().sum();
    let mut order: Vec<usize> = (0..segments.len()).collect();
    order.sort_by(|&i, &j| {
        let (fi, fj) = (shares[i] - shares[i].floor(), shares[j] - shares[j].floor());
        fj.total_cmp(&fi).then(i.cmp(&j))
    });
    for &i in order.iter().take(budget.saturating_sub(used)) {
        steps[i] += 1;
    }
    steps
}
