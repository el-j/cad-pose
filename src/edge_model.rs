//! 3D CAD crease and silhouette edge extraction for model-based tracking.

use nalgebra::Vector3;
use std::collections::HashMap;

const DEFAULT_SAMPLE_SPACING: f32 = 0.01;
const MAX_EDGE_POINTS: usize = 1 << 20;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Configuration for extracting trackable 3D edges from a triangle mesh.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct EdgeConfig {
    /// Minimum dihedral angle (degrees) between adjacent faces for an edge to be kept as a crease.
    /// Default: `35.0`.
    pub crease_angle_deg: f32,
    /// Target spacing between sampled points along edges (in mesh units, e.g., `0.01` = 10 mm).
    /// Non-positive and non-finite values use the default. Default: `0.01`.
    pub sample_spacing: f32,
    /// Maximum number of sampled edge points to retain (prevents dense CAD meshes from blowing
    /// the frame budget). Values above `1 << 20` are capped. Default: `1200`.
    pub max_points: usize,
    /// Include open boundary edges (edges belonging to only one triangle). Default: `true`.
    pub include_boundaries: bool,
}

impl Default for EdgeConfig {
    fn default() -> Self {
        Self {
            crease_angle_deg: 35.0,
            sample_spacing: 0.01,
            max_points: 1200,
            include_boundaries: true,
        }
    }
}

/// A single sampled 3D point on a CAD crease or boundary edge.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct EdgePoint {
    /// 3D point position in object coordinates.
    pub pos: [f32; 3],
    /// Unit tangent direction along the edge in object coordinates.
    pub dir: [f32; 3],
    /// Unit outward normal of the first adjacent triangle.
    pub normal_a: [f32; 3],
    /// Unit outward normal of the second adjacent triangle (`None` for boundary edges).
    pub normal_b: Option<[f32; 3]>,
    /// Optional user-defined tag (e.g., sub-mesh or part index).
    pub tag: u32,
}

impl EdgePoint {
    /// Returns `true` if at least one adjacent face of this edge faces the camera origin.
    #[inline]
    #[must_use]
    pub fn is_facing_camera(&self, cam_origin_obj: [f32; 3]) -> bool {
        let vx = cam_origin_obj[0] - self.pos[0];
        let vy = cam_origin_obj[1] - self.pos[1];
        let vz = cam_origin_obj[2] - self.pos[2];
        let dot_a = self.normal_a[0] * vx + self.normal_a[1] * vy + self.normal_a[2] * vz;
        if dot_a > 0.0 {
            return true;
        }
        match self.normal_b {
            Some(nb) => nb[0] * vx + nb[1] * vy + nb[2] * vz > 0.0,
            None => true,
        }
    }
}

/// Precomputed 3D edge representation of a CAD mesh for real-time Edge-ICP tracking.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct EdgeModel {
    /// Sampled 3D crease and boundary points.
    pub points: Vec<EdgePoint>,
}

/// Borrowed triangle sub-mesh with a user-defined tag (e.g., part or assembly ID).
#[derive(Debug, Clone, Copy)]
pub struct TaggedSubmesh<'a> {
    /// Vertex positions in object coordinates.
    pub vertices: &'a [[f32; 3]],
    /// Triangle index triples into `vertices`.
    pub indices: &'a [[u32; 3]],
    /// User-defined tag copied onto every extracted [`EdgePoint`].
    pub tag: u32,
}

/// A mesh edge kept for sampling, with the normals of its adjacent triangles.
pub(crate) struct KeptSegment {
    pub(crate) a: Vector3<f32>,
    pub(crate) b: Vector3<f32>,
    pub(crate) normal_a: Vector3<f32>,
    pub(crate) normal_b: Option<Vector3<f32>>,
    pub(crate) tag: u32,
    /// Length of the segment `b - a` (always greater than 1e-6).
    pub(crate) len: f32,
}

/// One undirected mesh edge with the unit normals of its first two adjacent triangles.
pub(crate) struct EdgeRecord {
    /// Smaller vertex index of the edge.
    pub(crate) a: u32,
    /// Larger vertex index of the edge.
    pub(crate) b: u32,
    /// Normal of the first valid triangle that uses this edge.
    pub(crate) normal_a: Vector3<f32>,
    /// Normal of the second valid triangle that uses this edge (`None` for a boundary edge).
    pub(crate) normal_b: Option<Vector3<f32>>,
    /// Number of valid triangles that use this edge (more than 2 on a non-manifold edge).
    pub(crate) faces: u32,
}

/// Returns the sanitized sample spacing: non-positive and non-finite values use the default.
pub(crate) fn sanitize_sample_spacing(sample_spacing: f32) -> f32 {
    if sample_spacing.is_finite() && sample_spacing > 0.0 {
        sample_spacing
    } else {
        DEFAULT_SAMPLE_SPACING
    }
}

/// Returns the point budget capped at the hard limit of `1 << 20` points.
pub(crate) fn cap_max_points(max_points: usize) -> usize {
    max_points.min(MAX_EDGE_POINTS)
}

/// Collects every undirected edge of the valid triangles of a mesh, sorted by vertex indices.
///
/// Triangles with an out-of-range index or a (near-)zero area are skipped. An edge used by more
/// than two triangles keeps the normals of the first two and counts every user in `faces`.
pub(crate) fn collect_edge_records(vertices: &[[f32; 3]], indices: &[[u32; 3]]) -> Vec<EdgeRecord> {
    let mut edges: HashMap<(u32, u32), EdgeRecord> = HashMap::with_capacity(indices.len() * 2);
    for tri in indices {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
            continue;
        }
        let p0 = Vector3::from(vertices[i0]);
        let p1 = Vector3::from(vertices[i1]);
        let p2 = Vector3::from(vertices[i2]);
        let cross = (p1 - p0).cross(&(p2 - p0));
        let area2 = cross.norm();
        if area2 <= 1e-9 {
            continue;
        }
        let normal = cross / area2;

        for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            let key = if u < v { (u, v) } else { (v, u) };
            edges
                .entry(key)
                .and_modify(|rec| {
                    if rec.normal_b.is_none() {
                        rec.normal_b = Some(normal);
                    }
                    rec.faces = rec.faces.saturating_add(1);
                })
                .or_insert(EdgeRecord {
                    a: key.0,
                    b: key.1,
                    normal_a: normal,
                    normal_b: None,
                    faces: 1,
                });
        }
    }

    // HashMap iteration order is random per instance; sort so the same mesh always yields the
    // same edge model (and the same subset when `max_points` truncates).
    let mut records: Vec<EdgeRecord> = edges.into_values().collect();
    records.sort_unstable_by_key(|r| (r.a, r.b));
    records
}

/// Turns an edge record into a segment to sample, or `None` when the edge is shorter than 1e-6.
pub(crate) fn kept_segment(
    vertices: &[[f32; 3]],
    rec: &EdgeRecord,
    tag: u32,
) -> Option<KeptSegment> {
    let pa = Vector3::from(vertices[rec.a as usize]);
    let pb = Vector3::from(vertices[rec.b as usize]);
    let len = (pb - pa).norm();
    (len > 1e-6).then_some(KeptSegment {
        a: pa,
        b: pb,
        normal_a: rec.normal_a,
        normal_b: rec.normal_b,
        tag,
        len,
    })
}

/// Returns the sample spacing actually used: `sample_spacing`, widened so that the summed length
/// of `segments` divided by the spacing does not exceed `max_points`, and at least `1e-5`.
pub(crate) fn adapted_spacing(
    segments: &[KeptSegment],
    sample_spacing: f32,
    max_points: usize,
) -> f32 {
    let total_length: f32 = segments.iter().map(|seg| seg.len).sum();
    let min_spacing = total_length / (max_points as f32);
    sample_spacing.max(min_spacing).max(1e-5)
}

/// Number of samples on a segment of length `len` at `spacing` (at least one).
pub(crate) fn sample_count(len: f32, spacing: f32) -> usize {
    ((len / spacing).ceil() as usize).max(1)
}

/// Sample `s` of `steps` evenly spaced midpoints on `seg` (corners are never sampled twice).
pub(crate) fn segment_sample(seg: &KeptSegment, s: usize, steps: usize) -> EdgePoint {
    let diff = seg.b - seg.a;
    let dir = diff / seg.len;
    let t = (s as f32 + 0.5) / (steps as f32);
    let p = seg.a + diff * t;
    EdgePoint {
        pos: [p.x, p.y, p.z],
        dir: [dir.x, dir.y, dir.z],
        normal_a: [seg.normal_a.x, seg.normal_a.y, seg.normal_a.z],
        normal_b: seg.normal_b.map(|n| [n.x, n.y, n.z]),
        tag: seg.tag,
    }
}

/// Samples segment midpoints at the [`adapted_spacing`], in segment order, and stops once
/// `max_points` points exist (later segments are then dropped).
fn sample_segments(
    segments: &[KeptSegment],
    sample_spacing: f32,
    max_points: usize,
) -> Vec<EdgePoint> {
    if segments.is_empty() || max_points == 0 {
        return Vec::new();
    }
    let spacing = adapted_spacing(segments, sample_spacing, max_points);
    let mut points = Vec::with_capacity(max_points.min(segments.len() * 4));
    for seg in segments {
        let steps = sample_count(seg.len, spacing);
        for s in 0..steps {
            if points.len() >= max_points {
                break;
            }
            points.push(segment_sample(seg, s, steps));
        }
        if points.len() >= max_points {
            break;
        }
    }
    points
}

impl EdgeModel {
    /// Extracts sharp crease and boundary edges from an indexed triangle mesh.
    #[must_use]
    pub fn from_triangles(vertices: &[[f32; 3]], indices: &[[u32; 3]], config: EdgeConfig) -> Self {
        Self::from_tagged_submeshes(
            &[TaggedSubmesh {
                vertices,
                indices,
                tag: 0,
            }],
            config,
        )
    }

    /// Extracts sharp crease and boundary edges from multiple tagged sub-meshes.
    #[must_use]
    pub fn from_tagged_submeshes(submeshes: &[TaggedSubmesh<'_>], config: EdgeConfig) -> Self {
        let crease_angle_deg = if config.crease_angle_deg.is_finite() {
            config.crease_angle_deg.clamp(0.0, 180.0)
        } else {
            EdgeConfig::default().crease_angle_deg
        };
        let sample_spacing = sanitize_sample_spacing(config.sample_spacing);
        let max_points = cap_max_points(config.max_points);
        let cos_thresh = crease_angle_deg.to_radians().cos();
        let mut kept_segments: Vec<KeptSegment> = Vec::new();

        for sub in submeshes {
            for rec in collect_edge_records(sub.vertices, sub.indices) {
                let keep = match rec.normal_b {
                    None => config.include_boundaries,
                    Some(nb) => rec.normal_a.dot(&nb) <= cos_thresh,
                };
                if !keep {
                    continue;
                }
                kept_segments.extend(kept_segment(sub.vertices, &rec, sub.tag));
            }
        }

        Self {
            points: sample_segments(&kept_segments, sample_spacing, max_points),
        }
    }

    /// Returns `true` if the model has no sampled edge points.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Number of sampled 3D edge points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }
}
