//! View-dependent outline (silhouette) points of a CAD mesh.
//!
//! [`EdgeModel`](crate::EdgeModel) keeps only sharp creases and open boundaries, which is all a
//! boxy part shows. The outline of a rounded part runs along *smooth* edges whose position on the
//! mesh depends on where the camera is. [`ContourModel`] therefore samples every interior
//! (two-triangle) edge once and picks, per viewpoint, the points whose two adjacent faces point to
//! opposite sides of the camera.

use crate::edge_model::{
    EdgePoint, KeptSegment, cap_max_points, collect_edge_records, kept_segment, sample_segments,
    sanitize_sample_spacing,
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
    /// Maximum number of sampled points to retain; the spacing widens so the whole mesh fits.
    /// Values above `1 << 20` are capped. Default: `4000`.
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
/// edges (three or more triangles) have no well-defined outline and are skipped. Points are
/// sampled with the same midpoint rule and spacing adaptation as `EdgeModel`, so both models
/// agree on shared edges.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct ContourModel {
    /// Sampled 3D points on interior edges, in object coordinates.
    pub points: Vec<EdgePoint>,
}

impl ContourModel {
    /// Samples every interior edge of an indexed triangle mesh.
    ///
    /// Triangles with an out-of-range index or a (near-)zero area are ignored. The result is
    /// deterministic: the same mesh and configuration always give the same points in the same
    /// order, including which points survive when `max_points` truncates.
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
            points: sample_segments(segments, sample_spacing, max_points),
        }
    }

    /// Returns the points on the outline seen from `camera_origin_obj` (camera centre in object
    /// coordinates).
    ///
    /// A point is on the outline when exactly one of its two face normals faces the camera:
    /// `dot(n, camera - pos)` is positive for one normal and not positive for the other. A face
    /// seen exactly edge-on (dot product zero) does not face the camera. Points without a second
    /// normal are never returned.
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
fn is_silhouette(p: &EdgePoint, camera: [f32; 3]) -> bool {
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
