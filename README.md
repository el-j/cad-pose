# cad-pose

**Pure-Rust 3D CAD model-based 6DoF pose tracking** — zero C/C++ dependencies, zero OpenCV, zero CMake, `#![forbid(unsafe_code)]`.

`cad-pose` aligns known 3D triangle meshes to live grayscale camera frames in real time. It is designed for Augmented Reality (AR), robotics manipulation, and industrial inspection on mobile ARM, desktop, and embedded targets.

## Features

- **Crease & Silhouette Edge Extraction (`EdgeModel`):** Samples sharp dihedral edges ($\theta > \theta_{\text{crease}}$) and boundary edges from any triangle mesh, retaining adjacent face normals for fast runtime visibility and silhouette culling.
- **Pure-Rust 6DoF PnP (`solve_pnp`, `solve_pnp_ransac`, `solve_planar_quad`):** Efficient Perspective-n-Point (EPnP) via `nalgebra` SVD followed by Levenberg–Marquardt reprojection refinement, plus planar 4-corner homography pose estimation for fiducial targets.
- **Zero-Allocation Sobel + $O(N)$ Euclidean Distance Transform:** Felzenszwalb & Huttenlocher separable distance transform storing both distance and nearest-edge vector `(dx, dy)` inside a reusable `AlignerWorkspace`.
- **Huber-Weighted $\mathrm{SE}(3)$ Edge-ICP (`refine_edge_icp`):** Coarse-to-fine analytical Lie-algebra Gauss–Newton / Levenberg–Marquardt refinement that naturally rejects partial occlusions (hands, tools, reflections) in a few milliseconds with zero per-frame heap allocations.
- **Adaptive $\mathrm{SE}(3)$ Pose Smoother (`PoseSmoother`):** Smooths 6DoF poses (`SLERP` + `LERP`) without noticeable lag.

## Quick Example

```rust
use cad_pose::{
    AlignerWorkspace, EdgeConfig, EdgeModel, PinholeIntrinsics, Pose6D, refine_edge_icp,
};

let model = EdgeModel::from_triangles(&vertices, &indices, EdgeConfig::default());
let mut workspace = AlignerWorkspace::new(640, 360);

let refined = refine_edge_icp(
    &model,
    &gray_frame,
    640,
    360,
    &intrinsics,
    initial_pose,
    &mut workspace,
)?;
```

## Coordinate System

`cad-pose` uses a standard **right-handed optical camera frame**:
- `+X` right, `+Y` down, `+Z` forward (into the scene).
- `Pose6D` transforms points from **object space** into **camera optical space**: $p_{\text{cam}} = R \cdot p_{\text{obj}} + t$.
- Units are unit-agnostic (typically **meters**).

## License

Dual-licensed under **MIT** or **Apache-2.0**.
