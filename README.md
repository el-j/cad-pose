# cad-pose

**Pure-Rust 3D CAD model-based 6DoF pose tracking** — zero C/C++ dependencies, zero OpenCV, zero CMake, `#![forbid(unsafe_code)]`.

`cad-pose` aligns known 3D triangle meshes to live grayscale camera frames in real time. It is designed for Augmented Reality (AR), robotics manipulation, and industrial inspection on mobile ARM, desktop, and embedded targets.

## Features

- **Crease & Silhouette Edge Extraction (`EdgeModel`):** Samples sharp dihedral edges ($\theta > \theta_{\text{crease}}$) and boundary edges from any triangle mesh, retaining adjacent face normals for fast runtime visibility and silhouette culling.
- **Pure-Rust 6DoF PnP (`solve_pnp`, `solve_pnp_ransac`, `solve_planar_quad`):** True 4-control-point EPnP, planar homography, and DLT via `nalgebra` SVD followed by Levenberg–Marquardt reprojection refinement.
- **Pure-Rust Fiducial Quad Detector (`detect_quads`, `detect_and_solve_quads`):** Integral-image adaptive thresholding, connected-component convex hull fitting, and sub-pixel edge-line intersection for instant marker-based cold-start lock under uneven lighting.
- **Pure-Rust 6DoF Visual-Inertial Odometry (`VisualInertialTracker`, `ImuAttitudeTracker`):** Grid-bucketed Shi-Tomasi corners, 2-level pyramidal Lucas–Kanade (KLT) optical flow with forward–backward outlier rejection, 200 Hz IMU attitude tracking, and IMU-derotated Huber 3D translation estimation.
- **Zero-Allocation Sobel + 1px NMS + $O(N)$ Euclidean Distance Transform:** Felzenszwalb & Huttenlocher separable distance transform with adaptive thresholding and exact nearest-edge coordinates inside a reusable `AlignerWorkspace`.
- **Huber/Cauchy-Weighted $\mathrm{SE}(3)$ Edge-ICP (`refine_edge_icp`):** Coarse-to-fine analytical Lie-algebra Gauss–Newton / Levenberg–Marquardt refinement that naturally rejects partial occlusions (hands, tools, reflections) in a few milliseconds with zero per-frame heap allocations.
- **Adaptive $\mathrm{SE}(3)$ Pose Smoother (`PoseSmoother`):** Smooths 6DoF poses (`SLERP` + `LERP`) without noticeable lag.

## Quick Example (ARCore-Style Session API)

```rust
use cad_pose::{ArSession, EdgeConfig, EdgeModel, SessionConfig, TrackingState};

let mut session = ArSession::new(SessionConfig {
    enable_quad_detection: true,
    ..SessionConfig::default()
});
session.set_cad_model(EdgeModel::from_triangles(&vertices, &indices, EdgeConfig::default()));
session.resume();

// Inside your camera / render loop:
session.push_imu(imu_sample);
let frame = session.update(&gray_frame, width, height, timestamp_ns, &intrinsics);

if frame.camera().tracking_state() == TrackingState::Tracking {
    let view = frame.camera().view_matrix();
    let proj = frame.camera().projection_matrix(0.05, 50.0);
    for hit in frame.hit_test(screen_x, screen_y) {
        let anchor_id = session.create_anchor(hit.hit_pose);
        // render 3D overlays anchored in world space...
    }
}
```

### Low-Level Building Blocks

All primitives (`solve_pnp`, `solve_pnp_ransac`, `solve_planar_quad`, `detect_and_solve_quads`, `VisualInertialTracker`, `refine_edge_icp`, `PoseSmoother`) are also exported directly for custom CV and robotics pipelines.

## Coordinate System

`cad-pose` uses a standard **right-handed optical camera frame**:
- `+X` right, `+Y` down, `+Z` forward (into the scene).
- `Pose6D` transforms points from **object space** into **camera optical space**: $p_{\text{cam}} = R \cdot p_{\text{obj}} + t$.
- Units are unit-agnostic (typically **meters**).

## License & Attribution

Licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE)).

Per Section 4(d) of Apache-2.0, distributions and derivative works must retain the attribution in [NOTICE](NOTICE) (crediting `cad-pose` / Repair Garage 3D).
