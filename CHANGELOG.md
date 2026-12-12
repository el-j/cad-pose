# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `solve_markerless_pose_detailed` and `MarkerlessSolution`, reporting how many correspondences the pose was
  fitted from and `inlier_fraction()`, so callers can judge fit quality (the RMSE covers inliers only and is
  exact for four points). `solve_markerless_pose` is unchanged. (#9)
- `PoseError::LowObjectConfidence { got, min }`, returned instead of a misleading
  `InsufficientMarkerlessCorrespondences { got: 0 }` when the object confidence is below the minimum. (#10)

### Changed

- **Breaking:** `PoseError` is now `#[non_exhaustive]`, and has a new variant. Exhaustive `match`es need a wildcard
  arm; this needs a 0.2.0 release.

## [0.1.1] - 2026-12-12

### Fixed

- `EdgeModel::from_tagged_submeshes` no longer depends on `HashMap` iteration order: edges are sorted before
  sampling, so the same mesh always yields the same model, including which edges survive a `max_points` cap.
- `solve_markerless_pose` feeds correspondences to PnP/RANSAC in keypoint-id order, so identical input gives an
  identical solution.

### Changed

- Added backend-independent markerless pose initialization from detector keypoints to CAD 3D
  keypoints via `ObjectDetection`, `ModelKeypoint`, and `ArSession::lock_from_object_detection`.
- Added radial-distortion inversion and distortion-aware PnP/Edge-ICP Jacobians.
- Corrected rendering projection orientation and bounded fiducial hit testing to marker pixels.
- Reoriented detected planes toward the camera for physically meaningful upward/downward classification.
- Split session lighting/plane geometry into its own tested internal module.
- Hardened ICP, quad-detector, image-workspace, and planar-marker configuration edge cases.
- Added a Makefile, Criterion benchmarks, per-module tests, dependency policy, and clean-room package validation.

## [0.1.0] - 2026-12-12

### Added

- Pure-Rust camera pose, pinhole projection, and coordinate conversion primitives.
- Triangle-mesh edge extraction and reusable pose-alignment workspaces.
- PnP, RANSAC-PnP, and planar quadrilateral pose solvers.
- Sobel/NMS edge detection, Euclidean distance transform, and robust `SE(3)` Edge-ICP.
- Quad detection, visual-inertial odometry, IMU attitude tracking, and pose smoothing.
- AR-style session, camera, frame, hit testing, plane, point-cloud, light estimate, and anchor APIs.
- Optional `glam` and `serde` integrations.
- Deterministic integration tests and runnable synthetic examples.
- Native Android CameraX/JNI and Linux V4L2 applications using live room camera tracking.

[Unreleased]: https://github.com/el-j/cad-pose/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/el-j/cad-pose/releases/tag/v0.1.0
