# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `PointModel`, deterministic triangle/sub-mesh surface sampling, robust `refine_depth_icp`,
  point-to-plane refinement with point-to-point fallback, and `AlignmentQuality` for
  CAD-to-depth point-cloud pose registration.
- `cad_depth_alignment` example and a Criterion benchmark for synthetic depth-to-CAD alignment.

## [0.3.2] - 2026-12-13

### Added

- Stable unidentified-marker selection with ambiguity telemetry and a configurable
  `visual_fallback_timeout_ns`.
- `MarkerDefinition`, `IdentifiedMarkerObservation`, `solve_identified_marker`, and
  `ArSession::lock_from_identified_marker` for externally decoded marker IDs.
- `MarkerModelDefinition`, `IdentifiedMarkerSolution`, and `solve_identified_markers` for
  simultaneous identified targets with different quadrilateral shapes and physical layouts.
- Per-frame selected quad, candidate count, ambiguity, marker age, and explicit
  `AmbiguousMarkers` / `MarkerTimeout` failure reasons.
- Android Camera2 intrinsics/distortion fallback handling and live gyroscope/accelerometer input.
- Android tap-to-focus/meter controls, a scenario selector/reset UI, and multi-candidate cube
  rendering for single, moving, multiple, continuity, and marker-loss test cases.

## [0.3.1] - 2026-12-13

### Fixed

- The Android demo now uses AndroidX window-insets compatibility so help and tracking status
  remain visible above status/navigation bars on devices with edge-to-edge display behavior.

## [0.3.0] - 2026-12-12

### Added

- `FitQuality`, `MarkerlessAcceptance`, and `PoseGate` for a documented markerless acceptance
  recipe covering correspondence quality, depth, reprojection error, and temporal stability
  (#19).
- `ArSession::lock_from_solution` commits an already-gated pose and its intrinsics without
  running PnP a second time (#18).
- `RefinedPose::initial_robust_cost`, `final_robust_cost`, `improved()`, and
  `relative_improvement()` so consumers can verify that Edge-ICP actually helped (#17).
- `RansacConfig::min_inliers`, returning `PoseError::InsufficientInliers` when no trustworthy
  consensus is found, plus adaptive RANSAC iteration stopping (#13).
- `PinholeIntrinsics::is_valid`, `VioConfig::min_tracked_features`, duplicate-keypoint and
  insufficient-inlier error variants, and property-based hostile-input tests (#13-#16).
- The Android demo's in-app usage guide and explicit marker-relative/visual-fallback states.

### Changed

- Raised the crate and native-demo MSRV to Rust 1.100.1 and upgraded direct dependencies to
  `nalgebra 0.35`, `criterion 0.8.2`, `proptest 1.12`, and `jni 0.22.4`.
- Updated the Android demo to the latest stable Android Gradle Plugin, Gradle, AndroidX,
  and CameraX toolchain.
- Dependabot now groups Cargo, Gradle, nested demo, and GitHub Actions updates into reviewable
  batches instead of opening one PR per dependency.
- **Breaking:** `ArSession::lock_from_object_detection` now returns `MarkerlessSolution`,
  preserving correspondence and fit-quality diagnostics. Existing callers can use
  `.pnp.pose`/`.pnp.rmse_px` instead of the old top-level `PnpSolution` fields.
- Updated the native Android and Linux demos to v0.3 fit-quality reporting and added a runnable
  markerless detector-to-CAD example using `solve_markerless_pose_detailed`.
- Android and Linux demos now consume `cad-pose` through local `path` dependencies and thus test
  the checked-out source instead of the latest crates.io release.
- **Breaking:** `ArSession::create_anchor` now returns `Result<AnchorId, PoseError>` and rejects
  non-finite poses. `RansacConfig` and `VioConfig` gained consensus fields, so exhaustive struct
  literals must use `..Default::default()` or fill the new fields.

### Fixed

- Edge-ICP now preserves a monotonic full-resolution robust objective: coarse results that worsen
  the fine-level cost are discarded, and no level returns a worse pose (#17).
- `ArSession::lock_from_solution` rejects non-finite poses and invalid intrinsics atomically,
  while `lock_pose` continues to leave intrinsics unchanged by design (#18).
- Reject conflicting duplicate CAD model keypoint IDs before markerless pose fitting (#16).
- Bounded `EdgeConfig` point generation and sanitize NaN angles and invalid sample spacing (#14).
- Widened distance-field nearest-edge coordinates to `u32`; invalid camera intrinsics no longer
  become artificially large unprojection rays.
- VIO-only sessions report `InsufficientFeatures` instead of claiming `Tracking` on blank frames;
  non-finite anchors and invalid intrinsics are rejected.
- The native demo reapplies a fresh fiducial pose whenever the marker is visible, limiting movement
  to the explicit visual fallback used after the marker leaves view.

## [0.2.0] - 2026-12-12

### Added

- `solve_markerless_pose_detailed` and `MarkerlessSolution`, reporting how many correspondences the pose was
  fitted from and `inlier_fraction()`, so callers can judge fit quality (the RMSE covers inliers only and is
  exact for four points). `solve_markerless_pose` is unchanged. (#9)
- `PoseError::LowObjectConfidence { got, min }`, returned instead of a misleading
  `InsufficientMarkerlessCorrespondences { got: 0 }` when the object confidence is below the minimum. (#10)

### Fixed

- `solve_pnp`, `solve_pnp_ransac`, `solve_planar_quad` and the markerless solvers **hung forever** on NaN, infinite
  or huge (> 1e15) coordinates, because nalgebra's SVD never converges on them. Input is now validated up front
  (`PoseError::NonFiniteInput`, `PoseError::InvalidIntrinsics`) and every SVD has an iteration cap.
- Coincident or collinear 3D points, and identical pixels, are rejected with `PoseError::DegenerateGeometry` instead
  of "fitting" with a near-zero RMSE and an undetermined rotation.
- `PinholeIntrinsics::project` returned `Some(NaN)` for a NaN depth and the principal point for an infinite one; it
  now returns `None` for any non-finite input or result. `DistanceFieldWorkspace::sample_dist_and_grad` rejects NaN.
- `PoseSmoother::update` ignores non-finite measurements; one NaN used to poison the filter permanently.
- `ImuAttitudeTracker::push` skips non-finite samples; one NaN used to destroy the attitude permanently.
- `ArSession::lock_pose` ignores a non-finite pose instead of propagating NaN into every rendered matrix.
- `refine_edge_icp` no longer overflows `width * height` for absurd dimensions (panic in debug, wrap in release).
- A NaN detector or keypoint confidence is rejected by the markerless solver rather than accepted.
- New `tests/robustness.rs` covers all of the above, with a timeout guard against hangs.

### Changed

- **Breaking:** `PoseError` is now `#[non_exhaustive]` and has new variants (`LowObjectConfidence`, `NonFiniteInput`,
  `InvalidIntrinsics`). Exhaustive `match`es need a wildcard arm.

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

[Unreleased]: https://github.com/el-j/cad-pose/compare/v0.3.2...HEAD
[0.3.2]: https://github.com/el-j/cad-pose/releases/tag/v0.3.2
[0.3.1]: https://github.com/el-j/cad-pose/releases/tag/v0.3.1
[0.3.0]: https://github.com/el-j/cad-pose/releases/tag/v0.3.0
[0.2.0]: https://github.com/el-j/cad-pose/releases/tag/v0.2.0
[0.1.1]: https://github.com/el-j/cad-pose/releases/tag/v0.1.1
[0.1.0]: https://github.com/el-j/cad-pose/releases/tag/v0.1.0
