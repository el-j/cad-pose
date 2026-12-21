# CAD-to-depth registration implementation plan

## 1. Establish the crate boundary

**Goal:** add geometric depth registration without taking ownership of model loading, depth APIs,
semantic detection, neural networks, or application-specific pose search.

**Decision:**

- Accept CAD points or triangle meshes already converted to Rust arrays.
- Accept 3D depth points in the same coordinate units.
- Require a coarse initial pose and perform local registration.
- Keep camera/depth SDK integration and global multi-seed search in consumer code.

**Status:** complete.

## 2. Define deterministic CAD surface sampling

**Goal:** represent a CAD mesh as bounded, reproducible 3D samples for ICP.

**Implementation:**

- `PointModel::from_points` accepts pre-sampled CAD geometry.
- `PointModel::from_triangles` samples valid triangle interiors at a requested spacing.
- `PointModel::from_tagged_submeshes` preserves part/assembly tags.
- Invalid triangles/indices/non-finite coordinates are skipped.
- Point count is deterministically capped to prevent hostile meshes from exhausting the frame budget.

**Status:** complete with determinism, normal, bound, and tag tests.

## 3. Implement robust depth ICP

**Goal:** refine a coarse object-to-depth-frame pose.

**Implementation:**

- Find nearest depth correspondences for each transformed model sample.
- Reject correspondences beyond a configurable distance.
- Use Huber-weighted Kabsch rigid alignment.
- Optionally use CAD triangle normals for point-to-plane linearized SE(3) updates.
- Automatically fall back to Kabsch when the point model lacks enough valid normals.
- Report which metric produced the accepted final fit.
- Iterate until translation/rotation tolerances converge or the iteration bound is reached.
- Bound brute-force nearest-neighbor work to a configurable comparison budget; dense sensor clouds
  must be downsampled.
- Reject empty data, degenerate geometry, non-finite values, and insufficient correspondences.
- Never return a fit with a higher final objective than the accepted initial state.

**Status:** complete.

## 4. Report fit quality instead of only a pose

**Goal:** let applications distinguish plausible fits from lucky or ambiguous ones.

**Implementation:**

- `AlignmentQuality` reports inliers, model support, target coverage, RMSE, maximum residual, and
  geometric observability.
- `DepthIcpResult` reports iterations, convergence, and initial/final objective values.
- `AlignmentQuality::score` provides a bounded convenience score but does not replace
  application-specific acceptance policy.

**Status:** complete.

## 5. Test correctness and failure paths

**Goal:** validate registration behavior independently of a physical sensor.

**Cases:**

- recover a synthetic known rigid transform;
- remain accurate with unrelated distant outliers;
- deterministically sample meshes and preserve tags/normals;
- reject empty, non-finite, collinear, and too-distant inputs;
- verify no-default-feature compatibility and public API use.

**Status:** complete.

## 6. Add an executable consumer example

**Goal:** show how a downstream application adapts depth points to CAD geometry.

**Implementation:** `examples/cad_depth_alignment.rs` demonstrates model creation, synthetic depth
input, coarse pose initialization, registration, and quality gating.

**Status:** complete; runs successfully.

## 7. Measure and document performance

**Goal:** establish a reproducible baseline rather than make universal hardware claims.

**Implementation:** the Criterion suite includes `depth_icp_twelve_points`.

**Measured baseline:** Apple M3 Pro, Rust 1.100.1, optimized release build: **5.40 us median** for the
twelve-point synthetic fit.

**Status:** complete.

## 8. Validate the release surface

**Required checks:**

- formatting and Clippy with warnings denied;
- all targets with all features and without default features;
- layout/stub policy;
- rustdoc with warnings denied;
- package verification;
- 95% line-coverage floor;
- benchmark and runnable example.

**Status:** complete.

## Recommended next 0.3.x steps

These build on, but are not silently included in, the completed point-to-point path:

1. Add a depth-frame adapter that converts aligned `depth + intrinsics + pose` into meter points.
2. Add spatial indexing to scale nearest-neighbor registration beyond small/mid-sized point models.
3. Add application-selected multi-start seeds for symmetrical objects.
4. Add an RGB+depth combined refinement recipe after independent RGB and depth matches have passed
   their own quality gates.
5. Add optional bundle adjustment only if multi-view tracking requirements justify the added API
   complexity.

Semantic object recognition, ONNX execution, YOLO/NMS, CAD file parsing, and sensor SDK integration
remain adapter responsibilities.
