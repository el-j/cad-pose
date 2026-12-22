# cad-pose

[![CI](https://github.com/el-j/cad-pose/actions/workflows/ci.yml/badge.svg)](https://github.com/el-j/cad-pose/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/cad-pose.svg)](https://crates.io/crates/cad-pose)
[![Documentation](https://docs.rs/cad-pose/badge.svg)](https://docs.rs/cad-pose)
[![License](https://img.shields.io/crates/l/cad-pose.svg)](LICENSE)

Pure-Rust 3D CAD model-based 6DoF pose tracking with zero C/C++ dependencies, no OpenCV, no CMake, and no unsafe code.

`cad-pose` aligns known triangle meshes and fiducial markers to grayscale camera frames. It is aimed at AR, robotics, inspection, and prototyping on desktop, mobile ARM, and other Rust-capable targets.

> [!NOTE]
> The crate is currently at the `0.4.x` maturity level. Its APIs and numerical behavior may still evolve, so pin a compatible version and validate accuracy against your camera, depth sensor, model scale, and operating conditions before production use.

## What it provides

- **Model preparation:** extract crease, silhouette, and boundary samples from triangle meshes.
- **Pose initialization:** EPnP, RANSAC-PnP, planar quadrilateral solving, and pure-Rust fiducial quad detection.
- **Pose refinement:** reusable edge workspaces, Sobel/NMS, an exact `O(N)` Euclidean distance transform, Huber/Cauchy-weighted `SE(3)` refinement, and robust 3D depth-point ICP.
- **Visual-inertial tracking:** Shi-Tomasi feature detection, pyramidal Lucas-Kanade flow, forward-backward rejection, and IMU attitude/translation estimation.
- **High-level AR session:** lifecycle, tracking state, camera prediction, light estimate, point cloud, plane detection, hit testing, and anchors.
- **Interop:** optional `glam` matrix conversion and optional `serde` support.

## Install

```bash
cargo add cad-pose
```

The minimum supported Rust version of the library is **1.89**, tested in CI. Development, the
demo apps and releases use the pinned **1.100.1** toolchain (`rust-toolchain.toml`).

## Quick start

This is the smallest useful pose-estimation flow: known 3D points, matching image pixels, and calibrated intrinsics.

```rust
use cad_pose::{PinholeIntrinsics, solve_pnp};

fn main() -> Result<(), cad_pose::PoseError> {
    let intrinsics = PinholeIntrinsics::new(
        600.0, 600.0, 320.0, 240.0, 640, 480,
    );

    let points_3d = [
        [-0.15, -0.10, -0.05],
        [ 0.15, -0.10,  0.02],
        [ 0.14,  0.12, -0.04],
        [-0.12,  0.11,  0.06],
    ];
    let points_2d = [
        [214.12, 169.41],
        [417.83, 174.78],
        [417.67, 323.72],
        [245.00, 308.75],
    ];

    let solution = solve_pnp(&points_3d, &points_2d, &intrinsics)?;
    println!("Pose: {:?}", solution.pose);
    println!("Reprojection RMSE: {:.3} px", solution.rmse_px);
    Ok(())
}
```

## Articulated objects

Objects made of rigid parts joined by fixed or revolute joints (doors, arms, lids) are tracked as
one model: `refine_articulated` solves the root pose and every joint angle together, and
`refine_articulated_with_mounts` adds observed mount points. Outline (silhouette) points
complement crease edges through `ContourModel`. See [the articulated guide](docs/ARTICULATED.md)
and `cargo run --release --example articulated_arm`.

## Runnable source examples

The published crate includes complete, executable examples:

| Example | Purpose | Run |
| --- | --- | --- |
| [`pnp_and_quad.rs`](examples/pnp_and_quad.rs) | EPnP, RANSAC-PnP, and planar fiducial pose | `cargo run --release --example pnp_and_quad` |
| [`synthetic_track.rs`](examples/synthetic_track.rs) | Synthetic mesh rendering plus Edge-ICP refinement | `cargo run --release --example synthetic_track` |
| [`ar_session_demo.rs`](examples/ar_session_demo.rs) | AR-session lifecycle, quad lock, VIO, light estimate, point cloud, planes, hit test, and anchors | `cargo run --release --example ar_session_demo` |
| [`markerless_pose.rs`](examples/markerless_pose.rs) | Detector keypoint handoff, robust markerless pose, RMSE, and inlier fraction | `cargo run --release --example markerless_pose` |
| [`multi_object_adapter.rs`](examples/multi_object_adapter.rs) | Simulated living-room/kitchen detector output to independent multi-object 3D poses | `cargo run --release --example multi_object_adapter` |
| [`cad_depth_alignment.rs`](examples/cad_depth_alignment.rs) | Sampled CAD surface alignment to depth points with 3D fit-quality diagnostics | `cargo run --release --example cad_depth_alignment` |

The examples are also built by CI with all targets, so they remain usable as the API changes.

## Depth point-cloud registration

Depth cameras, structured-light sensors, stereo reconstruction, and AR depth APIs can provide 3D
points in a camera coordinate frame. `cad-pose` can align them directly to a sampled CAD surface:

```rust
use cad_pose::{DepthIcpConfig, PointModel, Pose6D, refine_depth_icp};

let vertices = [
    [-0.1, -0.1, 0.0],
    [0.1, -0.1, 0.0],
    [0.0, 0.1, 0.0],
    [0.0, 0.0, 0.1],
];
let triangles = [[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
let model = PointModel::from_triangles(&vertices, &triangles, 0.01, 4_000);
let result = refine_depth_icp(
    &model,
    &depth_points,
    coarse_initial_pose,
    &DepthIcpConfig {
        point_to_plane: true,
        ..DepthIcpConfig::default()
    },
)?;
println!("{:?} {:.3}", result.pose, result.quality.score(0.01));
```

The result contains inlier support, target coverage, RMS/maximum residual, geometric
observability, objective cost, convergence, the active metric, and the refined `Pose6D`.
Point-to-plane uses normals sampled from the CAD mesh. Models created from bare point positions
automatically fall back to the point-to-point Kabsch solver when too few valid normals exist. Use matching units between
the CAD model and depth points; meters are recommended. Point-to-point ICP is a local optimizer,
so provide a coarse pose from PnP, object detection, plane/contact constraints, or several
application-chosen initial seeds. Nearest-neighbor matching is currently brute force; the default
work bound is 16 million model-by-depth comparisons per pass, so downsample dense sensor clouds
before registration.

## Markerless object lock

A marker is only one way to initialize pose. It is not required if an application can supply
detector keypoints for the exact CAD object:

1. Use a dedicated pure-Rust object detector/segmentation runtime such as an ONNX-oriented
   Rust crate.
2. Train or configure it for the target part, producing at least four stable semantic keypoints
   per detected instance.
3. Map each detector keypoint ID to the corresponding 3D [`ModelKeypoint`](https://docs.rs/cad-pose/latest/cad_pose/struct.ModelKeypoint.html).
4. Pass the decoded [`ObjectDetection`](https://docs.rs/cad-pose/latest/cad_pose/struct.ObjectDetection.html)
   to `ArSession::lock_from_object_detection`, or solve and gate the detailed result first.
5. `cad-pose` solves robust PnP and continues with its existing Edge-ICP/VIO tracking.

When a platform or external fiducial library already decodes marker identity, pass its
`IdentifiedMarkerObservation` and the matching `MarkerDefinition` to
`ArSession::lock_from_identified_marker`. The crate intentionally decodes no AprilTag, ArUco,
barcode, or custom payload; it only solves pose from the stable identity, corners, intrinsics,
and physical marker dimensions.

Use `solve_identified_marker_model` for a single arbitrary four-corner shape, or
`solve_identified_markers` for a batch of markers with different IDs, sizes, and corner layouts.
The result contains one independent object-to-camera pose per marker, including reprojection RMSE.

Use `solve_markerless_pose_detailed` when the application also needs fit-quality diagnostics:
the returned `MarkerlessSolution` includes the offered correspondence count, PnP RMSE, and
`inlier_fraction()`. RMSE alone is not sufficient for a four-point fit, because an exact
four-point pose fit is underconstrained as a quality signal.

`cad-pose` deliberately does **not** own model loading, neural-network operators, dataset
handling, or YOLO post-processing. Those are detector-runtime concerns already solved by other
Rust crates. A bounding box alone cannot initialize 6DoF CAD pose reliably; stable keypoints,
segmentation-to-CAD correspondence, or a dedicated pose model is required.

Google Video Intelligence can provide 2D labels and boxes over cloud video, including an AutoML
streaming mode, but it is a cloud service and does not provide CAD-instance 6DoF pose. It can
therefore be an external detector adapter, not the on-device tracking implementation used by this
crate.

### Real-world object recognition is an adapter responsibility

Finding a chair, kettle, car part, or person in arbitrary room imagery requires a semantic
detector model. That remains deliberately outside `cad-pose`, which should not duplicate ML
runtimes or model-specific YOLO/NMS output parsing. Current pure-Rust options for that adapter
include:

- [`rten`](https://crates.io/crates/rten) or [`tract-onnx`](https://crates.io/crates/tract-onnx)
  to run ONNX models without C/C++ dependencies.
- [`candle-core`](https://crates.io/crates/candle-core) for custom pure-Rust networks.
- [`imageproc`](https://crates.io/crates/imageproc) and `rten-imageproc` for image operations.
- [`kornia-apriltag`](https://crates.io/crates/kornia-apriltag) for pure-Rust identified fiducials.
- [`ort`](https://crates.io/crates/ort) when maximum ONNX Runtime provider support is more
  important than keeping the final application free of native dependencies.

The integration boundary is:

1. The external model finds instances and stable semantic keypoints.
2. The adapter maps each class/instance ID to CAD model keypoints in model units.
3. `solve_identified_shapes` or `solve_markerless_pose_detailed` estimates independent 6DoF poses.
4. Gate fit quality with `MarkerlessAcceptance` / `PoseGate`.
5. Refine each accepted pose with `refine_edge_icp` and continue tracking.

The demo's current dark-square detector is a useful no-ML fixture, not a general room-object
recognizer. See [`apps/test-scenes/`](apps/test-scenes/) for single, moving, multi-marker,
ambiguity, continuity, and marker-loss test cases.

For production markerless initialization, gate `MarkerlessSolution::quality()` with
`MarkerlessAcceptance`, feed the pose through `PoseGate` for temporal stability, and commit the
exact accepted result with `ArSession::lock_from_solution`. This avoids solving twice and ensures
the session uses the camera intrinsics that produced the accepted pose.

```rust,ignore
let solution = cad_pose::solve_markerless_pose_detailed(
    &detection,
    &model_keypoints,
    &intrinsics,
    cad_pose::MarkerlessConfig::default(),
)?;
if cad_pose::MarkerlessAcceptance::default().accepts(&solution.quality())
    && pose_gate.update(solution.pnp.pose)
{
    session.lock_from_solution(solution.pnp.pose, &intrinsics)?;
}
```

## Native AR demo apps

For a real camera workflow, the repository includes native demo applications for:

- **Android:** CameraX preview and Rust/JNI tracking overlay.
- **Linux:** V4L2 webcam and native Rust framebuffer overlay.

Both apps use the same `ArSession` bridge, detect a printable 80 mm fiducial, render a
pose-locked wireframe cube, and report the current pose-fit RMSE and marker area. See the
[native app guide](https://github.com/el-j/cad-pose/tree/main/apps) and print the
[80 mm marker](https://github.com/el-j/cad-pose/blob/main/apps/marker-80mm.svg) at 100% scale.

The native demo dependency chain uses local `path` dependencies, so rebuilding these apps exercises
the checked-out source and unreleased `main` branch changes rather than the latest crates.io release.

The cube is intentionally marker-relative: move around it while keeping the marker visible. These
apps are not room-scale SLAM and do not persist freely placed content, reconstruct room geometry,
or provide occlusion. Visual tracking may continue briefly after the marker leaves view, with
drift expected.

Automatic quad sessions now apply target continuity: cold-starts with multiple similarly sized
unidentified quads report `AmbiguousMarkers`, and a previously selected quad is matched by
screen-space continuity instead of switching to the largest candidate. After the marker leaves
view, `visual_fallback_timeout_ns` limits unvalidated drift; the app reports `MarkerTimeout`.
Each `ArFrame` exposes candidate count, ambiguity, selected quad, and marker age for application
UX and diagnostics.

The `apps/` tree is intentionally excluded from the small crates.io package; it remains available in the GitHub source repository as a full-system integration example.

## Choosing an API level

### High-level tracking session

Use [`ArSession`](https://docs.rs/cad-pose/latest/cad_pose/struct.ArSession.html) when you want camera-loop lifecycle management and AR-facing state:

```rust
use cad_pose::{ArSession, SessionConfig, TrackingState};

let mut session = ArSession::new(SessionConfig {
    enable_quad_detection: true,
    ..SessionConfig::default()
});
session.resume();

// Supply grayscale camera frames in the usual camera/render loop.
session.push_imu(imu_sample);
let frame = session.update(&gray_frame, width, height, timestamp_ns, &intrinsics);

if frame.camera().tracking_state() == TrackingState::Tracking {
    let view = frame.camera().view_matrix();
    let projection = frame.camera().projection_matrix(0.05, 50.0);
    // Render overlays, run hit tests, and create anchors.
    let _ = (view, projection);
}
```

### Low-level building blocks

Use the individual modules when you already own tracking state and frame scheduling:

- [`solve_pnp`](https://docs.rs/cad-pose/latest/cad_pose/fn.solve_pnp.html), `solve_pnp_ransac`, and `solve_planar_quad`
- `detect_quads` and `detect_and_solve_quads`
- `EdgeModel` and `refine_edge_icp`
- `VisualInertialTracker` and `ImuAttitudeTracker`
- `PoseSmoother`

See the [crate API documentation](https://docs.rs/cad-pose) for complete configuration and error types.

## Features

| Feature | Default | Description |
| --- | --- | --- |
| `glam` | yes | `Pose6D` conversion to and from `glam::Mat4` |
| `serde` | no | Serialization for supported data and session types |

For a dependency-light nalgebra-only build:

```bash
cargo add cad-pose --no-default-features
```

## Inputs and coordinate conventions

- Grayscale frames are row-major `&[u8]` buffers with the supplied width and height.
- Camera coordinates are right-handed: `+X` right, `+Y` down, and `+Z` forward into the scene.
- `Pose6D` maps object space to camera optical space: `p_camera = R * p_object + t`.
- Units are scale-dependent and must be consistent across model coordinates, translation, and marker dimensions; meters are recommended.
- Camera intrinsics must describe the supplied image dimensions.

## Correctness and performance

`cargo test` covers:

- Exact distance-transform behavior.
- Four-point and RANSAC PnP recovery.
- Planar quad and fiducial detection.
- Edge-ICP convergence, noise, clutter, and partial occlusion.
- Visual-inertial tracking.
- Depth point-cloud to CAD registration, outlier rejection, convergence, and quality scoring.
- AR-session state, hit testing, planes, point clouds, and anchors.

The integration tests use deterministic synthetic frames, making the validation reproducible without camera hardware. Performance still depends on image size, sampled edge count, CPU, compiler profile, and scene conditions. Benchmark your target workload with `--release`.

Mutation testing (cargo-mutants) checks that the tests notice wrong code: every surviving mutant
is killed or excluded with a written reason. See [Mutation testing results](docs/MUTATION_RESULTS.md).

`make bench` runs Criterion benchmarks for PnP, RANSAC, the distance field, quad detection,
session updates, Edge-ICP, and depth point-cloud registration. Indicative measurements from the
current release candidate on an
Apple M3 Pro (Rust 1.100.1, release profile) are:

| Workload | Median |
| --- | ---: |
| Four-point PnP | 12.29 µs |
| RANSAC PnP, eight points/one outlier | 85.0 µs |
| Distance field, 640×480 step image | 3.24 ms |
| Quad detect + solve, 320×240 | 252 µs |
| `ArSession::update`, 320×240 | 489 µs |
| Edge-ICP, 480×270 synthetic triangle | 1.90 ms |
| Depth ICP, twelve points | 5.40 µs |

These are reproducible synthetic workloads, not universal camera guarantees. Use the benchmark
suite and a representative hardware/device camera for production sizing.

## Project standards

- [Contributing guide](CONTRIBUTING.md)
- [Code of conduct](CODE_OF_CONDUCT.md)
- [Security policy](SECURITY.md)
- [Support guide](SUPPORT.md)
- [Changelog](CHANGELOG.md)
- [Release process](RELEASING.md)

## License and attribution

Licensed under the [Apache License, Version 2.0](LICENSE).

Distributions and derivative works must retain the attribution in [NOTICE](NOTICE), crediting `cad-pose`, `el-j`, and the project contributors as described there.
