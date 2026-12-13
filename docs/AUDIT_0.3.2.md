# cad-pose 0.3.2 audit remediation

This document records the audit findings raised after the 0.3.2 release and the state of the
post-release remediation on the 0.3.x line. It does not claim that a new release is ready. The
semantic detector boundary and the limits below are intentionally explicit.

## Current verdict

The concrete code, configuration, documentation, and reproducibility findings have been handled.
The remaining items are evidence/coverage limits rather than known correctness failures:

| Area | Status | Evidence |
| --- | --- | --- |
| Formatting, linting, types | Met | `cargo fmt --all --check`; `cargo clippy --all-targets --all-features -- -D warnings` |
| Rust tests | Met | all-feature and no-default-feature suites pass |
| Package verification | Met | `cargo package --allow-dirty` packages and verifies 0.3.2 from a clean generated crate copy |
| Public documentation | Met for warnings | `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features` passes |
| Line coverage | Measured and gated at 95 % | 95.13 % lines (194/3984 missed), 95.66 % regions, 97.43 % functions |
| Mutation testing | Concrete findings resolved; whole-crate score not proven | 23/23 `is_valid` mutants and the reported distance-threshold mutant are caught |
| Physical Android scenarios | Measured on one device | Xiaomi 2406APNFAG, Android 16, arm64-v8a |
| Universal device/end-to-end coverage | Not proven | emulator/device matrices and additional OEM hardware are not covered |
| Semantic object recognition | Outside crate scope | stable IDs and keypoints come from an external detector |

## Resolved findings

### Degenerate camera validation

The original mutation shard missed four `PinholeIntrinsics::is_valid` mutations because no test
passed zero focal lengths or zero dimensions. Direct tests now cover zero/negative/non-finite
focal lengths, non-finite principal points, and zero/negative dimensions.

A focused rerun tested all 23 `is_valid` mutants: **23 caught, 0 missed, 0 timed out**.

### Adaptive distance-threshold mutation

The audit's `>` to `==` mutation in `DistanceFieldWorkspace::compute_from_gray` previously timed
out. The new regression uses nonzero gradient pixels with exact edge-count and output checks. The
focused mutant run reports **1 caught**.

### Identified-marker solver duplication

Rectangular markers, arbitrary quadrilateral models, and variable-length shapes now route through
one generic identified-shape solver. Public marker APIs remain thin compatibility wrappers, so
consumers are not forced to migrate. Duplicate IDs, unknown IDs, short point sets, 4-point PnP, and
larger RANSAC/inlier-polish sets have focused tests.

### Session structure

Camera matrix/state logic moved to `session_camera.rs`, and session defaults moved to
`session_config.rs`. `session.rs` is reduced from 1083 to under 1000 lines and no longer owns those
independent public surfaces.

Remaining large functions are still candidates for a later refactor, but their behavior is covered
through deterministic session and native-demo tests.

### Documentation and version consistency

Resolved:

- `CONTRIBUTING.md` now states Rust 1.100.1.
- Issue-template placeholders use 0.3.2.
- Native-demo CI and release jobs pin 1.100.1.
- Crate docs describe anonymous quads, identified shapes, keypoint-based external detectors, and
  session APIs.
- `README.md` records measured Criterion results on Apple M3 Pro with Rust 1.100.1.
- `Makefile` includes the multi-object adapter and a 95 % coverage floor.

### Marker continuity and camera fallback

Post-audit correctness fixes now ensure:

- a distant sole quad cannot steal the active target before timeout;
- timeout is evaluated on low-light/covered-camera frames;
- timeout clears continuity state so reacquisition is possible;
- the native demo does not re-lock after every update and erase marker age;
- malformed or unsupported Camera2 distortion/skew honestly falls back to FOV intrinsics.

These paths are covered by `tests/session.rs` and native-demo-core integration tests.

## CI and reproducibility

CI now includes `cargo llvm-cov --all-targets --all-features --fail-under-lines 95`. The coverage
gate is intentionally based on executable line coverage rather than an unsupported 100 % claim.

Rust toolchains are pinned to 1.100.1 across the main, native-demo, release, and Android jobs.
Dependency auditing is run through `make audit`; the Linux demo's transitive `paste 1.0.15`
unmaintained advisory is allowed by the repository policy, but there are no known vulnerabilities.

The package, core crate, Linux demo, Android-Rust JNI crate, and all ABIs of the Android APK were
built successfully.

## Physical Android evidence

The APK was exercised on one physical Xiaomi 2406APNFAG (Android 16, arm64-v8a):

- camera startup, permission flow, calibrated-camera status, IMU reporting;
- marker lock, cube tracking, translation and rotation;
- multiple equal candidates entering `AMBIGUOUS MARKERS`;
- first-target continuity when a moving second marker appears;
- independent overlays for different quadrilateral candidates;
- marker loss, visual fallback, timeout, and reacquisition;
- camera tap-to-focus while the Guide button alone toggles guide visibility;
- background/resume, approximately 30 FPS, and a 30-second stability run;
- no observed JNI/native crash during these scenarios.

This is strong single-device evidence, not universal device compatibility.

## Scope boundary: markerless and complex objects

`cad-pose` owns geometric pose estimation and tracking after detections exist. It does not load
models, run ONNX, perform YOLO/NMS, or assign semantic object classes. The batch shape API accepts
arbitrary 4+ stable 2D-to-3D correspondences, while an external detector supplies IDs and keypoint
indices.

Supported Rust integration approaches include `rten` or `tract-onnx` for pure-Rust ONNX inference,
`candle-core` for custom models, and `kornia-apriltag` for coded fiducials. `ort` is suitable when
native ONNX Runtime provider support is acceptable.

## Remaining honest limitations

1. Whole-crate 100 % mutation testing is not complete; the original 3266-mutant run was estimated at
   about 3.5 hours and was not finished.
2. Automatic Android device/emulator CI is not present. Kotlin/UI behavior has only physical-device
   evidence plus JNI/native unit and build checks.
3. Exact 100 % line/function/branch coverage is not achieved and should not be claimed.
4. Anonymous identical quads do not have persistent semantic identity. Identified tracking requires
   an external marker decoder or detector.
5. Room-object recognition for chairs, kettles, or similar items remains external by design.

## Measured performance

Criterion run on Apple M3 Pro, Rust 1.100.1, optimized release profile:

| Workload | Median |
| --- | ---: |
| Four-point PnP | 12.29 µs |
| RANSAC PnP, eight points/one outlier | 85.0 µs |
| Distance field, 640x480 step image | 3.24 ms |
| Quad detect + solve, 320x240 | 252 µs |
| `ArSession::update`, 320x240 | 489 µs |
| Edge-ICP, 480x270 triangle | 1.90 ms |

These synthetic measurements support regression comparison but are not production guarantees for
phone CPUs, camera noise, resolution, detector latency, or scene complexity.
