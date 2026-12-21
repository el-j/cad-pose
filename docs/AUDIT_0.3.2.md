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
| Line coverage | Measured and gated at 95 % | 97.47 % lines (125/4933 missed), 97.51 % regions, 98.85 % functions |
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

## Post-audit CAD/depth capability

The unreleased 0.3.x work adds a first depth-sensor registration path without expanding into model
loading or semantic inference:

- deterministic triangle and tagged-submesh sampling into `PointModel`;
- robust nearest-neighbor, Huber-weighted point-to-point and CAD-normal point-to-plane ICP from a
  coarse initial pose, with automatic metric fallback;
- a configurable brute-force correspondence-work bound for hostile or dense point clouds;
- reusable `AlignmentQuality` support, target coverage, residual, observability, and score fields;
- explicit errors for empty models/clouds, non-finite input, insufficient correspondences, and
  degenerate geometry;
- a runnable `cad_depth_alignment` example and a 12-point Criterion benchmark.

The depth benchmark measured **5.40 us** on Apple M3 Pro with Rust 1.100.1. This is a local
registration primitive: global pose search, point-to-plane ICP, sensor depth-map conversion, model
loading, and semantic detection remain integration responsibilities.

## Independent re-check (consumer project, 2026-12-13)

Measured on the staged tree after 0.3.2 (`04e9638` plus staged changes), Rust 1.100.1.

| Audit finding | Status | Evidence |
|---|---|---|
| fmt, clippy `-D warnings`, doc `-D warnings`, all tests | Still green | re-run |
| `is_valid` mutants (4 missed) | **Fixed** | `cargo mutants -F PinholeIntrinsics::is_valid`: none missed |
| `distance_transform.rs:159` test hang | **Fixed** | no timeout in the re-run |
| Duplicated marker solvers | **Fixed** | marker, marker-model and plural forms now route through `solve_identified_shape` |
| `session.rs` too large | **Improved** (1083 to 951 lines; `session_camera.rs`, `session_config.rs` split out) | still the largest file |
| `CONTRIBUTING.md` Rust version, template placeholders, demo toolchain pin | **Fixed** | |
| Untracked `multi_object_adapter.rs`, `apps/test-scenes/` | **Fixed** (tracked) | |
| Coverage gate in CI | **Added** (`--fail-under-lines 95`) | measured total is **95.13 %**, margin 0.13 points |
| Coverage | **Not improved**: 95.13 % (was 95.40 %); `icp.rs` still 89.85 %, `quad.rs` fell to 93.25 %, `session.rs` 92.84 % | `cargo llvm-cov` |
| Four `#[allow(clippy::too_many_arguments)]` | **Not fixed** (11 `allow(clippy` in `src`) | |
| Mutation baseline in CI | **Not added** | no `mutants` in workflows |
| Mutation, `compute_from_gray` | **New misses**: `distance_transform.rs:106` (`width < 3 || height < 3`, 5 mutants: no test with a 2- or 3-pixel side) and `:119` (`2 *` to `+` in the Sobel smoothing), 6 missed of 126 mutants tried in the two targeted functions | `cargo mutants -F ... -F compute_from_gray` |
| Whole-crate mutation score, Android/Kotlin tests | Still absent (the file above states it honestly) | |

The CI coverage gate is at risk: any further untested line fails it.

### Minimum supported Rust version

The 1.100.1 pin is **self-imposed**, not required by the code:

* With `--ignore-rust-version`, the current tree (nalgebra 0.35) builds and passes on **1.90**. 1.90 is the floor from
  dependencies (`nalgebra 0.35` needs 1.89, its `wide 1.8` needs 1.90).
* With `nalgebra = "0.34"` (copy of the tree, scratch only), the library compiles and **all 21 test suites pass on
  Rust 1.88**. Below that the crate's own code fails: it uses `let` chains (stable in 1.88, in `pnp.rs` and
  `object_detection.rs`), and nalgebra 0.34 itself fails on 1.85.
* Dev-dependencies set the test floor: `proptest 1.12` needs 1.88, `criterion 0.8` needs 1.86.

So: a library MSRV of 1.88 is reachable with nalgebra 0.34, and 1.90 with no code change at all by only lowering
`rust-version`. Keep CI on a pinned latest toolchain for development and add an MSRV job on the declared floor.

## Fixes applied after the re-check

| Item | Result |
|---|---|
| MSRV | `rust-version` lowered to **1.88**, `nalgebra` 0.35 to 0.34 (not part of the public API). The CI `msrv` job now runs `cargo +1.88 test --all-targets --all-features`; `make test-msrv` does the same. Development, demos and releases stay on 1.100.1. Verified: all tests pass on 1.88; the three demo apps pass on 1.100.1 with updated lockfiles |
| Coverage | **96.71 %** lines (was 95.13 %). New: `tests/coverage_gaps.rs` (robust-cost helpers, `solve_identified_shape`/`_marker_model` and their error paths, rectangular-marker validation, an exact Sobel/blur edge-count pin), `tests/session_icp.rs` (the Edge-ICP branch of `ArSession::update` had **no** session-level test), ICP invalid-intrinsics and non-finite-config tests. CI gate raised to 96 % |
| `compute_from_gray` mutants | The blur-weight mutant is now caught. The five on line 106 (the `< 3` size guard) are **equivalent mutants** (the loops are empty for those sizes anyway) and are excluded in `.cargo/mutants.toml` with the reason |
| Mutation in CI | New `mutation` job on pull requests: `cargo mutants --in-diff` on the changed `src` lines only |

### Still open (honest)

* **Whole-crate mutation score** is still unknown (3266 mutants, about 3.5 h). The CI job only covers changed lines.
* **Remaining uncovered lines (131)** are mostly numerical early returns (`try_svd(...)?`, `try_inverse()?`) and
  defensive guards that valid public input cannot reach; `icp.rs` 93 %, `pnp.rs` 94.8 %, `session.rs` 92.8 %.
  100 % is not realistic without fault injection.
* **`#[allow(clippy::too_many_arguments)]`** remains (11 `allow(clippy` in `src`). One is the public
  `refine_edge_icp_with_config`, which cannot change without a breaking release; the private ones were not refactored.
* **Android/Kotlin tests and device CI** are still absent.
* The new `mutation` CI job and the 1.88 `msrv` job have not run on GitHub yet.
* All of this is uncommitted in the working tree.
