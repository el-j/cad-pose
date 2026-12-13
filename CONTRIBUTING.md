# Contributing to cad-pose

Thank you for helping make CAD pose tracking more reliable, approachable, and useful.

## Before you start

- Search existing issues and pull requests.
- For substantial API, algorithm, or dependency changes, open an issue first.
- Keep changes focused and avoid unrelated formatting or refactoring.
- By contributing, you agree that your contribution is licensed under the repository's Apache-2.0 license.

## Local setup

Use the repository-pinned Rust 1.100.1 toolchain (the library itself supports Rust 1.88 and newer,
so do not use newer language or library features than 1.88 in `src/`):

```bash
git clone https://github.com/el-j/cad-pose.git
cd cad-pose
cargo test --all-targets --all-features
```

Before submitting:

```bash
cargo fmt --all --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-targets --all-features
cargo test --all-targets --no-default-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
cargo package
```

Run examples affected by your change with `cargo run --release --example <name>`.

Native demo work lives in `apps/`. Validate the shared bridge and Linux app with:

```bash
cargo test --manifest-path apps/native-demo-core/Cargo.toml --all-targets
cargo test --manifest-path apps/linux/Cargo.toml --all-targets
```

The Android app uses CameraX and the JNI bridge; its exact SDK/NDK build steps are documented in `apps/android/README.md`.

For the root crate, add or update the matching `tests/<src-module>.rs` file. The repository keeps
one dedicated integration test target per public source module in addition to broader end-to-end
tests. Run `make check` for the complete fast gate, `make coverage` for source coverage, and
`make bench` for the release-profile performance suite.

## Code expectations

- Preserve `#![forbid(unsafe_code)]` unless an unsafe change is first discussed and approved.
- Return typed errors instead of panicking in library code.
- Document public items and feature-gated behavior.
- Reuse workspaces and avoid avoidable per-frame allocations in tracking hot paths.
- Include deterministic tests for behavior changes and regressions.
- Prefer `f32` conventions already used by the public API.
- Keep numerical claims and coordinate assumptions explicit.

## Tests

Unit tests belong near the implementation. End-to-end or algorithmic tests belong in `tests/`.

Numerical tests should:

- Use deterministic synthetic inputs where practical.
- State the units and coordinate frame.
- Assert meaningful accuracy thresholds rather than exact floating-point equality.
- Fail with useful measured values in the assertion message.

## Pull requests

Include:

- The user-visible problem or goal.
- The chosen approach and any alternatives considered.
- How the change was validated.
- Accuracy, allocation, or performance impact when relevant.
- Screenshots, trajectories, or example output for visual/tracking changes.
- A changelog note for user-visible features, fixes, or breaking changes.

Keep commits reviewable. Maintainers may request tests, docs, benchmarks, or a smaller API.

## Documentation

Update `README.md` when setup or public workflows change. Add public rustdoc for new APIs and make examples executable. If an example demonstrates a feature, CI should compile it.

## Help

Use the bug report template for reproducible defects and the feature request template for proposals. For security issues, follow [SECURITY.md](SECURITY.md) instead of opening a public report.
