# Releasing cad-pose

1. Confirm the repository is public and GitHub Pages or external links are accessible.
2. Update `Cargo.toml` and `CHANGELOG.md` for the intended version.
3. Run the complete checks:

   ```bash
   cargo fmt --all --check
   cargo clippy --all-targets --all-features -- -D warnings
   cargo test --all-targets --all-features
   cargo test --all-targets --no-default-features
   RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
   cargo package
   ```

4. Build and run every example with `cargo run --release --example <name>`.
5. Inspect the package list with `cargo package --list` and verify that it contains all three examples, licenses, README, and source.
6. Merge the release commit into `main`.
7. Create and push the annotated version tag:

   ```bash
   git tag -a v0.1.0 -m "cad-pose 0.1.0"
   git push origin v0.1.0
   ```

8. The `release.yml` workflow reruns release validation and publishes to crates.io through the protected `production` environment.
9. The workflow creates the GitHub release from the tag and attaches the verified Android debug APK.
10. Confirm the crates.io page, docs.rs build, GitHub release, downloadable APK, and badges. Check that `cargo add cad-pose` resolves to the intended version.

If the workflow or a post-publish check fails, diagnose it before publishing a replacement. Crates.io versions are immutable; move forward with a patch release when source changes are required.
