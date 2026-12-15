# Releasing cad-pose

1. Confirm the repository is public and GitHub Pages or external links are accessible.
2. Update `Cargo.toml` and `CHANGELOG.md` for the intended version.
3. Run the complete checked-in gate:

   ```bash
   make check
   make test-msrv
   make coverage
   make deny
   make audit
   ```

4. Build and run every example: `make examples` runs all seven (`pnp_and_quad`,
   `synthetic_track`, `ar_session_demo`, `multi_object_adapter`, `cad_depth_alignment`,
   `articulated_arm` and `markerless_pose`) with `cargo run --release --example <name>`.
5. Inspect the package list with `cargo package --list` and verify that it contains all seven
   examples, licenses, README, and source.
6. Merge the release commit into `main` through a pull request whose CI is green, the
   `mutation` job included. That job runs only on pull requests. It mutates the lines in
   `git diff origin/<base>...HEAD -- src`, split into four shards of two parallel jobs each
   (`--shard k/4 --sharding round-robin --jobs 2`), and fails only on MISSED mutants. For a
   local run of the same selection, see `make mutate` and `docs/MUTATION_RESULTS.md`.

   The diff base is the remote `origin/<base>`, not a local branch. Commits on a local `main`
   that were never pushed are therefore part of the pull request's diff and go through the
   mutation gate. If such commits are pushed to `main` directly instead, they never meet the
   gate. Choose the order on purpose.
7. Create and push the annotated version tag:

   ```bash
   git tag -a vX.Y.Z -m "cad-pose X.Y.Z"
   git push origin vX.Y.Z
   ```

8. The `release.yml` workflow reruns release validation and publishes to crates.io through the protected `production` environment.
9. The workflow creates the GitHub release from the tag and attaches the verified Android debug APK.
10. Confirm the crates.io page, docs.rs build, GitHub release, downloadable APK, and badges. Check that `cargo add cad-pose` resolves to the intended version.

If the workflow or a post-publish check fails, diagnose it before publishing a replacement. Crates.io versions are immutable; move forward with a patch release when source changes are required.
