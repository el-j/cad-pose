# Mutation testing results

cad-pose is checked with [cargo-mutants](https://mutants.rs) 27.1.0. A mutant is a small change
to the source (an operator, a constant, a deleted line, a function body replaced by a default).
The test suite must fail for every mutant that changes behaviour.

This page records the round that brought the crate to a "near-clean" state (December 2026):
every surviving mutant is now either killed by an exact-value test or excluded in
`.cargo/mutants.toml` (in the repository root) with a written reason.

## How to run it

```sh
make mutate                     # whole crate, fails only on MISSED mutants
cargo mutants --all-features --jobs 4 --timeout 120 --minimum-test-timeout 10 -f src/quad.rs
```

Each exclusion in `.cargo/mutants.toml` is anchored on `file:line:col: mutation`. When code moves,
an excluded mutant comes back as MISSED instead of silently hiding a different one. If that
happens, re-check the reason and update the line number.

### What fails CI

The `mutation` job in `.github/workflows/ci.yml` tests only the mutants in the lines a pull
request changes (`--in-diff`). It fails on **MISSED** mutants only. It does not fail on timeouts
alone. All six situations below were produced with cargo-mutants 27.1.0 on this crate:

| Situation | Exit code |
| --- | ---: |
| Every mutant caught or unviable | 0 |
| Missed mutants, no timeouts | 2 |
| Timeouts, no missed mutants | 3 |
| Missed mutants **and** timeouts | 3 |
| Unmutated tree fails its tests | 4 |
| Usage error (unknown flag) | 1 |

Exit code 3 covers both "timeouts only" and "missed and timeouts". So the job does not decide on
the exit code alone:

- A non-empty `mutants.out/missed.txt` fails the job.
- After that, 0 and 3 pass.
- Any other code fails the job.

`mutants.out` is uploaded on every run (`if: always()`), so a report that has timeouts but passes
is still there to read. `make mutate` applies the same rule.

Timeouts are tolerated: the job prints any timed-out mutants as a warning and passes. So the
timeout must sit well above the time a finite run of the test suite takes. Otherwise a slow
surviving mutant would show up as a tolerated timeout instead of a failure.

An earlier version used a fixed `--timeout 60`. Once the unmutated suite took about 58 s, mutants
that survived after 72–87 s of testing would have been reported as timeouts and passed
silently. Neither the CI job nor `make mutate` sets a fixed timeout now. Both use
`--timeout-multiplier 3 --minimum-test-timeout 120`: cargo-mutants measures the unmutated suite
first and gives each mutant three times that, and at least 120 s. Only mutants that never end
still time out. The baseline measured at each round is recorded below.

The missed-mutant error message points to `.cargo/mutants.toml` for documented exclusions.

A timeout is a mutant that makes a loop never end, for example `index += step` turned into
`index *= step` with `index = 0`. The tests cannot finish, so such a mutant cannot be "caught"
by a failing assertion.

### CI sharding

The `mutation` job is a matrix of six shards (`--shard k/6` for k = 0 to 5). Each shard is a
separate GitHub job with its own 6 h limit, and runs two cargo-mutants jobs in parallel
(`--jobs 2`). `--sharding round-robin` deals mutant `i` to shard `i % 6`, so the mutants of
every file are spread over all six shards. The default (`slice`) would give one shard a
contiguous run of mutants, for example the slow articulated solver. `fail-fast: false` lets
every shard finish, and each shard uploads its own `mutants-out-shard-<k>` artifact. Each shard
applies the missed-mutant rule above to its own `mutants.out`, so the workflow fails if any
shard has a MISSED mutant. A shard that receives no mutants (a small diff) exits 0. The baseline
build and test run once per shard, as part of that shard's time.

Why six shards. Before this change the job ran every mutant serially. The diff of this branch
against `origin/main` (`v0.3.2`) has 1060 mutants after the exclusions (most in `depth_icp.rs`,
`icp.rs`, `articulated/solve.rs` and `quad.rs`). Measured locally on Apple silicon with
4 parallel jobs:
- the 686-mutant branch run below cost about 16 s per mutant and job, since most caught
  mutants fail early;
- the final `depth_icp.rs` run cost about 41 s per mutant and job (242 mutants in 41 min,
  unmutated suite 51 s). Every depth mutant waits for the slow `articulated_*` test binaries,
  which run first.

That puts the whole diff at about 248 x 41 s + 812 x 16 s, or about 6.5 h serially, before any
runner slowdown. Six shards with two jobs each, assuming two jobs give only about 1.5x on a
4-vCPU runner whose tests are already multi-threaded, need about 6.5 h / 6 / 1.5, which is
about 45 min at the local rate and about 2.2 h on a runner three times slower. That is under
the 6 h limit with a wide margin. Four shards would have needed about 3.2 h on such a runner.
These are estimates; the first real pull request run gives the actual figure. Check
`cargo mutants --list --in-diff pr.diff --shard k/6 --sharding round-robin` to see what one
shard gets. For this branch the six lists together are exactly the unsharded list:
1060 = 4 x 177 + 2 x 176.

`make mutate` uses the same flags, with `MUTATE_JOBS` (default 4) for `--jobs` and
`MUTATE_ARGS` for extra flags. The CI selection for shard 0, for example:

```sh
git diff origin/main...HEAD -- src > pr.diff
make mutate MUTATE_ARGS="--in-diff pr.diff --shard 0/6 --sharding round-robin" MUTATE_JOBS=2
```

The diff base is `origin/<base>` (the remote branch), as before. A local `main` with unpushed
commits does not change it: those commits are part of the pull request's diff and are mutated
too. When this was written, local `main` had four commits that were not on `origin/main`
(`29d0eb2`, `10bcfc6`, `f3f08c6` and `51eaaf6`, the last one adding depth ICP), which is why the
diff has 1060 mutants (1066 before the depth-ICP exclusions) and not the 686 of the "Final whole-branch run" below (whose base was
`51eaaf6`).

## Results per file

"Excluded" counts the mutants excluded by the patterns this round added to `.cargo/mutants.toml` (61 patterns, 92 mutants). The columns are
caught / missed / timeout / unviable.

Earlier runs did not record caught counts for `quad.rs`, `icp.rs`, `session.rs` and `vio.rs`.
For those files, "before" gives only the survivors listed then.

| File | Before | After | Excluded |
| --- | --- | --- | ---: |
| `camera.rs` | 271 / 12 / 0 / 49 | 281 / 0 / 0 / 49 | 2 |
| `distance_transform.rs` | 414 / 19 / 2 / 0 | 418 / 0 / 2 / 0 | 15 |
| `edge_model.rs` | 69 / 12 / 0 / 8 | 79 / 0 / 0 / 8 | 2 |
| `object_detection.rs` | 109 / 1 / 0 / 5 | 110 / 0 / 0 / 5 (note 1) | 1 |
| `session_geometry.rs` | 78 / 12 / 1 / 7 | 85 / 0 / 1 / 7 | 5 |
| `session_camera.rs` | 43 / 0 / 0 / 4 (5 listed as timeouts earlier) | 43 / 0 / 0 / 4 | 0 |
| `quad.rs` (595 mutants) | 90 missed | 566 / 0 / 1 / 8 | 20 |
| `icp.rs` (243 mutants, note 2) | 41 missed | 215 / 0 / 0 / 12 | 16 |
| `session.rs` (241 mutants) | 17 missed, 18 timeouts | 185 / 0 / 0 / 40 | 16 |
| `vio.rs` (498 mutants) | 27 timeouts | 426 / 0 / 0 / 57 (note 3) | 15 |

Notes on the table:

1. `object_detection.rs`: the NaN fix below adds one mutant (116 in all, 115 tested). Every
   `FitQuality::score` mutant, the new one included, and
   every earlier survivor was re-tested and caught. The keypoint de-duplication survivors
   (`solve_markerless_pose_detailed`) are killed by a new test.
2. `icp.rs` has 12 more mutants than before because the weighting moved into helpers (see
   below). The `icp.rs`, `session.rs` and `vio.rs` "after" counts come from a full pass over the
   three files with the full test suite (`cargo mutants --jobs 4 --timeout 120 -f src/icp.rs
   -f src/session.rs -f src/vio.rs`: 947 mutants, 824 caught, 14 missed, 109 unviable, 0
   timeouts, 66 min). A first full pass the same day (958 mutants, 82 missed) found the
   survivors that the new `vio.rs` tests below kill.
3. `vio.rs`: 14 mutants survived the second full pass. Two (`h[(0,0)] += 1e-4` and
   `h[(1,1)] += 1e-4` → `-=`) are killed by a test added afterwards; that was checked with a
   targeted full-suite run (8 regularization mutants, 8 caught). The other 12 are excluded with
   the reasons in `.cargo/mutants.toml` and listed below.

The earlier "timeouts" in `session.rs`, `session_camera.rs` and `vio.rs` all finished well within
the 120 s limit when re-run. Each one ended as caught or as missed. They were artefacts of a
heavily loaded machine (load average about 14 on 11 cores), not slow tests.

### Real timeouts that remain

These four mutants loop forever. They are accepted, and CI does not fail on them:

| Mutant | Why it never ends |
| --- | --- |
| `distance_transform.rs:357:19` `k -= 1` → `k /= 1` | the envelope index never decreases |
| `distance_transform.rs:372:19` `k_out += 1` → `k_out *= 1` | the envelope index never advances |
| `session_geometry.rs:37:15` `index += step` → `index *= step` | `index` starts at 0 |
| `quad.rs:273:14` `head += 1` → `head *= 1` | the flood-fill queue head never moves |

## Bug found

**`FitQuality::score` returned NaN for a NaN `min_inlier_fraction`.**
`MarkerlessAcceptance::accepts` treats a NaN floor as "accept nothing", but `score` let the
NaN through, so a caller ranking candidates by score saw NaN instead of a value in `[0, 1]`. It
now returns `0.0`. The regression test came first:
`score_stays_in_the_unit_interval_for_a_nan_inlier_fraction_floor` in `tests/quality_policy.rs`.

No other survivor exposed wrong behaviour.

## Code changes made for testability (behaviour unchanged)

- `quad.rs`: `detect_quads` is split into `adaptive_binarize` and `flood_blob`, so each step can
  be checked exactly against a brute-force reference. The diagonal flood-fill weight is now
  written as `SQRT_2` / `1.0` instead of `(ox² + oy²).sqrt().max(1.0)`. The values are the same,
  without the equivalent mutants.
- `session.rs`: the "not locked" frame no longer passes `selected_quad`. This is equivalent
  only under a condition: selecting a quad calls `lock_pose`, which refuses a non-finite pose,
  so a selected quad with a non-finite pose would leave the session unlocked and the old code
  would have reported it. Detected quads have finite poses (a non-finite pose gives a NaN
  reprojection error, which fails the RMSE filter), so that path cannot be reached through the
  public API. A `debug_assert!` in that branch and the test
  `unlocked_frames_never_report_a_selected_quad` pin the invariant. cargo-mutants 27.1.0 does not
  apply `exclude_re` to struct-field deletions, so the mutant could not be excluded instead.
- `icp.rs`: the per-match weighting of `run_level` is moved into pure helpers (`grad_norm`,
  `projected_tangent`, `orientation_weight`, `robust_weight`) with the same arithmetic in the
  same order, so the orientation and Cauchy/Huber weights are tested with exact values.

## Exclusions this round, by kind

The full reasons are next to each pattern in `.cargo/mutants.toml`.

### Equivalent: no input can observe the difference

- `camera.rs`: none.
- `distance_transform.rs`:
  - resizing a buffer to its own length;
  - the `w < 4 || h < 4` guard, where the interior is already empty;
  - `dist < 1e-4` vs `<=`, checked exhaustively on the reachable grid by the unit test
    `no_reachable_offset_has_a_distance_of_exactly_1e_4`;
  - the `DT_INF * 0.5` cut-off, where admitted "infinite" parabolas are dominated.
- `edge_model.rs`:
  - `u <= v` on equal keys;
  - an empty model either way.
- `object_detection.rs`: the zero-inlier guard after the NaN fix.
- `session_geometry.rs`:
  - a repeated sample index gives a zero cross product;
  - the plane extents are translation-invariant.
- `quad.rs`:
  - the seed scan wrap-around only reaches border components;
  - the `boundary.len() < 12` shortcut;
  - shoelace `+=` → `-=` under `.abs()`;
  - the initial values and first index in `max_area_quad`, which are always overwritten;
  - `x * ±1` vs `x / ±1`.
- `icp.rs`: the coarse pass with 0 iterations or 0 edges.
- `vio.rs`:
  - the accelerometer `/ mag` → `* mag` before normalization (same direction);
  - the corner-grid cell clamps, which never act inside the scanned interior;
  - `y - dy` / `x - dx` in the 3 × 3 structure tensor (same pixels; the sums are exact);
  - `sxy` negated (only its square is used).
- `session.rs`:
  - `select_quad`: the area order makes the first `>` a `>=` tie never seen, the `None` arm
    and the one-quad guard fall through to the same result, and the last arm is reached only
    with at least two quads;
  - the redundant intrinsics and finite-input checks in `hit_test`, where NaN rays produce no
    hit anyway;
  - `origin ∓ 0`;
  - the initial anchor state, which `make_frame` always overwrites.

### Accepted residual: a tuning constant or an exact float boundary

- `camera.rs`:
  - the Newton derivative exactly `1e-7`;
  - a radius exactly `0.0` after the last step.
- `session_geometry.rs`:
  - a cross product exactly `1e-5` long;
  - a normal with `|x|` exactly `0.9`.
- `quad.rs`:
  - an RMSE exactly 4.0 px;
  - a line determinant exactly `1e-6`.
- `icp.rs`:
  - the coarse Huber scale `0.75` and the scale of the cost that judges the coarse pose;
  - cost-tie comparisons;
  - the `g_norm < 1e-4` and `step < 1e-5` thresholds.
- `session.rs`:
  - hit-test boundaries `|denom| = 1e-5` and `t = 0.02`;
  - `select_quad`: a candidate exactly `gain` times larger than the current best (the areas
    are not exact, and no fixture within ±64 ulps of the product was found).
- `vio.rs`:
  - the IRLS and KLT early exits;
  - a KLT structure-tensor determinant of exactly `1e-2`.

### Unreachable by fixture (not proven equivalent)

- `icp.rs`: the damping increase after a failed Cholesky factorization. The damped matrix is
  positive definite in exact arithmetic; an f32 failure would need rounding to cancel a strictly
  positive diagonal, and no fixture we could construct does that.

## Tests added

All tests compare against exact or closed-form values, and each boundary is tested on both sides.

### `tests/exact_math.rs`

- Newton inverse distortion reaches float precision under strong distortion.
- The axis case and the case where Newton cannot step leave the input unchanged.
- Edge visibility uses every component of the view vector.
- Exact edge-sample counts.
- The automatic Sobel threshold is twice the mean.
- Non-maximum suppression puts the 12:5 slope in the diagonal bin.

### `src/session_geometry.rs`

- Exact RANSAC plane boundaries: the tie-break, the six-inlier floor, the observer side, and
  `|n·up| = 0.75`.

### `tests/quality_policy.rs`

- The NaN inlier-fraction floor.

### `src/quad.rs` (unit) and `tests/quad_exact.rs`

- Brute-force window-mean oracle for the adaptive threshold.
- Exact flood-fill area, border contact and boundary samples.
- Hand-checked `max_area_quad` hulls.
- The fill-ratio and corner-triangle floors.
- Clockwise corner order.
- The strict 2.5 px band, the 15 %–85 % window and the 6 px minimum edge in edge refinement.
- 16 px minimum frames.
- Exact component-area limits.

### `tests/icp_exact.rs` (new)

A step edge with model points at exactly known distances. It checks:

- the reported mean residual, inlier ratio and `converged`;
- the `min_inliers` and `max_residual` rules on both sides;
- the 64 px coarse-pass floor;
- the Cauchy cost scale;
- the coarse pass's `0.75 × max_residual`.

### `src/icp.rs` (unit)

- Exact gradient length and projected tangent (rotational Jacobian columns only).
- Orientation weight: perpendicular, aligned (either sign), cos 0.6 with a non-unit gradient,
  and a tangent of exactly `1e-4` px vs just above.
- Cauchy and Huber weights on both sides of the scale, including `dist == delta`.

### `src/distance_transform.rs` (unit)

- Exhaustive check that no reachable offset has a distance of exactly `1e-4`.

### `tests/object_detection.rs`

- A repeated keypoint id keeps its most confident detection.

### `tests/session_exact.rs`

(Since the release-hardening round, the marker tests below (hit distance on a tilted marker,
the marker 3x3 point-cloud grid, unlocked frames, dark-frame expiry, 4 % luma and vertical
marker jumps) are in `tests/session_markers.rs`, moved verbatim to keep each file under 1000
lines.)

- Exact hit distance on a 50°-tilted marker.
- The CAD reference plane passes through the model centroid.
- IMU samples reach `predict_camera`.
- VIO telemetry appears on frames.
- Point-cloud sampling: step `len / 64`, the marker 3×3 grid, and features at object depth.
- Timestamps of dark, paused and unlocked frames.
- `configure` restarts VIO only when its settings change.
- Unlocked frames (no marker, ambiguous markers, dark, paused) never report a selected quad.
- The plane radius is measured from the plane centre, not the origin.
- A mean luma of exactly 4 % is not dark; one grey level less is.
- A dark frame expires the marker only strictly after a non-zero timeout.
- Marker matching measures vertical jumps as well as horizontal ones.

### `tests/vio_exact.rs` and `src/vio.rs` (unit)

- A width-only or height-only change restarts tracking.
- Lost features are replenished.
- Forward motion is recovered as `tz` at 2 m.
- An 8 px shift needs the coarse level.
- A 0.5 px forward-backward tolerance.
- The KLT 5 px margins.
- Corner grid size floor and occupied cells.
- A diagonal edge is not a corner.
- `up_in_camera` after a reset is exactly the camera Y axis.
- Gravity correction turns the attitude by exactly 2 % of the error angle.
- Frames need at least 32 px in each direction.
- The forward-backward check compares the squared round-trip error.
- A 0.1 rad pure yaw (rendered exactly) leaves no translation after derotation.
- Features are replenished only below three quarters of the budget (budgets 9 and 8).
- `solve_derotated_translation`: the Huber M-estimate `a + delta / n` with one outlier, and the
  depth regularization when no match constrains `tz`, and the lateral regularization against a
  match whose Huber weight is as small as the regularization.
- `track_klt_level`: one Gauss-Newton step on a smooth patch with correlated gradients, the
  margin check on every iterate and after the last one.
- `sample_gray`: exact bilinear values.
- `detect_corners_grid` equals a direct structure-tensor reference on smooth and checkerboard
  images (ties), with budgets, score floors and occupied cells, including border points.

## Later round: outline-aware Edge-ICP

`refine_edge_icp_with_contour` adds the outline points of a `ContourModel` to the Edge-ICP point
set. The solver body moved from `refine_edge_icp_with_config` into the private
`refine_with_source`, and `run_level`, `measure_level_stats` and `eval_robust_cost` now take a
`PointSource` instead of an `EdgeModel`. So the nine `icp.rs` anchors above were moved to their
new lines (165→288, 173→296, 182→305, 214→337, 218→341, 245→368, 337→457, 371→492, 375→496),
and the six in `refine_edge_icp_with_config` now name `refine_with_source`. Their reasons still
hold: the outline points go through the same code. The anchors were checked by diffing
`cargo mutants --list -f src/icp.rs` with and without `--no-config`. Exactly the 16 mutants
excluded before and the 2 new ones below drop out.

`cargo mutants --all-features --in-diff` on the changes to `src/icp.rs` and `src/contour.rs`
since `b7622a6` (`contour.rs` did not change) gave 23 mutants: 13 caught, 2 missed, 8 unviable,
0 timeouts. The two missed mutants are equivalent and are now excluded:

- `icp.rs:469:17` and `icp.rs:653:63`: `* scale` → `/ scale` on the per-point weight and cost.
  Every scale is exactly `1.0` (edge points use the literal, outline points `OUTLINE_WEIGHT`,
  which is `1.0`), and `x / 1.0 == x * 1.0` bit for bit. These two entries must be deleted if
  `OUTLINE_WEIGHT` changes. The `+` variants on the same lines are caught.

The re-run with the updated config gave 21 mutants: 13 caught, 8 unviable, 0 missed.

Tests added:

- `src/icp.rs` (unit):
  - `PointSource::facing` yields the facing edge points, then the outline points, in order and
    with their exact scales. Both of an edge's normals facing away excludes it; a contour point
    with both faces towards the camera, neither, or seen edge-on is not on the outline.
  - `PointSource::is_empty` over every combination of empty and non-empty models.
- `tests/outline_icp.rs` (new), on a rendered rounded box whose only crease is a straight
  ridge:
  - From six starts (6 mm along the ridge, 0.05 rad about six axes), the outline gets to
    within 2 mm and 0.02 rad. The ridge alone stays more than 2 mm off, and further off than
    with the outline.
  - A part without creases is tracked by its outline alone.
  - With an empty contour the result is bit-identical to `refine_edge_icp_with_config` (three
    configurations, six starts, and the error path).
  - `inliers` counts the outline points exactly.
  - The cost never rises on a noisy image.
  - Input errors are kept.

The plain solver's output was also compared bit for bit with `b7622a6` once, outside the test
suite: 72 runs (clean and noisy images, three configurations, twelve starts) gave identical
bits for every field.

## Later round: articulated model

`src/articulated.rs` is new: `ArticulatedModel` validates a tree of parts and joints and runs
forward kinematics (`part_poses`, `merged`). A full run on the file
(`cargo mutants --all-features --jobs 4 --timeout 120 --minimum-test-timeout 10
-f src/articulated.rs`) gave 57 mutants: 52 caught, 0 missed, 0 timeouts, 5 unviable. No
exclusion was needed, so `.cargo/mutants.toml` is unchanged.

The unviable ones do not compile: `PoseError` and `Joint` have no `Default`, and three
operator swaps in `joint_transform` mix a quaternion with a vector.

Design choices that leave no boundary mutant to exclude:

- The axis norm is computed in `f64`, where no finite `f32` axis overflows or underflows, so
  only the exactly zero vector is rejected. There is no small-norm threshold.
- The breadth-first walk is `for head in 0..` over the growing link list, not a `head += 1`
  loop, so there is no counter mutant that could loop forever.
- The `u32` part-count guard is a `u32::try_from(..).is_err()` call. cargo-mutants generates
  no mutant for it. Its error line is the one line of the file that coverage does not reach
  (it would need more than 4 billion parts).

Tests (`tests/articulated.rs`, new; first named `articulated_model.rs`, renamed so that
`make test-layout` finds one test file per `src/*.rs` module):

- Forward kinematics against hand computation: a two-link arm, a three-link arm whose
  composition order is checked by a point that would land elsewhere if reversed, translated and
  rotated root poses, parts listed before their parents, and a 10 000-link chain (fixed and
  revolute) built and evaluated without recursion.
- Each validation rule with its exact reason string (31 cases). Among them: duplicate joints
  between the same pair of parts, a cycle away from the root, an orphan listed first, fixed
  joints with each limit nonzero, and an empty model. The first broken rule in input order
  is the one reported.
- Clamping at both limits and inside the range, locked joints (`min == max`), and fixed joints
  ignoring any finite angle bit for bit.
- Axis normalisation is bit-identical across scales from the smallest subnormal to
  `f32::MAX`.
- Angle-slice length and non-finite angles, and non-finite root poses, are rejected.
- Three mounts stay attached at the closed-form mating angle; the off-axis one separates away
  from it.
- `merged` keeps the point counts, sets the input-order tags, and moves positions, directions
  and both normals.

## Later round: articulated solver

`refine_articulated` solves the root pose and the joint angles of an `ArticulatedModel`
together (`src/articulated/solve.rs`, new). To share one code path with the rigid solver,
`src/icp.rs` was refactored without changing a result:

- `refine_with_source` became `align`, generic over an `Aligner` (the rigid model and the
  articulated model). It holds the input checks, the pyramid, the cost guards and the
  statistics.
- The per-point residual, pose Jacobian and weight of `run_level` moved into `contribution`;
  the projection prefix shared with the cost and the statistics moved into `sample_at`.
- The damping schedule moved into `Damping`.
- `PointSource::Parts` yields the merged model's points lazily, in `merged` order.

The plain and outline solvers were compared bit for bit with `181f651` outside the test suite:
576 runs (clean and noisy images, ridge and flat fixtures, four configurations, six axes,
three perturbation scales, both entry points) gave identical bits for every field.

Anchors moved with the code. Checked by diffing `cargo mutants --list -f src/icp.rs` with and
without `--no-config`; exactly the moved mutants drop out:

| Old anchor | New anchor |
| --- | --- |
| `288:33` in `refine_with_source` | `429:33` in `align` |
| `296:25` in `refine_with_source` | `437:25` in `align` |
| `305:49` in `refine_with_source` | `445:49` in `align` |
| `341:27` in `refine_with_source` | `473:27` in `align` |
| `368:26` in `refine_with_source` | `480:26` in `align` |
| `457:23` in `run_level` | `587:15` in `contribution` |
| `469:17` in `run_level` | `598:9` in `contribution` |
| `492:20` in `run_level` | `626:21` in `Damping::failed` |
| `496:24` in `run_level` | `688:24` in `run_level` |
| `653:63` in `eval_robust_cost` | `824:77` in `eval_robust_cost` |

The `337:24` entry (the scale of the cost that judged the coarse pose) is deleted. That cost
now uses the fine-level parameters, which are built once, so there is no separate mutant left.

`cargo mutants --all-features --in-diff` on `git diff 181f651 -- src` gave 247 mutants:
199 caught, 4 missed, 4 timeouts, 40 unviable (21 min).

- The four timeouts were `ArticulatedModel::parent_link` replaced by `Some(..)`, which made the
  ancestor walk of `assemble` endless. The walk is now bounded by the part count, so these
  mutants end and are caught.
- `articulated/solve.rs` `inliers < params.min_inliers` (`==`, `<=`) was missed. It is now
  killed by `a_level_iterates_only_with_at_least_min_inliers`: exactly 8 inliers with
  `min_inliers` 8 iterates, with 9 returns the start untouched.
- `icp.rs:626:9` `Damping::failed` → `()` is excluded. It is the same unreachable
  failed-factorization path as the `*=` entry on that line.
- `articulated/solve.rs:526:28` `step.norm() < STEP_TOLERANCE` → `<=` is excluded. It is the
  same accepted residual as in the rigid `run_level`. The `==` variant is caught.

After these changes, the mutants of `parent_link`, the articulated `run_level`, `assemble` and
`Damping::failed` were re-run (`-F 'parent_link|Articulated.*run_level|assemble|Damping::failed'`).
The result: 24 mutants, 22 caught, 1 unviable, 0 missed. The one timeout was
`Damping::failed` → `()`; its first exclusion pattern ended in ` in `, which a whole-function
mutant's name does not have. The pattern now ends in `$`. `cargo mutants --list` confirms that
it and the `solve.rs:526:28` entry drop out (17 `icp.rs` mutants and 1 `solve.rs` mutant
excluded in all).

Tests added:

- `tests/articulated_solve.rs` (new), on two rendered boxes hinged with a 1 cm gap. Some cases
  check against tolerances:
  - The arm angle is recovered from 0.3 rad to 0.6 rad, with the root 4 mm off in three
    directions: angle within 0.03, root within 3 mm. Achieved: at most 0.02 rad and 0.45 mm.
    With the angle locked, the root ends 11 mm off.
  - A truth beyond the range stops exactly at the limit, and the limit is flagged.
  - On a noisy image the cost never rises, and two runs are bit-identical.
  - With only fixed joints the result equals `refine_edge_icp_with_contour` on the merged model,
    bit for bit (two joint origins, three configurations, two starts, two ignored angles).
  - A joint without visible points keeps its start angle bit for bit, and the other joint is
    solved exactly as without it. Out-of-range starts are clamped first. A locked joint keeps
    its value.
  - Input errors and their order.
  - The exact `min_inliers` rule above.
- `src/articulated/solve.rs` (unit), with exact values:
  - `at_limit` on both sides of `1e-4` and at each bound;
  - `central_difference`;
  - the angle column against the closed-form central difference on the step edge;
  - joint frames placed by the parent pose;
  - `NormalEquations` row accumulation, `hold` and the damped step;
  - which joints are unknowns;
  - assembled rows rebuilt by hand, with the columns of every movable ancestor joint;
  - the hold rule at limits, all cases;
  - `stepped`;
  - `PointSource::Parts` equal to the merged model's points.
- `src/articulated.rs` (unit) and `tests/articulated.rs`: `part_poses_into`,
  `parent_link`, `moved_point`, the accessors, and the `1e15` root-pose bound on every
  component, on both sides.

### Fix round: final tree, baseline-derived timeout

Three things changed after the round above:

- The suite was trimmed and split: the fixed-joint equality now runs as three parallel tests.
- `at_limit` is now false for joints the solver cannot move.
- Input validation became the pure `start_state`.

The full in-diff run was then repeated against `181f651` with the new timeout rule:
`--timeout-multiplier 3 --minimum-test-timeout 120 --jobs 4`.

- The unmutated baseline was 27 s of build and 45 s of test, so the timeout was set to 136 s.
- The run tested 247 mutants in 18 min: 205 caught, 1 missed, 41 unviable, 0 timeouts.
- The missed mutant was `articulated/solve.rs:535:28` `step.norm() < STEP_TOLERANCE` → `==`.
  - One of the trimmed fixed-joint starts used to catch it.
  - It is now killed by `a_model_without_joints_equals_rigid_icp_down_to_the_early_exit`.
  - That test runs a joint-free model on the step edge with 5 and 40 fine iterations. It must stop on the same iteration as rigid ICP, bit for bit, which a solver that never exits early does not do.
- That test is the only change after the full run. A targeted re-run on the final tree confirms
  the fix: `-F 'Articulated.*run_level|start_state|refine_articulated|check_inputs|part_poses_into'`
  gave 14 mutants, 11 caught, 3 unviable, 0 missed. Its baseline was 16 s of build and 42 s of test.
- The `<=` variant on that line stays excluded, as an exact 1e-5 step. Its anchor moved from 526 to 535.

## Later round: mount observations

`refine_articulated_with_mounts` adds `MountObservation`s (a joint id, a mount index, a pixel
and a weight) to the articulated solver as weighted reprojection rows. `refine_articulated` is
now that function with an empty observation slice. `icp::MIN_DEPTH` became `pub(crate)` so
that mounts use the same near-plane rule as edge points.

The articulated and rigid results were compared bit for bit with `c806b29`, outside the test
suite, in release builds:
- 576 articulated runs: clean and noisy images, four configurations, four models, six root
  offsets and three start angles.
- The same 576 runs through `refine_articulated_with_mounts` with no observations, and again
  with one zero-weight and one `-0.0`-weight observation.
- The 576 rigid runs of the previous round.

Every field was identical. A positive control with weight 1.0 changed all 576 runs.

Anchor moved: `articulated/solve.rs:535:28` (the exact 1e-5 step) is now `875:28`. The comment
on `Damping::failed` was updated: a far mount can make H infinite, but H then stays infinite
whatever the damping, so the exclusion stays equivalent.

`cargo mutants --all-features --in-diff` on `git diff c806b29` with
`--timeout-multiplier 3 --minimum-test-timeout 120 --jobs 4` gave 96 mutants: 58 caught,
0 missed, 0 timeouts, 38 unviable, in 4 min. The baseline was 15 s of build and 45 s of test,
so the timeout was 136 s. No exclusion was added.

Tests added:

- `tests/articulated_mounts.rs` (new):
  - The fixture is a block with a 64-sided disc hinged about the disc's own axis, so the
    outline carries no angle information. The test checks this: turning the disc by a facet
    changes fewer than 200 pixels.
  - Without mounts, the disc stays 14 mm off.
  - With three mount pixels (sub-pixel offsets, weight 30) and two 4 mm root starts, the
    mounts end within 2 mm in the camera frame and within 0.3 mm relative to the block.
    Measured: at most 0.67 mm and 0.06 mm. A sweep over 15 starts (outside the suite) gave at
    most 0.80 mm and 0.07 mm.
  - The validation rules and their order. Duplicates, zero and `-0.0` weights, and pixels of
    exactly 1e15 are accepted.
  - Zero-weight observations give a result `==` to `refine_articulated`. The same pixel with
    weight 1 moves the result.
  - A mount 1 m behind the camera gives a result `==` to the result without it.
- `src/articulated/solve.rs` (unit):
  - The exact residual (3, -4), cost 25, pose block of H and pose part of g for a mount at
    (1/16, 1/8, 1).
  - The angle column against its closed form.
  - Chain rows rebuilt by hand and compared bit for bit. Angle columns against the closed form
    a × (p − o) through the pinhole. Pose columns against a central difference of the twist.
  - Mounts use the full-resolution camera at every level.
  - The 2 cm near plane, exactly at the boundary and one ulp beyond. Behind the camera.
  - A fixed-joint mount fills only the pose columns.
  - A zero-weight mount whose rows would overflow (0 · ∞ = NaN) leaves the system exactly zero.
  - A pixel derivative is zero when a turned point is hidden.

## Final whole-branch run

This section is the single place for the final numbers of the branch. A last
`cargo mutants --all-features --in-diff` over `git diff 51eaaf6...HEAD -- src` (the branch base
to the final commit, 5298 diff lines, as CI computes it) with `--timeout-multiplier 3
--minimum-test-timeout 120 --jobs 4` tested **686 mutants: 590 caught, 0 missed, 1 timeout,
95 unviable**. The unmutated baseline was 15 s of build and 45 s of test, so the timeout was
138 s. The run took 46 min; the machine was not idle (load average about 30), so the time is an
upper bound. The one timeout is the known endless loop `quad.rs:273:14` (`head += 1` →
`*= 1`, listed above). Exit code 3 (timeouts only), which CI accepts.

These are **in-diff** counts: only mutants on lines the branch changed. They are not the
whole-file counts of the first table.

| File | Caught | Missed | Timeout | Unviable |
| --- | ---: | ---: | ---: | ---: |
| `articulated.rs` | 66 | 0 | 0 | 7 |
| `articulated/solve.rs` | 134 | 0 | 0 | 53 |
| `contour.rs` | 58 | 0 | 0 | 2 |
| `edge_model.rs` | 48 | 0 | 0 | 12 |
| `icp.rs` | 168 | 0 | 0 | 19 |
| `object_detection.rs` | 4 | 0 | 0 | 0 |
| `quad.rs` | 110 | 0 | 1 | 1 |
| `session.rs` | 2 | 0 | 0 | 1 |
| **Total** | **590** | **0** | **1** | **95** |

(The branch also touched `distance_transform.rs`, `error.rs`, `session_geometry.rs` and
`vio.rs`; their changed lines produced no mutants that are not already excluded.)

Anchor moved in the documentation commit: `articulated/solve.rs` (the exact 1e-5 step): the anchor was `875:28` (`535:28`
before) and is now `879:28`, after doc lines were added above it.
`cargo mutants --list -f src/articulated/solve.rs` with and without `--no-config` differs by
exactly that mutant. Any further edit above that line needs the anchor renumbered; the other
line-anchored exclusions in `.cargo/mutants.toml` shift the same way.

Other results of the final round: `cargo llvm-cov --all-targets --all-features
--fail-under-lines 96` exits 0 with 98.33 % line coverage.

## Later round: release hardening (depth ICP)

`depth_icp.rs` (depth point-cloud registration) predates the branch base `51eaaf6` of the rounds
above and had never been mutation-tested. A first in-diff run (`v0.3.2...HEAD`, only the
`depth_icp` and `error` test targets) found **90 missed of 248**, including whole function
bodies (`correspondence_cost`, `robust_weight`, `fit_rigid`, `AlignmentQuality::score`).

Tests added (`tests/depth_icp_exact.rs` and, for `PointModel` sampling,
`tests/depth_icp_sampling.rs`; both new, public API only). The fixtures use dyadic
coordinates and Pythagorean offsets (triples scaled by 1/16), so squared distances, distances
and costs are exact in `f32` and are compared with `assert_eq!`:

- One fixed pose (`max_iterations: 0`) with four matched points at 2/16, 3/16, 5/16 and 7/16:
  exact initial and final cost on both Huber branches (and at the branch point), exact `rmse`,
  `max_residual`, `inlier_fraction`, `target_coverage`; `observability` 0.5 in closed form.
  The gate is inclusive (a match exactly at the gate is kept, one ulp below it is dropped), and
  a model point 0.5 away is outside a 7/16 gate but inside a mangled `d + d` or `d / d` gate.
- An exact nearest-neighbour tie goes to the first depth point, which changes the coverage.
  Observability of an off-centre point set against the closed-form 2 x 2 eigenvalues.
- Observability is taken about the centroid of the matched points only: four off-centre
  matched points plus two unmatched model points give the closed-form 0.550; dividing the
  matched sum by all six model points gives 0.574 (checked by hand mutation; cargo-mutants does
  not generate that mutant).
- One weighted rigid fit in closed form: symmetric pairs shifted along z by 1/8 (weight 1) and
  1/2 (weight 1/2) move the pose by exactly 1/5, not the unweighted 1/4.
- A tangential (twisting) match with weight 1/2 turns the fit about z by `atan(1/6)`, not the
  unweighted `atan(1/4)` or the inverted `atan(1/3)`.
- An exact rigid motion of an off-centre model is recovered by one fit (within 2e-6) and
  converges on exactly the second iteration; a start on the truth converges on the first.
- The acceptance loop: a candidate that pulls a distant point into the gate is refused and the
  loop stops after one iteration with the start kept bit for bit; a candidate that lowers the
  cost by only about 2.5e-6 relative (below the 1e-5 slack) is accepted.
- Settings: NaN `max_correspondence_distance` is `NonFiniteInput` (new); zero, negative and
  infinite gates and deltas fall back to the defaults; `min_inliers` exactly met passes and one
  more fails; the floor of three; the work bound is inclusive and `0` means the default
  16 000 000 (checked against 4 001 x 4 000 points); coordinates of exactly `1e15` are accepted
  and the next `f32` above is rejected, for depth and model points; a non-finite start pose.
- `AlignmentQuality::score` against the documented weighted sum (four cases), both clamps, and
  `0.0` for each unusable field and for zero, negative and non-finite scales.
- Sampling: exact barycentric grids on an off-origin triangle in all three vertex orders, the
  unit normal and its flip, the spacing (and its 1 cm fallback) and the budget-derived
  subdivision cap, the exact point budget across triangles and sub-meshes with tags, and every
  skipped-triangle case (out-of-range index, zero area, NaN, above `1e15`, and finite corners
  whose cross product overflows).
- Robust weights that underflow to zero (a subnormal delta) give `DegenerateGeometry`.

Six mutants are excluded in `.cargo/mutants.toml`, with the reasons there. (Line numbers as in
the file now; three doc lines added on `DepthIcpConfig` fields later moved each anchor by +3
from the numbers first recorded, 398 → 401 and so on, checked with `--list` with and without
`--no-config`.)

| Mutant | Kind | Why |
| --- | --- | --- |
| `401:27` `candidate > current * (1 + 1e-5)` → `>=` | accepted residual | exact f32 tie with the slackened cost; both slack directions are tested |
| `508:34` `!finite(total) \|\| total <= 0` → `&&` | equivalent | the total weight is always finite; at 0 the mutant divides by zero, and the NaN covariance is refused by `nearest_rotation` |
| `517:78`, `518:79` centring `-` → `+` on one side | accepted residual | the other factor is centred, so the extra term is (weighted sum of centred vectors) x centroid, which is 0 only up to rounding: in f32 that sum is a few ulps, so the rotation may differ in its last bits, below any test tolerance |
| `524:9` first `\|\|` of the singular-value guard → `&&` | equivalent | an infinite s0 fails `s1 <= s0 * 1e-6`; a NaN one makes `nearest_rotation` refuse the matrix; a finite s0 <= 0 is a zero matrix |
| `573:20` scatter `+=` → `-=` in `measure_quality` | equivalent | negation keeps the singular values |

No mutant exposed wrong behaviour. One behaviour was changed on purpose (not a mutant): a NaN
`max_correspondence_distance` used to fall back silently to `0.05` and is now rejected.

Results (`-f src/depth_icp.rs`, the whole file, which is entirely in the PR diff):

- Iteration run, depth test targets only (`-- --test depth_icp --test depth_icp_exact --test
  error`, `--jobs 6`): 248 mutants before the exclusions, then **242 tested: 207 caught,
  0 missed, 0 timeouts, 35 unviable** (10 min).
- Final run, full suite, CI flags (`--all-features --timeout-multiplier 3
  --minimum-test-timeout 120 --jobs 4`), after `nalgebra 0.35` was restored: unmutated
  baseline 35 s build and 51 s test (timeout 155 s); **242 tested: 207 caught, 0 missed,
  0 timeouts, 35 unviable** in 41 min, exit code 0.

Other changes of this round that move anchors: the `const _: () = assert!(OUTLINE_WEIGHT ==
1.0)` and the stability note on `OUTLINE_WEIGHT` add 7 lines above every `icp.rs` anchor, so
each moved by +7 (`429` → `436`, ..., `824` → `831`). `cargo mutants --list` with and without
`--no-config` excludes exactly the same 18 mutants before and after (17 in `icp.rs`, shifted by
7, and `articulated/solve.rs:879:28`, which did not move: the `ArticulatedSolution` doctest was
rewritten with the same number of lines). The assertion makes the build fail if
`OUTLINE_WEIGHT` changes, so the two exclusions that need it to be `1.0` cannot silently
become wrong.

## Honest limits

- The `quad.rs` "after" counts come from a run that used only the quad-related test targets:
  - `--lib`, `lib`, `quad`, `quad_exact`, `session`, `session_exact`, `session_icp`,
    `properties` and `vio_and_quad`;
  - this makes it about 4× faster;
  - the survivors were then re-tested with the full suite;
  - a mutant caught by that subset is also caught by the full suite.
- `icp.rs`, `session.rs` and `vio.rs` were re-run in full (note 2). After that pass only a test
  and exclusions with reasons were added; the two mutants the test targets were re-run.
- `session_camera.rs` was not re-run in full. Only its earlier timeouts were re-tested, with the
  full suite. Its production code did not change and tests were only added, so earlier caught
  mutants stay caught.
- Accepted residuals are real behaviour differences that no constructible input reaches,
  mostly exact float ties and two ICP tuning scales. They are documented, not proven
  unreachable.
- cargo-mutants does not mutate everything: macros, constants in some positions, and code
  excluded by the pre-existing PnP entries. A clean run is not a proof of correctness.
- There is no device CI for the Android demo (`apps/`): it is built and run by hand, not by
  any workflow here. The Kotlin/Gradle job was not run locally for this round.
- Documented equivalent mutants and accepted residuals (above) are excluded, not killed. They
  are argued, not proven, and a clean in-diff run says nothing about unchanged lines.
- Exclusions are anchored on `file:line:col`. Lines shift whenever code or doc comments above
  them change, and an excluded mutant then comes back as MISSED until its anchor is renumbered.
  Check with `cargo mutants --list` with and without `--no-config`.
- The whole-branch run was made on a loaded machine; the timeout is derived from the unmutated
  suite (138 s) and so is stable, but wall-clock times here are upper bounds.
- The documentation round was tested on Rust 1.88 (the MSRV then; it is 1.89 since the
  release-hardening round restored `nalgebra 0.35`) and 1.100.1 (newest stable installed
  and the pinned toolchain). A run on 1.99.1 was started and stopped, not completed.

## Point-to-plane depth ICP (merged for 0.4.0, 2026-12-22)

Mutants in the lines of `src/depth_icp.rs` changed against `main` (`b7ca808`), depth test targets
only: 111 mutants, 11 missed at first, all in the new plane metric. `tests/depth_icp_plane.rs`
catches them; the repeat run has 0 missed and 0 timeouts. No exclusion was added; the line numbers
of the existing `depth_icp.rs` exclusions moved.
