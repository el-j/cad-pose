# Articulated models

An object made of rigid parts connected by joints (a door on a frame, an arm on a base, a lid on
a box) is tracked as one: the solver finds the **root pose** and **one angle per joint**
together, from the same grayscale image and with the same robust Edge-ICP machinery as the rigid
solver.

```text
ArticulatedPart (edges + contour)  --  Joint  -->  ArticulatedPart  ...
        root                       axis, origin            child
```

## Concepts

- **Part** (`ArticulatedPart`): a name, an `EdgeModel` (crease and boundary edges) and a
  `ContourModel` (outline candidates). Either may be empty.
- **Joint** (`Joint`): connects a `parent` part to a `child` part. Every part except the root has
  exactly one parent, so the parts form a tree. `JointKind::Fixed` never moves (its angle is
  always `0.0`, and its limits must be zero). `JointKind::Revolute` turns the child about an
  axis, right-handed, between `min_rad` and `max_rad`.
- **Axis and origin** are written in the **parent's frame**. The axis need not be a unit vector
  (it is normalised; only the exactly zero vector is rejected). `origin` is a point on the axis.
- **The child frame equals the parent frame at angle 0.** Write the child's mesh (and its
  mounts' `child_point`s) in the parent's frame as the assembly sits at angle 0, not in some
  local frame of the child. At angle `θ`:
  `p_parent = origin + R(axis, θ) · (p_child − origin)`.
- **Units.** Angles are in **radians**. Lengths are in the model's units, which are metres
  whenever the pose translation is in metres (as it is for `PinholeIntrinsics` poses).
- **Angle order** is the input order of the joints given to `ArticulatedModel::new`. The
  `angles` argument of `part_poses`, `merged` and the solvers, and the `angles` and `at_limit`
  of the solution, all use it. `ArticulatedModel::joints()` returns that order.
- **Clamping and `at_limit`.** Start angles are clamped into `[min_rad, max_rad]` before
  solving (a fixed joint's to `0.0`); the solution's angles are always inside the range.
  `at_limit[i]` is `true` when the solver *moved* joint `i` and its final angle is within `1e-4`
  rad of a limit. It is `false` for a joint the solver cannot move: a fixed joint, or a revolute
  joint with `min_rad == max_rad` (locked). A joint with no visible points keeps its start
  angle and is flagged only if that start lies within `1e-4` rad of a limit.
- **Outline versus crease edges.** `EdgeModel` points lie on creases and boundaries: they are
  there from every viewpoint that sees both faces. A smooth or rounded part (a disc, a cylinder)
  has no creases, yet its silhouette is the strongest edge in the image. `ContourModel` samples
  every interior edge and, per frame, keeps those where one adjacent face looks towards the
  camera and the other away (the *outline*). The solver uses both sets.
- **Contour budget.** `ContourConfig::max_points` (default 4000) caps the number of sampled
  points. The budget is spread over the whole mesh (evenly strided over the edge list on dense
  meshes, never a prefix), so the outline stays complete on every side of the part.
- **Mount observations.** A `Mount` pairs a point on the parent with the point on the child that
  meets it. A `MountObservation` says "mount `mount_index` of joint `joint_id` was seen at
  pixel `[u, v]`" (for example a detected marker or hole). The solver adds the reprojection
  error of the mount's `child_point` to its cost. This resolves angles the image edges leave
  open, such as a disc turning about its own axis.
  - The **weight** is unitless: it says *how many in-scale edge points one observation counts
    as*. Tens are typical. A weight of `1` is usually far too weak (three mounts at weight 1
    stop about halfway in the test fixture, at weight 30 they fix the disc to a fraction of a
    millimetre). A weight of `0` drops the observation. The cost grows
    linearly with the weight; one so large that it overflows to infinity (around `1e38` in the
    test fixture) leaves nothing to improve, so the start is returned unchanged, with infinite
    costs and no error.

## Example

The model, the synthetic image, the solve and the checks live in
[`examples/articulated_arm.rs`](../examples/articulated_arm.rs) (run it with
`cargo run --release --example articulated_arm`); CI runs the same code from
`tests/articulated_example.rs`. It starts 4 mm and 0.3 rad off and ends at about 0.2 mm and
0.016 rad. The building blocks, compiled as a doc-test:

```rust
use cad_pose::{
    AlignerWorkspace, ArticulatedModel, ArticulatedPart, IcpConfig, Joint, JointKind,
    MountObservation, PinholeIntrinsics, Pose6D, PoseError, refine_articulated_with_mounts,
};

// A door hinged about +y through x = -0.4, opening at most 1.2 rad. A real part carries an
// EdgeModel and a ContourModel (see the example file); empty ones are only enough to build.
let part = |id: &str| ArticulatedPart { id: id.into(), ..Default::default() };
let hinge = Joint {
    id: 1,
    parent: "frame".into(),
    child: "door".into(),
    kind: JointKind::Revolute,
    axis: [0.0, 1.0, 0.0],
    origin: [-0.4, 0.0, 0.0],
    min_rad: 0.0,
    max_rad: 1.2,
    mounts: Vec::new(),
};
let model = ArticulatedModel::new(vec![part("frame"), part("door")], vec![hinge], "frame")?;
assert_eq!(model.joint_count(), 1);

// Forward kinematics: angles are clamped, the hinge line stays put.
let poses = model.part_poses(&Pose6D::identity(), &[std::f32::consts::FRAC_PI_2])?;
assert!((poses[1].1.rotation.angle() - 1.2).abs() < 1e-6);

// Without any points to track the solver refuses, which also shows the input checks run first.
let camera = PinholeIntrinsics::new(500.0, 500.0, 32.0, 24.0, 64, 48);
let image = vec![0_u8; 64 * 48];
let mut workspace = AlignerWorkspace::new(64, 48);
let result = refine_articulated_with_mounts(
    &model, &image, 64, 48, &camera, Pose6D::identity(), &[0.5],
    &[], // mount observations: MountObservation { joint_id, mount_index, pixel, weight }
    &IcpConfig::default(), &mut workspace,
);
assert_eq!(result, Err(PoseError::EmptyEdgeModel));
let _ = MountObservation { joint_id: 1, mount_index: 0, pixel: [10.0, 10.0], weight: 30.0 };
# Ok::<(), PoseError>(())
```

## Known limits

- **Noisy angle columns.** The Jacobian columns of the joint angles for edge points use central
  finite differences (step `1e-3` rad). They are noisy for points that only slide along their
  own edge (for example the rim of a disc turning about its axis). Analytic columns are a planned
  follow-up. Mount observations are the remedy today.
- **Weak root tilt.** The tilt of the root is weakly determined by edges alone: in the test
  fixture a 4 mm start leaves a residual of 22-25 mrad.
- **Mounts at the coarse level.** Mount pixels are computed at full resolution at every pyramid
  level, so at the coarse level mounts weigh about 4x more relative to the edges than at the fine
  level. Costs and guards are evaluated at the fine level, so the never-worse guarantee still
  holds.
- **Silhouette without occlusion.** The outline is chosen by the stored face-normal winding of
  the mesh. There is no occlusion test: an outline edge hidden behind another part still
  contributes.
- **Creases on the outline count twice.** An interior crease edge is sampled by both the
  `EdgeModel` and the `ContourModel`. While it lies on the outline it is matched twice, so it
  weighs double in the fit, and `RefinedPose::inliers` is inflated. `inlier_ratio` and
  `mean_residual_px` lean toward those points, because both the inlier count and the
  visible-point count include the duplicates. The same holds for
  `refine_edge_icp_with_contour`. The duplicates are not removed yet; tune acceptance thresholds
  on these statistics with this in mind, and expect the numbers to change when they are.
- **Edges excluded from `ContourModel`.** Boundary-only edges (one adjacent triangle) and edges
  with duplicated vertices are not in it; boundary edges stay in the `EdgeModel`.
- **Cost.** A dense factorisation is done per iteration: `O((6 + m)^3)` for `m` movable
  joints, on top of `O(n · (6 + d))` for the points. There is no hard cap on the joint count.
  As a guide, stay below about 1 000 movable joints per solve, and far fewer for per-frame
  tracking. Measured on one root with `N` revolute cuboid children (release build, Apple
  silicon, one `refine_articulated` call):

  | Joints `N` | Time | Peak memory |
  | ---: | ---: | ---: |
  | 250 | 0.24 s | 13 MB |
  | 500 | 0.53 s | 22 MB |
  | 1 000 | 1.5 s | 41 MB |
  | 3 000 | 20.3 s | 159 MB |

  Above about 1 000 joints the time grows roughly with the cube of `N` (10 000 joints would take
  about 12 minutes). For a large assembly, solve only the joints that can move in the current
  view: a `JointKind::Fixed` joint, or a revolute joint locked with `min_rad == max_rad` at its
  current angle, is not an unknown and adds nothing to the factorisation.

See also [Mutation testing results](MUTATION_RESULTS.md) for what the tests pin down.
