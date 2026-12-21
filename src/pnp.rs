//! Pure-Rust Perspective-n-Point (PnP), RANSAC-PnP, and planar quad pose estimation.

use crate::camera::{PinholeIntrinsics, Pose6D};
use crate::error::PoseError;
use nalgebra::{DMatrix, Matrix3, Matrix6, Vector3, Vector6};

/// Result of a PnP solve, including final reprojection error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PnpSolution {
    /// Estimated object-to-camera 6DoF pose.
    pub pose: Pose6D,
    /// Root-mean-square reprojection error in pixels over the inlier correspondences only.
    ///
    /// A fit from exactly four points is exact, so this is near zero for *any* four non-collinear
    /// pixels; judge quality together with the inlier count versus the correspondences offered
    /// (see `MarkerlessSolution::inlier_fraction`).
    pub rmse_px: f32,
    /// Number of inliers used in the final pose polish.
    pub inliers: usize,
}

/// Iteration cap for SVDs; non-finite input never converges, and an unbounded SVD would hang.
const MAX_SVD_ITERS: usize = 500;

/// Largest coordinate magnitude accepted (squared sums must stay finite in `f32`).
const MAX_COORD: f32 = 1.0e15;

/// Rejects non-finite or absurd input and unusable intrinsics before any numeric work.
fn validate_inputs(
    points_3d: &[[f32; 3]],
    points_2d: &[[f32; 2]],
    intrinsics: &PinholeIntrinsics,
) -> Result<(), PoseError> {
    let ok = |v: &f32| v.is_finite() && v.abs() <= MAX_COORD;
    if !points_3d.iter().flatten().all(ok) || !points_2d.iter().flatten().all(ok) {
        return Err(PoseError::NonFiniteInput);
    }
    let i = intrinsics;
    let finite = [i.fx, i.fy, i.cx, i.cy, i.k1, i.k2]
        .iter()
        .all(|v| v.is_finite());
    if !finite || i.fx <= 0.0 || i.fy <= 0.0 {
        return Err(PoseError::InvalidIntrinsics);
    }
    // Coincident or collinear 3D points leave the rotation about the line undetermined, yet
    // would "fit" with a tiny RMSE. Identical pixels are equally meaningless.
    let n = points_3d.len() as f32;
    if n > 0.0 {
        let c = points_3d
            .iter()
            .fold(Vector3::zeros(), |a, p| a + Vector3::from(*p))
            / n;
        let cov = points_3d.iter().fold(Matrix3::<f32>::zeros(), |a, p| {
            let d = Vector3::from(*p) - c;
            a + d * d.transpose()
        });
        let eig = cov.symmetric_eigenvalues();
        let mut sorted = [eig[0], eig[1], eig[2]];
        sorted.sort_by(f32::total_cmp);
        let (mid, big) = (sorted[1], sorted[2]);
        // Spread below 1 nm, or second axis below 1e-4 of the first (variance ratio 1e-8): collinear.
        if !big.is_finite() || (big / n).sqrt() < 1e-9 || mid < big * 1e-8 {
            return Err(PoseError::DegenerateGeometry);
        }
    }
    if let Some(first) = points_2d.first() {
        let spread = points_2d
            .iter()
            .map(|p| (p[0] - first[0]).abs().max((p[1] - first[1]).abs()))
            .fold(0.0_f32, f32::max);
        if spread < 1e-3 {
            return Err(PoseError::DegenerateGeometry);
        }
    }
    Ok(())
}

/// Configuration for [`solve_pnp_ransac`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RansacConfig {
    /// Maximum RANSAC iterations. Default: `100`.
    pub max_iterations: usize,
    /// Reprojection error threshold (pixels) to classify a point as an inlier. Default: `4.0`.
    pub reprojection_threshold_px: f32,
    /// Deterministic PRNG seed. Default: `0x5EED_CAFE_1234_5678`.
    pub seed: u64,
    /// Minimum consensus size required for `N > 4`. Four-point inputs still use the exact PnP
    /// path; values below four are raised to four. Default: `5`.
    pub min_inliers: usize,
}

impl Default for RansacConfig {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            reprojection_threshold_px: 4.0,
            seed: 0x5EED_CAFE_1234_5678,
            min_inliers: 5,
        }
    }
}

pub(crate) fn effective_reprojection_threshold(config: RansacConfig) -> f32 {
    if config.reprojection_threshold_px.is_finite() && config.reprojection_threshold_px > 0.0 {
        config.reprojection_threshold_px
    } else {
        RansacConfig::default().reprojection_threshold_px
    }
}

/// Solves 6DoF object-to-camera pose from `N >= 4` 2D–3D correspondences using
/// DLT/Homography initialization followed by Levenberg–Marquardt reprojection refinement.
///
/// Handles both general 3D non-coplanar point sets and planar configurations automatically.
pub fn solve_pnp(
    points_3d: &[[f32; 3]],
    points_2d: &[[f32; 2]],
    intrinsics: &PinholeIntrinsics,
) -> Result<PnpSolution, PoseError> {
    if points_3d.len() != points_2d.len() {
        return Err(PoseError::LengthMismatch {
            len_3d: points_3d.len(),
            len_2d: points_2d.len(),
        });
    }
    if points_3d.len() < 4 {
        return Err(PoseError::InsufficientCorrespondences {
            needed: 4,
            got: points_3d.len(),
        });
    }
    validate_inputs(points_3d, points_2d, intrinsics)?;

    // Try planar homography (coplanar targets), true EPnP (general 3D for N >= 4), and DLT (N >= 6),
    // then refine each candidate with Levenberg–Marquardt and pick the lowest reprojection RMSE.
    let mut candidates: Vec<Pose6D> = Vec::with_capacity(4);

    if let Some(p) = init_epnp(points_3d, points_2d, intrinsics) {
        candidates.push(p);
    }
    if let Some(p) = init_planar_pnp(points_3d, points_2d, intrinsics) {
        candidates.push(p);
    }
    if points_3d.len() >= 6
        && let Some(p) = init_dlt_pnp(points_3d, points_2d, intrinsics)
    {
        candidates.push(p);
    }
    if candidates.is_empty() {
        // Fallback: centroid-aligned front-facing seed for LM.
        let mut c = Vector3::zeros();
        for p in points_3d {
            c += Vector3::from(*p);
        }
        c /= points_3d.len() as f32;
        candidates.push(Pose6D::from_parts(
            nalgebra::UnitQuaternion::identity(),
            Vector3::new(-c.x, -c.y, 1.0 - c.z),
        ));
    }

    let mut best: Option<PnpSolution> = None;
    for init in candidates {
        let refined = refine_pnp_lm(points_3d, points_2d, intrinsics, init, 30);
        if let Some(rmse) = compute_rmse(points_3d, points_2d, intrinsics, &refined)
            && best.is_none_or(|b| rmse < b.rmse_px)
        {
            best = Some(PnpSolution {
                pose: refined,
                rmse_px: rmse,
                inliers: points_3d.len(),
            });
        }
    }

    // The analytic initializers can all land in a poor local minimum for oblique views of very
    // few points. Multi-start from the 24 axis-aligned orientations before giving up.
    if best.is_none_or(|b| b.rmse_px > MULTISTART_RMSE_PX) {
        for seed in axis_aligned_seeds(points_3d, points_2d, intrinsics) {
            let refined = refine_pnp_lm(points_3d, points_2d, intrinsics, seed, 30);
            if let Some(rmse) = compute_rmse(points_3d, points_2d, intrinsics, &refined)
                && best.is_none_or(|b| rmse < b.rmse_px)
            {
                best = Some(PnpSolution {
                    pose: refined,
                    rmse_px: rmse,
                    inliers: points_3d.len(),
                });
            }
        }
    }

    best.ok_or(PoseError::DegenerateGeometry)
}

/// Reprojection error above which [`solve_pnp`] retries from many starting orientations.
const MULTISTART_RMSE_PX: f32 = 1.0;

/// Starting poses for the multi-start fallback: the 24 proper rotations of a cube, with the
/// object centroid placed on the optical axis at a depth inferred from the pixel spread.
fn axis_aligned_seeds(
    points_3d: &[[f32; 3]],
    points_2d: &[[f32; 2]],
    intrinsics: &PinholeIntrinsics,
) -> Vec<Pose6D> {
    let n = points_3d.len() as f32;
    let mut centroid = Vector3::zeros();
    for p in points_3d {
        centroid += Vector3::from(*p);
    }
    centroid /= n;
    let radius_3d = (points_3d
        .iter()
        .map(|p| (Vector3::from(*p) - centroid).norm_squared())
        .sum::<f32>()
        / n)
        .sqrt();
    let mut mean_px = [0.0_f32; 2];
    for p in points_2d {
        mean_px[0] += p[0] / n;
        mean_px[1] += p[1] / n;
    }
    let radius_px = (points_2d
        .iter()
        .map(|p| (p[0] - mean_px[0]).powi(2) + (p[1] - mean_px[1]).powi(2))
        .sum::<f32>()
        / n)
        .sqrt();
    let focal = 0.5 * (intrinsics.fx + intrinsics.fy);
    let depth = (focal * radius_3d / radius_px.max(1e-3)).clamp(1e-3, 1e6);
    let ray = intrinsics.unproject(mean_px);
    let target = Vector3::new(ray[0], ray[1], 1.0) * depth;

    let mut seeds = Vec::with_capacity(24);
    let signs = [1.0_f32, -1.0];
    let perms: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for perm in perms {
        for sx in signs {
            for sy in signs {
                for sz in signs {
                    let mut rot = Matrix3::<f32>::zeros();
                    rot[(0, perm[0])] = sx;
                    rot[(1, perm[1])] = sy;
                    rot[(2, perm[2])] = sz;
                    if rot.determinant() < 0.5 {
                        continue;
                    }
                    let t = target - rot * centroid;
                    seeds.push(Pose6D::from_matrix_translation(rot, [t.x, t.y, t.z]));
                }
            }
        }
    }
    seeds
}

/// Robust 6DoF PnP with RANSAC outlier rejection followed by Levenberg–Marquardt polish on all
/// inliers.
///
/// A successful result must contain at least [`RansacConfig::min_inliers`] correspondences.
/// Four-point inputs bypass RANSAC and use the exact PnP solver because no outlier consensus can
/// be evaluated from a sample of four.
pub fn solve_pnp_ransac(
    points_3d: &[[f32; 3]],
    points_2d: &[[f32; 2]],
    intrinsics: &PinholeIntrinsics,
    config: RansacConfig,
) -> Result<PnpSolution, PoseError> {
    if points_3d.len() != points_2d.len() {
        return Err(PoseError::LengthMismatch {
            len_3d: points_3d.len(),
            len_2d: points_2d.len(),
        });
    }
    let n = points_3d.len();
    if n < 4 {
        return Err(PoseError::InsufficientCorrespondences { needed: 4, got: n });
    }
    validate_inputs(points_3d, points_2d, intrinsics)?;
    if n == 4 {
        return solve_pnp(points_3d, points_2d, intrinsics);
    }

    let reprojection_threshold_px = effective_reprojection_threshold(config);
    let thresh_sq = reprojection_threshold_px * reprojection_threshold_px;
    let required_inliers = config.min_inliers.max(4);
    let mut rng = SplitMix64(config.seed);
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_pose = Pose6D::identity();

    let mut sub_3d = [[0.0_f32; 3]; 4];
    let mut sub_2d = [[0.0_f32; 2]; 4];

    let mut iteration_limit = config.max_iterations;
    for iteration in 0..config.max_iterations {
        let mut idx = [0usize; 4];
        for k in 0..4 {
            loop {
                let candidate = (rng.next_u64() as usize) % n;
                if !idx[..k].contains(&candidate) {
                    idx[k] = candidate;
                    break;
                }
            }
            sub_3d[k] = points_3d[idx[k]];
            sub_2d[k] = points_2d[idx[k]];
        }

        let Ok(sol) = solve_pnp(&sub_3d, &sub_2d, intrinsics) else {
            continue;
        };

        let mut inliers = Vec::new();
        for i in 0..n {
            if let Some(proj) = intrinsics.project(sol.pose.transform_point(points_3d[i])) {
                let dx = proj[0] - points_2d[i][0];
                let dy = proj[1] - points_2d[i][1];
                if dx * dx + dy * dy <= thresh_sq {
                    inliers.push(i);
                }
            }
        }

        if inliers.len() > best_inliers.len() {
            best_inliers = inliers;
            best_pose = sol.pose;
            if best_inliers.len() == n {
                break;
            }
            let inlier_ratio = (best_inliers.len() as f64 / n as f64).clamp(0.0, 1.0);
            if inlier_ratio > 0.0 {
                let sample_probability = inlier_ratio.powi(4);
                if sample_probability < 1.0 {
                    let needed =
                        ((1.0 - 0.99_f64).ln() / (1.0 - sample_probability).ln()).ceil() as usize;
                    iteration_limit = iteration_limit.min(needed.max(1));
                }
            }
        }
        if iteration + 1 >= iteration_limit {
            break;
        }
    }

    if best_inliers.len() < required_inliers {
        return Err(PoseError::InsufficientInliers {
            needed: required_inliers,
            got: best_inliers.len(),
        });
    }

    let mut polished_pose = best_pose;
    let mut final_inliers = best_inliers;
    for _ in 0..3 {
        let in_3d: Vec<[f32; 3]> = final_inliers.iter().map(|&i| points_3d[i]).collect();
        let in_2d: Vec<[f32; 2]> = final_inliers.iter().map(|&i| points_2d[i]).collect();
        polished_pose = refine_pnp_lm(&in_3d, &in_2d, intrinsics, polished_pose, 30);
        let reclassified =
            classify_inliers(points_3d, points_2d, intrinsics, &polished_pose, thresh_sq);
        if reclassified.len() < required_inliers {
            return Err(PoseError::InsufficientInliers {
                needed: required_inliers,
                got: reclassified.len(),
            });
        }
        if reclassified == final_inliers {
            break;
        }
        final_inliers = reclassified;
    }
    let in_3d: Vec<[f32; 3]> = final_inliers.iter().map(|&i| points_3d[i]).collect();
    let in_2d: Vec<[f32; 2]> = final_inliers.iter().map(|&i| points_2d[i]).collect();
    let rmse = compute_rmse(&in_3d, &in_2d, intrinsics, &polished_pose)
        .ok_or(PoseError::DegenerateGeometry)?;

    Ok(PnpSolution {
        pose: polished_pose,
        rmse_px: rmse,
        inliers: final_inliers.len(),
    })
}

fn classify_inliers(
    points_3d: &[[f32; 3]],
    points_2d: &[[f32; 2]],
    intrinsics: &PinholeIntrinsics,
    pose: &Pose6D,
    threshold_squared: f32,
) -> Vec<usize> {
    (0..points_3d.len())
        .filter(|&index| {
            intrinsics
                .project(pose.transform_point(points_3d[index]))
                .is_some_and(|projected| {
                    let dx = projected[0] - points_2d[index][0];
                    let dy = projected[1] - points_2d[index][1];
                    dx * dx + dy * dy <= threshold_squared
                })
        })
        .collect()
}

/// Solves 6DoF pose for a rectangular planar target (e.g., a printed fiducial marker)
/// centered at the origin in the `Z = 0` plane, given its `[width, height]` and 4 detected 2D
/// corners ordered `[top-left, top-right, bottom-right, bottom-left]`.
pub fn solve_planar_quad(
    quad_size_xy: [f32; 2],
    corners_2d: &[[f32; 2]; 4],
    intrinsics: &PinholeIntrinsics,
) -> Result<PnpSolution, PoseError> {
    if quad_size_xy[0] <= 0.0 || quad_size_xy[1] <= 0.0 {
        return Err(PoseError::DegenerateGeometry);
    }
    let hx = quad_size_xy[0] * 0.5;
    let hy = quad_size_xy[1] * 0.5;
    let pts_3d = [
        [-hx, -hy, 0.0],
        [hx, -hy, 0.0],
        [hx, hy, 0.0],
        [-hx, hy, 0.0],
    ];
    solve_pnp(&pts_3d, corners_2d, intrinsics)
}

/// Pure-Rust Efficient Perspective-n-Point (EPnP, Lepetit et al.) initialization for `N >= 4`
/// non-coplanar 3D points using 4 PCA control points and Procrustes rigid alignment.
fn init_epnp(
    points_3d: &[[f32; 3]],
    points_2d: &[[f32; 2]],
    intrinsics: &PinholeIntrinsics,
) -> Option<Pose6D> {
    let n = points_3d.len();
    if n < 4 {
        return None;
    }

    // 1. Compute 4 control points in object space: centroid + 3 PCA principal axes.
    let mut c0 = Vector3::zeros();
    for p in points_3d {
        c0 += Vector3::from(*p);
    }
    c0 /= n as f32;

    let mut cov = Matrix3::<f32>::zeros();
    for p in points_3d {
        let d = Vector3::from(*p) - c0;
        cov += d * d.transpose();
    }
    let svd_cov = cov.try_svd(true, false, f32::EPSILON, MAX_SVD_ITERS)?;
    let u = svd_cov.u?;
    let s = svd_cov.singular_values;
    // If the smallest singular value is tiny, the points are planar (handled by init_planar_pnp).
    if s[0] < 1e-8 || s[2] < s[0] * 1e-4 {
        return None;
    }

    let nf = n as f32;
    let cw = [
        c0,
        c0 + u.column(0) * (s[0] / nf).sqrt(),
        c0 + u.column(1) * (s[1] / nf).sqrt(),
        c0 + u.column(2) * (s[2] / nf).sqrt(),
    ];

    // 2. Express each 3D point in barycentric coordinates `alpha_i` of the 4 control points.
    let basis = Matrix3::from_columns(&[cw[1] - cw[0], cw[2] - cw[0], cw[3] - cw[0]]);
    let basis_inv = basis.try_inverse()?;

    let mut alphas = Vec::with_capacity(n);
    for p in points_3d {
        let abc = basis_inv * (Vector3::from(*p) - cw[0]);
        let a0 = 1.0 - abc[0] - abc[1] - abc[2];
        alphas.push([a0, abc[0], abc[1], abc[2]]);
    }

    // 3. Assemble the `max(2N, 12) x 12` linear system `M * x = 0` for the 4 camera-space
    //    control points `cc[0..4]` (padded to 12 rows so thin SVD returns the full nullspace).
    let mut m = DMatrix::<f64>::zeros((2 * n).max(12), 12);
    for i in 0..n {
        let ray = intrinsics.unproject(points_2d[i]);
        let u_n = f64::from(ray[0]);
        let v_n = f64::from(ray[1]);
        for (j, &alpha) in alphas[i].iter().enumerate() {
            let a = f64::from(alpha);
            let col = j * 3;
            m[(2 * i, col)] = a;
            m[(2 * i, col + 2)] = -a * u_n;
            m[(2 * i + 1, col + 1)] = a;
            m[(2 * i + 1, col + 2)] = -a * v_n;
        }
    }

    let svd_m = m.try_svd(false, true, f64::EPSILON, MAX_SVD_ITERS)?;
    let vt = svd_m.v_t?;
    let v0 = vt.row(vt.nrows() - 1);

    // 4. Recover camera-space control points from the 1D nullspace vector, scaled to match the
    //    true pairwise inter-control-point distances in object space.
    let mut cc_raw = [Vector3::zeros(); 4];
    for j in 0..4 {
        cc_raw[j] = Vector3::new(v0[j * 3] as f32, v0[j * 3 + 1] as f32, v0[j * 3 + 2] as f32);
    }

    let mut num = 0.0_f32;
    let mut den = 0.0_f32;
    for i in 0..4 {
        for j in (i + 1)..4 {
            let dw = (cw[i] - cw[j]).norm();
            let dc = (cc_raw[i] - cc_raw[j]).norm();
            num += dw * dc;
            den += dc * dc;
        }
    }
    if den < 1e-10 {
        return None;
    }
    let scale = num / den;

    // Test both `+scale` and `-scale`, choosing the sign that places points in front of camera.
    let mut best: Option<(f32, Pose6D)> = None;
    for sign in [1.0_f32, -1.0_f32] {
        let s_val = scale * sign;
        let cc = [
            cc_raw[0] * s_val,
            cc_raw[1] * s_val,
            cc_raw[2] * s_val,
            cc_raw[3] * s_val,
        ];
        if cc.iter().map(|p| p.z).sum::<f32>() <= 0.0 {
            continue;
        }
        if let Some(pose) = kabsch_align(&cw, &cc)
            && let Some(rmse) = compute_rmse(points_3d, points_2d, intrinsics, &pose)
            && best.is_none_or(|(b, _)| rmse < b)
        {
            best = Some((rmse, pose));
        }
    }
    best.map(|(_, p)| p)
}

/// Kabsch / Procrustes rigid alignment solving `dst_i ≈ R * src_i + t`.
fn kabsch_align(src: &[Vector3<f32>; 4], dst: &[Vector3<f32>; 4]) -> Option<Pose6D> {
    let cs = (src[0] + src[1] + src[2] + src[3]) * 0.25;
    let cd = (dst[0] + dst[1] + dst[2] + dst[3]) * 0.25;
    let mut h = Matrix3::<f32>::zeros();
    for i in 0..4 {
        h += (dst[i] - cd) * (src[i] - cs).transpose();
    }
    let rot = nearest_rotation(&h)?;
    let t = cd - rot * cs;
    Some(Pose6D::from_matrix_translation(rot, [t.x, t.y, t.z]))
}

/// Planar homography initialization (works for any 4+ coplanar or near-coplanar points by fitting
/// a local plane via PCA and decomposing `H = [r1 r2 t]`).
fn init_planar_pnp(
    points_3d: &[[f32; 3]],
    points_2d: &[[f32; 2]],
    intrinsics: &PinholeIntrinsics,
) -> Option<Pose6D> {
    let n = points_3d.len();
    let mut centroid = Vector3::zeros();
    for p in points_3d {
        centroid += Vector3::from(*p);
    }
    centroid /= n as f32;

    // Local 2D basis via covariance SVD.
    let mut cov = Matrix3::<f32>::zeros();
    for p in points_3d {
        let d = Vector3::from(*p) - centroid;
        cov += d * d.transpose();
    }
    let svd_cov = cov.try_svd(true, false, f32::EPSILON, MAX_SVD_ITERS)?;
    let u = svd_cov.u?;
    if svd_cov.singular_values[1] < 1e-8 {
        return None;
    }
    let mut b1 = u.column(0).into_owned();
    let mut b2 = u.column(1).into_owned();
    let mut b3 = b1.cross(&b2);
    if b3.norm() < 1e-6 {
        return None;
    }
    b1.normalize_mut();
    b2.normalize_mut();
    b3.normalize_mut();
    let basis = Matrix3::from_columns(&[b1, b2, b3]);

    // Build normalized 2D-to-2D homography system `A * h = 0`.
    // Ensure at least 9 rows so `nalgebra`'s thin SVD returns the full 9-column V^T nullspace.
    let mut a = DMatrix::<f64>::zeros((2 * n).max(9), 9);
    for i in 0..n {
        let d = Vector3::from(points_3d[i]) - centroid;
        let x = f64::from(d.dot(&b1));
        let y = f64::from(d.dot(&b2));
        let ray = intrinsics.unproject(points_2d[i]);
        let u_n = f64::from(ray[0]);
        let v_n = f64::from(ray[1]);

        a[(2 * i, 0)] = -x;
        a[(2 * i, 1)] = -y;
        a[(2 * i, 2)] = -1.0;
        a[(2 * i, 6)] = u_n * x;
        a[(2 * i, 7)] = u_n * y;
        a[(2 * i, 8)] = u_n;

        a[(2 * i + 1, 3)] = -x;
        a[(2 * i + 1, 4)] = -y;
        a[(2 * i + 1, 5)] = -1.0;
        a[(2 * i + 1, 6)] = v_n * x;
        a[(2 * i + 1, 7)] = v_n * y;
        a[(2 * i + 1, 8)] = v_n;
    }

    let svd = a.try_svd(false, true, f64::EPSILON, MAX_SVD_ITERS)?;
    let vt = svd.v_t?;
    let h_row = vt.row(vt.nrows() - 1);
    let mut h = Matrix3::new(
        h_row[0] as f32,
        h_row[1] as f32,
        h_row[2] as f32,
        h_row[3] as f32,
        h_row[4] as f32,
        h_row[5] as f32,
        h_row[6] as f32,
        h_row[7] as f32,
        h_row[8] as f32,
    );

    // Ensure positive depth (`t.z > 0`).
    if h[(2, 2)] < 0.0 {
        h = -h;
    }
    let scale = 0.5 * (h.column(0).norm() + h.column(1).norm());
    if scale < 1e-6 {
        return None;
    }
    let r1 = h.column(0) / scale;
    let r2 = h.column(1) / scale;
    let r3 = r1.cross(&r2);
    let t_local = h.column(2) / scale;

    // Project onto closest valid rotation in SO(3).
    let r_raw = Matrix3::from_columns(&[r1.into_owned(), r2.into_owned(), r3]);
    let r_local = nearest_rotation(&r_raw)?;
    let r_world = r_local * basis.transpose();
    let t_world = t_local - r_world * centroid;

    Some(Pose6D::from_matrix_translation(
        r_world,
        [t_world.x, t_world.y, t_world.z],
    ))
}

/// General 3D Direct Linear Transform (DLT) initialization for `N >= 6` non-coplanar points.
fn init_dlt_pnp(
    points_3d: &[[f32; 3]],
    points_2d: &[[f32; 2]],
    intrinsics: &PinholeIntrinsics,
) -> Option<Pose6D> {
    let n = points_3d.len();
    let mut a = DMatrix::<f64>::zeros(2 * n, 12);
    for i in 0..n {
        let x = f64::from(points_3d[i][0]);
        let y = f64::from(points_3d[i][1]);
        let z = f64::from(points_3d[i][2]);
        let ray = intrinsics.unproject(points_2d[i]);
        let u = f64::from(ray[0]);
        let v = f64::from(ray[1]);

        a[(2 * i, 0)] = x;
        a[(2 * i, 1)] = y;
        a[(2 * i, 2)] = z;
        a[(2 * i, 3)] = 1.0;
        a[(2 * i, 8)] = -u * x;
        a[(2 * i, 9)] = -u * y;
        a[(2 * i, 10)] = -u * z;
        a[(2 * i, 11)] = -u;

        a[(2 * i + 1, 4)] = x;
        a[(2 * i + 1, 5)] = y;
        a[(2 * i + 1, 6)] = z;
        a[(2 * i + 1, 7)] = 1.0;
        a[(2 * i + 1, 8)] = -v * x;
        a[(2 * i + 1, 9)] = -v * y;
        a[(2 * i + 1, 10)] = -v * z;
        a[(2 * i + 1, 11)] = -v;
    }

    let svd = a.try_svd(false, true, f64::EPSILON, MAX_SVD_ITERS)?;
    let vt = svd.v_t?;
    let p = vt.row(vt.nrows() - 1);
    let mut r_raw = Matrix3::new(
        p[0] as f32,
        p[1] as f32,
        p[2] as f32,
        p[4] as f32,
        p[5] as f32,
        p[6] as f32,
        p[8] as f32,
        p[9] as f32,
        p[10] as f32,
    );
    let mut t_raw = Vector3::new(p[3] as f32, p[7] as f32, p[11] as f32);

    if r_raw.determinant() < 0.0 {
        r_raw = -r_raw;
        t_raw = -t_raw;
    }

    let r_svd = r_raw.try_svd(true, true, f32::EPSILON, MAX_SVD_ITERS)?;
    let scale =
        (r_svd.singular_values[0] + r_svd.singular_values[1] + r_svd.singular_values[2]) / 3.0;
    if scale < 1e-6 {
        return None;
    }
    let rot = nearest_rotation(&r_raw)?;
    let mut t = t_raw / scale;

    // Flip if the centroid landed behind the camera.
    let mut avg_z = 0.0_f32;
    for pt in points_3d {
        avg_z += (rot * Vector3::from(*pt) + t).z;
    }
    if avg_z < 0.0 {
        t = -t;
    }

    Some(Pose6D::from_matrix_translation(rot, [t.x, t.y, t.z]))
}

pub(crate) fn nearest_rotation(m: &Matrix3<f32>) -> Option<Matrix3<f32>> {
    // A non-finite matrix has no meaningful nearest rotation; the SVD would return NaNs.
    if !m.iter().all(|value| value.is_finite()) {
        return None;
    }
    let svd = m.try_svd(true, true, f32::EPSILON, MAX_SVD_ITERS)?;
    let u = svd.u?;
    let vt = svd.v_t?;
    let mut r = u * vt;
    if r.determinant() < 0.0 {
        let mut s = Matrix3::identity();
        s[(2, 2)] = -1.0;
        r = u * s * vt;
    }
    Some(r)
}

/// Levenberg–Marquardt nonlinear least-squares polish on SE(3).
fn refine_pnp_lm(
    points_3d: &[[f32; 3]],
    points_2d: &[[f32; 2]],
    intrinsics: &PinholeIntrinsics,
    mut pose: Pose6D,
    max_iters: usize,
) -> Pose6D {
    let mut lambda = 1e-3_f32;
    let mut cur_cost = total_sq_error(points_3d, points_2d, intrinsics, &pose);

    for _ in 0..max_iters {
        let mut h = Matrix6::<f32>::zeros();
        let mut g = Vector6::<f32>::zeros();

        for (p3, p2) in points_3d.iter().zip(points_2d.iter()) {
            let pc = pose.transform_point(*p3);
            if pc[2] <= 1e-4 {
                continue;
            }
            let Some(proj) = intrinsics.project(pc) else {
                continue;
            };
            let rx = proj[0] - p2[0];
            let ry = proj[1] - p2[1];

            let Some([j_u, j_v]) = intrinsics.projection_jacobian(pc) else {
                continue;
            };

            h += j_u * j_u.transpose() + j_v * j_v.transpose();
            g += j_u * rx + j_v * ry;
        }

        let mut damped = h;
        for d in 0..6 {
            damped[(d, d)] += lambda * (h[(d, d)].max(1e-6));
        }

        let Some(chol) = damped.cholesky() else {
            lambda *= 10.0;
            continue;
        };
        let step = -chol.solve(&g);
        if step.norm() < 1e-6 {
            break;
        }

        let candidate = pose.apply_left_twist(&step);
        let cand_cost = total_sq_error(points_3d, points_2d, intrinsics, &candidate);
        if cand_cost < cur_cost {
            pose = candidate;
            cur_cost = cand_cost;
            lambda = (lambda * 0.3).max(1e-7);
        } else {
            lambda = (lambda * 5.0).min(1e6);
        }
    }
    pose
}

fn total_sq_error(
    points_3d: &[[f32; 3]],
    points_2d: &[[f32; 2]],
    intrinsics: &PinholeIntrinsics,
    pose: &Pose6D,
) -> f32 {
    let mut sum = 0.0_f32;
    for (p3, p2) in points_3d.iter().zip(points_2d.iter()) {
        let Some(proj) = intrinsics.project(pose.transform_point(*p3)) else {
            return f32::INFINITY;
        };
        let dx = proj[0] - p2[0];
        let dy = proj[1] - p2[1];
        sum += dx * dx + dy * dy;
    }
    sum
}

fn compute_rmse(
    points_3d: &[[f32; 3]],
    points_2d: &[[f32; 2]],
    intrinsics: &PinholeIntrinsics,
    pose: &Pose6D,
) -> Option<f32> {
    let sq = total_sq_error(points_3d, points_2d, intrinsics, pose);
    if !sq.is_finite() || points_3d.is_empty() {
        return None;
    }
    Some((sq / (points_3d.len() as f32)).sqrt())
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::unwrap_used)]
    #![allow(clippy::type_complexity)]

    use super::*;
    use nalgebra::UnitQuaternion;

    fn synthetic() -> (PinholeIntrinsics, [f32; 3], Vec<[f32; 3]>, Vec<[f32; 2]>) {
        let camera = PinholeIntrinsics::new(600.0, 500.0, 320.0, 240.0, 640, 480);
        let pose = Pose6D::from_parts(
            UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1),
            Vector3::new(0.03, -0.02, 0.9),
        );
        let points = vec![
            [-0.15, -0.10, -0.05],
            [0.15, -0.10, 0.02],
            [0.14, 0.12, -0.04],
            [-0.12, 0.11, 0.06],
            [0.0, -0.02, 0.12],
            [0.08, 0.05, -0.10],
            [-0.07, -0.06, 0.09],
            [0.11, -0.09, 0.08],
        ];
        let pixels = points
            .iter()
            .map(|point| camera.project(pose.transform_point(*point)).unwrap())
            .collect();
        (
            camera,
            [pose.translation.x, pose.translation.y, pose.translation.z],
            points,
            pixels,
        )
    }

    #[test]
    fn private_initializers_cover_general_planar_and_degenerate_geometry() {
        let (camera, _, points, pixels) = synthetic();
        assert!(init_epnp(&points[..8], &pixels[..8], &camera).is_some());
        assert!(init_epnp(&points[..3], &pixels[..3], &camera).is_none());
        assert!(init_dlt_pnp(&points, &pixels, &camera).is_some());

        let planar = [
            [-0.1, -0.1, 0.0],
            [0.1, -0.1, 0.0],
            [0.1, 0.1, 0.0],
            [-0.1, 0.1, 0.0],
        ];
        let pose = Pose6D::from_parts(
            UnitQuaternion::from_euler_angles(0.1, -0.2, 0.15),
            Vector3::new(0.0, 0.0, 0.8),
        );
        let planar_pixels =
            planar.map(|point| camera.project(pose.transform_point(point)).unwrap());
        assert!(init_epnp(&planar, &planar_pixels, &camera).is_none());
        assert!(init_planar_pnp(&planar, &planar_pixels, &camera).is_some());

        let collinear = [[0.0, 0.0, 0.0]; 4];
        assert!(init_epnp(&collinear, &[[0.0; 2]; 4], &camera).is_none());
        assert!(init_planar_pnp(&collinear, &[[0.0; 2]; 4], &camera).is_none());
    }

    #[test]
    fn non_finite_input_makes_every_initializer_fail_instead_of_returning_garbage() {
        let (camera, _, points, pixels) = synthetic();
        let mut nan_pixels = pixels.clone();
        nan_pixels.fill([f32::NAN, f32::NAN]);
        let mut nan_points = points.clone();
        nan_points.fill([f32::NAN; 3]);
        for init in [init_epnp, init_dlt_pnp, init_planar_pnp] {
            for (p3, p2) in [(&points, &nan_pixels), (&nan_points, &pixels)] {
                if let Some(pose) = init(&p3[..8], &p2[..8], &camera) {
                    assert!(
                        pose.translation.iter().any(|v| !v.is_finite()),
                        "a finite pose from non-finite data"
                    );
                }
            }
        }
        let nan_matrix = Matrix3::from_element(f32::NAN);
        assert!(nearest_rotation(&nan_matrix).is_none());
        let nan_vectors = [Vector3::new(f32::NAN, 0.0, 0.0); 4];
        assert!(kabsch_align(&nan_vectors, &nan_vectors).is_none());
    }

    #[test]
    fn rigid_alignment_rotation_projection_and_cost_helpers_are_independent() {
        let source = [
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
        ];
        let transform = Pose6D::from_parts(
            UnitQuaternion::from_euler_angles(0.2, -0.1, 0.3),
            Vector3::new(0.2, -0.1, 0.4),
        );
        let destination = source
            .map(|point| Vector3::from(transform.transform_point([point.x, point.y, point.z])));
        let aligned = kabsch_align(&source, &destination).expect("rigid points must align");
        assert!(aligned.translation_error(&transform) < 1e-5);
        assert!(aligned.rotation_error_rad(&transform) < 1e-5);

        let proper =
            nearest_rotation(&Matrix3::new(2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0)).unwrap();
        assert!((proper.determinant() - 1.0).abs() < 1e-5);
        let reflection = Matrix3::new(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
        assert!(nearest_rotation(&reflection).unwrap().determinant() > 0.99);

        let (camera, translation, points, pixels) = synthetic();
        let expected = Pose6D::from_parts(
            UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1),
            Vector3::from(translation),
        );
        assert!(total_sq_error(&points, &pixels, &camera, &expected) < 1e-3);
        assert!(compute_rmse(&points, &pixels, &camera, &expected).unwrap() < 0.01);
        assert!(compute_rmse(&[], &[], &camera, &expected).is_none());
        assert!(total_sq_error(&[points[0]], &[[f32::NAN; 2]], &camera, &expected).is_nan());
        assert_eq!(
            refine_pnp_lm(&points, &pixels, &camera, expected, 0),
            expected
        );
    }

    #[test]
    fn every_initializer_recovers_the_exact_pose_from_noise_free_data() {
        let (camera, translation, points, pixels) = synthetic();
        let truth = Pose6D::from_parts(
            UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1),
            Vector3::from(translation),
        );
        for (name, pose) in [
            ("dlt", init_dlt_pnp(&points, &pixels, &camera)),
            ("epnp", init_epnp(&points, &pixels, &camera)),
        ] {
            assert!(pose.is_some(), "{name} failed on clean data");
            let pose = pose.unwrap();
            assert!(
                pose.translation_error(&truth) < 2e-3,
                "{name}: translation off by {}",
                pose.translation_error(&truth)
            );
            assert!(
                pose.rotation_error_rad(&truth) < 2e-2,
                "{name}: rotation off by {}",
                pose.rotation_error_rad(&truth)
            );
        }

        // A planar target seen from a tilted pose, with the plane not through the origin so the
        // centroid / basis bookkeeping of the planar initializer is exercised.
        let planar = [
            [-0.10, -0.08, 0.02],
            [0.12, -0.08, 0.02],
            [0.12, 0.09, 0.02],
            [-0.10, 0.09, 0.02],
            [0.01, 0.0, 0.02],
        ];
        let planar_truth = Pose6D::from_parts(
            UnitQuaternion::from_euler_angles(0.25, -0.15, 0.3),
            Vector3::new(0.04, -0.03, 0.7),
        );
        let planar_pixels: Vec<[f32; 2]> = planar
            .iter()
            .map(|point| {
                camera
                    .project(planar_truth.transform_point(*point))
                    .unwrap()
            })
            .collect();
        let pose = init_planar_pnp(&planar, &planar_pixels, &camera).expect("planar init");
        assert!(pose.translation_error(&planar_truth) < 2e-3);
        assert!(pose.rotation_error_rad(&planar_truth) < 2e-2);
    }

    #[test]
    fn splitmix_matches_the_reference_sequence() {
        // Reference values of the public-domain SplitMix64 generator seeded with 1234567.
        let mut rng = SplitMix64(1_234_567);
        assert_eq!(rng.next_u64(), 6_457_827_717_110_365_317);
        assert_eq!(rng.next_u64(), 3_203_168_211_198_807_973);
        assert_eq!(rng.next_u64(), 9_817_491_932_198_370_423);
    }

    fn cloud(scale: f32, offset: [f32; 3]) -> Vec<[f32; 3]> {
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ]
        .iter()
        .map(|p| {
            [
                p[0] * scale + offset[0],
                p[1] * scale + offset[1],
                p[2] * scale + offset[2],
            ]
        })
        .collect()
    }

    const SPREAD_PIXELS: [[f32; 2]; 4] = [[10.0, 10.0], [90.0, 12.0], [85.0, 70.0], [12.0, 80.0]];

    #[test]
    fn validate_inputs_accepts_a_healthy_cloud_wherever_it_sits() {
        let (camera, ..) = synthetic();
        assert!(
            validate_inputs(&[], &[], &camera).is_ok(),
            "empty is vacuous"
        );
        assert!(validate_inputs(&cloud(1.0, [0.0; 3]), &SPREAD_PIXELS, &camera).is_ok());
        // Far from the origin the covariance must still be taken about the centroid.
        let far = cloud(1.0, [1.0e5, -1.0e5, 1.0e5]);
        assert!(validate_inputs(&far, &SPREAD_PIXELS, &camera).is_ok());
    }

    #[test]
    fn validate_inputs_rejects_degenerate_geometry_at_the_documented_thresholds() {
        let (camera, ..) = synthetic();
        // Spread (rms radius) of 0.7 nm is below the 1 nm floor; 2 nm is above it.
        let tiny = cloud(0.7e-9, [0.0; 3]);
        assert_eq!(
            validate_inputs(&tiny, &SPREAD_PIXELS, &camera),
            Err(PoseError::DegenerateGeometry)
        );
        let small = cloud(2.0e-9, [0.0; 3]);
        assert!(validate_inputs(&small, &SPREAD_PIXELS, &camera).is_ok());

        // Collinear points: second principal axis is far below 1e-4 of the first.
        let line: Vec<[f32; 3]> = (0..4).map(|i| [i as f32 * 0.1, 0.0, 0.0]).collect();
        assert_eq!(
            validate_inputs(&line, &SPREAD_PIXELS, &camera),
            Err(PoseError::DegenerateGeometry)
        );
        // Nearly collinear but still above the ratio (second axis 1e-3 of the first) is accepted.
        let thin = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0e-3, 0.0],
            [1.0, 1.0e-3, 1.0e-3],
        ];
        assert!(validate_inputs(&thin, &SPREAD_PIXELS, &camera).is_ok());

        // Pixel spread: identical pixels are meaningless; exactly 1e-3 px is accepted.
        let healthy = cloud(1.0, [0.0; 3]);
        assert_eq!(
            validate_inputs(&healthy, &[[5.0, 5.0]; 4], &camera),
            Err(PoseError::DegenerateGeometry)
        );
        let almost = [[0.0, 0.0], [5.0e-4, 0.0], [0.0, 5.0e-4], [0.0, 0.0]];
        assert_eq!(
            validate_inputs(&healthy, &almost, &camera),
            Err(PoseError::DegenerateGeometry)
        );
        let just_enough = [[0.0, 0.0], [1.0e-3, 0.0], [0.0, 0.0], [0.0, 0.0]];
        assert!(validate_inputs(&healthy, &just_enough, &camera).is_ok());
    }

    #[test]
    fn validate_inputs_rejects_each_bad_intrinsic_independently() {
        let healthy = cloud(1.0, [0.0; 3]);
        let good = PinholeIntrinsics::new(600.0, 500.0, 320.0, 240.0, 640, 480);
        assert!(validate_inputs(&healthy, &SPREAD_PIXELS, &good).is_ok());
        for bad in [
            PinholeIntrinsics::new(0.0, 500.0, 320.0, 240.0, 640, 480),
            PinholeIntrinsics::new(600.0, 0.0, 320.0, 240.0, 640, 480),
            PinholeIntrinsics::new(-1.0, 500.0, 320.0, 240.0, 640, 480),
            PinholeIntrinsics::new(600.0, -1.0, 320.0, 240.0, 640, 480),
            PinholeIntrinsics::new(f32::NAN, 500.0, 320.0, 240.0, 640, 480),
            PinholeIntrinsics::new(600.0, 500.0, f32::INFINITY, 240.0, 640, 480),
        ] {
            assert_eq!(
                validate_inputs(&healthy, &SPREAD_PIXELS, &bad),
                Err(PoseError::InvalidIntrinsics)
            );
        }
    }

    #[test]
    fn reprojection_threshold_uses_only_positive_finite_values() {
        let with = |reprojection_threshold_px| {
            effective_reprojection_threshold(RansacConfig {
                reprojection_threshold_px,
                ..RansacConfig::default()
            })
        };
        assert_eq!(with(2.5), 2.5);
        assert_eq!(with(1.0e-6), 1.0e-6);
        for unusable in [0.0, -3.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(with(unusable), 4.0, "{unusable} must fall back to 4 px");
        }
    }

    #[test]
    fn initializers_recover_many_poses_and_point_counts() {
        let (camera, _, points, _) = synthetic();
        let poses = [
            (0.0, 0.0, 0.0, [0.0, 0.0, 0.8]),
            (0.4, -0.2, 0.9, [0.05, 0.04, 1.2]),
            (-0.5, 0.3, -1.2, [-0.1, 0.02, 0.6]),
            (1.1, 0.2, 0.4, [0.02, -0.08, 1.0]),
            (0.1, -1.0, -0.3, [0.0, 0.0, 0.7]),
            (2.0, 0.3, -0.6, [0.03, 0.03, 0.9]),
        ];
        for (roll, pitch, yaw, t) in poses {
            let truth = Pose6D::from_parts(
                UnitQuaternion::from_euler_angles(roll, pitch, yaw),
                Vector3::from(t),
            );
            for count in [4, 5, 6, 8] {
                let pts = &points[..count];
                let pix: Vec<[f32; 2]> = pts
                    .iter()
                    .map(|p| camera.project(truth.transform_point(*p)).unwrap())
                    .collect();
                let epnp = init_epnp(pts, &pix, &camera);
                if count < 6 {
                    // Fewer than six points give fewer than 12 equations for the 12 unknowns, so
                    // the EPnP null space is ambiguous: it is only a seed there and `solve_pnp`
                    // relies on the other initializers plus the LM polish.
                    let _ = epnp;
                    // Four or five points can have several exact reprojections (the P4P
                    // ambiguity), so only the reprojection error is meaningful there.
                    let solved = solve_pnp(pts, &pix, &camera).expect("solve few");
                    assert!(
                        solved.rmse_px < 0.5,
                        "pose {roll} {pitch} {yaw} n={count}: {}",
                        solved.rmse_px
                    );
                    assert_eq!(solved.inliers, count);
                    continue;
                }
                assert!(
                    epnp.is_some(),
                    "epnp failed: pose {roll} {pitch} {yaw} n={count}"
                );
                let pose = epnp.unwrap();
                assert!(
                    pose.translation_error(&truth) < 5e-3 && pose.rotation_error_rad(&truth) < 5e-2,
                    "epnp pose {roll} {pitch} {yaw} n={count}: {} / {}",
                    pose.translation_error(&truth),
                    pose.rotation_error_rad(&truth)
                );
                if count >= 6 {
                    let dlt = init_dlt_pnp(pts, &pix, &camera).expect("dlt");
                    assert!(
                        dlt.translation_error(&truth) < 5e-3
                            && dlt.rotation_error_rad(&truth) < 5e-2,
                        "dlt pose {roll} {pitch} {yaw} n={count}"
                    );
                }
                // The full solver must reach the exact answer from any of them.
                let solved = solve_pnp(pts, &pix, &camera).expect("solve");
                assert!(solved.pose.translation_error(&truth) < 1e-3);
                assert!(solved.rmse_px < 0.05);
                assert_eq!(solved.inliers, count);
            }
        }
    }

    #[test]
    fn levenberg_marquardt_converges_from_a_perturbed_start_and_never_gets_worse() {
        let (camera, translation, points, pixels) = synthetic();
        let truth = Pose6D::from_parts(
            UnitQuaternion::from_euler_angles(0.2, -0.3, 0.1),
            Vector3::from(translation),
        );
        let start = Pose6D::from_parts(
            UnitQuaternion::from_euler_angles(0.28, -0.22, 0.17),
            Vector3::new(0.06, -0.06, 0.98),
        );
        let before = total_sq_error(&points, &pixels, &camera, &start);
        let refined = refine_pnp_lm(&points, &pixels, &camera, start, 30);
        let after = total_sq_error(&points, &pixels, &camera, &refined);
        assert!(after < before * 1e-4, "{before} -> {after}");
        assert!(refined.translation_error(&truth) < 1e-3);
        assert!(refined.rotation_error_rad(&truth) < 1e-3);
        // One iteration helps but cannot have converged; more iterations are monotone.
        let one = total_sq_error(
            &points,
            &pixels,
            &camera,
            &refine_pnp_lm(&points, &pixels, &camera, start, 1),
        );
        assert!(one < before);
        assert!(after <= one);
        // Points behind the camera are skipped rather than corrupting the update.
        let mut behind = points.clone();
        behind[0] = [0.0, 0.0, -5.0];
        let mut bad_pixels = pixels.clone();
        bad_pixels[0] = [100.0, 100.0];
        let robust = refine_pnp_lm(&behind, &bad_pixels, &camera, truth, 10);
        assert!(robust.translation_error(&truth) < 0.05);
    }

    #[test]
    fn splitmix_is_deterministic_and_distinct() {
        let mut first = SplitMix64(7);
        let mut second = SplitMix64(7);
        for _ in 0..4 {
            assert_eq!(first.next_u64(), second.next_u64());
        }
        assert_ne!(SplitMix64(0).next_u64(), SplitMix64(1).next_u64());
    }
}
