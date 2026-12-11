//! Pure-Rust Perspective-n-Point (PnP), RANSAC-PnP, and planar quad pose estimation.

use crate::camera::{PinholeIntrinsics, Pose6D};
use crate::error::PoseError;
use nalgebra::{DMatrix, Matrix3, Matrix6, SVector, Vector3, Vector6};

/// Result of a PnP solve, including final reprojection error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PnpSolution {
    /// Estimated object-to-camera 6DoF pose.
    pub pose: Pose6D,
    /// Root-mean-square reprojection error in pixels over the inlier correspondences.
    pub rmse_px: f32,
    /// Number of inliers used in the final pose polish.
    pub inliers: usize,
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
}

impl Default for RansacConfig {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            reprojection_threshold_px: 4.0,
            seed: 0x5EED_CAFE_1234_5678,
        }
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

    // Try both general 3D DLT (when >= 6 non-coplanar points) and planar homography init,
    // then refine the best candidate(s) with Levenberg-Marquardt.
    let mut candidates: Vec<Pose6D> = Vec::with_capacity(3);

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

    best.ok_or(PoseError::DegenerateGeometry)
}

/// Robust 6DoF PnP with RANSAC outlier rejection followed by Levenberg–Marquardt polish on all inliers.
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
    if n == 4 {
        return solve_pnp(points_3d, points_2d, intrinsics);
    }

    let thresh_sq = config.reprojection_threshold_px * config.reprojection_threshold_px;
    let mut rng = SplitMix64(config.seed);
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_pose = Pose6D::identity();

    let mut sub_3d = [[0.0_f32; 3]; 4];
    let mut sub_2d = [[0.0_f32; 2]; 4];

    for _ in 0..config.max_iterations {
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
        }
    }

    if best_inliers.len() < 4 {
        return Err(PoseError::DegenerateGeometry);
    }

    let in_3d: Vec<[f32; 3]> = best_inliers.iter().map(|&i| points_3d[i]).collect();
    let in_2d: Vec<[f32; 2]> = best_inliers.iter().map(|&i| points_2d[i]).collect();
    let polished = refine_pnp_lm(&in_3d, &in_2d, intrinsics, best_pose, 30);
    let rmse =
        compute_rmse(&in_3d, &in_2d, intrinsics, &polished).ok_or(PoseError::DegenerateGeometry)?;

    Ok(PnpSolution {
        pose: polished,
        rmse_px: rmse,
        inliers: best_inliers.len(),
    })
}

/// Solves 6DoF pose for a rectangular planar target (e.g., a magnetic workshop fiducial tag)
/// centered at the origin in the `Z = 0` plane, given its `[width, height]` and 4 detected 2D
/// corners ordered `[top-left, top-right, bottom-right, bottom-left]`.
pub fn solve_planar_quad(
    quad_size_xy: [f32; 2],
    corners_2d: &[[f32; 2]; 4],
    intrinsics: &PinholeIntrinsics,
) -> Result<PnpSolution, PoseError> {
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
    let svd_cov = cov.svd(true, false);
    let u = svd_cov.u?;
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

    let svd = a.svd(false, true);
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

    let svd = a.svd(false, true);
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

    let r_svd = r_raw.svd(true, true);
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

fn nearest_rotation(m: &Matrix3<f32>) -> Option<Matrix3<f32>> {
    let svd = m.svd(true, true);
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

            let inv_z = 1.0 / pc[2];
            let inv_z2 = inv_z * inv_z;
            let x = pc[0];
            let y = pc[1];

            // Analytical Jacobian of `pi(K * exp(xi^) * pc)` w.r.t. `xi = [wx, wy, wz, vx, vy, vz]`.
            let j_u = SVector::<f32, 6>::new(
                -intrinsics.fx * x * y * inv_z2,
                intrinsics.fx * (1.0 + x * x * inv_z2),
                -intrinsics.fx * y * inv_z,
                intrinsics.fx * inv_z,
                0.0,
                -intrinsics.fx * x * inv_z2,
            );
            let j_v = SVector::<f32, 6>::new(
                -intrinsics.fy * (1.0 + y * y * inv_z2),
                intrinsics.fy * x * y * inv_z2,
                intrinsics.fy * x * inv_z,
                0.0,
                intrinsics.fy * inv_z,
                -intrinsics.fy * y * inv_z2,
            );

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
