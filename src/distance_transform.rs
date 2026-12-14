//! Pure-Rust, zero-allocation Sobel edge detection and O(N) Felzenszwalb Euclidean Distance Transform.

/// Sentinel value representing infinity in the squared distance transform.
const DT_INF: f32 = 1.0e12;

/// Reusable scratch buffers for zero-allocation edge detection and distance transforms.
#[derive(Debug, Clone)]
pub struct DistanceFieldWorkspace {
    width: usize,
    height: usize,
    blur: Vec<u8>,
    gx: Vec<i16>,
    gy: Vec<i16>,
    mag_sq: Vec<u32>,
    edges: Vec<u8>,
    tmp: Vec<f32>,
    tmp_y: Vec<u32>,
    dt_sq: Vec<f32>,
    dt: Vec<f32>,
    nearest_x: Vec<u32>,
    nearest_y: Vec<u32>,
    // 1D Felzenszwalb lower-envelope scratch buffers (length >= max(width, height) + 1).
    v: Vec<usize>,
    z: Vec<f32>,
    f: Vec<f32>,
}

impl DistanceFieldWorkspace {
    /// Allocates a workspace sized for images up to `width × height`.
    #[must_use]
    pub fn new(width: usize, height: usize) -> Self {
        let mut ws = Self {
            width: 0,
            height: 0,
            blur: Vec::new(),
            gx: Vec::new(),
            gy: Vec::new(),
            mag_sq: Vec::new(),
            edges: Vec::new(),
            tmp: Vec::new(),
            tmp_y: Vec::new(),
            dt_sq: Vec::new(),
            dt: Vec::new(),
            nearest_x: Vec::new(),
            nearest_y: Vec::new(),
            v: Vec::new(),
            z: Vec::new(),
            f: Vec::new(),
        };
        ws.ensure_size(width, height);
        ws
    }

    /// Ensures internal buffers fit `width × height` without reallocating if already large enough.
    pub fn ensure_size(&mut self, width: usize, height: usize) {
        let Some(n) = width.checked_mul(height) else {
            self.width = 0;
            self.height = 0;
            return;
        };
        let max_dim = width.max(height);
        self.width = width;
        self.height = height;
        if self.blur.len() < n {
            self.blur.resize(n, 0);
            self.gx.resize(n, 0);
            self.gy.resize(n, 0);
            self.mag_sq.resize(n, 0);
            self.edges.resize(n, 0);
            self.tmp.resize(n, 0.0);
            self.tmp_y.resize(n, 0);
            self.dt_sq.resize(n, 0.0);
            self.dt.resize(n, 0.0);
            self.nearest_x.resize(n, 0);
            self.nearest_y.resize(n, 0);
        }
        let scratch_len = max_dim.saturating_add(1);
        if self.v.len() < scratch_len {
            self.v.resize(scratch_len, 0);
            self.z.resize(scratch_len, 0.0);
            self.f.resize(scratch_len, 0.0);
        }
    }

    /// Computes a 3×3 Gaussian blur, Sobel gradient magnitude threshold, and exact O(N) 2D
    /// Euclidean Distance Transform on `gray` (`width × height`).
    ///
    /// Returns the number of detected edge pixels. If the buffer is too short or the dimensions
    /// overflow, this returns `0` and leaves the active distance field set to infinity.
    pub fn compute_from_gray(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        grad_threshold: u32,
    ) -> usize {
        self.ensure_size(width, height);
        let Some(n) = width.checked_mul(height) else {
            return 0;
        };
        if gray.len() < n {
            let active_len = n.min(self.dt.len());
            self.dt[..active_len].fill(DT_INF.sqrt());
            return 0;
        }
        if width < 3 || height < 3 {
            self.dt[..n].fill(DT_INF.sqrt());
            return 0;
        }

        // 1. Separable 3x3 binomial blur `[1 2 1; 2 4 2; 1 2 1] / 16`.
        self.blur[..n].copy_from_slice(&gray[..n]);
        for y in 1..(height - 1) {
            let row = y * width;
            let row_u = (y - 1) * width;
            let row_d = (y + 1) * width;
            for x in 1..(width - 1) {
                let sum = u32::from(gray[row_u + x - 1])
                    + 2 * u32::from(gray[row_u + x])
                    + u32::from(gray[row_u + x + 1])
                    + 2 * u32::from(gray[row + x - 1])
                    + 4 * u32::from(gray[row + x])
                    + 2 * u32::from(gray[row + x + 1])
                    + u32::from(gray[row_d + x - 1])
                    + 2 * u32::from(gray[row_d + x])
                    + u32::from(gray[row_d + x + 1]);
                self.blur[row + x] = (sum >> 4) as u8;
            }
        }

        // 2. Sobel gradients + 1-pixel Non-Maximum Suppression (NMS) for razor-sharp edge crests.
        //    When `grad_threshold == 0`, automatically selects an adaptive threshold from the
        //    image's gradient distribution (handles low-light and bright scenes alike).
        self.mag_sq[..n].fill(0);
        self.edges[..n].fill(0);
        let mut sum_mag_sq: u64 = 0;
        let mut active_px: u64 = 0;
        for y in 1..(height - 1) {
            let row = y * width;
            let row_u = (y - 1) * width;
            let row_d = (y + 1) * width;
            for x in 1..(width - 1) {
                let tl = i32::from(self.blur[row_u + x - 1]);
                let tc = i32::from(self.blur[row_u + x]);
                let tr = i32::from(self.blur[row_u + x + 1]);
                let ml = i32::from(self.blur[row + x - 1]);
                let mr = i32::from(self.blur[row + x + 1]);
                let bl = i32::from(self.blur[row_d + x - 1]);
                let bc = i32::from(self.blur[row_d + x]);
                let br = i32::from(self.blur[row_d + x + 1]);

                let gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
                let gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
                let idx = row + x;
                let m2 = (gx * gx + gy * gy) as u32;
                self.gx[idx] = gx as i16;
                self.gy[idx] = gy as i16;
                self.mag_sq[idx] = m2;
                if m2 > 0 {
                    sum_mag_sq += u64::from(m2);
                    active_px += 1;
                }
            }
        }
        let thresh_sq = if grad_threshold == 0 {
            let mean_m2 = sum_mag_sq / active_px.max(1);
            (mean_m2.saturating_mul(2)).clamp(900, 12_000) as u32
        } else {
            grad_threshold * grad_threshold
        };

        let mut edge_count = 0usize;
        for y in 2..(height - 2) {
            let row = y * width;
            for x in 2..(width - 2) {
                let idx = row + x;
                let m = self.mag_sq[idx];
                if m < thresh_sq {
                    continue;
                }
                let gx = i32::from(self.gx[idx]);
                let gy = i32::from(self.gy[idx]);
                let ax = gx.abs();
                let ay = gy.abs();

                // Quantize gradient direction to 0, 45, 90, 135 deg using tan(22.5 deg) ≈ 5/12.
                let (n1, n2) = if ay * 12 < ax * 5 {
                    (self.mag_sq[idx - 1], self.mag_sq[idx + 1])
                } else if ax * 12 < ay * 5 {
                    (self.mag_sq[idx - width], self.mag_sq[idx + width])
                } else if (gx ^ gy) >= 0 {
                    (self.mag_sq[idx - width - 1], self.mag_sq[idx + width + 1])
                } else {
                    (self.mag_sq[idx - width + 1], self.mag_sq[idx + width - 1])
                };

                if m >= n1 && m >= n2 {
                    self.edges[idx] = 255;
                    edge_count += 1;
                }
            }
        }

        if edge_count == 0 {
            self.dt[..n].fill(DT_INF.sqrt());
            return 0;
        }

        // 3. O(N) Felzenszwalb & Huttenlocher separable 2D Euclidean Distance Transform,
        //    tracking exact nearest-edge pixel coordinates `(nearest_x, nearest_y)`.
        // Pass A: along columns.
        for x in 0..width {
            for y in 0..height {
                self.f[y] = if self.edges[y * width + x] != 0 {
                    0.0
                } else {
                    DT_INF
                };
            }
            dt_1d(
                &self.f[..height],
                &mut self.v,
                &mut self.z,
                |y, val, argmin| {
                    let idx = y * width + x;
                    self.tmp[idx] = val;
                    self.tmp_y[idx] = argmin as u32;
                },
            );
        }

        // Pass B: along rows.
        for y in 0..height {
            let row = y * width;
            self.f[..width].copy_from_slice(&self.tmp[row..row + width]);
            dt_1d(
                &self.f[..width],
                &mut self.v,
                &mut self.z,
                |x, val, argmin| {
                    let idx = row + x;
                    self.dt_sq[idx] = val;
                    self.nearest_x[idx] = argmin as u32;
                    self.nearest_y[idx] = self.tmp_y[row + argmin];
                },
            );
        }

        for i in 0..n {
            self.dt[i] = self.dt_sq[i].sqrt();
        }

        edge_count
    }

    /// Current active image width.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Current active image height.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Slice of Euclidean distances to the nearest detected edge (length `width * height`).
    #[inline]
    #[must_use]
    pub fn distances(&self) -> &[f32] {
        &self.dt[..self.width * self.height]
    }

    /// Computes the exact sub-pixel Euclidean distance and unit gradient `(dist, d_du, d_dv)`
    /// toward/away from the nearest detected edge pixel at `(u, v)`.
    ///
    /// Returns `None` if `(u, v)` is outside the valid interior of the image.
    #[inline]
    #[must_use]
    pub fn sample_dist_and_grad(&self, u: f32, v: f32) -> Option<(f32, f32, f32)> {
        let w = self.width;
        let h = self.height;
        if w < 4 || h < 4 {
            return None;
        }
        // Written so NaN is rejected too (every comparison with NaN is false).
        if u.is_nan()
            || v.is_nan()
            || u < 1.5
            || v < 1.5
            || u >= (w as f32 - 2.5)
            || v >= (h as f32 - 2.5)
        {
            return None;
        }
        let xi = u.floor() as usize;
        let yi = v.floor() as usize;
        let idx = yi * w + xi;
        // Edge pixel centers sit at (nx + 0.5, ny + 0.5).
        let ex = self.nearest_x[idx] as f32 + 0.5;
        let ey = self.nearest_y[idx] as f32 + 0.5;
        let dx = u - ex;
        let dy = v - ey;
        let dist = (dx * dx + dy * dy).sqrt();
        if dist < 1e-4 {
            Some((0.0, 0.0, 0.0))
        } else {
            Some((dist, dx / dist, dy / dist))
        }
    }
}

/// 1D squared Euclidean Distance Transform in O(n) (Felzenszwalb & Huttenlocher, 2012),
/// reporting `(q, min_val, argmin_index)`.
fn dt_1d<F>(f: &[f32], v: &mut [usize], z: &mut [f32], mut write_out: F)
where
    F: FnMut(usize, f32, usize),
{
    let n = f.len();
    if n == 0 {
        return;
    }

    // Find the first finite parabola; if none exist, the entire 1D slice stays at DT_INF.
    let Some(first) = f.iter().position(|&val| val < DT_INF * 0.5) else {
        for q in 0..n {
            write_out(q, DT_INF, 0);
        }
        return;
    };

    let mut k: usize = 0;
    v[0] = first;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in (first + 1)..n {
        let fq = f[q];
        if fq >= DT_INF * 0.5 {
            continue;
        }
        let qf = q as f32;
        loop {
            let vk = v[k];
            let vkf = vk as f32;
            let s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    let mut k_out: usize = 0;
    for q in 0..n {
        let qf = q as f32;
        while z[k_out + 1] < qf {
            k_out += 1;
        }
        let argmin = v[k_out];
        let dq = qf - (argmin as f32);
        write_out(q, dq * dq + f[argmin], argmin);
    }
}

/// Downsamples a grayscale image by 2× (box filter) into `dst` without heap allocation.
///
/// Returns `(0, 0)` if the source buffer is too short or the dimensions overflow.
pub fn downsample_2x(src: &[u8], width: usize, height: usize, dst: &mut Vec<u8>) -> (usize, usize) {
    let Some(expected) = width.checked_mul(height) else {
        return (0, 0);
    };
    if src.len() < expected {
        return (0, 0);
    }
    let hw = width / 2;
    let hh = height / 2;
    let n = hw * hh;
    if dst.len() < n {
        dst.resize(n, 0);
    }
    for y in 0..hh {
        let sy0 = (2 * y) * width;
        let sy1 = sy0 + width;
        let dy = y * hw;
        for x in 0..hw {
            let sx = 2 * x;
            let sum = u32::from(src[sy0 + sx])
                + u32::from(src[sy0 + sx + 1])
                + u32::from(src[sy1 + sx])
                + u32::from(src[sy1 + sx + 1]);
            dst[dy + x] = (sum >> 2) as u8;
        }
    }
    (hw, hh)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::panic)]

    use super::*;

    #[test]
    fn dt_exact_for_vertical_step_edge() {
        let w = 64;
        let h = 32;
        let mut img = vec![20u8; w * h];
        for y in 0..h {
            for x in 32..w {
                img[y * w + x] = 220;
            }
        }
        let mut ws = DistanceFieldWorkspace::new(w, h);
        let edges = ws.compute_from_gray(&img, w, h, 80);
        assert!(edges > 0);
        // At x = 12, distance to the edge around x = 31..32 should be ~19 px.
        let (d, gx, gy) = ws
            .sample_dist_and_grad(12.0, 16.0)
            .unwrap_or((0.0, 0.0, 0.0));
        assert!((d - 19.0).abs() < 2.0, "d = {d}");
        assert!(
            gx < -0.8,
            "gx = {gx} (should point left, away from edge at x=32)"
        );
        assert!(gy.abs() < 0.1, "gy = {gy}");
    }

    #[test]
    fn one_dimensional_distance_transform_handles_empty_sparse_and_infinite_inputs() {
        let mut values = Vec::new();
        let mut v = vec![0; 6];
        let mut z = vec![0.0; 6];
        let mut empty_writes = 0;
        dt_1d(&[], &mut v, &mut z, |_, _, _| empty_writes += 1);
        assert_eq!(empty_writes, 0);

        let mut infinite = vec![];
        dt_1d(&[DT_INF; 3], &mut v, &mut z, |q, value, argmin| {
            infinite.push((q, value, argmin));
        });
        assert_eq!(infinite, [(0, DT_INF, 0), (1, DT_INF, 0), (2, DT_INF, 0)]);

        dt_1d(
            &[DT_INF, 0.0, DT_INF, 0.0, DT_INF],
            &mut v,
            &mut z,
            |q, value, argmin| {
                values.push((q, value, argmin));
            },
        );
        assert_eq!(values.len(), 5);
        assert_eq!(values[1], (1, 0.0, 1));
        assert_eq!(values[2], (2, 1.0, 1));
        assert_eq!(values[3], (3, 0.0, 3));
    }

    #[test]
    fn zero_distance_gradient_and_overflow_are_well_defined() {
        let mut workspace = DistanceFieldWorkspace::new(8, 8);
        let mut image = vec![0_u8; 8 * 8];
        image[4 * 8 + 4] = 255;
        let edges = workspace.compute_from_gray(&image, 8, 8, 1);
        if edges > 0 {
            for y in 2..6 {
                for x in 2..6 {
                    assert!(workspace.sample_dist_and_grad(x as f32, y as f32).is_some());
                }
            }
        }
        assert_eq!(downsample_2x(&[], usize::MAX, 2, &mut Vec::new()), (0, 0));
    }

    /// Backs the `dist < 1e-4` exclusion in `.cargo/mutants.toml`: sample points have u, v >= 1.5
    /// and edge centres sit at n + 0.5, so dx and dy are multiples of 2^-23 (the f32 spacing in
    /// [1, 2); coarser above). No such pair has a rounded hypot of exactly 1e-4, so `<` and `<=`
    /// agree on every input.
    #[test]
    fn no_reachable_offset_has_a_distance_of_exactly_1e_4() {
        let step = 2.0_f32.powi(-23);
        let limit = (1.0e-4 / step) as i32 + 2;
        for i in 0..=limit {
            for j in 0..=limit {
                let (dx, dy) = (i as f32 * step, j as f32 * step);
                assert_ne!((dx * dx + dy * dy).sqrt(), 1.0e-4_f32, "{i} {j}");
            }
        }
    }
}
