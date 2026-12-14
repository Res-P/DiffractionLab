use std::f64::consts::PI;

use rayon::prelude::*;

use crate::core::Complex64;
use crate::core::cpu_ref::Grid2D;
use crate::core::lens::{Lens, LensGeometry, RAYLEIGH_FACTOR};
use crate::core::math::delta_r;
use crate::core::source::{PreparedSourceMask, Source};

fn fft_1d_core(buf: &mut [Complex64], inverse: bool, normalize: bool) {
    let n = buf.len();
    assert!(n.is_power_of_two(), "FFT length must be a power of 2, got {n}");
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    // Butterfly stages with exact per-stage twiddles (avoids iterative w *= w_step drift)
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut twiddles = Vec::new();
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * PI / (len as f64);
        if half == 1 {
            for start in (0..n).step_by(2) {
                let u = buf[start];
                let t = buf[start + 1];
                buf[start] = u + t;
                buf[start + 1] = u - t;
            }
        } else {
            twiddles.clear();
            twiddles.extend((0..half).map(|k| Complex64::cis(angle * (k as f64))));
            for start in (0..n).step_by(len) {
                let (lo, hi) = buf[start..start + len].split_at_mut(half);
                for (k, &w) in twiddles.iter().enumerate() {
                    let u = lo[k];
                    let t = w * hi[k];
                    lo[k] = u + t;
                    hi[k] = u - t;
                }
            }
        }
        len <<= 1;
    }

    if inverse && normalize {
        let inv_n = 1.0 / (n as f64);
        for v in buf.iter_mut() {
            *v = v.scale(inv_n);
        }
    }
}

/// Iterative radix-2 Cooley-Tukey 1D FFT in place (`buf.len()` must be a power of 2).
pub fn fft_1d_inplace(buf: &mut [Complex64], inverse: bool) {
    fft_1d_core(buf, inverse, true);
}

/// Cache-blocked parallel transpose of a `width × height` row-major matrix into `height × width`.
fn transpose_2d(src: &[Complex64], dst: &mut [Complex64], width: usize, height: usize) {
    const TILE: usize = 32;
    if width == 0 || height == 0 {
        return;
    }
    let tile_rows = TILE.min(width);
    dst.par_chunks_mut(tile_rows * height)
        .enumerate()
        .for_each(|(tx, dst_band)| {
            let x_start = tx * tile_rows;
            let x_len = (width - x_start).min(tile_rows);
            for y_start in (0..height).step_by(TILE) {
                let y_end = (y_start + TILE).min(height);
                for y in y_start..y_end {
                    let src_row = &src[y * width + x_start..y * width + x_start + x_len];
                    for (lx, &val) in src_row.iter().enumerate() {
                        dst_band[lx * height + y] = val;
                    }
                }
            }
        });
}

fn fft_2d_core(data: &mut [Complex64], width: usize, height: usize, inverse: bool, normalize: bool) {
    assert_eq!(data.len(), width * height);
    assert!(width.is_power_of_two() && height.is_power_of_two());
    if width <= 1 && height <= 1 {
        return;
    }

    data.par_chunks_mut(width)
        .for_each(|row| fft_1d_core(row, inverse, normalize));

    let mut transposed = vec![Complex64::ZERO; width * height];
    transpose_2d(data, &mut transposed, width, height);

    transposed
        .par_chunks_mut(height)
        .for_each(|col| fft_1d_core(col, inverse, normalize));

    transpose_2d(&transposed, data, height, width);
}

/// Parallel 2D radix-2 FFT in place (`width` and `height` must be powers of 2).
pub fn fft_2d_inplace(data: &mut [Complex64], width: usize, height: usize, inverse: bool) {
    fft_2d_core(data, width, height, inverse, true);
}

/// Sample the incident field × mask × lens transmittance onto an `n_fft × n_fft` grid
/// covering `[-half_l, +half_l)²` for Band-Limited ASM propagation, with optional central stop `r_central_stop`.
#[allow(clippy::too_many_arguments)]
pub fn build_aperture_grid_2d(
    lens: &Lens,
    lambda: f64,
    source: &Source,
    mask: Option<&PreparedSourceMask>,
    n_fft: usize,
    half_l: f64,
    r_central_stop: f64,
) -> Vec<Complex64> {
    assert!(n_fft.is_power_of_two() && n_fft >= 2);
    let dx = (2.0 * half_l) / (n_fft as f64);
    let q_off = 0.25 * dx;
    let k = 2.0 * PI / lambda;
    let r_cs_sq = if r_central_stop > 0.0 {
        r_central_stop * r_central_stop
    } else {
        0.0
    };

    match &lens.geometry {
        LensGeometry::Rings(rings) => {
            let mut ring_table: Vec<(f64, f64, Complex64)> = rings
                .iter()
                .filter(|r| r.amp != 0.0 && r.r_out > r.r_in)
                .map(|r| (r.r_in, r.r_out, r.transmittance(lambda, lens.lambda_0)))
                .collect();
            ring_table.sort_by(|a, b| a.1.total_cmp(&b.1));
            let max_r = ring_table.last().map_or(0.0, |r| r.1);

            let sample_ring_t = |r: f64| -> Complex64 {
                let idx = ring_table.partition_point(|entry| entry.1 < r);
                if let Some(&(r_in, r_out, t)) = ring_table.get(idx)
                    && r >= r_in
                    && r <= r_out
                {
                    return t;
                }
                Complex64::ZERO
            };

            let max_r_bound_sq = (max_r + dx) * (max_r + dx);
            let mut grid = vec![Complex64::ZERO; n_fft * n_fft];
            grid.par_chunks_mut(n_fft)
                .enumerate()
                .for_each(|(iy, row)| {
                    let eta = -half_l + ((iy as f64) + 0.5) * dx;
                    if eta.abs() > max_r + dx {
                        return;
                    }
                    let eta_sq = eta * eta;
                    for (ix, cell) in row.iter_mut().enumerate() {
                        let xi = -half_l + ((ix as f64) + 0.5) * dx;
                        let r_sq = xi * xi + eta_sq;
                        if r_sq < r_cs_sq || r_sq > max_r_bound_sq {
                            continue;
                        }
                        let mask_t = match mask {
                            Some(m) => {
                                let mt = m.transmittance(xi, eta);
                                if mt == Complex64::ZERO {
                                    continue;
                                }
                                mt
                            }
                            None => Complex64::ONE,
                        };
                        let dx0 = xi - q_off;
                        let dx1 = xi + q_off;
                        let dy0 = eta - q_off;
                        let dy1 = eta + q_off;
                        let t_avg = (sample_ring_t((dx0 * dx0 + dy0 * dy0).sqrt())
                            + sample_ring_t((dx1 * dx1 + dy0 * dy0).sqrt())
                            + sample_ring_t((dx0 * dx0 + dy1 * dy1).sqrt())
                            + sample_ring_t((dx1 * dx1 + dy1 * dy1).sqrt()))
                        .scale(0.25);
                        if t_avg == Complex64::ZERO {
                            continue;
                        }
                        let inc = source.evaluate(xi, eta, lambda);
                        *cell = inc.field * mask_t * t_avg;
                    }
                });
            grid
        }
        LensGeometry::IdealLens {
            radius,
            focal_length,
        } => {
            let r_max = *radius;
            let f_len = *focal_length;
            let mut grid = vec![Complex64::ZERO; n_fft * n_fft];
            grid.par_chunks_mut(n_fft)
                .enumerate()
                .for_each(|(iy, row)| {
                    let eta = -half_l + ((iy as f64) + 0.5) * dx;
                    if eta.abs() > r_max {
                        return;
                    }
                    for (ix, cell) in row.iter_mut().enumerate() {
                        let xi = -half_l + ((ix as f64) + 0.5) * dx;
                        let r_sq = xi * xi + eta * eta;
                        if r_sq < r_cs_sq || r_sq > r_max * r_max {
                            continue;
                        }
                        let mask_t = match mask {
                            Some(m) => {
                                let mt = m.transmittance(xi, eta);
                                if mt == Complex64::ZERO {
                                    continue;
                                }
                                mt
                            }
                            None => Complex64::ONE,
                        };
                        let (_, dr_lens) = delta_r(r_sq, f_len);
                        let t_lens = Complex64::cis(-k * dr_lens);
                        let inc = source.evaluate(xi, eta, lambda);
                        *cell = inc.field * mask_t * t_lens;
                    }
                });
            grid
        }
        _ => vec![Complex64::ZERO; n_fft * n_fft],
    }
}

/// Zero out all pixels outside circular `radius` on an `n_fft × n_fft` grid over `[-half_l, +half_l)²`
/// (used for Order-Sorting Aperture clipping in 2D ASM).
pub fn apply_circular_aperture_2d(field: &mut [Complex64], n_fft: usize, half_l: f64, radius: f64) {
    assert_eq!(field.len(), n_fft * n_fft);
    let dx = (2.0 * half_l) / (n_fft as f64);
    let r_sq_max = radius * radius;
    field.par_chunks_mut(n_fft).enumerate().for_each(|(iy, row)| {
        let eta = -half_l + ((iy as f64) + 0.5) * dx;
        let eta_sq = eta * eta;
        for (ix, cell) in row.iter_mut().enumerate() {
            let xi = -half_l + ((ix as f64) + 0.5) * dx;
            if xi * xi + eta_sq > r_sq_max {
                *cell = Complex64::ZERO;
            }
        }
    });
}

/// Compute the 2D angular spectrum `FFT(aperture)` (L2-cached across `z` changes).
pub fn compute_asm_spectrum(aperture: &[Complex64], n_fft: usize) -> Vec<Complex64> {
    let mut spec = aperture.to_vec();
    fft_2d_inplace(&mut spec, n_fft, n_fft, false);
    spec
}

/// Propagate a precomputed 2D angular spectrum to distance `z` using the
/// Band-Limited Angular Spectrum Method (Matsushima & Shimobaba, 2009).
pub fn propagate_asm_from_spectrum(
    spectrum: &[Complex64],
    n_fft: usize,
    half_l: f64,
    lambda: f64,
    z: f64,
) -> Vec<Complex64> {
    assert_eq!(spectrum.len(), n_fft * n_fft);
    let l = 2.0 * half_l;
    let df = 1.0 / l;
    let inv_lambda = 1.0 / lambda;
    let inv_lambda_sq = inv_lambda * inv_lambda;
    let f_lim = inv_lambda / (2.0 * df * z.abs()).hypot(1.0);
    let inv_f_lim_sq = 1.0 / (f_lim * f_lim);
    let half_n = (n_fft / 2) as isize;
    let n_isize = n_fft as isize;

    let mut field = vec![Complex64::ZERO; n_fft * n_fft];
    field
        .par_chunks_mut(n_fft)
        .enumerate()
        .for_each(|(iy, row)| {
            let ky = if (iy as isize) < half_n {
                iy as isize
            } else {
                (iy as isize) - n_isize
            };
            let fy = (ky as f64) * df;
            let fy_sq = fy * fy;
            let lfy_sq = (lambda * fy) * (lambda * fy);
            let spec_row = &spectrum[iy * n_fft..(iy + 1) * n_fft];

            for (ix, out_cell) in row.iter_mut().enumerate() {
                let kx = if (ix as isize) < half_n {
                    ix as isize
                } else {
                    (ix as isize) - n_isize
                };
                let fx = (kx as f64) * df;
                let fx_sq = fx * fx;
                let f_perp_sq = fx_sq + fy_sq;
                if f_perp_sq >= inv_lambda_sq {
                    continue;
                }
                let lfx_sq = (lambda * fx) * (lambda * fx);
                if fx_sq * inv_f_lim_sq + lfy_sq > 1.0 || fy_sq * inv_f_lim_sq + lfx_sq > 1.0 {
                    continue;
                }
                let fz = (inv_lambda_sq - f_perp_sq).sqrt();
                let phase = -2.0 * PI * z * f_perp_sq / (fz + inv_lambda);
                *out_cell = spec_row[ix] * Complex64::cis(phase);
            }
        });

    fft_2d_inplace(&mut field, n_fft, n_fft, true);
    field
}

/// Bilinearly resample a `[-half_l, +half_l)²` ASM field onto `grid`, returning `(field, intensity)`.
pub fn resample_asm_field_to_grid(
    field: &[Complex64],
    n_fft: usize,
    half_l: f64,
    grid: &Grid2D,
) -> (Vec<Complex64>, Vec<f64>) {
    if grid.nx == 0 || grid.ny == 0 || n_fft == 0 {
        return (Vec::new(), Vec::new());
    }
    assert_eq!(field.len(), n_fft * n_fft);
    let dx = (2.0 * half_l) / (n_fft as f64);
    let inv_dx = 1.0 / dx;
    let max_idx = (n_fft - 1) as f64;
    let total = grid.nx * grid.ny;
    let mut data = vec![Complex64::ZERO; total];
    let mut intensity = vec![0.0_f64; total];

    data.par_chunks_mut(grid.nx)
        .zip(intensity.par_chunks_mut(grid.nx))
        .enumerate()
        .for_each(|(iy, (d_row, i_row))| {
            let y = grid.y_at(iy);
            let fy = (y + half_l) * inv_dx - 0.5;
            if fy < -0.5 || fy > max_idx + 0.5 {
                return;
            }
            let y0 = (fy.floor().max(0.0) as usize).min(n_fft - 1);
            let y1 = (y0 + 1).min(n_fft - 1);
            let ty = (fy - (y0 as f64)).clamp(0.0, 1.0);

            for ix in 0..grid.nx {
                let x = grid.x_at(ix);
                let fx = (x + half_l) * inv_dx - 0.5;
                if fx < -0.5 || fx > max_idx + 0.5 {
                    continue;
                }
                let x0 = (fx.floor().max(0.0) as usize).min(n_fft - 1);
                let x1 = (x0 + 1).min(n_fft - 1);
                let tx = (fx - (x0 as f64)).clamp(0.0, 1.0);

                let c00 = field[y0 * n_fft + x0];
                let c10 = field[y0 * n_fft + x1];
                let c01 = field[y1 * n_fft + x0];
                let c11 = field[y1 * n_fft + x1];

                let top = c00.scale(1.0 - tx) + c10.scale(tx);
                let bot = c01.scale(1.0 - tx) + c11.scale(tx);
                let val = top.scale(1.0 - ty) + bot.scale(ty);
                d_row[ix] = val;
                i_row[ix] = val.norm_sqr();
            }
        });

    (data, intensity)
}

/// Centered 1D `fftshift` for even-length slices.
pub fn fftshift_1d(data: &mut [Complex64]) {
    let n = data.len();
    if n < 2 {
        return;
    }
    assert!(n.is_multiple_of(2), "fftshift_1d requires even length, got {n}");
    let half = n / 2;
    let (left, right) = data.split_at_mut(half);
    left.swap_with_slice(&mut right[..half]);
}

/// Centered 2D `fftshift` (quadrant swap) for even `width × height` matrices.
pub fn fftshift_2d(data: &mut [Complex64], width: usize, height: usize) {
    assert_eq!(data.len(), width * height);
    if width < 2 || height < 2 {
        return;
    }
    assert!(
        width.is_multiple_of(2) && height.is_multiple_of(2),
        "fftshift_2d requires even dimensions, got {width}x{height}"
    );
    let hw = width / 2;
    let hh = height / 2;
    let (top, bot) = data.split_at_mut(hh * width);
    top.par_chunks_mut(width)
        .zip(bot.par_chunks_mut(width))
        .for_each(|(t_row, b_row)| {
            let (tl, tr) = t_row.split_at_mut(hw);
            let (bl, br) = b_row.split_at_mut(hw);
            tl.swap_with_slice(br);
            tr.swap_with_slice(bl);
        });
}

/// Choose `M × M` Fresnel OSA grid parameters `(m, l_osa, dx_osa, tight_grid, m_min)`:
/// `tight_grid` covers only the circular OSA opening `[-0.5*d_osa, +0.5*d_osa]²`
/// while `l_osa >= d_osa` provides zero-padding so output resolution satisfies
/// `dx_out = lambda * dz / l_osa <= delta_rayleigh / 2`.
pub fn select_fresnel_osa_grid(
    d_osa: f64,
    lens_diameter: f64,
    lambda: f64,
    z_target: f64,
    dz: f64,
    high_quality: bool,
) -> (usize, f64, f64, Grid2D, usize) {
    let m = if high_quality { 512usize } else { 256usize };
    let dz_abs = dz.abs().max(1e-5);
    let delta_rayleigh = RAYLEIGH_FACTOR * lambda * z_target.max(dz_abs) / lens_diameter.max(1e-9);
    let l_osa = (d_osa * 1.5).max(2.0 * lambda * dz_abs / delta_rayleigh.max(1e-12));
    let dx_osa = l_osa / (m as f64);
    let half_idx = (((0.5 * d_osa) / dx_osa).floor() as usize).min(m / 2 - 1);
    let k_in = 2 * half_idx + 1;
    let m_min = m / 2 - half_idx;
    let half_span = (half_idx as f64) * dx_osa;
    let tight_grid = Grid2D {
        x_min: -half_span,
        x_max: half_span,
        y_min: -half_span,
        y_max: half_span,
        nx: k_in,
        ny: k_in,
    };
    (m, l_osa, dx_osa, tight_grid, m_min)
}

/// Single-step Fresnel 2D FFT propagation from an OSA plane (`OSA -> Screen`) with
/// quadratic-phase demodulation `exp(+i * k / (2 * dz) * r'^2)`.
///
/// Returns `(field_m_by_m, dx_out)` where `field_m_by_m` is centered at `(m/2, m/2)`
/// with pixel spacing `dx_out = lambda * dz / (m * dx_osa)`.
#[allow(clippy::too_many_arguments)]
pub fn fresnel_osa_propagate_xy(
    tight_field: &[Complex64],
    k_in: usize,
    m_min: usize,
    m: usize,
    dx_osa: f64,
    r_osa: f64,
    lambda: f64,
    dz: f64,
) -> (Vec<Complex64>, f64) {
    assert_eq!(tight_field.len(), k_in * k_in);
    assert!(m.is_power_of_two() && m_min + k_in <= m);
    let k = 2.0 * PI / lambda;
    let r_osa_sq = r_osa * r_osa;
    let half_m = (m / 2) as isize;
    let dz_abs = dz.abs().max(1e-5);
    let dz_sign = if dz >= 0.0 { 1.0 } else { -1.0 };
    let dz_eff = dz_sign * dz_abs;

    let mut buf = vec![Complex64::ZERO; m * m];
    for iy in 0..k_in {
        let my = m_min + iy;
        let y = ((my as isize - half_m) as f64) * dx_osa;
        let y_sq = y * y;
        let src_row = &tight_field[iy * k_in..(iy + 1) * k_in];
        let dst_row = &mut buf[my * m..(my + 1) * m];
        for (ix, &val) in src_row.iter().enumerate().take(k_in) {
            let mx = m_min + ix;
            let x = ((mx as isize - half_m) as f64) * dx_osa;
            let r_sq = x * x + y_sq;
            if r_sq <= r_osa_sq {
                let (_, dr) = delta_r(r_sq, dz_abs);
                dst_row[mx] = val * Complex64::cis(dz_sign * k * dr);
            }
        }
    }

    fftshift_2d(&mut buf, m, m);
    fft_2d_core(&mut buf, m, m, dz < 0.0, false);
    fftshift_2d(&mut buf, m, m);

    let dx_out = lambda * dz_abs / ((m as f64) * dx_osa);
    let prefactor = Complex64::new(0.0, -(dx_osa * dx_osa) / (lambda * dz_eff));

    buf.par_chunks_mut(m).enumerate().for_each(|(q, row)| {
        let y = ((q as isize - half_m) as f64) * dx_out;
        let y_sq = y * y;
        for (p, cell) in row.iter_mut().enumerate() {
            let x = ((p as isize - half_m) as f64) * dx_out;
            let r_sq = x * x + y_sq;
            let (_, dr) = delta_r(r_sq, dz_abs);
            *cell = *cell * prefactor * Complex64::cis(dz_sign * k * dr);
        }
    });

    (buf, dx_out)
}

/// Bilinearly resample a centered `m × m` Fresnel OSA output buffer onto `target`,
/// strictly zeroing values outside the alias-free window `W = m * dx_out`.
pub fn resample_fresnel_osa_to_grid(
    field: &[Complex64],
    m: usize,
    dx_out: f64,
    target: &Grid2D,
) -> (Vec<Complex64>, Vec<f64>) {
    if target.nx == 0 || target.ny == 0 || m == 0 {
        return (Vec::new(), Vec::new());
    }
    assert_eq!(field.len(), m * m);
    let half_m = (m / 2) as f64;
    let half_w = 0.5 * (m as f64) * dx_out;
    let inv_dx = 1.0 / dx_out.max(1e-18);
    let max_idx = (m - 1) as f64;

    let total = target.nx * target.ny;
    let mut data = vec![Complex64::ZERO; total];
    let mut intensity = vec![0.0_f64; total];

    data.par_chunks_mut(target.nx)
        .zip(intensity.par_chunks_mut(target.nx))
        .enumerate()
        .for_each(|(iy, (d_row, i_row))| {
            let y = target.y_at(iy);
            if y.abs() > half_w {
                return;
            }
            let fy = y * inv_dx + half_m;
            if fy < 0.0 || fy > max_idx {
                return;
            }
            let y0 = (fy.floor() as usize).min(m - 1);
            let y1 = (y0 + 1).min(m - 1);
            let ty = fy - (y0 as f64);

            for ix in 0..target.nx {
                let x = target.x_at(ix);
                if x.abs() > half_w {
                    continue;
                }
                let fx = x * inv_dx + half_m;
                if fx < 0.0 || fx > max_idx {
                    continue;
                }
                let x0 = (fx.floor() as usize).min(m - 1);
                let x1 = (x0 + 1).min(m - 1);
                let tx = fx - (x0 as f64);

                let c00 = field[y0 * m + x0];
                let c10 = field[y0 * m + x1];
                let c01 = field[y1 * m + x0];
                let c11 = field[y1 * m + x1];

                let top = c00.scale(1.0 - tx) + c10.scale(tx);
                let bot = c01.scale(1.0 - tx) + c11.scale(tx);
                let val = top.scale(1.0 - ty) + bot.scale(ty);
                d_row[ix] = val;
                i_row[ix] = val.norm_sqr();
            }
        });

    (data, intensity)
}

/// Precomputed phase-demodulated Stage-1 OSA field, reusable across all `z` columns in `XZ` mode.
pub struct PreparedOsaStage1 {
    pub k_s1: usize,
    pub dx_s1: f64,
    pub r_osa: f64,
    pub d_foc: Option<f64>,
    pub demod: Vec<Complex64>,
}

/// Demodulate a Stage-1 OSA field once so multiple observation planes / `XZ` columns can reuse it.
pub fn prepare_osa_stage1(
    stage1_field: &[Complex64],
    k_s1: usize,
    dx_s1: f64,
    r_osa: f64,
    d_foc: Option<f64>,
    lambda: f64,
) -> PreparedOsaStage1 {
    assert_eq!(stage1_field.len(), k_s1 * k_s1);
    let k = 2.0 * PI / lambda;
    let demod = demodulate_osa_stage1(stage1_field, k_s1, dx_s1, r_osa, d_foc, k);
    PreparedOsaStage1 {
        k_s1,
        dx_s1,
        r_osa,
        d_foc,
        demod,
    }
}

/// Select a compact `k_s1 × k_s1` Stage-1 sampling grid covering `[-r_osa, +r_osa]²`,
/// independent of observation plane `z`.
pub fn select_osa_stage1_grid(r_osa: f64, high_quality: bool) -> (usize, f64, Grid2D) {
    let k_s1 = if high_quality { 257usize } else { 129usize };
    let r = r_osa.max(1e-9);
    let dx_s1 = (2.0 * r) / ((k_s1 - 1) as f64);
    let grid = Grid2D {
        x_min: -r,
        x_max: r,
        y_min: -r,
        y_max: r,
        nx: k_s1,
        ny: k_s1,
    };
    (k_s1, dx_s1, grid)
}

#[inline]
fn bilinear_sample_osa(
    u_slow: &[Complex64],
    k_s1: usize,
    dx_s1: f64,
    r_osa: f64,
    x: f64,
    y: f64,
) -> Complex64 {
    if x * x + y * y > r_osa * r_osa || k_s1 < 2 {
        return Complex64::ZERO;
    }
    let fx = (x + r_osa) / dx_s1;
    let fy = (y + r_osa) / dx_s1;
    let max_i = (k_s1 - 1) as f64;
    if fx < 0.0 || fx > max_i || fy < 0.0 || fy > max_i {
        return Complex64::ZERO;
    }
    let x0 = (fx.floor() as usize).min(k_s1 - 1);
    let y0 = (fy.floor() as usize).min(k_s1 - 1);
    let x1 = (x0 + 1).min(k_s1 - 1);
    let y1 = (y0 + 1).min(k_s1 - 1);
    let tx = fx - (x0 as f64);
    let ty = fy - (y0 as f64);
    let c00 = u_slow[y0 * k_s1 + x0];
    let c10 = u_slow[y0 * k_s1 + x1];
    let c01 = u_slow[y1 * k_s1 + x0];
    let c11 = u_slow[y1 * k_s1 + x1];
    let top = c00.scale(1.0 - tx) + c10.scale(tx);
    let bot = c01.scale(1.0 - tx) + c11.scale(tx);
    top.scale(1.0 - ty) + bot.scale(ty)
}

fn demodulate_osa_stage1(
    stage1_field: &[Complex64],
    k_s1: usize,
    dx_s1: f64,
    r_osa: f64,
    d_foc: Option<f64>,
    k: f64,
) -> Vec<Complex64> {
    let df_opt = d_foc.filter(|df| df.abs() > 1e-6);
    let mut u_slow = vec![Complex64::ZERO; k_s1 * k_s1];
    let r_lim_sq = (r_osa + 1.5 * dx_s1) * (r_osa + 1.5 * dx_s1);
    for iy in 0..k_s1 {
        let y = -r_osa + (iy as f64) * dx_s1;
        let y_sq = y * y;
        for ix in 0..k_s1 {
            let x = -r_osa + (ix as f64) * dx_s1;
            let r_sq = x * x + y_sq;
            if r_sq <= r_lim_sq {
                let idx = iy * k_s1 + ix;
                u_slow[idx] = match df_opt {
                    Some(df) => {
                        let phi = df.signum() * k * delta_r(r_sq, df.abs()).1;
                        stage1_field[idx] * Complex64::cis(phi)
                    }
                    None => stage1_field[idx],
                };
            }
        }
    }
    u_slow
}

/// General phase-demodulated Stage-2 Fresnel OSA propagator for arbitrary observation planes `z`
/// (both near focus and far out-of-focus / defocused planes), with automatic Band-Limited ASM fallback
/// when `dz` is very small.
#[allow(clippy::too_many_arguments)]
pub fn fresnel_osa_propagate_xy_general(
    stage1_field: &[Complex64],
    k_s1: usize,
    dx_s1: f64,
    r_osa: f64,
    d_foc: Option<f64>,
    lambda: f64,
    dz: f64,
    out_grid: &Grid2D,
    high_quality: bool,
) -> (Vec<Complex64>, Vec<f64>, String) {
    assert_eq!(stage1_field.len(), k_s1 * k_s1);
    let k = 2.0 * PI / lambda;
    let dz_abs = dz.abs().max(1e-5);
    let dz_sign = if dz >= 0.0 { 1.0 } else { -1.0 };
    let dz_eff = dz_sign * dz_abs;
    let u_slow = demodulate_osa_stage1(stage1_field, k_s1, dx_s1, r_osa, d_foc, k);

    let r_beam = match d_foc {
        Some(df) if df.abs() > 1e-6 => r_osa * (1.0 - dz / df).abs(),
        _ => r_osa,
    };
    let delta_airy = RAYLEIGH_FACTOR * lambda * dz_abs / (2.0 * r_osa).max(1e-9);
    let vp_extent = out_grid
        .x_min
        .abs()
        .max(out_grid.x_max.abs())
        .max(out_grid.y_min.abs())
        .max(out_grid.y_max.abs());
    let half_w_req = (1.3 * r_beam + 8.0 * delta_airy)
        .max(vp_extent.min(2.5 * r_beam.max(20.0 * delta_airy)))
        .max(1e-9);

    let min_l_osa = 1.05 * 2.0 * r_osa;
    let chosen = [256usize, 512, 1024, 2048].into_iter().find_map(|m_fft| {
        let l_osa_max = (m_fft as f64) * lambda * dz_abs / (2.0 * half_w_req);
        if l_osa_max >= min_l_osa {
            Some((m_fft, l_osa_max))
        } else {
            None
        }
    });

    if let Some((m_fft, l_osa_max)) = chosen {
        let l_osa_focus = (2.0 * lambda * dz_abs / delta_airy.max(1e-12)).max(1.5 * 2.0 * r_osa);
        let l_osa = l_osa_focus.clamp(min_l_osa, l_osa_max);
        let dx_fft = l_osa / (m_fft as f64);
        let half_m = (m_fft / 2) as isize;
        let r_osa_sq = r_osa * r_osa;

        let mut buf = vec![Complex64::ZERO; m_fft * m_fft];
        buf.par_chunks_mut(m_fft).enumerate().for_each(|(my, row)| {
            let y = ((my as isize - half_m) as f64) * dx_fft;
            if y.abs() > r_osa {
                return;
            }
            let y_sq = y * y;
            let x_max = (r_osa_sq - y_sq).max(0.0).sqrt();
            let ix_lo = (((-x_max / dx_fft).floor() as isize) + half_m).max(0) as usize;
            let ix_hi = (((x_max / dx_fft).ceil() as isize) + half_m).min((m_fft - 1) as isize) as usize;
            for (mx, cell) in row.iter_mut().enumerate().take(ix_hi + 1).skip(ix_lo) {
                let x = ((mx as isize - half_m) as f64) * dx_fft;
                let r_sq = x * x + y_sq;
                if r_sq <= r_osa_sq {
                    let u = bilinear_sample_osa(&u_slow, k_s1, dx_s1, r_osa, x, y);
                    let phi_foc = match d_foc {
                        Some(df) if df.abs() > 1e-6 => {
                            df.signum() * k * delta_r(r_sq, df.abs()).1
                        }
                        _ => 0.0,
                    };
                    let (_, dr_dz) = delta_r(r_sq, dz_abs);
                    *cell = u * Complex64::cis(dz_sign * k * dr_dz - phi_foc);
                }
            }
        });

        fftshift_2d(&mut buf, m_fft, m_fft);
        fft_2d_core(&mut buf, m_fft, m_fft, dz < 0.0, false);
        fftshift_2d(&mut buf, m_fft, m_fft);

        let dx_out = lambda * dz_abs / l_osa;
        let prefactor = Complex64::new(0.0, -(dx_fft * dx_fft) / (lambda * dz_eff));
        buf.par_chunks_mut(m_fft).enumerate().for_each(|(q, row)| {
            let y = ((q as isize - half_m) as f64) * dx_out;
            let y_sq = y * y;
            for (p, cell) in row.iter_mut().enumerate() {
                let x = ((p as isize - half_m) as f64) * dx_out;
                let (_, dr) = delta_r(x * x + y_sq, dz_abs);
                *cell = *cell * prefactor * Complex64::cis(dz_sign * k * dr);
            }
        });

        let (data, intensity) = resample_fresnel_osa_to_grid(&buf, m_fft, dx_out, out_grid);
        return (data, intensity, format!("RS+OSA FFT ({m_fft}²)"));
    }

    // Fallback: Band-Limited ASM for very small dz
    let n_fft = if high_quality { 1024usize } else { 512usize };
    let half_l = (1.5 * r_osa.max(r_beam).max(vp_extent.min(3.0 * r_osa))).max(1e-6);
    let dx_asm = (2.0 * half_l) / (n_fft as f64);
    let r_osa_sq = r_osa * r_osa;

    let mut aperture = vec![Complex64::ZERO; n_fft * n_fft];
    aperture
        .par_chunks_mut(n_fft)
        .enumerate()
        .for_each(|(iy, row)| {
            let y = -half_l + ((iy as f64) + 0.5) * dx_asm;
            if y.abs() > r_osa {
                return;
            }
            let y_sq = y * y;
            for (ix, cell) in row.iter_mut().enumerate() {
                let x = -half_l + ((ix as f64) + 0.5) * dx_asm;
                let r_sq = x * x + y_sq;
                if r_sq <= r_osa_sq {
                    let u = bilinear_sample_osa(&u_slow, k_s1, dx_s1, r_osa, x, y);
                    let phi_foc = match d_foc {
                        Some(df) if df.abs() > 1e-6 => {
                            df.signum() * k * delta_r(r_sq, df.abs()).1
                        }
                        _ => 0.0,
                    };
                    *cell = u * Complex64::cis(-phi_foc);
                }
            }
        });

    let spec = compute_asm_spectrum(&aperture, n_fft);
    let field = propagate_asm_from_spectrum(&spec, n_fft, half_l, lambda, dz);
    let (data, intensity) = resample_asm_field_to_grid(&field, n_fft, half_l, out_grid);
    (data, intensity, format!("RS+OSA ASM ({n_fft}²)"))
}

/// General 1D Fresnel slice along `y = 0` (`x_min..=x_max`) for `XZ` mode from a
/// pre-demodulated `PreparedOsaStage1` (avoids recomputing Stage-1 demodulation on every `z` column).
pub fn fresnel_osa_propagate_x_line_prepared(
    prepared: &PreparedOsaStage1,
    lambda: f64,
    dz: f64,
    x_min: f64,
    x_max: f64,
    nx: usize,
) -> Vec<Complex64> {
    if nx == 0 {
        return Vec::new();
    }
    let k = 2.0 * PI / lambda;
    let dz_abs = dz.abs().max(1e-5);
    let dz_sign = if dz >= 0.0 { 1.0 } else { -1.0 };
    let dz_eff = dz_sign * dz_abs;
    let r_osa = prepared.r_osa;
    let d_foc = prepared.d_foc;
    let k_s1 = prepared.k_s1;
    let dx_s1 = prepared.dx_s1;
    let u_slow = &prepared.demod;

    let r_beam = match d_foc {
        Some(df) if df.abs() > 1e-6 => r_osa * (1.0 - dz / df).abs(),
        _ => r_osa,
    };
    let delta_airy = RAYLEIGH_FACTOR * lambda * dz_abs / (2.0 * r_osa).max(1e-9);
    let vp_extent = x_min.abs().max(x_max.abs());
    let half_w_req = (1.3 * r_beam + 8.0 * delta_airy)
        .max(vp_extent.min(2.5 * r_beam.max(20.0 * delta_airy)))
        .max(1e-9);
    let min_l_osa = 1.05 * 2.0 * r_osa;

    let (m_fft, l_osa_max) = [256usize, 512, 1024, 2048, 4096]
        .into_iter()
        .find_map(|m| {
            let l_max = (m as f64) * lambda * dz_abs / (2.0 * half_w_req);
            (l_max >= min_l_osa).then_some((m, l_max))
        })
        .unwrap_or((4096, min_l_osa));

    let l_osa_focus = (2.0 * lambda * dz_abs / delta_airy.max(1e-12)).max(1.5 * 2.0 * r_osa);
    let l_osa = l_osa_focus.clamp(min_l_osa, l_osa_max.max(min_l_osa));
    let dx_fft = l_osa / (m_fft as f64);
    let half_m = (m_fft / 2) as isize;
    let r_osa_sq = r_osa * r_osa;
    let n_y = (m_fft / 2).max(128);
    let dy_fft = (2.0 * r_osa) / (n_y as f64);

    let mut proj = vec![Complex64::ZERO; m_fft];
    for iy in 0..n_y {
        let y = -r_osa + ((iy as f64) + 0.5) * dy_fft;
        let y_sq = y * y;
        let x_max_y = (r_osa_sq - y_sq).max(0.0).sqrt();
        let ix_lo = (((-x_max_y / dx_fft).floor() as isize) + half_m).max(0) as usize;
        let ix_hi = (((x_max_y / dx_fft).ceil() as isize) + half_m).min((m_fft - 1) as isize) as usize;
        for (mx, cell) in proj.iter_mut().enumerate().take(ix_hi + 1).skip(ix_lo) {
            let x = ((mx as isize - half_m) as f64) * dx_fft;
            let r_sq = x * x + y_sq;
            if r_sq <= r_osa_sq {
                let u = bilinear_sample_osa(u_slow, k_s1, dx_s1, r_osa, x, y);
                let phi_foc = match d_foc {
                    Some(df) if df.abs() > 1e-6 => df.signum() * k * delta_r(r_sq, df.abs()).1,
                    _ => 0.0,
                };
                let (_, dr_dz) = delta_r(r_sq, dz_abs);
                *cell += u * Complex64::cis(dz_sign * k * dr_dz - phi_foc);
            }
        }
    }

    fftshift_1d(&mut proj);
    fft_1d_core(&mut proj, dz < 0.0, false);
    fftshift_1d(&mut proj);

    let dx_out = lambda * dz_abs / l_osa;
    let prefactor = Complex64::new(0.0, -(dx_fft * dy_fft) / (lambda * dz_eff));
    for (p, cell) in proj.iter_mut().enumerate() {
        let x = ((p as isize - half_m) as f64) * dx_out;
        let (_, dr) = delta_r(x * x, dz_abs);
        *cell = *cell * prefactor * Complex64::cis(dz_sign * k * dr);
    }

    let half_w = 0.5 * (m_fft as f64) * dx_out;
    let inv_dx = 1.0 / dx_out.max(1e-18);
    let max_idx = (m_fft - 1) as f64;
    let dx_target = if nx <= 1 {
        0.0
    } else {
        (x_max - x_min) / ((nx - 1) as f64)
    };

    (0..nx)
        .map(|ix| {
            let x = x_min + (ix as f64) * dx_target;
            if x.abs() > half_w {
                return Complex64::ZERO;
            }
            let fx = x * inv_dx + (m_fft / 2) as f64;
            if fx < 0.0 || fx > max_idx {
                return Complex64::ZERO;
            }
            let x0 = (fx.floor() as usize).min(m_fft - 1);
            let x1 = (x0 + 1).min(m_fft - 1);
            let tx = fx - (x0 as f64);
            proj[x0].scale(1.0 - tx) + proj[x1].scale(tx)
        })
        .collect()
}

/// General 1D Fresnel slice along `y = 0` (`x_min..=x_max`) for `XZ` mode from a Stage-1 OSA field.
#[allow(clippy::too_many_arguments)]
pub fn fresnel_osa_propagate_x_line_general(
    stage1_field: &[Complex64],
    k_s1: usize,
    dx_s1: f64,
    r_osa: f64,
    d_foc: Option<f64>,
    lambda: f64,
    dz: f64,
    x_min: f64,
    x_max: f64,
    nx: usize,
) -> Vec<Complex64> {
    if nx == 0 {
        return Vec::new();
    }
    let prepared = prepare_osa_stage1(stage1_field, k_s1, dx_s1, r_osa, d_foc, lambda);
    fresnel_osa_propagate_x_line_prepared(&prepared, lambda, dz, x_min, x_max, nx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::math::SplitMix64;
    use crate::core::source::{SourceMask, SourceMaskShape};

    #[test]
    fn fft_1d_and_2d_roundtrip_and_parseval() {
        let mut rng = SplitMix64::new(12345);
        let n = 64usize;
        let orig: Vec<Complex64> = (0..n)
            .map(|_| Complex64::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect();
        let energy_in: f64 = orig.iter().map(|c| c.norm_sqr()).sum();

        let mut buf = orig.clone();
        fft_1d_inplace(&mut buf, false);
        let energy_freq: f64 = buf.iter().map(|c| c.norm_sqr()).sum::<f64>() / (n as f64);
        assert!((energy_in - energy_freq).abs() < 1e-11);

        fft_1d_inplace(&mut buf, true);
        let max_err = orig
            .iter()
            .zip(buf.iter())
            .map(|(&a, &b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-12, "1D FFT roundtrip err={max_err}");

        let w = 32usize;
        let h = 16usize;
        let orig2d: Vec<Complex64> = (0..w * h)
            .map(|_| Complex64::new(rng.next_f64() - 0.5, rng.next_f64() - 0.5))
            .collect();
        let mut buf2d = orig2d.clone();
        fft_2d_inplace(&mut buf2d, w, h, false);
        fft_2d_inplace(&mut buf2d, w, h, true);
        let max_err2d = orig2d
            .iter()
            .zip(buf2d.iter())
            .map(|(&a, &b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        assert!(max_err2d < 1e-12, "2D FFT roundtrip err={max_err2d}");
    }

    #[test]
    fn band_limited_asm_matches_cpu_rect_and_ideal_square() {
        let lambda = 550e-9;
        let f0 = 0.1;
        let z = 0.2; // 2f -> 1:1 imaging
        let lens = Lens::ideal_lens(6e-3, f0, lambda);
        let mask = SourceMask {
            shape: SourceMaskShape::Square { width: 2e-3 },
            z_src: 0.0,
        }
        .prepare(lambda, lens.radius);
        let source = Source::plane_on_axis(1.0);

        let n_fft = 512usize;
        let half_l = 4e-3;
        let aperture =
            build_aperture_grid_2d(&lens, lambda, &source, Some(&mask), n_fft, half_l, 0.0);
        let spec = compute_asm_spectrum(&aperture, n_fft);
        let field = propagate_asm_from_spectrum(&spec, n_fft, half_l, lambda, z);

        let grid = Grid2D {
            x_min: -3.5e-3,
            x_max: 3.5e-3,
            y_min: -3.5e-3,
            y_max: 3.5e-3,
            nx: 33,
            ny: 33,
        };
        let (_, intensity) = resample_asm_field_to_grid(&field, n_fft, half_l, &grid);

        let mut inside_sum = 0.0;
        let mut inside_cnt = 0usize;
        let mut outside_far_sum = 0.0;
        let mut outside_far_cnt = 0usize;
        for iy in 0..grid.ny {
            let y = grid.y_at(iy);
            for ix in 0..grid.nx {
                let x = grid.x_at(ix);
                let val = intensity[iy * grid.nx + ix];
                if x.abs() < 0.75e-3 && y.abs() < 0.75e-3 {
                    inside_sum += val;
                    inside_cnt += 1;
                } else if x.abs() > 2.0e-3 && y.abs() > 2.0e-3 {
                    outside_far_sum += val;
                    outside_far_cnt += 1;
                }
            }
        }
        let inside_mean = inside_sum / (inside_cnt as f64);
        let outside_far_mean = outside_far_sum / (outside_far_cnt as f64);
        assert!(inside_mean > 0.5);
        assert!(
            outside_far_mean < 1e-4 * inside_mean,
            "ASM background halo too high: inside={inside_mean}, far={outside_far_mean}"
        );
    }

    #[test]
    fn backward_fresnel_osa_preserves_sign_and_zero_dz_is_finite() {
        let r_osa = 1e-3;
        let lambda = 550e-9;
        let (k_s1, dx_s1, _grid) = select_osa_stage1_grid(r_osa, false);
        let mut stage1 = vec![Complex64::ZERO; k_s1 * k_s1];
        // Place an off-axis spot at x > 0 (right side of OSA)
        let iy_c = k_s1 / 2;
        let ix_right = (k_s1 * 3) / 4;
        for dy in -2_isize..=2 {
            for dx in -2_isize..=2 {
                let yy = (iy_c as isize + dy) as usize;
                let xx = (ix_right as isize + dx) as usize;
                stage1[yy * k_s1 + xx] = Complex64::ONE;
            }
        }
        let out_grid = Grid2D {
            x_min: -1.5e-3,
            x_max: 1.5e-3,
            y_min: -1.5e-3,
            y_max: 1.5e-3,
            nx: 33,
            ny: 33,
        };
        let (back_f, back_i, _) = fresnel_osa_propagate_xy_general(
            &stage1,
            k_s1,
            dx_s1,
            r_osa,
            None,
            lambda,
            -0.01,
            &out_grid,
            false,
        );
        assert!(back_f.iter().all(|c| c.re.is_finite() && c.im.is_finite()));
        let mut right_sum = 0.0;
        let mut left_sum = 0.0;
        for iy in 0..out_grid.ny {
            for ix in 0..out_grid.nx {
                let x = out_grid.x_at(ix);
                let v = back_i[iy * out_grid.nx + ix];
                if x > 0.1e-3 {
                    right_sum += v;
                } else if x < -0.1e-3 {
                    left_sum += v;
                }
            }
        }
        assert!(
            right_sum > left_sum * 2.0,
            "Backward Fresnel OSA inverted x: right={right_sum}, left={left_sum}"
        );

        let zero_line = fresnel_osa_propagate_x_line_general(
            &stage1,
            k_s1,
            dx_s1,
            r_osa,
            None,
            lambda,
            0.0,
            -1e-3,
            1e-3,
            33,
        );
        assert!(zero_line.iter().all(|c| c.re.is_finite() && c.im.is_finite()));
    }
}
