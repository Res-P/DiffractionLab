pub mod color;
pub mod objects;
pub mod psf_cache;

use rayon::prelude::*;

use crate::core::Complex64;
use crate::core::fft::fft_2d_inplace;

use self::color::{display_spectral_xyz, planck_radiance};
use self::objects::{RgbImageData, StarSpec, sample_object_spectral_layer};
use self::psf_cache::{L3PsfCache, L3PsfEntry, TelescopeFilter, sample_1d_psf_linear};

/// Convolve an owned `n_fft × n_fft` zero-padded spectral object layer in place with `OTF`,
/// returning the `n_obj × n_obj` non-negative spatial intensity slice without cloning the input.
pub fn convolve_with_otf_inplace(
    mut spec: Vec<Complex64>,
    otf: &[Complex64],
    n_fft: usize,
    n_obj: usize,
) -> Vec<f64> {
    assert_eq!(spec.len(), n_fft * n_fft);
    assert_eq!(otf.len(), n_fft * n_fft);

    fft_2d_inplace(&mut spec, n_fft, n_fft, false);
    for (s, &h) in spec.iter_mut().zip(otf.iter()) {
        *s *= h;
    }
    fft_2d_inplace(&mut spec, n_fft, n_fft, true);

    let mut out = vec![0.0_f64; n_obj * n_obj];
    for iy in 0..n_obj {
        let row_src = &spec[iy * n_fft..iy * n_fft + n_obj];
        let row_dst = &mut out[iy * n_obj..(iy + 1) * n_obj];
        for (dst, &src) in row_dst.iter_mut().zip(row_src.iter()) {
            *dst = src.re.max(0.0);
        }
    }
    out
}

/// Convolve an `n_fft × n_fft` zero-padded spectral object layer with a precomputed `OTF`,
/// returning the `n_obj × n_obj` non-negative spatial intensity slice.
pub fn convolve_with_otf(
    obj_padded: &[Complex64],
    otf: &[Complex64],
    n_fft: usize,
    n_obj: usize,
) -> Vec<f64> {
    convolve_with_otf_inplace(obj_padded.to_vec(), otf, n_fft, n_obj)
}

/// Render an extended RGB object (planet, Moon, disk, resolution target, custom image)
/// into an `n_obj × n_obj` CIE 1931 XYZ HDR buffer using the L3 OTF cache.
pub fn render_extended_scene_xyz<F>(
    cache: &L3PsfCache,
    obj_rgb: &RgbImageData,
    obj_theta_rad: f64,
    illuminant_fn: F,
    filter: TelescopeFilter,
) -> Vec<[f64; 3]>
where
    F: Fn(f64) -> f64 + Sync,
{
    let n_obj = cache.n_obj;
    let n_fft = cache.n_fft;
    let obj_phys_diam = cache.z_focus * obj_theta_rad;
    let obj_diameter_px = obj_phys_diam / cache.dx_grid.max(1e-12);

    // Normalize illuminant photopic weight so overall brightness stays consistent across grids
    let total_photopic: f64 = cache
        .entries
        .iter()
        .map(|e| {
            let l_nm = e.lambda_m * 1e9;
            let ill = if (380.0..=780.0).contains(&l_nm) {
                illuminant_fn(l_nm)
            } else {
                illuminant_fn(l_nm).max(1.0)
            };
            ill * display_spectral_xyz(l_nm)[1] * e.delta_lambda_nm
        })
        .sum::<f64>()
        .max(1e-12);
    let norm = 1.0 / total_photopic;

    let active_entries: Vec<&L3PsfEntry> = cache
        .entries
        .iter()
        .filter(|e| filter.transmittance(e.lambda_m * 1e9) > 0.0)
        .collect();
    if active_entries.is_empty() {
        return vec![[0.0_f64; 3]; n_obj * n_obj];
    }

    active_entries
        .par_iter()
        .fold(
            || vec![[0.0_f64; 3]; n_obj * n_obj],
            |mut acc, entry| {
                let l_nm = entry.lambda_m * 1e9;
                let t_filt = filter.transmittance(l_nm);
                let ill = if (380.0..=780.0).contains(&l_nm) {
                    illuminant_fn(l_nm)
                } else {
                    illuminant_fn(l_nm).max(1.0)
                };
                let padded = sample_object_spectral_layer(
                    obj_rgb,
                    n_obj,
                    n_fft,
                    obj_diameter_px,
                    l_nm,
                    ill,
                    t_filt,
                );
                let conv = convolve_with_otf_inplace(padded, &entry.otf, n_fft, n_obj);
                let cmf = display_spectral_xyz(l_nm);
                let w = entry.delta_lambda_nm * norm;
                let wx = cmf[0] * w;
                let wy = cmf[1] * w;
                let wz = cmf[2] * w;
                for (dst, val) in acc.iter_mut().zip(conv) {
                    dst[0] += val * wx;
                    dst[1] += val * wy;
                    dst[2] += val * wz;
                }
                acc
            },
        )
        .reduce(
            || vec![[0.0_f64; 3]; n_obj * n_obj],
            |mut a, b| {
                for (dst, src) in a.iter_mut().zip(b.iter()) {
                    dst[0] += src[0];
                    dst[1] += src[1];
                    dst[2] += src[2];
                }
                a
            },
        )
}

#[inline]
fn sample_entry_psf(entry: &L3PsfEntry, dx_m: f64, dy_m: f64) -> f64 {
    if let Some((prof, rho_max)) = &entry.psf_1d {
        return sample_1d_psf_linear(prof, *rho_max, dx_m.hypot(dy_m));
    }
    if let Some((psf_2d, n_psf, dx_psf)) = &entry.psf_2d {
        if *n_psf == 0 || *dx_psf <= 0.0 || !dx_psf.is_finite() || psf_2d.len() < (*n_psf) * (*n_psf) {
            return 0.0;
        }
        let half_px = (*n_psf / 2) as f64;
        let fx = dx_m / (*dx_psf) + half_px;
        let fy = dy_m / (*dx_psf) + half_px;
        let max_i = (*n_psf - 1) as f64;
        if fx < 0.0 || fx > max_i || fy < 0.0 || fy > max_i {
            return 0.0;
        }
        let x0 = (fx.floor() as usize).min(*n_psf - 1);
        let y0 = (fy.floor() as usize).min(*n_psf - 1);
        let x1 = (x0 + 1).min(*n_psf - 1);
        let y1 = (y0 + 1).min(*n_psf - 1);
        let tx = fx - (x0 as f64);
        let ty = fy - (y0 as f64);
        let c00 = psf_2d[y0 * (*n_psf) + x0];
        let c10 = psf_2d[y0 * (*n_psf) + x1];
        let c01 = psf_2d[y1 * (*n_psf) + x0];
        let c11 = psf_2d[y1 * (*n_psf) + x1];
        let top = c00 * (1.0 - tx) + c10 * tx;
        let bot = c01 * (1.0 - tx) + c11 * tx;
        return top * (1.0 - ty) + bot * ty;
    }
    0.0
}

/// Render single or multiple stars into an arbitrary-zoom angular viewport (`width × height`)
/// by directly summing shifted L3 PSFs weighted by Planck black-body spectra and magnitudes.
#[allow(clippy::too_many_arguments)]
pub fn render_stars_xyz(
    cache: &L3PsfCache,
    stars: &[StarSpec],
    filter: TelescopeFilter,
    width: usize,
    height: usize,
    theta_x_min: f64,
    theta_x_max: f64,
    theta_y_min: f64,
    theta_y_max: f64,
) -> Vec<[f64; 3]> {
    let mut xyz = vec![[0.0_f64; 3]; width * height];
    if stars.is_empty() || cache.entries.is_empty() || width == 0 || height == 0 {
        return xyz;
    }

    // Normalize each star's Planck spectrum so a 6504 K star of magnitude 0 has unit photopic sum
    let star_weights: Vec<Vec<f64>> = stars
        .iter()
        .map(|st| {
            let flux = 10.0_f64.powf(-0.4 * st.magnitude);
            let mut raw_y = 0.0_f64;
            let raw: Vec<f64> = cache
                .entries
                .iter()
                .map(|e| {
                    let b = planck_radiance(e.lambda_m, st.temp_k);
                    let cmf = display_spectral_xyz(e.lambda_m * 1e9);
                    raw_y += b * cmf[1] * e.delta_lambda_nm;
                    b
                })
                .collect();
            if raw_y > 0.0 {
                let norm = flux / raw_y;
                raw.into_iter().map(|v| v * norm).collect()
            } else {
                let fallback_y: f64 = cache
                    .entries
                    .iter()
                    .map(|e| display_spectral_xyz(e.lambda_m * 1e9)[1] * e.delta_lambda_nm)
                    .sum::<f64>()
                    .max(1e-12);
                let norm = flux / fallback_y;
                vec![norm; cache.entries.len()]
            }
        })
        .collect();

    // Scale relative to peak PSF intensity of the reference wavelength so exposure ~ 1.0 looks good
    let peak_psf = cache
        .entries
        .iter()
        .map(|e| sample_entry_psf(e, 0.0, 0.0))
        .fold(0.0_f64, f64::max)
        .max(1e-18);
    let inv_peak = 1.0 / peak_psf;

    let dtx = if width <= 1 {
        0.0
    } else {
        (theta_x_max - theta_x_min) / ((width - 1) as f64)
    };
    let dty = if height <= 1 {
        0.0
    } else {
        (theta_y_max - theta_y_min) / ((height - 1) as f64)
    };

    struct ActiveStarLayer<'a> {
        entry: &'a L3PsfEntry,
        z_k: f64,
        star_weights_xyz: Vec<(f64, f64, [f64; 3])>,
    }

    let active_layers: Vec<ActiveStarLayer<'_>> = cache
        .entries
        .iter()
        .enumerate()
        .filter_map(|(k_idx, entry)| {
            let l_nm = entry.lambda_m * 1e9;
            let t_filt = filter.transmittance(l_nm);
            if t_filt <= 0.0 {
                return None;
            }
            let z_k = entry.z_plane;
            let cmf = display_spectral_xyz(l_nm);
            let dl = entry.delta_lambda_nm;
            let star_weights_xyz = stars
                .iter()
                .enumerate()
                .map(|(s_idx, st)| {
                    let sx = -z_k * st.theta_x_rad;
                    let sy = -z_k * st.theta_y_rad;
                    let w = star_weights[s_idx][k_idx] * t_filt * dl * inv_peak;
                    (sx, sy, [cmf[0] * w, cmf[1] * w, cmf[2] * w])
                })
                .collect();
            Some(ActiveStarLayer {
                entry,
                z_k,
                star_weights_xyz,
            })
        })
        .collect();

    xyz.par_chunks_mut(width)
        .enumerate()
        .for_each(|(iy, row)| {
            let ty = theta_y_min + (iy as f64) * dty;
            for (ix, cell) in row.iter_mut().enumerate() {
                let tx = theta_x_min + (ix as f64) * dtx;
                let mut acc = [0.0_f64; 3];

                for layer in &active_layers {
                    let px = -layer.z_k * tx;
                    let py = -layer.z_k * ty;
                    for &(sx, sy, w_xyz) in &layer.star_weights_xyz {
                        let psf_val = sample_entry_psf(layer.entry, px - sx, py - sy);
                        acc[0] += w_xyz[0] * psf_val;
                        acc[1] += w_xyz[1] * psf_val;
                        acc[2] += w_xyz[2] * psf_val;
                    }
                }
                *cell = acc;
            }
        });

    xyz
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::lens::Lens;
    use crate::gpu::GpuDiffractionEngine;
    use crate::telescope::psf_cache::{L3BuildJob, TelescopeOsaConfig, WavelengthGridMode};

    #[test]
    fn test_psf_delta_convolution_returns_psf_and_conserves_energy() {
        let n_obj = 32usize;
        let n_psf = 32usize;
        let n_fft = (n_obj + n_psf - 1).next_power_of_two();
        let half = n_psf / 2;

        // Build a synthetic normalized PSF (Gaussian)
        let mut psf = vec![0.0_f64; n_psf * n_psf];
        let mut psf_sum = 0.0_f64;
        for iy in 0..n_psf {
            let dy = (iy as f64) - (half as f64);
            for ix in 0..n_psf {
                let dx = (ix as f64) - (half as f64);
                let v = (-0.5 * (dx * dx + dy * dy) / 4.0).exp();
                psf[iy * n_psf + ix] = v;
                psf_sum += v;
            }
        }
        for v in psf.iter_mut() {
            *v /= psf_sum;
        }

        // Wrap PSF into n_fft x n_fft and compute OTF
        let mut wrapped = vec![Complex64::ZERO; n_fft * n_fft];
        for ky in 0..n_psf {
            let wy = ((ky as isize) - (half as isize)).rem_euclid(n_fft as isize) as usize;
            for kx in 0..n_psf {
                let wx = ((kx as isize) - (half as isize)).rem_euclid(n_fft as isize) as usize;
                wrapped[wy * n_fft + wx] = Complex64::new(psf[ky * n_psf + kx], 0.0);
            }
        }
        fft_2d_inplace(&mut wrapped, n_fft, n_fft, false);

        // Delta function at center (half, half) inside n_obj x n_obj
        let mut delta = vec![Complex64::ZERO; n_fft * n_fft];
        delta[half * n_fft + half] = Complex64::ONE;

        let conv = convolve_with_otf(&delta, &wrapped, n_fft, n_obj);
        let conv_sum: f64 = conv.iter().sum();
        assert!(
            (conv_sum - 1.0).abs() < 1e-11,
            "Energy not conserved in delta*PSF convolution: sum={conv_sum}"
        );

        let max_diff = conv
            .iter()
            .zip(psf.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-12,
            "Delta*PSF convolution did not return PSF: max_diff={max_diff}"
        );
    }

    #[test]
    fn test_double_star_rayleigh_resolution() {
        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let lambda = 550e-9;
        let d = 0.02; // 20 mm ideal lens
        let f0 = 0.2; // 200 mm
        let lens = Lens::ideal_lens(d, f0, lambda);
        let rayleigh_rad = 1.22 * lambda / d;
        let dx_grid = 0.25 * lambda * f0 / d;

        let job = L3BuildJob::new(
            1,
            lens,
            f0,
            dx_grid,
            128,
            128,
            1.0,
            TelescopeOsaConfig::default(),
            WavelengthGridMode::Narrowband,
            TelescopeFilter::Custom {
                center_nm: 550.0,
                fwhm_nm: 1.0,
            },
            false,
            false,
        );
        let cache = job.build_all(&engine).expect("L3 build");

        // 1) At Rayleigh limit (>= 1.22 lambda / D): central dip < 0.85 * peak
        let half_sep = 0.5 * rayleigh_rad;
        let stars_resolved = [
            StarSpec {
                theta_x_rad: -half_sep,
                theta_y_rad: 0.0,
                magnitude: 0.0,
                temp_k: 6504.0,
            },
            StarSpec {
                theta_x_rad: half_sep,
                theta_y_rad: 0.0,
                magnitude: 0.0,
                temp_k: 6504.0,
            },
        ];
        let xyz_res = render_stars_xyz(
            &cache,
            &stars_resolved,
            TelescopeFilter::Broadband,
            101,
            1,
            -1.5 * rayleigh_rad,
            1.5 * rayleigh_rad,
            0.0,
            0.0,
        );
        let mid_y = xyz_res[50][1];
        let max_y = xyz_res.iter().map(|c| c[1]).fold(0.0_f64, f64::max);
        assert!(
            mid_y < 0.85 * max_y,
            "Double star not resolved at Rayleigh limit: mid={mid_y:.4}, max={max_y:.4}"
        );

        // 2) Well below Rayleigh limit (0.5 * 1.22 lambda / D): single merged peak
        let half_close = 0.25 * rayleigh_rad;
        let stars_unresolved = [
            StarSpec {
                theta_x_rad: -half_close,
                theta_y_rad: 0.0,
                magnitude: 0.0,
                temp_k: 6504.0,
            },
            StarSpec {
                theta_x_rad: half_close,
                theta_y_rad: 0.0,
                magnitude: 0.0,
                temp_k: 6504.0,
            },
        ];
        let xyz_unres = render_stars_xyz(
            &cache,
            &stars_unresolved,
            TelescopeFilter::Broadband,
            101,
            1,
            -1.5 * rayleigh_rad,
            1.5 * rayleigh_rad,
            0.0,
            0.0,
        );
        let mid_u = xyz_unres[50][1];
        let max_u = xyz_unres.iter().map(|c| c[1]).fold(0.0_f64, f64::max);
        assert!(
            mid_u > 0.99 * max_u,
            "Double star should be unresolved at 0.5*Rayleigh: mid={mid_u:.4}, max={max_u:.4}"
        );
    }

    #[test]
    fn test_zero_delta_lambda_and_euv_render() {
        use crate::telescope::objects::generate_bright_disk;
        use crate::telescope::psf_cache::build_wavelength_grid;

        let f_zero = TelescopeFilter::Custom {
            center_nm: 13.5,
            fwhm_nm: 0.0,
        };
        let grid = build_wavelength_grid(WavelengthGridMode::Quality, 13.5, f_zero);
        assert_eq!(grid.len(), 1);
        assert!((grid[0].0 - 13.5e-9).abs() < 1e-18);
        assert_eq!(f_zero.transmittance(13.5), 1.0);

        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let lens = Lens::ideal_lens(0.02, 0.2, 13.5e-9);
        let dx_grid = 0.25 * 13.5e-9 * 0.2 / 0.02;
        let job = L3BuildJob::new(
            2,
            lens,
            0.2,
            dx_grid,
            64,
            64,
            1.0,
            TelescopeOsaConfig::default(),
            WavelengthGridMode::Quality,
            f_zero,
            false,
            false,
        );
        let cache = job.build_all(&engine).expect("EUV L3 build");
        let disk = generate_bright_disk(64);
        let xyz = render_extended_scene_xyz(
            &cache,
            &disk,
            2.0 * (180.0 * 3600.0 / std::f64::consts::PI) * 1e-6,
            |_| 1.0,
            f_zero,
        );
        let max_y = xyz.iter().map(|c| c[1]).fold(0.0_f64, f64::max);
        assert!(max_y > 0.0, "EUV 13.5 nm render should be non-black");
    }
}
