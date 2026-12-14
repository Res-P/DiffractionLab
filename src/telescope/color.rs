use egui::{Color32, ColorImage};
use rayon::prelude::*;

/// Standard CIE 1931 2-degree color matching functions `(x_bar, y_bar, z_bar)`
/// from 380 nm to 780 nm in 5 nm steps (81 entries).
const CIE1931_2DEG: [[f64; 3]; 81] = [
    [0.001368, 0.000039, 0.006450], // 380
    [0.002236, 0.000064, 0.010550], // 385
    [0.004243, 0.000120, 0.020050], // 390
    [0.007650, 0.000217, 0.036210], // 395
    [0.014310, 0.000396, 0.067850], // 400
    [0.023190, 0.000640, 0.110200], // 405
    [0.043510, 0.001210, 0.207400], // 410
    [0.077630, 0.002180, 0.371300], // 415
    [0.134380, 0.004000, 0.645600], // 420
    [0.214770, 0.007300, 1.039050], // 425
    [0.283900, 0.011600, 1.385600], // 430
    [0.328500, 0.016840, 1.622960], // 435
    [0.348280, 0.023000, 1.747060], // 440
    [0.348060, 0.029800, 1.782600], // 445
    [0.336200, 0.038000, 1.772110], // 450
    [0.318700, 0.048000, 1.744100], // 455
    [0.290800, 0.060000, 1.669200], // 460
    [0.251100, 0.073900, 1.528100], // 465
    [0.195360, 0.090980, 1.287640], // 470
    [0.142100, 0.112600, 1.041900], // 475
    [0.095640, 0.139020, 0.812950], // 480
    [0.057950, 0.169300, 0.616200], // 485
    [0.032010, 0.208020, 0.465180], // 490
    [0.014700, 0.258600, 0.353300], // 495
    [0.004900, 0.323000, 0.272000], // 500
    [0.002400, 0.407300, 0.212300], // 505
    [0.009300, 0.503000, 0.158200], // 510
    [0.029100, 0.608200, 0.111700], // 515
    [0.063270, 0.710000, 0.078250], // 520
    [0.109600, 0.793200, 0.057250], // 525
    [0.165500, 0.862000, 0.042160], // 530
    [0.225750, 0.914850, 0.029840], // 535
    [0.290400, 0.954000, 0.020300], // 540
    [0.359700, 0.980300, 0.013400], // 545
    [0.433450, 0.994950, 0.008750], // 550
    [0.512050, 1.000000, 0.005750], // 555
    [0.594500, 0.995000, 0.003900], // 560
    [0.678400, 0.978600, 0.002750], // 565
    [0.762100, 0.952000, 0.002100], // 570
    [0.842500, 0.915400, 0.001800], // 575
    [0.916300, 0.870000, 0.001650], // 580
    [0.978600, 0.816300, 0.001400], // 585
    [1.026300, 0.757000, 0.001100], // 590
    [1.056700, 0.694900, 0.001000], // 595
    [1.062200, 0.631000, 0.000800], // 600
    [1.045600, 0.566800, 0.000600], // 605
    [1.002600, 0.503000, 0.000340], // 610
    [0.938400, 0.441200, 0.000240], // 615
    [0.854450, 0.381000, 0.000190], // 620
    [0.751400, 0.321000, 0.000100], // 625
    [0.642400, 0.265000, 0.000050], // 630
    [0.541900, 0.217000, 0.000030], // 635
    [0.447900, 0.175000, 0.000020], // 640
    [0.360800, 0.138200, 0.000010], // 645
    [0.283500, 0.107000, 0.000000], // 650
    [0.218700, 0.081600, 0.000000], // 655
    [0.164900, 0.061000, 0.000000], // 660
    [0.121200, 0.044580, 0.000000], // 665
    [0.087400, 0.032000, 0.000000], // 670
    [0.063600, 0.023200, 0.000000], // 675
    [0.046770, 0.017000, 0.000000], // 680
    [0.032900, 0.011920, 0.000000], // 685
    [0.022700, 0.008210, 0.000000], // 690
    [0.015840, 0.005723, 0.000000], // 695
    [0.011359, 0.004102, 0.000000], // 700
    [0.008111, 0.002929, 0.000000], // 705
    [0.005790, 0.002091, 0.000000], // 710
    [0.004109, 0.001484, 0.000000], // 715
    [0.002899, 0.001047, 0.000000], // 720
    [0.002049, 0.000740, 0.000000], // 725
    [0.001440, 0.000520, 0.000000], // 730
    [0.001000, 0.000361, 0.000000], // 735
    [0.000690, 0.000249, 0.000000], // 740
    [0.000476, 0.000172, 0.000000], // 745
    [0.000332, 0.000120, 0.000000], // 750
    [0.000235, 0.000085, 0.000000], // 755
    [0.000166, 0.000060, 0.000000], // 760
    [0.000117, 0.000042, 0.000000], // 765
    [0.000083, 0.000030, 0.000000], // 770
    [0.000059, 0.000021, 0.000000], // 775
    [0.000042, 0.000015, 0.000000], // 780
];

/// Linearly interpolate CIE 1931 2-degree `(x_bar, y_bar, z_bar)` at `lambda_nm`.
#[inline]
pub fn cie1931_xyz(lambda_nm: f64) -> [f64; 3] {
    if !(380.0..=780.0).contains(&lambda_nm) {
        return [0.0, 0.0, 0.0];
    }
    let pos = (lambda_nm - 380.0) / 5.0;
    let idx = (pos.floor() as usize).min(79);
    let t = (pos - (idx as f64)).clamp(0.0, 1.0);
    let a = CIE1931_2DEG[idx];
    let b = CIE1931_2DEG[idx + 1];
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
    ]
}

/// Spectral XYZ weights for rendering: exact CIE 1931 inside `[380, 780] nm`,
/// and false-color sRGB->XYZ outside (for EUV / X-ray `10..380 nm` and IR `> 780 nm`).
#[inline]
pub fn display_spectral_xyz(lambda_nm: f64) -> [f64; 3] {
    if (380.0..=780.0).contains(&lambda_nm) {
        return cie1931_xyz(lambda_nm);
    }
    let [r, g, b] = crate::ui::colormap::wavelength_to_rgb(lambda_nm);
    let (r, g, b) = (r as f64, g as f64, b as f64);
    [
        0.4124 * r + 0.3576 * g + 0.1805 * b,
        0.2126 * r + 0.7152 * g + 0.0722 * b,
        0.0193 * r + 0.1192 * g + 0.9505 * b,
    ]
}

/// Convert CIE 1931 XYZ to linear sRGB using IEC 61966-2-1 (D65 white point).
#[inline]
pub fn xyz_to_linear_srgb(xyz: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = xyz;
    [
        3.2406 * x - 1.5372 * y - 0.4986 * z,
        -0.9689 * x + 1.8758 * y + 0.0415 * z,
        0.0557 * x - 0.2040 * y + 1.0570 * z,
    ]
}

/// Planck black-body spectral radiance `B(lambda, T)` in relative units (`lambda` in meters).
#[inline]
pub fn planck_radiance(lambda_m: f64, temp_k: f64) -> f64 {
    if !lambda_m.is_finite() || !temp_k.is_finite() || lambda_m <= 0.0 || temp_k <= 0.0 {
        return 0.0;
    }
    const H_C_OVER_K: f64 = 0.014_387_768_77; // h*c / k_B in m*K
    let x = H_C_OVER_K / (lambda_m * temp_k);
    if x > 700.0 {
        return 0.0;
    }
    let l5 = lambda_m.powi(5);
    1.0 / (l5 * x.exp_m1())
}

/// Standard CIE D65 relative spectral power distribution from 380 nm to 780 nm (5 nm steps).
const CIE_D65_SPD: [f64; 81] = [
    49.9755, 52.3118, 54.6482, 68.7015, 82.7549, 87.1204, 91.4860, 92.4589, 93.4318, 90.0570,
    86.6823, 95.7736, 104.865, 110.936, 117.008, 117.410, 117.812, 116.336, 114.861, 115.392,
    115.923, 112.367, 108.811, 109.082, 109.354, 108.578, 107.802, 106.296, 104.790, 106.239,
    107.689, 106.047, 104.405, 104.225, 104.046, 102.023, 100.000, 98.1671, 96.3342, 96.0611,
    95.7880, 92.2368, 88.6856, 89.3459, 90.0062, 89.8026, 89.5991, 88.6489, 87.6987, 85.4936,
    83.2886, 83.4939, 83.6992, 81.8630, 80.0268, 80.1207, 80.2146, 81.2462, 82.2778, 80.2810,
    78.2842, 74.0027, 69.7213, 70.6652, 71.6091, 72.9790, 74.3490, 67.9765, 61.6040, 65.7448,
    69.8856, 72.4863, 75.0870, 69.3398, 63.5927, 55.0054, 46.4182, 56.6118, 66.8054, 65.0941,
    63.3828,
];

/// Standard CIE D65 daylight spectrum normalized to 1.0 at 560 nm, so white albedo `(1,1,1)`
/// maps to neutral D65 white in sRGB.
pub fn solar_spectrum(lambda_nm: f64) -> f64 {
    if !(380.0..=780.0).contains(&lambda_nm) {
        return 0.0;
    }
    let pos = (lambda_nm - 380.0) / 5.0;
    let idx = (pos.floor() as usize).min(79);
    let t = (pos - (idx as f64)).clamp(0.0, 1.0);
    (CIE_D65_SPD[idx] * (1.0 - t) + CIE_D65_SPD[idx + 1] * t) / 100.0
}

static SRGB_U8_TO_LINEAR_LUT: std::sync::LazyLock<[f64; 256]> =
    std::sync::LazyLock::new(|| {
        std::array::from_fn(|c| {
            let s = (c as f64) / 255.0;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        })
    });

/// Inverse sRGB gamma (u8 -> linear `[0, 1]`).
#[inline]
pub fn srgb_u8_to_linear(c: u8) -> f64 {
    SRGB_U8_TO_LINEAR_LUT[c as usize]
}

/// Forward sRGB gamma (`[0, 1]` -> u8).
#[inline]
pub fn linear_to_srgb_u8(c: f64) -> u8 {
    let clamped = c.clamp(0.0, 1.0);
    let s = if clamped <= 0.0031308 {
        12.92 * clamped
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Smooth normalized spectral reflectance basis curves `(b_R, b_G, b_B)` at `lambda_nm`,
/// calibrated so `b_R + b_G + b_B == 1.0` at every wavelength (white `(1,1,1)` -> flat unit albedo).
#[inline]
pub fn rgb_basis(lambda_nm: f64) -> [f64; 3] {
    if !(380.0..=780.0).contains(&lambda_nm) {
        return [0.2126, 0.7152, 0.0722];
    }
    let g_r = (-0.5 * ((lambda_nm - 615.0) / 42.0).powi(2)).exp();
    let g_g = (-0.5 * ((lambda_nm - 540.0) / 38.0).powi(2)).exp();
    let g_b = (-0.5 * ((lambda_nm - 455.0) / 38.0).powi(2)).exp();
    let sum = (g_r + g_g + g_b).max(1e-12);
    [g_r / sum, g_g / sum, g_b / sum]
}

/// Reconstruct spectral albedo from linear RGB at `lambda_nm`.
#[inline]
pub fn rgb_to_albedo(r_lin: f64, g_lin: f64, b_lin: f64, lambda_nm: f64) -> f64 {
    let [br, bg, bb] = rgb_basis(lambda_nm);
    r_lin * br + g_lin * bg + b_lin * bb
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ToneMappingMode {
    Linear,
    Reinhard,
    Asinh { alpha: f64 },
}

#[inline]
fn apply_tonemap_channel(v: f64, exposure: f64, mode: ToneMappingMode) -> f64 {
    if v.is_nan() {
        return 0.0;
    }
    let e = (v.max(0.0)) * exposure;
    if !e.is_finite() {
        return 1.0;
    }
    match mode {
        ToneMappingMode::Linear => e.clamp(0.0, 1.0),
        ToneMappingMode::Reinhard => e / (1.0 + e),
        ToneMappingMode::Asinh { alpha } => {
            let a = alpha.max(0.1);
            (a * e).asinh() / a.asinh()
        }
    }
}

/// Convert an HDR CIE 1931 XYZ buffer to an `egui::ColorImage` (with Y flip, exposure,
/// tonemapping, sRGB gamma, and optional circular eyepiece field-stop mask).
pub fn hdr_xyz_to_color_image(
    width: usize,
    height: usize,
    xyz: &[[f64; 3]],
    exposure: f64,
    tonemap: ToneMappingMode,
    eyepiece_circle_radius_norm: Option<f32>,
) -> ColorImage {
    if width == 0 || height == 0 || xyz.len() < width * height {
        return ColorImage::filled([1, 1], Color32::BLACK);
    }
    let mut pixels = vec![Color32::BLACK; width * height];
    let w_f = width.max(1) as f32;
    let h_f = height.max(1) as f32;

    pixels
        .par_chunks_mut(width)
        .enumerate()
        .for_each(|(row_screen, out_row)| {
            // Screen row 0 is top -> physical row (height - 1)
            let iy = height - 1 - row_screen;
            let ny = if let Some(r_norm) = eyepiece_circle_radius_norm {
                let y_n = ((row_screen as f32 + 0.5) / h_f) * 2.0 - 1.0;
                Some((y_n, r_norm))
            } else {
                None
            };

            for (ix, out_px) in out_row.iter_mut().enumerate() {
                let mut vignette = 1.0_f64;
                if let Some((y_n, r_norm)) = ny {
                    let x_n = ((ix as f32 + 0.5) / w_f) * 2.0 - 1.0;
                    let dist = x_n.hypot(y_n);
                    if dist > r_norm {
                        *out_px = Color32::from_rgb(6, 7, 10);
                        continue;
                    }
                    let edge = (r_norm - dist) / (0.015_f32.max(1e-4));
                    vignette = (edge as f64).clamp(0.0, 1.0);
                }

                let rgb_lin = xyz_to_linear_srgb(xyz[iy * width + ix]);
                let r = linear_to_srgb_u8(
                    apply_tonemap_channel(rgb_lin[0], exposure, tonemap) * vignette,
                );
                let g = linear_to_srgb_u8(
                    apply_tonemap_channel(rgb_lin[1], exposure, tonemap) * vignette,
                );
                let b = linear_to_srgb_u8(
                    apply_tonemap_channel(rgb_lin[2], exposure, tonemap) * vignette,
                );
                *out_px = Color32::from_rgb(r, g, b);
            }
        });

    ColorImage::new([width, height], pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cie1931_white_spectrum_gives_neutral_srgb() {
        // Equal-energy / D65-calibrated white spectrum across 400..=700 nm
        let mut xyz = [0.0_f64; 3];
        let k_count = 61usize;
        let dl = 300.0 / ((k_count - 1) as f64);
        for i in 0..k_count {
            let lam = 400.0 + (i as f64) * dl;
            let spd = solar_spectrum(lam);
            let cmf = cie1931_xyz(lam);
            xyz[0] += spd * cmf[0] * dl;
            xyz[1] += spd * cmf[1] * dl;
            xyz[2] += spd * cmf[2] * dl;
        }
        let rgb = xyz_to_linear_srgb(xyz);
        let max_c = rgb[0].max(rgb[1]).max(rgb[2]).max(1e-12);
        let r_n = rgb[0] / max_c;
        let g_n = rgb[1] / max_c;
        let b_n = rgb[2] / max_c;
        assert!(
            (r_n - g_n).abs() < 0.04 && (b_n - g_n).abs() < 0.04,
            "White spectrum not neutral in linear sRGB: R={r_n:.4}, G={g_n:.4}, B={b_n:.4}"
        );
    }

    #[test]
    fn hdr_xyz_guards_zero_size_and_infinity() {
        let empty_img = hdr_xyz_to_color_image(0, 0, &[], 1.0, ToneMappingMode::Reinhard, None);
        assert_eq!(empty_img.resolution(), [1, 1]);

        let inf_xyz = vec![[0.95047e307, 1.0e307, 1.08883e307]; 4];
        let inf_img = hdr_xyz_to_color_image(2, 2, &inf_xyz, 1e10, ToneMappingMode::Reinhard, None);
        assert_eq!(inf_img.pixels()[0], Color32::WHITE);
    }
}
