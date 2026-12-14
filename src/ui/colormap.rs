use std::f64::consts::PI;

use egui::{Color32, ColorImage};
use rayon::prelude::*;

use crate::core::Complex64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayMode {
    Linear,
    Log,
    Phase,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Palette {
    Wavelength,
    Grayscale,
    Inferno,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalizationMode {
    /// Normalize each frame to its current peak intensity `I / I_max`.
    AutoMax,
    /// Absolute eye-like brightness independent of viewport `I_max` (with Reinhard + sRGB curve).
    AbsoluteEye,
}

/// Approximate RGB color for wavelength `lambda_nm` in `[10, 2000]` (false color outside `[380, 750]`).
#[inline]
pub fn wavelength_to_rgb(lambda_nm: f64) -> [f32; 3] {
    if lambda_nm < 50.0 {
        return [0.45, 0.88, 1.0];
    }
    if lambda_nm < 200.0 {
        let t = ((lambda_nm - 50.0) / 150.0) as f32;
        return [
            0.45 + (0.38 - 0.45) * t,
            0.88 + (0.52 - 0.88) * t,
            1.0,
        ];
    }
    if lambda_nm < 380.0 {
        let t = ((lambda_nm - 200.0) / 180.0) as f32;
        return [
            0.38 + (0.55 - 0.38) * t,
            0.52 + (0.25 - 0.52) * t,
            1.0,
        ];
    }
    if lambda_nm > 750.0 {
        return [0.85, 0.18, 0.18];
    }
    let l = lambda_nm.clamp(380.0, 750.0);
    let (r, g, b) = if l < 440.0 {
        (-(l - 440.0) / 60.0, 0.0, 1.0)
    } else if l < 490.0 {
        (0.0, (l - 440.0) / 50.0, 1.0)
    } else if l < 510.0 {
        (0.0, 1.0, -(l - 510.0) / 20.0)
    } else if l < 580.0 {
        ((l - 510.0) / 70.0, 1.0, 0.0)
    } else if l < 645.0 {
        (1.0, -(l - 645.0) / 65.0, 0.0)
    } else {
        (1.0, 0.0, 0.0)
    };

    let factor = if l < 420.0 {
        0.3 + 0.7 * (l - 380.0) / 40.0
    } else if l > 700.0 {
        0.3 + 0.7 * (750.0 - l) / 50.0
    } else {
        1.0
    };

    [(r * factor) as f32, (g * factor) as f32, (b * factor) as f32]
}

const INFERNO_STOPS: [[f32; 3]; 9] = [
    [0.001, 0.000, 0.014],
    [0.122, 0.047, 0.282],
    [0.337, 0.059, 0.435],
    [0.541, 0.133, 0.416],
    [0.737, 0.216, 0.329],
    [0.890, 0.349, 0.200],
    [0.976, 0.549, 0.039],
    [0.980, 0.784, 0.196],
    [0.988, 0.998, 0.645],
];

/// Interpolated Inferno perceptually uniform colormap for `t in [0, 1]`.
#[inline]
pub fn inferno_rgb(t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    let scaled = t * ((INFERNO_STOPS.len() - 1) as f32);
    let idx = (scaled.floor() as usize).min(INFERNO_STOPS.len() - 2);
    let f = scaled - (idx as f32);
    let a = INFERNO_STOPS[idx];
    let b = INFERNO_STOPS[idx + 1];
    [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
    ]
}

/// Cyclic HSV hue mapping for optical phase `phase_rad in [-pi, pi]`.
#[inline]
pub fn phase_to_rgb(phase_rad: f64) -> [f32; 3] {
    let h = ((phase_rad + PI) / (2.0 * PI)).rem_euclid(1.0) * 6.0;
    let sector = (h.floor() as i32).rem_euclid(6);
    let f = (h - h.floor()) as f32;
    let q = 1.0 - f;
    match sector {
        0 => [1.0, f, 0.0],
        1 => [q, 1.0, 0.0],
        2 => [0.0, 1.0, f],
        3 => [0.0, q, 1.0],
        4 => [f, 0.0, 1.0],
        _ => [1.0, 0.0, q],
    }
}

#[inline]
fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Convert a row-major complex field (`iy = 0` at `y_min` / bottom) and its anti-aliased
/// intensity buffer into an `egui::ColorImage` (flipped vertically so row 0 is screen top).
#[allow(clippy::too_many_arguments)]
pub fn field_to_color_image(
    width: usize,
    height: usize,
    field: &[Complex64],
    intensity: &[f64],
    max_intensity: f64,
    mode: DisplayMode,
    log_gamma: f64,
    palette: Palette,
    norm_mode: NormalizationMode,
    exposure: f64,
    lambda_nm: f64,
) -> ColorImage {
    if width == 0
        || height == 0
        || field.len() < width * height
        || intensity.len() < width * height
    {
        return ColorImage::filled([1, 1], Color32::BLACK);
    }

    let inv_max = if max_intensity > 0.0 {
        1.0 / max_intensity
    } else {
        0.0
    };
    let log_denom = (1.0 + log_gamma).ln().max(1e-12);
    let wl_rgb = wavelength_to_rgb(lambda_nm);

    let pixels: Vec<Color32> = (0..(width * height))
        .into_par_iter()
        .map(|img_idx| {
            let ix = img_idx % width;
            let iy_screen = img_idx / width;
            let iy_phys = height - 1 - iy_screen;
            let src_idx = iy_phys * width + ix;
            let u = field[src_idx];
            let intens = intensity[src_idx];

            let rgb = match mode {
                DisplayMode::Phase => {
                    let amp_norm = match norm_mode {
                        NormalizationMode::AutoMax => {
                            (u.norm_sqr() * inv_max).sqrt().clamp(0.0, 1.0) as f32
                        }
                        NormalizationMode::AbsoluteEye => {
                            let s = (u.norm_sqr() * exposure).max(0.0).sqrt();
                            (s / (1.0 + s)).clamp(0.0, 1.0) as f32
                        }
                    };
                    let val = 0.15 + 0.85 * amp_norm;
                    let c = phase_to_rgb(u.arg());
                    [c[0] * val, c[1] * val, c[2] * val]
                }
                DisplayMode::Linear | DisplayMode::Log => match norm_mode {
                    NormalizationMode::AutoMax => {
                        let rel = (intens * inv_max).clamp(0.0, 1.0);
                        let t = if mode == DisplayMode::Log {
                            ((1.0 + log_gamma * rel).ln() / log_denom) as f32
                        } else {
                            rel as f32
                        };
                        match palette {
                            Palette::Grayscale => [t, t, t],
                            Palette::Inferno => inferno_rgb(t),
                            Palette::Wavelength => [wl_rgb[0] * t, wl_rgb[1] * t, wl_rgb[2] * t],
                        }
                    }
                    NormalizationMode::AbsoluteEye => {
                        let x = (intens * exposure).max(0.0);
                        if !x.is_finite() {
                            match palette {
                                Palette::Grayscale | Palette::Wavelength => [1.0, 1.0, 1.0],
                                Palette::Inferno => inferno_rgb(1.0),
                            }
                        } else if mode == DisplayMode::Log {
                            let t = ((1.0 + log_gamma * x).ln() / log_denom).clamp(0.0, 1.0) as f32;
                            match palette {
                                Palette::Grayscale => [t, t, t],
                                Palette::Inferno => inferno_rgb(t),
                                Palette::Wavelength => [wl_rgb[0] * t, wl_rgb[1] * t, wl_rgb[2] * t],
                            }
                        } else {
                            let tm = (x / (1.0 + x)) as f32;
                            let srgb = linear_to_srgb(tm);
                            match palette {
                                Palette::Grayscale => [srgb, srgb, srgb],
                                Palette::Inferno => inferno_rgb(srgb),
                                Palette::Wavelength => {
                                    // Desaturate bright cores toward white like human cones
                                    let bloom = (((x - 1.5).max(0.0)) / (x + 2.0)).clamp(0.0, 0.85) as f32;
                                    let r = wl_rgb[0] + (1.0 - wl_rgb[0]) * bloom;
                                    let g = wl_rgb[1] + (1.0 - wl_rgb[1]) * bloom;
                                    let b = wl_rgb[2] + (1.0 - wl_rgb[2]) * bloom;
                                    [r * srgb, g * srgb, b * srgb]
                                }
                            }
                        }
                    }
                },
            };

            Color32::from_rgba_unmultiplied(
                to_u8(rgb[0]),
                to_u8(rgb[1]),
                to_u8(rgb[2]),
                255,
            )
        })
        .collect();

    ColorImage::new([width, height], pixels)
}

/// Format a physical length in meters into readable units (`нм`, `мкм`, `мм`, `м`).
pub fn format_length(meters: f64) -> String {
    if !meters.is_finite() {
        return "—".to_owned();
    }
    let abs = meters.abs();
    if abs == 0.0 {
        "0 мкм".to_owned()
    } else if abs < 1e-6 {
        format!("{:.2} нм", meters * 1e9)
    } else if abs < 1e-3 {
        format!("{:.2} мкм", meters * 1e6)
    } else if abs < 1.0 {
        format!("{:.3} мм", meters * 1e3)
    } else {
        format!("{:.4} м", meters)
    }
}

/// Format an angle in radians into arcseconds / arcminutes / degrees.
pub fn format_angle(rad: f64) -> String {
    if !rad.is_finite() {
        return "—".to_owned();
    }
    let arcsec = rad * (180.0 * 3600.0 / PI);
    if arcsec.abs() < 60.0 {
        format!("{arcsec:.2}\"")
    } else if arcsec.abs() < 3600.0 {
        format!("{:.2}'", arcsec / 60.0)
    } else {
        format!("{:.3}°", rad.to_degrees())
    }
}

/// Format an estimated remaining duration in seconds into compact Russian text.
pub fn format_eta(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "—".to_owned();
    }
    if secs < 1.0 {
        "< 1 с".to_owned()
    } else if secs < 60.0 {
        format!("{:.0} с", secs.ceil())
    } else if secs < 3600.0 {
        let total = secs.ceil() as u64;
        let m = total / 60;
        let s = total % 60;
        format!("{m} мин {s:02} с")
    } else {
        let total = secs.ceil() as u64;
        let h = total / 3600;
        let m = (total % 3600) / 60;
        format!("{h} ч {m:02} мин")
    }
}

/// Open a native Save File dialog and export an `egui::ColorImage` as lossless PNG.
pub fn save_color_image_png_dialog(
    img: &ColorImage,
    default_name: &str,
) -> Result<Option<String>, String> {
    let Some(mut path) = rfd::FileDialog::new()
        .add_filter("PNG", &["png"])
        .set_file_name(default_name)
        .save_file()
    else {
        return Ok(None);
    };
    if path.extension().is_none() {
        path.set_extension("png");
    }
    let w = img.resolution()[0] as u32;
    let h = img.resolution()[1] as u32;
    let mut raw = Vec::with_capacity(img.pixels().len() * 4);
    for px in img.pixels() {
        raw.extend_from_slice(&px.to_array());
    }
    let rgba = image::RgbaImage::from_raw(w, h, raw)
        .ok_or_else(|| "Некорректный размер изображения для PNG".to_owned())?;
    rgba.save_with_format(&path, image::ImageFormat::Png)
        .map_err(|e| format!("Ошибка сохранения PNG: {e}"))?;
    Ok(Some(path.display().to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colormap_wavelength_and_inferno_sanity() {
        let blue = wavelength_to_rgb(450.0);
        assert!(blue[2] > 0.9 && blue[0] < 0.1);
        let green = wavelength_to_rgb(530.0);
        assert!(green[1] > 0.9);
        let red = wavelength_to_rgb(650.0);
        assert!(red[0] > 0.9 && red[2] < 0.1);

        let dark = inferno_rgb(0.0);
        let bright = inferno_rgb(1.0);
        assert!(dark[0] < 0.05 && bright[0] > 0.95 && bright[1] > 0.95);
    }

    #[test]
    fn field_to_color_image_flips_y_and_preserves_size() {
        let field = vec![
            Complex64::new(0.0, 0.0), // bottom-left
            Complex64::new(0.0, 0.0), // bottom-right
            Complex64::new(1.0, 0.0), // top-left
            Complex64::new(0.5, 0.0), // top-right
        ];
        let intensity: Vec<f64> = field.iter().map(|u| u.norm_sqr()).collect();
        let img = field_to_color_image(
            2,
            2,
            &field,
            &intensity,
            1.0,
            DisplayMode::Linear,
            1000.0,
            Palette::Grayscale,
            NormalizationMode::AutoMax,
            1.0,
            550.0,
        );
        assert_eq!(img.resolution(), [2, 2]);
        // Screen row 0 is physical top (iy_phys = 1), so pixel (0, 0) should be white
        assert_eq!(img.pixels()[0], Color32::WHITE);
        assert_eq!(img.pixels()[2], Color32::BLACK);
    }

    #[test]
    fn absolute_eye_mode_is_independent_of_max_intensity() {
        let field = vec![Complex64::new(0.5, 0.0); 4];
        let intensity = vec![0.25; 4];
        let img_a = field_to_color_image(
            2,
            2,
            &field,
            &intensity,
            1.0,
            DisplayMode::Linear,
            1000.0,
            Palette::Wavelength,
            NormalizationMode::AbsoluteEye,
            2.0,
            550.0,
        );
        let img_b = field_to_color_image(
            2,
            2,
            &field,
            &intensity,
            10_000.0,
            DisplayMode::Linear,
            1000.0,
            Palette::Wavelength,
            NormalizationMode::AbsoluteEye,
            2.0,
            550.0,
        );
        assert_eq!(img_a.pixels(), img_b.pixels());
    }
}
