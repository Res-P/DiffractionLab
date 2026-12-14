use rayon::prelude::*;

use crate::core::Complex64;

use super::color::srgb_u8_to_linear;

#[derive(Debug, Clone)]
pub struct RgbImageData {
    pub width: usize,
    pub height: usize,
    /// Row-major sRGB bytes (`y = 0` is bottom / physical orientation or top — consistent with sampling).
    pub pixels: Vec<[u8; 3]>,
}

impl RgbImageData {
    pub fn from_file(path: &str) -> Result<Self, String> {
        let img = image::open(path).map_err(|e| format!("Не удалось открыть '{path}': {e}"))?;
        let img = if img.width() > 2048 || img.height() > 2048 {
            img.resize(2048, 2048, image::imageops::FilterType::Triangle)
        } else {
            img
        };
        let rgb = img.to_rgb8();
        let width = rgb.width() as usize;
        let height = rgb.height() as usize;
        let raw = rgb.into_raw();
        let mut pixels = Vec::with_capacity(width * height);
        // Flip vertically so row 0 is physical bottom (+y up)
        for iy in 0..height {
            let src_y = height - 1 - iy;
            let row_start = src_y * width * 3;
            for ix in 0..width {
                let p = row_start + ix * 3;
                pixels.push([raw[p], raw[p + 1], raw[p + 2]]);
            }
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Decode an image from bytes, find the tight bounding box of non-black pixels,
    /// center a square crop flush with the object's limbs, and resample to `target_size × target_size`
    /// with physical `+y` up.
    pub fn from_bytes_cropped_square(bytes: &[u8], target_size: usize) -> Result<Self, String> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| format!("Не удалось декодировать изображение: {e}"))?;
        let rgb = img.to_rgb8();
        let src_w = rgb.width() as usize;
        let src_h = rgb.height() as usize;
        if src_w == 0 || src_h == 0 || target_size == 0 {
            return Err("Изображение имеет нулевой размер".to_owned());
        }
        let raw = rgb.into_raw();

        let mut min_x = src_w;
        let mut max_x = 0usize;
        let mut min_y = src_h;
        let mut max_y = 0usize;
        for y in 0..src_h {
            let row = y * src_w * 3;
            for x in 0..src_w {
                let p = row + x * 3;
                if raw[p].max(raw[p + 1]).max(raw[p + 2]) > 8 {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
            }
        }
        if min_x > max_x || min_y > max_y {
            min_x = 0;
            max_x = src_w.saturating_sub(1);
            min_y = 0;
            max_y = src_h.saturating_sub(1);
        }

        let box_w = (max_x - min_x + 1) as f64;
        let box_h = (max_y - min_y + 1) as f64;
        let side = box_w.max(box_h);
        let cx = 0.5 * ((min_x + max_x + 1) as f64);
        let cy = 0.5 * ((min_y + max_y + 1) as f64);
        let x0_crop = cx - 0.5 * side;
        let y0_crop = cy - 0.5 * side;

        let mut pixels = vec![[0u8, 0u8, 0u8]; target_size * target_size];
        for iy in 0..target_size {
            // Physical bottom (iy = 0) corresponds to bottom of source image (y = y0_crop + side)
            let v = 1.0 - (((iy as f64) + 0.5) / (target_size as f64));
            let sy = y0_crop + v * side - 0.5;
            if sy < 0.0 || sy > ((src_h - 1) as f64) {
                continue;
            }
            let sy0 = (sy.floor() as usize).min(src_h - 1);
            let sy1 = (sy0 + 1).min(src_h - 1);
            let ty = sy - (sy0 as f64);

            for ix in 0..target_size {
                let u = ((ix as f64) + 0.5) / (target_size as f64);
                let sx = x0_crop + u * side - 0.5;
                if sx < 0.0 || sx > ((src_w - 1) as f64) {
                    continue;
                }
                let sx0 = (sx.floor() as usize).min(src_w - 1);
                let sx1 = (sx0 + 1).min(src_w - 1);
                let tx = sx - (sx0 as f64);

                let i00 = (sy0 * src_w + sx0) * 3;
                let i10 = (sy0 * src_w + sx1) * 3;
                let i01 = (sy1 * src_w + sx0) * 3;
                let i11 = (sy1 * src_w + sx1) * 3;

                let mut rgb_out = [0u8; 3];
                for c in 0..3 {
                    let top = (raw[i00 + c] as f64) * (1.0 - tx) + (raw[i10 + c] as f64) * tx;
                    let bot = (raw[i01 + c] as f64) * (1.0 - tx) + (raw[i11 + c] as f64) * tx;
                    rgb_out[c] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
                }
                pixels[iy * target_size + ix] = rgb_out;
            }
        }

        Ok(Self {
            width: target_size,
            height: target_size,
            pixels,
        })
    }

    #[inline]
    pub fn sample_bilinear_srgb(&self, u: f64, v: f64) -> [f64; 3] {
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) || self.width == 0 || self.height == 0
        {
            return [0.0, 0.0, 0.0];
        }
        let fx = u * ((self.width - 1) as f64);
        let fy = v * ((self.height - 1) as f64);
        let x0 = (fx.floor() as usize).min(self.width - 1);
        let y0 = (fy.floor() as usize).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - (x0 as f64);
        let ty = fy - (y0 as f64);

        let p00 = self.pixels[y0 * self.width + x0];
        let p10 = self.pixels[y0 * self.width + x1];
        let p01 = self.pixels[y1 * self.width + x0];
        let p11 = self.pixels[y1 * self.width + x1];

        let mut out = [0.0_f64; 3];
        for c in 0..3 {
            let c00 = srgb_u8_to_linear(p00[c]);
            let c10 = srgb_u8_to_linear(p10[c]);
            let c01 = srgb_u8_to_linear(p01[c]);
            let c11 = srgb_u8_to_linear(p11[c]);
            let top = c00 * (1.0 - tx) + c10 * tx;
            let bot = c01 * (1.0 - tx) + c11 * tx;
            out[c] = top * (1.0 - ty) + bot * ty;
        }
        out
    }
}

/// Procedural uniform bright disk (ideal for testing contrast, central stop, and OSA).
pub fn generate_bright_disk(size: usize) -> RgbImageData {
    let mut pixels = vec![[0, 0, 0]; size * size];
    let half = 0.5 * (size as f64);
    let r_disk = 0.45 * (size as f64);
    let aa = 1.5_f64;
    for iy in 0..size {
        let y = (iy as f64) + 0.5 - half;
        for ix in 0..size {
            let x = (ix as f64) + 0.5 - half;
            let r = x.hypot(y);
            let cov = ((r_disk + 0.5 * aa - r) / aa).clamp(0.0, 1.0);
            let val = (cov * 255.0).round() as u8;
            pixels[iy * size + ix] = [val, val, val];
        }
    }
    RgbImageData {
        width: size,
        height: size,
        pixels,
    }
}

/// Procedural high-contrast resolution test target (3-bar groups + Siemens star).
pub fn generate_resolution_target(size: usize) -> RgbImageData {
    let mut pixels = vec![[0, 0, 0]; size * size];
    let s = size as f64;
    for iy in 0..size {
        let ny = ((iy as f64) + 0.5) / s * 2.0 - 1.0; // -1..1
        for ix in 0..size {
            let nx = ((ix as f64) + 0.5) / s * 2.0 - 1.0;
            let r = nx.hypot(ny);
            if r > 0.96 {
                continue;
            }
            let mut val = 0.04_f64; // dark background inside frame

            // Outer circular ring border
            if (r - 0.92).abs() < 0.015 {
                val = 0.95;
            }

            // Central Siemens star (r < 0.24)
            if r < 0.24 && r > 0.025 {
                let angle = ny.atan2(nx);
                let spokes = (16.0 * angle).sin();
                val = if spokes > 0.0 { 0.98 } else { 0.02 };
            }

            // 4 groups of horizontal/vertical 3-bar targets
            let groups = [
                (-0.62, 0.42, 0.24, 0.045, true),   // coarse vertical bars
                (0.38, 0.42, 0.24, 0.045, false),   // coarse horizontal bars
                (-0.62, -0.58, 0.22, 0.024, true),  // medium vertical bars
                (0.40, -0.58, 0.22, 0.024, false),  // medium horizontal bars
                (-0.22, 0.52, 0.20, 0.014, true),   // fine vertical bars
                (0.02, -0.66, 0.20, 0.014, false),  // fine horizontal bars
            ];
            for (gx, gy, gsize, pitch, vertical) in groups {
                if nx >= gx && nx <= gx + gsize && ny >= gy && ny <= gy + gsize {
                    let u = if vertical {
                        (nx - gx) / pitch
                    } else {
                        (ny - gy) / pitch
                    };
                    if u < 5.0 && (u.fract() < 0.5) {
                        val = 0.98;
                    }
                }
            }

            let c = (val * 255.0).round() as u8;
            pixels[iy * size + ix] = [c, c, c];
        }
    }
    RgbImageData {
        width: size,
        height: size,
        pixels,
    }
}

/// Load the real Jupiter image (`jupiter.png`), centered and cropped flush to the planet limbs.
pub fn generate_jupiter_preset(size: usize) -> RgbImageData {
    const BYTES: &[u8] = include_bytes!("../../resources/jupiter.png");
    RgbImageData::from_bytes_cropped_square(BYTES, size).unwrap_or_else(|_| generate_bright_disk(size))
}

/// Load the real Mars image (`mars.png`), centered and cropped flush to the planet limbs.
pub fn generate_mars_preset(size: usize) -> RgbImageData {
    const BYTES: &[u8] = include_bytes!("../../resources/mars.png");
    RgbImageData::from_bytes_cropped_square(BYTES, size).unwrap_or_else(|_| generate_bright_disk(size))
}

/// Load the real Moon image (`moon.png`), centered and cropped flush to the lunar disk.
pub fn generate_moon_preset(size: usize) -> RgbImageData {
    const BYTES: &[u8] = include_bytes!("../../resources/moon.png");
    RgbImageData::from_bytes_cropped_square(BYTES, size).unwrap_or_else(|_| generate_bright_disk(size))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanetPreset {
    Jupiter,
    Mars,
    Moon,
    Custom,
}

impl PlanetPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Jupiter => "Юпитер (40\")",
            Self::Mars => "Марс (15\")",
            Self::Moon => "Луна (1860\")",
            Self::Custom => "Своё изображение (PNG/JPG)",
        }
    }

    pub fn default_theta_arcsec(self) -> f64 {
        match self {
            Self::Jupiter => 40.0,
            Self::Mars => 15.0,
            Self::Moon => 1860.0,
            Self::Custom => 40.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelescopeObjectKind {
    BrightDisk,
    ResolutionTarget,
    Stars,
    Planet,
}

impl TelescopeObjectKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::BrightDisk => "Светлый круг (диск)",
            Self::ResolutionTarget => "Тестовая мира",
            Self::Stars => "Звёзды (одиночная / двойная)",
            Self::Planet => "Планета / Луна / PNG-JPG",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StarSpec {
    pub theta_x_rad: f64,
    pub theta_y_rad: f64,
    pub magnitude: f64,
    pub temp_k: f64,
}

/// Sample `obj_rgb` onto `[0..n_obj, 0..n_obj]` of an `n_fft × n_fft` zero-padded buffer
/// where the object spans `obj_diameter_px` pixels centered at `(n_obj / 2, n_obj / 2)`.
pub fn sample_object_spectral_layer(
    obj_rgb: &RgbImageData,
    n_obj: usize,
    n_fft: usize,
    obj_diameter_px: f64,
    lambda_nm: f64,
    illuminant: f64,
    filter_t: f64,
) -> Vec<Complex64> {
    let mut padded = vec![Complex64::ZERO; n_fft * n_fft];
    if obj_diameter_px <= 0.0 || illuminant <= 0.0 || filter_t <= 0.0 {
        return padded;
    }
    let half_obj = 0.5 * (n_obj as f64);
    let scale = illuminant * filter_t;
    let [br, bg, bb] = super::color::rgb_basis(lambda_nm);

    padded
        .par_chunks_mut(n_fft)
        .take(n_obj)
        .enumerate()
        .for_each(|(iy, row)| {
            let v = ((iy as f64) + 0.5 - half_obj) / obj_diameter_px + 0.5;
            if !(0.0..=1.0).contains(&v) {
                return;
            }
            for (ix, cell) in row.iter_mut().take(n_obj).enumerate() {
                let u = ((ix as f64) + 0.5 - half_obj) / obj_diameter_px + 0.5;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let [r_lin, g_lin, b_lin] = obj_rgb.sample_bilinear_srgb(u, v);
                let alb = r_lin * br + g_lin * bg + b_lin * bb;
                *cell = Complex64::new(alb * scale, 0.0);
            }
        });

    padded
}
