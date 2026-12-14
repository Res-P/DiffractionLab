use std::f64::consts::PI;

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect, Sense, Stroke, TextureHandle, Vec2};

use crate::core::Complex64;

use super::colormap::format_length;

/// Physical viewport bounds in meters.
/// In `XY` mode: `x_min..x_max = x`, `y_min..y_max = y`.
/// In horizontal `XZ` mode: `x_min..x_max = z` (left -> right), `y_min..y_max = x`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportCamera {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
}

impl ViewportCamera {
    pub fn new_xy(half_extent: f64) -> Self {
        let h = half_extent.max(1e-7);
        Self {
            x_min: -h,
            x_max: h,
            y_min: -h,
            y_max: h,
        }
    }

    /// Horizontal `XZ` camera: `z` along horizontal axis (`z_min..z_max`), `x` along vertical (`-x_half..+x_half`).
    pub fn new_xz(z_min: f64, z_max: f64, x_half: f64) -> Self {
        let z0 = z_min.max(0.0);
        let z1 = z_max.max(z0 + 1e-4);
        let xh = x_half.max(1e-7);
        Self {
            x_min: z0,
            x_max: z1,
            y_min: -xh,
            y_max: xh,
        }
    }

    #[inline]
    pub fn width(&self) -> f64 {
        (self.x_max - self.x_min).max(1e-12)
    }

    #[inline]
    pub fn height(&self) -> f64 {
        (self.y_max - self.y_min).max(1e-12)
    }

    /// Zoom around normalized cursor position `(nx, ny_from_bottom) in [0, 1]^2`.
    pub fn zoom_at(
        &mut self,
        norm_x: f64,
        norm_y_from_bottom: f64,
        zoom_factor: f64,
        lock_positive_x: bool,
    ) {
        let f = zoom_factor.clamp(0.2, 5.0);
        let px = self.x_min + norm_x * self.width();
        let py = self.y_min + norm_y_from_bottom * self.height();

        let new_w = (self.width() * f).clamp(1e-7, 500.0);
        let new_h = (self.height() * f).clamp(1e-7, 500.0);

        let mut new_x_min = px - norm_x * new_w;
        if lock_positive_x && new_x_min < 0.0 {
            new_x_min = 0.0;
        }
        self.x_min = new_x_min;
        self.x_max = new_x_min + new_w;

        self.y_min = py - norm_y_from_bottom * new_h;
        self.y_max = self.y_min + new_h;
    }

    /// Pan by normalized screen drag delta `(dx_norm, dy_norm_from_bottom)`.
    pub fn pan(&mut self, delta_norm_x: f64, delta_norm_y_from_bottom: f64, lock_positive_x: bool) {
        let dx = delta_norm_x * self.width();
        let dy = delta_norm_y_from_bottom * self.height();
        let w = self.width();
        let mut new_x_min = self.x_min - dx;
        if lock_positive_x && new_x_min < 0.0 {
            new_x_min = 0.0;
        }
        self.x_min = new_x_min;
        self.x_max = new_x_min + w;

        self.y_min -= dy;
        self.y_max -= dy;
    }

    /// Keep physical aspect ratio 1:1 in `XY` mode when the panel resizes.
    pub fn enforce_isotropic_xy(&mut self, aspect_w_over_h: f64) {
        if !aspect_w_over_h.is_finite() || aspect_w_over_h <= 0.05 {
            return;
        }
        let cx = 0.5 * (self.x_min + self.x_max);
        let h = self.height();
        let target_w = h * aspect_w_over_h;
        if ((self.width() - target_w) / target_w).abs() > 1e-3 {
            self.x_min = cx - 0.5 * target_w;
            self.x_max = cx + 0.5 * target_w;
        }
    }
}

/// Last rendered complex field, anti-aliased intensity buffer, and physical bounds.
#[derive(Debug, Clone)]
pub struct FieldBuffer {
    pub width: usize,
    pub height: usize,
    pub data: Vec<Complex64>,
    pub intensity: Vec<f64>,
    pub max_intensity: f64,
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub is_xz: bool,
    pub is_preview: bool,
}

impl FieldBuffer {
    pub fn sample_at(&self, phys_x: f64, phys_y: f64) -> Option<(Complex64, f64)> {
        if self.width == 0
            || self.height == 0
            || self.data.len() < self.width * self.height
            || self.intensity.len() < self.width * self.height
        {
            return None;
        }
        let u = (phys_x - self.x_min) / (self.x_max - self.x_min);
        let v = (phys_y - self.y_min) / (self.y_max - self.y_min);
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return None;
        }
        let ix = ((u * ((self.width - 1) as f64)).round() as usize).min(self.width - 1);
        let iy = ((v * ((self.height - 1) as f64)).round() as usize).min(self.height - 1);
        let idx = iy * self.width + ix;
        Some((self.data[idx], self.intensity[idx]))
    }
}

#[derive(Debug, Clone)]
pub struct XyMaskOverlay {
    pub is_circle: bool,
    /// Expected half-width (or radius) at the current observation plane `z` in thin-lens linear optics.
    pub half_size: f64,
    pub center_x: f64,
    pub center_y: f64,
    pub label: String,
}

#[derive(Debug, Clone, Default)]
pub struct ViewportGuides {
    /// Vertical dashed lines in horizontal `XZ` mode: `(z_meters, label, color)`.
    pub xz_focus_lines: Vec<(f64, String, Color32)>,
    /// Optional marginal rays `(lens_radius, inv_z_img)` in horizontal `XZ` mode.
    pub xz_marginal_rays: Option<(f64, f64)>,
    /// Optional Order-Sorting Aperture `(z_osa, r_osa)` in horizontal `XZ` mode.
    pub xz_osa_guide: Option<(f64, f64)>,
    /// Optional dashed source-mask projection overlay in `XY` mode.
    pub xy_mask_overlay: Option<XyMaskOverlay>,
}

#[derive(Debug, Clone, Copy)]
pub struct CursorReadout {
    pub phys_x: f64,
    pub phys_y: f64,
    pub intensity: f64,
    pub rel_intensity: f64,
    pub phase: f64,
}

pub struct ViewportOutput {
    pub camera_changed: bool,
    pub cursor: Option<CursorReadout>,
    pub view_rect: Rect,
}

impl Default for ViewportOutput {
    fn default() -> Self {
        Self {
            camera_changed: false,
            cursor: None,
            view_rect: Rect::NOTHING,
        }
    }
}

/// Round a target physical length down to a clean `1/2/5 * 10^n` scale-bar step.
pub fn nice_scale_length(target_meters: f64) -> f64 {
    if target_meters <= 0.0 || !target_meters.is_finite() {
        return 1e-3;
    }
    let exp = target_meters.log10().floor();
    let base = 10.0_f64.powf(exp);
    let frac = target_meters / base;
    let nice = if frac >= 5.0 {
        5.0
    } else if frac >= 2.0 {
        2.0
    } else {
        1.0
    };
    nice * base
}

/// Clip line segment `[a, b]` to `clip` using Liang–Barsky algorithm.
fn clip_segment_to_rect(a: Pos2, b: Pos2, clip: Rect) -> Option<(Pos2, Pos2)> {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;

    let checks = [
        (-dx, a.x - clip.left()),
        (dx, clip.right() - a.x),
        (-dy, a.y - clip.top()),
        (dy, clip.bottom() - a.y),
    ];
    for (p, q) in checks {
        if p.abs() < 1e-12 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    Some((
        Pos2::new(a.x + t0 * dx, a.y + t0 * dy),
        Pos2::new(a.x + t1 * dx, a.y + t1 * dy),
    ))
}

pub fn draw_dashed_line(
    painter: &Painter,
    a: Pos2,
    b: Pos2,
    dash_len: f32,
    gap_len: f32,
    stroke: Stroke,
) {
    if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
        return;
    }
    let pad = dash_len.max(0.0) + gap_len.max(0.0) + 4.0;
    let clip = painter.clip_rect().expand(pad);
    let Some((ca, cb)) = clip_segment_to_rect(a, b, clip) else {
        return;
    };
    let delta = cb - ca;
    let total = delta.length();
    if !total.is_finite() || total < 1e-3 {
        return;
    }
    let dir = delta / total;
    let step = (dash_len + gap_len).max(1.0);
    let max_segments = 2048usize;
    let mut dist = 0.0;
    let mut count = 0usize;
    while dist < total && count < max_segments {
        let d_end = (dist + dash_len).min(total);
        painter.line_segment([ca + dir * dist, ca + dir * d_end], stroke);
        dist += step;
        count += 1;
    }
}

pub fn draw_dashed_rect(
    painter: &Painter,
    rect: Rect,
    dash_len: f32,
    gap_len: f32,
    stroke: Stroke,
) {
    let tl = rect.left_top();
    let tr = rect.right_top();
    let br = rect.right_bottom();
    let bl = rect.left_bottom();
    draw_dashed_line(painter, tl, tr, dash_len, gap_len, stroke);
    draw_dashed_line(painter, tr, br, dash_len, gap_len, stroke);
    draw_dashed_line(painter, br, bl, dash_len, gap_len, stroke);
    draw_dashed_line(painter, bl, tl, dash_len, gap_len, stroke);
}

pub fn draw_dashed_circle(
    painter: &Painter,
    center: Pos2,
    radius_px: f32,
    segments: usize,
    stroke: Stroke,
) {
    if radius_px < 1.0 {
        return;
    }
    let n = segments.max(16);
    for i in (0..n).step_by(2) {
        let a0 = (2.0 * PI * (i as f64) / (n as f64)) as f32;
        let a1 = (2.0 * PI * ((i + 1) as f64) / (n as f64)) as f32;
        let p0 = Pos2::new(center.x + radius_px * a0.cos(), center.y + radius_px * a0.sin());
        let p1 = Pos2::new(center.x + radius_px * a1.cos(), center.y + radius_px * a1.sin());
        painter.line_segment([p0, p1], stroke);
    }
}

/// Render the interactive optical bench viewport with zoom-to-cursor, LMB pan, guides, and scale bar.
pub fn show_viewport(
    ui: &mut egui::Ui,
    camera: &mut ViewportCamera,
    is_xz: bool,
    is_fixed_frame: bool,
    texture: Option<&TextureHandle>,
    field_buffer: Option<&FieldBuffer>,
    guides: &ViewportGuides,
) -> ViewportOutput {
    let mut output = ViewportOutput::default();
    let avail = ui.available_size().max(Vec2::new(64.0, 64.0));
    let (rect, response) = ui.allocate_exact_size(avail, Sense::click_and_drag());
    output.view_rect = rect;

    if !is_xz {
        let aspect = (rect.width() / rect.height().max(1.0)) as f64;
        let prev_w = camera.width();
        camera.enforce_isotropic_xy(aspect);
        if ((camera.width() - prev_w) / prev_w).abs() > 1e-3 {
            output.camera_changed = true;
        }
    }

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, Color32::from_rgb(10, 12, 16));

    if let Some(tex) = texture {
        if is_fixed_frame {
            if let Some(buf) = field_buffer {
                let u0 = ((buf.x_min - camera.x_min) / camera.width()) as f32;
                let u1 = ((buf.x_max - camera.x_min) / camera.width()) as f32;
                let v0 = ((camera.y_max - buf.y_max) / camera.height()) as f32;
                let v1 = ((camera.y_max - buf.y_min) / camera.height()) as f32;
                let img_rect = Rect::from_min_max(
                    Pos2::new(rect.left() + u0 * rect.width(), rect.top() + v0 * rect.height()),
                    Pos2::new(rect.left() + u1 * rect.width(), rect.top() + v1 * rect.height()),
                );
                painter.image(
                    tex.id(),
                    img_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
                painter.rect_stroke(
                    img_rect,
                    0.0,
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(180, 200, 230, 110)),
                    egui::StrokeKind::Outside,
                );
            }
        } else {
            painter.image(
                tex.id(),
                rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        }
    }

    // Helper: physical -> screen coordinate
    let phys_to_screen = |px: f64, py: f64| -> Pos2 {
        let sx = rect.left() + (((px - camera.x_min) / camera.width()) as f32) * rect.width();
        let sy = rect.bottom() - (((py - camera.y_min) / camera.height()) as f32) * rect.height();
        Pos2::new(sx, sy)
    };

    // Draw guides
    if is_xz {
        // Optical axis x = 0
        if (camera.y_min..=camera.y_max).contains(&0.0) {
            let p0 = phys_to_screen(camera.x_min, 0.0);
            let p1 = phys_to_screen(camera.x_max, 0.0);
            draw_dashed_line(
                &painter,
                p0,
                p1,
                6.0,
                6.0,
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 65)),
            );
        }

        // Marginal linear-optics rays from (z=0, ±r_lens) with slope -inv_z_img
        if let Some((r_lens, inv_z_img)) = guides.xz_marginal_rays {
            let ray_stroke =
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(140, 210, 255, 100));
            for sign in [-1.0_f64, 1.0_f64] {
                let x_at_z0 = sign * r_lens * (1.0 - camera.x_min * inv_z_img);
                let x_at_z1 = sign * r_lens * (1.0 - camera.x_max * inv_z_img);
                draw_dashed_line(
                    &painter,
                    phys_to_screen(camera.x_min, x_at_z0),
                    phys_to_screen(camera.x_max, x_at_z1),
                    7.0,
                    6.0,
                    ray_stroke,
                );
            }
        }

        // Vertical focus plane dashed lines
        for (idx, (z_pos, label, color)) in guides.xz_focus_lines.iter().enumerate() {
            if *z_pos >= camera.x_min && *z_pos <= camera.x_max {
                let top = phys_to_screen(*z_pos, camera.y_max);
                let bot = phys_to_screen(*z_pos, camera.y_min);
                draw_dashed_line(&painter, top, bot, 7.0, 5.0, Stroke::new(1.3, *color));
                painter.text(
                    Pos2::new(top.x + 5.0, rect.top() + 10.0 + (idx as f32) * 16.0),
                    Align2::LEFT_TOP,
                    label,
                    FontId::proportional(12.0),
                    *color,
                );
            }
        }
        // Order-Sorting Aperture (OSA) blocker bars in XZ mode
        if let Some((z_osa, r_osa)) = guides.xz_osa_guide
            && z_osa >= camera.x_min
            && z_osa <= camera.x_max
        {
            let osa_color = Color32::from_rgba_unmultiplied(255, 165, 60, 230);
            let osa_stroke = Stroke::new(3.0, osa_color);
            let top = phys_to_screen(z_osa, camera.y_max);
            let gap_top = phys_to_screen(z_osa, r_osa);
            let gap_bot = phys_to_screen(z_osa, -r_osa);
            let bot = phys_to_screen(z_osa, camera.y_min);
            if gap_top.y > top.y {
                painter.line_segment([top, gap_top], osa_stroke);
            }
            if bot.y > gap_bot.y {
                painter.line_segment([gap_bot, bot], osa_stroke);
            }
            draw_dashed_line(
                &painter,
                gap_top,
                gap_bot,
                4.0,
                4.0,
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 195, 110, 140)),
            );
            painter.text(
                Pos2::new(top.x + 6.0, rect.bottom() - 22.0),
                Align2::LEFT_BOTTOM,
                format!("OSA (z={})", format_length(z_osa)),
                FontId::proportional(11.5),
                osa_color,
            );
        }
    } else if let Some(m) = &guides.xy_mask_overlay {
        let center_px = phys_to_screen(m.center_x, m.center_y);
        let rx_px = ((m.half_size / camera.width()) as f32) * rect.width();
        let ry_px = ((m.half_size / camera.height()) as f32) * rect.height();
        let stroke = Stroke::new(1.4, Color32::from_rgba_unmultiplied(120, 235, 255, 200));
        if m.is_circle {
            let circ_segs = ((rx_px * 0.45) as usize).clamp(32, 160);
            draw_dashed_circle(&painter, center_px, rx_px, circ_segs, stroke);
        } else {
            let mask_rect = Rect::from_center_size(center_px, Vec2::new(2.0 * rx_px, 2.0 * ry_px));
            draw_dashed_rect(&painter, mask_rect, 7.0, 5.0, stroke);
        }
        painter.text(
            Pos2::new(center_px.x, (center_px.y - ry_px - 6.0).max(rect.top() + 14.0)),
            Align2::CENTER_BOTTOM,
            &m.label,
            FontId::proportional(12.0),
            Color32::from_rgba_unmultiplied(150, 240, 255, 220),
        );
    }

    // Mouse wheel zoom-to-cursor
    if response.hovered() {
        let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_y.abs() > 0.01 {
            let hover_pos = ui.input(|i| i.pointer.hover_pos()).unwrap_or(rect.center());
            let nx = ((hover_pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
            let ny_from_bottom =
                ((rect.bottom() - hover_pos.y) / rect.height().max(1.0)).clamp(0.0, 1.0) as f64;
            let zoom_factor = (-scroll_y as f64 * 0.0025).exp();
            camera.zoom_at(nx, ny_from_bottom, zoom_factor, is_xz);
            output.camera_changed = true;
        }
    }

    // LMB drag pan
    if response.dragged_by(egui::PointerButton::Primary) {
        let delta = response.drag_delta();
        if delta.length_sq() > 0.0 {
            let dnx = (delta.x / rect.width().max(1.0)) as f64;
            let dny = (-delta.y / rect.height().max(1.0)) as f64;
            camera.pan(dnx, dny, is_xz);
            output.camera_changed = true;
        }
    }

    // Cursor physical coordinates and intensity readout
    if response.hovered()
        && let Some(pos) = ui.input(|i| i.pointer.hover_pos())
    {
        let nx = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0) as f64;
        let ny = ((rect.bottom() - pos.y) / rect.height().max(1.0)).clamp(0.0, 1.0) as f64;
        let phys_x = camera.x_min + nx * camera.width();
        let phys_y = camera.y_min + ny * camera.height();

        let (intensity, rel_intensity, phase) = if let Some(buf) = field_buffer {
            if let Some((u, i)) = buf.sample_at(phys_x, phys_y) {
                let rel = if buf.max_intensity > 0.0 {
                    i / buf.max_intensity
                } else {
                    0.0
                };
                (i, rel, u.arg())
            } else {
                (0.0, 0.0, 0.0)
            }
        } else {
            (0.0, 0.0, 0.0)
        };

        output.cursor = Some(CursorReadout {
            phys_x,
            phys_y,
            intensity,
            rel_intensity,
            phase,
        });
    }

    // Scale bar in bottom-left corner
    let target_bar_m = camera.width() * 0.18;
    let bar_m = nice_scale_length(target_bar_m);
    let bar_px = ((bar_m / camera.width()) * (rect.width() as f64)) as f32;
    if bar_px >= 12.0 && bar_px <= rect.width() * 0.5 {
        let margin = 16.0;
        let base_y = rect.bottom() - margin;
        let start_x = rect.left() + margin;
        let end_x = start_x + bar_px;

        let pill_rect = Rect::from_min_max(
            Pos2::new(start_x - 8.0, base_y - 26.0),
            Pos2::new(end_x + 8.0, base_y + 8.0),
        );
        painter.rect_filled(pill_rect, 4.0, Color32::from_rgba_unmultiplied(0, 0, 0, 175));
        let stroke = Stroke::new(2.0, Color32::WHITE);
        painter.line_segment([Pos2::new(start_x, base_y), Pos2::new(end_x, base_y)], stroke);
        painter.line_segment(
            [Pos2::new(start_x, base_y - 5.0), Pos2::new(start_x, base_y + 2.0)],
            stroke,
        );
        painter.line_segment(
            [Pos2::new(end_x, base_y - 5.0), Pos2::new(end_x, base_y + 2.0)],
            stroke,
        );
        let label = if is_xz {
            format!("z: {}", format_length(bar_m))
        } else {
            format_length(bar_m)
        };
        painter.text(
            Pos2::new(0.5 * (start_x + end_x), base_y - 8.0),
            Align2::CENTER_BOTTOM,
            label,
            FontId::proportional(12.0),
            Color32::WHITE,
        );
    }

    output
}
