use std::f32::consts::PI;

use egui::{Align2, Color32, FontId, Painter, Pos2, Stroke, Vec2};

use crate::core::source::SourceMaskShape;

use super::colormap::format_length;
use super::viewport::draw_dashed_line;

pub struct SchematicBenchInfo {
    pub lens_kind_label: &'static str,
    pub focal_length_design: Option<f64>,
    pub focal_length_lambda: Option<f64>,
    pub z_obs: f64,
    pub is_xz: bool,
    pub xz_z_range: Option<(f64, f64)>,
    pub mask_shape: Option<SourceMaskShape>,
    pub mask_z_src: f64,
    pub source_label: &'static str,
    pub is_pinholes: bool,
    pub is_rect: bool,
    pub osa_z: Option<f64>,
    pub osa_cs_ratio: f64,
}

fn plane_quad(cx: f32, cy: f32, half_h: f32, tilt_x: f32, tilt_y: f32) -> [Pos2; 4] {
    [
        Pos2::new(cx - tilt_x, cy - half_h + tilt_y),
        Pos2::new(cx + tilt_x, cy - half_h - tilt_y),
        Pos2::new(cx + tilt_x, cy + half_h - tilt_y),
        Pos2::new(cx - tilt_x, cy + half_h + tilt_y),
    ]
}

#[allow(clippy::too_many_arguments)]
fn draw_tilted_plane(
    painter: &Painter,
    cx: f32,
    cy: f32,
    half_h: f32,
    tilt_x: f32,
    tilt_y: f32,
    fill: Color32,
    stroke: Stroke,
    dashed: bool,
) {
    let pts = plane_quad(cx, cy, half_h, tilt_x, tilt_y);
    if !dashed {
        painter.add(egui::Shape::convex_polygon(pts.to_vec(), fill, stroke));
    } else {
        for i in 0..4 {
            draw_dashed_line(painter, pts[i], pts[(i + 1) % 4], 5.0, 4.0, stroke);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_tilted_ellipse_filled(
    painter: &Painter,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    skew_y: f32,
    fill: Color32,
    stroke: Stroke,
) {
    let n = 40usize;
    let pts: Vec<Pos2> = (0..n)
        .map(|i| {
            let a = 2.0 * PI * (i as f32) / (n as f32);
            let c = a.cos();
            let s = a.sin();
            Pos2::new(cx + rx * c, cy + ry * s - skew_y * c)
        })
        .collect();
    painter.add(egui::Shape::convex_polygon(pts, fill, stroke));
}

#[allow(clippy::too_many_arguments)]
fn draw_tilted_ellipse(
    painter: &Painter,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    skew_y: f32,
    stroke: Stroke,
    dashed: bool,
) {
    let n = 40usize;
    let pt = |i: usize| -> Pos2 {
        let a = 2.0 * PI * (i as f32) / (n as f32);
        let c = a.cos();
        let s = a.sin();
        Pos2::new(cx + rx * c, cy + ry * s - skew_y * c)
    };
    if dashed {
        for i in (0..n).step_by(2) {
            painter.line_segment([pt(i), pt(i + 1)], stroke);
        }
    } else {
        let pts: Vec<Pos2> = (0..n).map(pt).collect();
        painter.add(egui::Shape::closed_line(pts, stroke));
    }
}

fn draw_dim_bracket(painter: &Painter, x0: f32, x1: f32, y: f32, label: &str, color: Color32) {
    if (x1 - x0).abs() < 12.0 {
        return;
    }
    let stroke = Stroke::new(1.1, color);
    painter.line_segment([Pos2::new(x0, y + 6.0), Pos2::new(x0, y)], stroke);
    painter.line_segment([Pos2::new(x0, y), Pos2::new(x1, y)], stroke);
    painter.line_segment([Pos2::new(x1, y), Pos2::new(x1, y + 6.0)], stroke);
    painter.text(
        Pos2::new(0.5 * (x0 + x1), y - 3.0),
        Align2::CENTER_BOTTOM,
        label,
        FontId::proportional(11.5),
        color,
    );
}

fn draw_eye_icon(painter: &Painter, pos: Pos2, color: Color32) {
    let stroke = Stroke::new(1.5, color);
    let n = 16usize;
    let mut upper = Vec::with_capacity(n + 1);
    let mut lower = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let t = -1.0 + 2.0 * (i as f32) / (n as f32);
        let x = pos.x + t * 14.0;
        let dy = 8.0 * (1.0 - t * t);
        upper.push(Pos2::new(x, pos.y - dy));
        lower.push(Pos2::new(x, pos.y + dy));
    }
    painter.add(egui::Shape::line(upper, stroke));
    painter.add(egui::Shape::line(lower, stroke));
    painter.circle_stroke(pos, 4.2, stroke);
    painter.circle_filled(pos, 1.8, color);
}

/// Show a non-metric orthographic schematic window of the optical bench setup.
pub fn show_schematic_window(ctx: &egui::Context, open: &mut bool, info: &SchematicBenchInfo) {
    egui::Window::new("Схема оптического стенда")
        .open(open)
        .default_size([680.0, 310.0])
        .min_size([480.0, 240.0])
        .resizable(true)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(format!(
                    "Элемент: {} | Источник: {}",
                    info.lens_kind_label, info.source_label
                ));
                if let Some(f_l) = info.focal_length_lambda {
                    ui.separator();
                    ui.label(format!("f(λ) = {}", format_length(f_l)));
                }
            });

            let avail = ui.available_size().max(Vec2::new(400.0, 200.0));
            let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 4.0, Color32::from_rgb(16, 20, 28));

            let w = rect.width();
            let cy = rect.top() + rect.height() * 0.56;
            let half_h = (rect.height() * 0.27).clamp(36.0, 78.0);
            let tilt_x = 14.0_f32;
            let tilt_y = 14.0_f32;

            let x_src = rect.left() + w * 0.12;
            let x_lens = rect.left() + w * 0.36;
            let x_f = rect.left() + w * 0.55;
            let x_2f = rect.left() + w * 0.74;

            let f_ref = info.focal_length_lambda.or(info.focal_length_design);
            let x_obs = if let Some(f) = f_ref.filter(|&f| f > 0.0) {
                let ratio = info.z_obs / f;
                if ratio < 0.92 {
                    x_lens + (x_f - x_lens) * (ratio as f32).clamp(0.25, 0.88)
                } else if ratio <= 1.08 {
                    x_f
                } else if ratio < 1.92 {
                    x_f + (x_2f - x_f) * ((ratio - 1.0) as f32).clamp(0.12, 0.88)
                } else if ratio <= 2.08 {
                    x_2f + 10.0
                } else {
                    (x_2f + (rect.right() - 48.0 - x_2f) * 0.55).min(rect.right() - 48.0)
                }
            } else {
                x_2f
            };

            // Optical axis
            draw_dashed_line(
                &painter,
                Pos2::new(x_src - 22.0, cy),
                Pos2::new(rect.right() - 18.0, cy),
                5.0,
                5.0,
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 55)),
            );

            // Marginal rays from lens edges through f (showing linear-optics beam convergence/divergence)
            if f_ref.is_some() {
                let ray_stroke =
                    Stroke::new(1.1, Color32::from_rgba_unmultiplied(110, 200, 255, 130));
                let ray_h = half_h * 0.68;
                let x_end = (x_obs + 24.0).max(x_2f + 26.0).min(rect.right() - 26.0);
                let slope = ray_h / (x_f - x_lens);
                let y_end_top = cy + slope * (x_end - x_f);
                let y_end_bot = cy - slope * (x_end - x_f);
                draw_dashed_line(
                    &painter,
                    Pos2::new(x_lens, cy - ray_h),
                    Pos2::new(x_end, y_end_top),
                    5.0,
                    4.0,
                    ray_stroke,
                );
                draw_dashed_line(
                    &painter,
                    Pos2::new(x_lens, cy + ray_h),
                    Pos2::new(x_end, y_end_bot),
                    5.0,
                    4.0,
                    ray_stroke,
                );
            }

            // 1. Source / Mask plane
            draw_tilted_plane(
                &painter,
                x_src,
                cy,
                half_h,
                tilt_x,
                tilt_y,
                Color32::from_rgba_unmultiplied(40, 55, 80, 70),
                Stroke::new(1.4, Color32::from_rgb(170, 190, 220)),
                false,
            );
            match info.mask_shape {
                Some(SourceMaskShape::Square { .. }) => {
                    draw_tilted_plane(
                        &painter,
                        x_src,
                        cy,
                        half_h * 0.42,
                        tilt_x * 0.42,
                        tilt_y * 0.42,
                        Color32::from_rgba_unmultiplied(100, 210, 255, 65),
                        Stroke::new(1.3, Color32::from_rgb(130, 225, 255)),
                        false,
                    );
                }
                Some(SourceMaskShape::Circle { .. }) => {
                    draw_tilted_ellipse(
                        &painter,
                        x_src,
                        cy,
                        tilt_x * 0.48,
                        half_h * 0.45,
                        tilt_y * 0.45,
                        Stroke::new(1.3, Color32::from_rgb(130, 225, 255)),
                        false,
                    );
                }
                None => {
                    for dy in [-half_h * 0.4, 0.0, half_h * 0.4] {
                        painter.line_segment(
                            [Pos2::new(x_src - 6.0, cy + dy), Pos2::new(x_src + 6.0, cy + dy)],
                            Stroke::new(1.2, Color32::from_rgb(130, 225, 255)),
                        );
                    }
                }
            }
            painter.text(
                Pos2::new(x_src, cy + half_h + tilt_y + 8.0),
                Align2::CENTER_TOP,
                if info.mask_shape.is_some() {
                    "Маска / Источник"
                } else {
                    "Источник"
                },
                FontId::proportional(11.5),
                Color32::from_rgb(185, 200, 220),
            );

            // 2. Lens plane
            draw_tilted_plane(
                &painter,
                x_lens,
                cy,
                half_h,
                tilt_x,
                tilt_y,
                Color32::from_rgba_unmultiplied(50, 90, 120, 60),
                Stroke::new(1.6, Color32::from_rgb(200, 220, 245)),
                false,
            );
            if info.is_rect {
                draw_tilted_plane(
                    &painter,
                    x_lens,
                    cy,
                    half_h * 0.52,
                    tilt_x * 0.52,
                    tilt_y * 0.52,
                    Color32::TRANSPARENT,
                    Stroke::new(1.3, Color32::from_rgb(130, 220, 255)),
                    false,
                );
            } else if info.is_pinholes {
                for ring_i in 1..=3 {
                    let frac = (ring_i as f32) / 3.5;
                    let n_dots = 6 * ring_i;
                    for d in 0..n_dots {
                        let a = 2.0 * PI * (d as f32) / (n_dots as f32);
                        let c = a.cos();
                        let s = a.sin();
                        let px = x_lens + tilt_x * 0.68 * frac * c;
                        let py = cy + half_h * 0.68 * frac * s - tilt_y * 0.68 * frac * c;
                        painter.circle_filled(
                            Pos2::new(px, py),
                            1.6,
                            Color32::from_rgb(140, 225, 255),
                        );
                    }
                }
            } else {
                for frac in [0.22_f32, 0.44, 0.66] {
                    draw_tilted_ellipse(
                        &painter,
                        x_lens,
                        cy,
                        tilt_x * frac,
                        half_h * frac,
                        tilt_y * frac,
                        Stroke::new(1.2, Color32::from_rgb(140, 220, 255)),
                        false,
                    );
                }
            }
            if info.osa_cs_ratio > 0.0 {
                let cs_frac = (info.osa_cs_ratio as f32).clamp(0.05, 0.85) * 0.66;
                draw_tilted_ellipse_filled(
                    &painter,
                    x_lens,
                    cy,
                    (tilt_x * cs_frac).max(2.0),
                    (half_h * cs_frac).max(3.5),
                    tilt_y * cs_frac,
                    Color32::from_rgb(35, 35, 42),
                    Stroke::new(1.2, Color32::from_rgb(255, 165, 60)),
                );
            }
            if let Some(z_osa) = info.osa_z {
                let x_osa = x_lens + 0.72 * (x_f - x_lens);
                let osa_color = Color32::from_rgb(255, 165, 60);
                let osa_stroke = Stroke::new(2.6, osa_color);
                let gap = 14.0_f32;
                painter.line_segment(
                    [Pos2::new(x_osa, cy - half_h * 0.9), Pos2::new(x_osa, cy - gap)],
                    osa_stroke,
                );
                painter.line_segment(
                    [Pos2::new(x_osa, cy + gap), Pos2::new(x_osa, cy + half_h * 0.9)],
                    osa_stroke,
                );
                painter.text(
                    Pos2::new(x_osa, cy - half_h * 0.9 - 4.0),
                    Align2::CENTER_BOTTOM,
                    format!("OSA\n{}", format_length(z_osa)),
                    FontId::proportional(10.5),
                    osa_color,
                );
            }
            painter.text(
                Pos2::new(x_lens, cy + half_h + tilt_y + 8.0),
                Align2::CENTER_TOP,
                "Линза (z=0)",
                FontId::proportional(11.5),
                Color32::from_rgb(210, 225, 245),
            );

            // 3. Focus f & Double focus 2f
            if f_ref.is_some() {
                painter.circle_filled(Pos2::new(x_f, cy), 3.5, Color32::from_rgb(255, 210, 100));
                painter.text(
                    Pos2::new(x_f, cy - 10.0),
                    Align2::CENTER_BOTTOM,
                    "f",
                    FontId::proportional(14.0),
                    Color32::from_rgb(255, 215, 110),
                );

                // Dashed 2f plane + dashed inverted mask image
                draw_tilted_plane(
                    &painter,
                    x_2f,
                    cy,
                    half_h * 0.72,
                    tilt_x * 0.72,
                    tilt_y * 0.72,
                    Color32::TRANSPARENT,
                    Stroke::new(1.2, Color32::from_rgba_unmultiplied(255, 190, 120, 160)),
                    true,
                );
                if let Some(shape) = info.mask_shape {
                    let mask_col = Stroke::new(1.2, Color32::from_rgba_unmultiplied(120, 230, 255, 180));
                    match shape {
                        SourceMaskShape::Square { .. } => draw_tilted_plane(
                            &painter,
                            x_2f,
                            cy,
                            half_h * 0.35,
                            tilt_x * 0.35,
                            tilt_y * 0.35,
                            Color32::TRANSPARENT,
                            mask_col,
                            true,
                        ),
                        SourceMaskShape::Circle { .. } => draw_tilted_ellipse(
                            &painter,
                            x_2f,
                            cy,
                            tilt_x * 0.38,
                            half_h * 0.35,
                            tilt_y * 0.35,
                            mask_col,
                            true,
                        ),
                    }
                }
                painter.circle_filled(Pos2::new(x_2f, cy), 3.2, Color32::from_rgb(255, 180, 110));
                painter.text(
                    Pos2::new(x_2f, cy + half_h * 0.72 + tilt_y * 0.72 + 8.0),
                    Align2::CENTER_TOP,
                    "2f",
                    FontId::proportional(13.0),
                    Color32::from_rgb(255, 195, 130),
                );
            }

            // 4. Observation plane + Eye icon
            if info.is_xz {
                let band_col = Color32::from_rgba_unmultiplied(120, 240, 160, 45);
                let z_band_left = x_lens + 28.0;
                let z_band_right = (x_2f + 30.0).min(rect.right() - 48.0);
                painter.rect_filled(
                    egui::Rect::from_min_max(
                        Pos2::new(z_band_left, cy - half_h * 0.8),
                        Pos2::new(z_band_right, cy + half_h * 0.8),
                    ),
                    3.0,
                    band_col,
                );
                if let Some((z0, z1)) = info.xz_z_range {
                    painter.text(
                        Pos2::new(0.5 * (z_band_left + z_band_right), cy + half_h + tilt_y + 8.0),
                        Align2::CENTER_TOP,
                        format!("Сечение XZ: {} .. {}", format_length(z0), format_length(z1)),
                        FontId::proportional(11.5),
                        Color32::from_rgb(130, 240, 170),
                    );
                }
            } else {
                draw_tilted_plane(
                    &painter,
                    x_obs,
                    cy,
                    half_h * 0.92,
                    tilt_x * 0.92,
                    tilt_y * 0.92,
                    Color32::from_rgba_unmultiplied(110, 230, 150, 45),
                    Stroke::new(1.7, Color32::from_rgb(120, 240, 160)),
                    false,
                );
                draw_eye_icon(
                    &painter,
                    Pos2::new((x_obs + tilt_x + 22.0).min(rect.right() - 20.0), cy),
                    Color32::from_rgb(140, 240, 180),
                );
                painter.text(
                    Pos2::new(x_obs, cy + half_h * 0.92 + tilt_y + 8.0),
                    Align2::CENTER_TOP,
                    format!("Экран z = {}", format_length(info.z_obs)),
                    FontId::proportional(11.5),
                    Color32::from_rgb(140, 240, 170),
                );
            }

            // Top dimension brackets with actual physical distances
            let bracket_y = rect.top() + 26.0;
            let src_label = if info.mask_shape.is_some() {
                if info.mask_z_src > 0.0 {
                    format_length(info.mask_z_src)
                } else {
                    "z_src = 0".to_owned()
                }
            } else {
                "∞ / источник".to_owned()
            };
            draw_dim_bracket(
                &painter,
                x_src,
                x_lens,
                bracket_y,
                &src_label,
                Color32::from_rgb(185, 200, 220),
            );

            if let Some(f) = f_ref.filter(|&f| f > 0.0) {
                let f_str = format_length(f);
                draw_dim_bracket(
                    &painter,
                    x_lens,
                    x_f,
                    bracket_y,
                    &f_str,
                    Color32::from_rgb(255, 215, 110),
                );
                draw_dim_bracket(
                    &painter,
                    x_f,
                    x_2f,
                    bracket_y,
                    &f_str,
                    Color32::from_rgb(255, 195, 130),
                );
                if !info.is_xz && (x_obs - x_2f).abs() > 14.0 && x_obs > x_2f {
                    draw_dim_bracket(
                        &painter,
                        x_2f,
                        x_obs,
                        bracket_y,
                        &format_length(info.z_obs - 2.0 * f),
                        Color32::from_rgb(140, 240, 170),
                    );
                }
            }
        });
}

pub struct SchematicTelescopeInfo {
    pub lens_kind_label: &'static str,
    pub object_label: String,
    pub objective_d_m: f64,
    pub objective_f_m: f64,
    pub z_focus_m: f64,
    pub eyepiece_f_m: f64,
    pub gamma_mag: f64,
    pub d_exit_m: f64,
    pub tfov_label: String,
    pub filter_label: String,
    pub is_pinholes: bool,
    pub is_rect: bool,
    pub osa_z: Option<f64>,
    pub osa_cs_ratio: f64,
    pub focal_scan: bool,
}

/// Show an orthographic schematic window of the telescope optical train:
/// Object (infinity) -> Objective (+ optional OSA) -> Focus -> Eyepiece -> Eye.
pub fn show_telescope_schematic_window(
    ctx: &egui::Context,
    open: &mut bool,
    info: &SchematicTelescopeInfo,
) {
    egui::Window::new("Схема телескопа")
        .open(open)
        .default_size([720.0, 320.0])
        .min_size([500.0, 250.0])
        .resizable(true)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(format!(
                    "Объектив: {} (D = {}) | Γ = {:.1}× | D_вых = {} | TFOV = {} | Фильтр: {}",
                    info.lens_kind_label,
                    format_length(info.objective_d_m),
                    info.gamma_mag,
                    format_length(info.d_exit_m),
                    info.tfov_label,
                    info.filter_label,
                ));
            });

            let avail = ui.available_size().max(Vec2::new(420.0, 200.0));
            let (rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 4.0, Color32::from_rgb(16, 20, 28));

            let w = rect.width();
            let cy = rect.top() + rect.height() * 0.56;
            let half_h = (rect.height() * 0.27).clamp(36.0, 78.0);
            let tilt_x = 13.0_f32;
            let tilt_y = 13.0_f32;

            let x_obj = rect.left() + w * 0.10;
            let x_lens = rect.left() + w * 0.34;
            let x_foc = rect.left() + w * 0.62;
            let x_eye_lens = rect.left() + w * 0.77;
            let x_eye = (rect.left() + w * 0.91).min(rect.right() - 22.0);

            // Optical axis
            draw_dashed_line(
                &painter,
                Pos2::new(x_obj - 16.0, cy),
                Pos2::new(x_eye + 14.0, cy),
                5.0,
                5.0,
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 55)),
            );

            // 1. Distant object at infinity
            painter.circle_filled(Pos2::new(x_obj, cy), 12.0, Color32::from_rgb(235, 210, 140));
            painter.circle_stroke(
                Pos2::new(x_obj, cy),
                12.0,
                Stroke::new(1.2, Color32::from_rgb(255, 235, 180)),
            );
            painter.text(
                Pos2::new(x_obj, cy + half_h + tilt_y + 8.0),
                Align2::CENTER_TOP,
                format!("Объект (∞)\n{}", info.object_label),
                FontId::proportional(11.0),
                Color32::from_rgb(220, 225, 235),
            );

            // Incoming collimated rays (object -> objective) and converging cone (objective -> focus -> eyepiece -> eye)
            let ray_h = half_h * 0.66;
            let ray_stroke = Stroke::new(1.15, Color32::from_rgba_unmultiplied(110, 205, 255, 150));
            let ep_h = ray_h * 0.28;
            for sign in [-1.0_f32, 1.0_f32] {
                let y_in = cy + sign * ray_h;
                let y_ep = cy - sign * ep_h;
                // Parallel incoming
                draw_dashed_line(
                    &painter,
                    Pos2::new(x_obj + 18.0, y_in),
                    Pos2::new(x_lens, y_in),
                    5.0,
                    4.0,
                    ray_stroke,
                );
                // Objective -> Focus -> Eyepiece
                painter.line_segment([Pos2::new(x_lens, y_in), Pos2::new(x_foc, cy)], ray_stroke);
                painter.line_segment([Pos2::new(x_foc, cy), Pos2::new(x_eye_lens, y_ep)], ray_stroke);
                // Eyepiece -> Eye (collimated exit pupil)
                painter.line_segment([Pos2::new(x_eye_lens, y_ep), Pos2::new(x_eye, y_ep)], ray_stroke);
            }

            // 2. Objective lens plane
            draw_tilted_plane(
                &painter,
                x_lens,
                cy,
                half_h,
                tilt_x,
                tilt_y,
                Color32::from_rgba_unmultiplied(50, 90, 120, 60),
                Stroke::new(1.6, Color32::from_rgb(200, 220, 245)),
                false,
            );
            if info.is_rect {
                draw_tilted_plane(
                    &painter,
                    x_lens,
                    cy,
                    half_h * 0.52,
                    tilt_x * 0.52,
                    tilt_y * 0.52,
                    Color32::TRANSPARENT,
                    Stroke::new(1.3, Color32::from_rgb(130, 220, 255)),
                    false,
                );
            } else if info.is_pinholes {
                for ring_i in 1..=3 {
                    let frac = (ring_i as f32) / 3.5;
                    let n_dots = 6 * ring_i;
                    for d in 0..n_dots {
                        let a = 2.0 * PI * (d as f32) / (n_dots as f32);
                        let c = a.cos();
                        let s = a.sin();
                        let px = x_lens + tilt_x * 0.68 * frac * c;
                        let py = cy + half_h * 0.68 * frac * s - tilt_y * 0.68 * frac * c;
                        painter.circle_filled(
                            Pos2::new(px, py),
                            1.6,
                            Color32::from_rgb(140, 225, 255),
                        );
                    }
                }
            } else {
                for frac in [0.22_f32, 0.44, 0.66] {
                    draw_tilted_ellipse(
                        &painter,
                        x_lens,
                        cy,
                        tilt_x * frac,
                        half_h * frac,
                        tilt_y * frac,
                        Stroke::new(1.2, Color32::from_rgb(140, 220, 255)),
                        false,
                    );
                }
            }
            if info.osa_cs_ratio > 0.0 {
                let cs_frac = (info.osa_cs_ratio as f32).clamp(0.05, 0.85) * 0.66;
                draw_tilted_ellipse_filled(
                    &painter,
                    x_lens,
                    cy,
                    (tilt_x * cs_frac).max(2.0),
                    (half_h * cs_frac).max(3.5),
                    tilt_y * cs_frac,
                    Color32::from_rgb(35, 35, 42),
                    Stroke::new(1.2, Color32::from_rgb(255, 165, 60)),
                );
            }
            painter.text(
                Pos2::new(x_lens, cy + half_h + tilt_y + 8.0),
                Align2::CENTER_TOP,
                format!("Объектив\nD={}", format_length(info.objective_d_m)),
                FontId::proportional(11.0),
                Color32::from_rgb(210, 225, 245),
            );

            // Optional OSA
            if let Some(z_osa) = info.osa_z {
                let x_osa = x_lens + 0.72 * (x_foc - x_lens);
                let osa_color = Color32::from_rgb(255, 165, 60);
                let osa_stroke = Stroke::new(2.5, osa_color);
                let gap = 13.0_f32;
                painter.line_segment(
                    [Pos2::new(x_osa, cy - half_h * 0.85), Pos2::new(x_osa, cy - gap)],
                    osa_stroke,
                );
                painter.line_segment(
                    [Pos2::new(x_osa, cy + gap), Pos2::new(x_osa, cy + half_h * 0.85)],
                    osa_stroke,
                );
                painter.text(
                    Pos2::new(x_osa, cy - half_h * 0.85 - 4.0),
                    Align2::CENTER_BOTTOM,
                    format!("OSA\n{}", format_length(z_osa)),
                    FontId::proportional(10.5),
                    osa_color,
                );
            }

            // 3. Focal plane
            draw_dashed_line(
                &painter,
                Pos2::new(x_foc, cy - half_h * 0.5),
                Pos2::new(x_foc, cy + half_h * 0.5),
                4.0,
                4.0,
                Stroke::new(1.1, Color32::from_rgba_unmultiplied(255, 215, 110, 140)),
            );
            if info.focal_scan {
                painter.circle_filled(Pos2::new(x_foc - 8.0, cy), 3.0, Color32::from_rgb(255, 95, 95));
                painter.circle_filled(Pos2::new(x_foc, cy), 3.2, Color32::from_rgb(120, 240, 120));
                painter.circle_filled(Pos2::new(x_foc + 8.0, cy), 3.0, Color32::from_rgb(100, 175, 255));
            } else {
                painter.circle_filled(Pos2::new(x_foc, cy), 3.5, Color32::from_rgb(255, 215, 110));
            }
            painter.text(
                Pos2::new(x_foc, cy + half_h + tilt_y + 8.0),
                Align2::CENTER_TOP,
                format!("Фокус\n{}", format_length(info.z_focus_m)),
                FontId::proportional(11.0),
                Color32::from_rgb(255, 215, 110),
            );

            // 4. Eyepiece (biconvex lens symbol)
            let ep_vis_h = half_h * 0.52;
            let ep_stroke = Stroke::new(1.8, Color32::from_rgb(130, 235, 185));
            let n_arc = 16usize;
            let mut left_arc = Vec::with_capacity(n_arc + 1);
            let mut right_arc = Vec::with_capacity(n_arc + 1);
            for i in 0..=n_arc {
                let t = -1.0 + 2.0 * (i as f32) / (n_arc as f32);
                let y = cy + t * ep_vis_h;
                let bulge = 6.0 * (1.0 - t * t);
                left_arc.push(Pos2::new(x_eye_lens - bulge, y));
                right_arc.push(Pos2::new(x_eye_lens + bulge, y));
            }
            painter.add(egui::Shape::line(left_arc, ep_stroke));
            painter.add(egui::Shape::line(right_arc, ep_stroke));
            painter.text(
                Pos2::new(x_eye_lens, cy + half_h + tilt_y + 8.0),
                Align2::CENTER_TOP,
                format!("Окуляр\nf_e={}", format_length(info.eyepiece_f_m)),
                FontId::proportional(11.0),
                Color32::from_rgb(140, 240, 185),
            );

            // 5. Eye
            draw_eye_icon(&painter, Pos2::new(x_eye, cy), Color32::from_rgb(150, 235, 255));
            painter.text(
                Pos2::new(x_eye, cy + half_h + tilt_y + 8.0),
                Align2::CENTER_TOP,
                format!("Глаз\nD_вых={}", format_length(info.d_exit_m)),
                FontId::proportional(11.0),
                Color32::from_rgb(150, 235, 255),
            );

            // Top dimension brackets
            let bracket_y = rect.top() + 26.0;
            draw_dim_bracket(
                &painter,
                x_lens,
                x_foc,
                bracket_y,
                &format!("f_об ≈ {}", format_length(info.objective_f_m)),
                Color32::from_rgb(255, 215, 110),
            );
            draw_dim_bracket(
                &painter,
                x_foc,
                x_eye_lens,
                bracket_y,
                &format!("f_e = {}", format_length(info.eyepiece_f_m)),
                Color32::from_rgb(140, 240, 185),
            );
        });
}
