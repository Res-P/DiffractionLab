use std::time::{Duration, Instant};

use egui::{
    Align2, Color32, ColorImage, FontId, Pos2, Rect, ScrollArea, Stroke, TextureHandle,
    TextureOptions,
};

use rayon::prelude::*;

use crate::core::lens::{Lens, LensGeometry};
use crate::gpu::GpuDiffractionEngine;
use crate::telescope::color::{ToneMappingMode, hdr_xyz_to_color_image, planck_radiance, solar_spectrum};
use crate::telescope::objects::{
    PlanetPreset, RgbImageData, StarSpec, TelescopeObjectKind, generate_bright_disk,
    generate_jupiter_preset, generate_mars_preset, generate_moon_preset,
    generate_resolution_target,
};
use crate::telescope::psf_cache::{
    L3BuildJob, L3PsfCache, TelescopeFilter, TelescopeOsaConfig, WavelengthGridMode, compute_l3_key,
};
use crate::telescope::{render_extended_scene_xyz, render_stars_xyz};

use super::bench::compute_gpu_cooldown;
use super::colormap::{format_angle, save_color_image_png_dialog};
use super::schematic::{SchematicTelescopeInfo, show_telescope_schematic_window};

const ARCSEC_TO_RAD: f64 = std::f64::consts::PI / (180.0 * 3600.0);
const RAD_TO_ARCSEC: f64 = 1.0 / ARCSEC_TO_RAD;
const N_OBJ_GRID: usize = 256;
const N_PSF_GRID: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FilterChoice {
    Broadband,
    HAlpha,
    Oiii,
    SolarContinuum,
    Custom,
}

impl FilterChoice {
    fn label(self) -> &'static str {
        match self {
            Self::Broadband => "Широкополосный (400–700 нм)",
            Self::HAlpha => "H-α (656.3 нм, 7 нм)",
            Self::Oiii => "O-III (500.7 нм, 7 нм)",
            Self::SolarContinuum => "Solar Continuum (540 нм, 10 нм)",
            Self::Custom => "Произвольный",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TonemapChoice {
    Linear,
    Reinhard,
    Asinh,
}

impl TonemapChoice {
    fn label(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::Reinhard => "Reinhard",
            Self::Asinh => "Asinh (астро)",
        }
    }
}

pub struct TelescopeState {
    // Object settings
    object_kind: TelescopeObjectKind,
    disk_theta_arcsec: f64,
    disk_pure_white: bool,
    disk_temp_k: f64,
    target_theta_arcsec: f64,

    // Stars
    star_temp1_k: f64,
    double_star: bool,
    star_temp2_k: f64,
    star_sep_arcsec: f64,
    star_pa_deg: f64,
    star_delta_mag: f64,

    // Planet / Moon / Custom
    planet_preset: PlanetPreset,
    planet_theta_arcsec: f64,
    custom_image_path: String,
    custom_image_error: Option<String>,
    jupiter_img: Option<RgbImageData>,
    mars_img: Option<RgbImageData>,
    moon_img: Option<RgbImageData>,
    custom_img: Option<RgbImageData>,
    disk_img: Option<RgbImageData>,
    target_img: Option<RgbImageData>,

    // Eyepiece & Focuser
    eyepiece_f_mm: f64,
    afov_deg: f64,
    show_eyepiece_mask: bool,
    apply_eye_pupil: bool,
    z_focus_mm: f64,

    // Filter & Wavelength grid & OSA & Comparison
    filter_choice: FilterChoice,
    custom_filter_center_nm: f64,
    custom_filter_fwhm_nm: f64,
    grid_mode: WavelengthGridMode,
    use_osa_lens: bool,
    use_osa_ideal: bool,
    focal_scan: bool,
    focal_scan_adaptive_osa: bool,
    compare_ideal: bool,
    normalize_brightness: bool,
    show_schematic: bool,

    // Display (L4)
    exposure: f64,
    tonemap_choice: TonemapChoice,
    asinh_alpha: f64,

    // Angular camera in radians
    cam_cx_rad: f64,
    cam_cy_rad: f64,
    cam_half_rad: f64,

    // Caches
    l3_lens: Option<L3PsfCache>,
    l3_ideal: Option<L3PsfCache>,
    active_job: Option<(bool, L3BuildJob)>, // (is_ideal, job)
    next_gpu_allowed_at: Option<Instant>,
    hdr_dirty: bool,
    texture_dirty: bool,
    cached_hdr_xyz: Vec<[f64; 3]>,
    cached_hdr_w: usize,
    cached_hdr_h: usize,
    cached_hdr_half_rad: f64,
    cached_hdr_cx_rad: f64,
    cached_hdr_cy_rad: f64,
    texture: Option<TextureHandle>,
    save_status: Option<(bool, String)>,
    last_render_ms: f64,
    last_error: Option<String>,
    failed_l3_key: Option<u64>,
}

impl Default for TelescopeState {
    fn default() -> Self {
        Self {
            object_kind: TelescopeObjectKind::Planet,
            disk_theta_arcsec: 20.0,
            disk_pure_white: true,
            disk_temp_k: 6504.0,
            target_theta_arcsec: 40.0,
            star_temp1_k: 6000.0,
            double_star: true,
            star_temp2_k: 10000.0,
            star_sep_arcsec: 15.0,
            star_pa_deg: 25.0,
            star_delta_mag: 0.5,
            planet_preset: PlanetPreset::Jupiter,
            planet_theta_arcsec: 40.0,
            custom_image_path: String::new(),
            custom_image_error: None,
            jupiter_img: None,
            mars_img: None,
            moon_img: None,
            custom_img: None,
            disk_img: None,
            target_img: None,
            eyepiece_f_mm: 10.0,
            afov_deg: 60.0,
            show_eyepiece_mask: false,
            apply_eye_pupil: false,
            z_focus_mm: 100.0,
            filter_choice: FilterChoice::Broadband,
            custom_filter_center_nm: 550.0,
            custom_filter_fwhm_nm: 15.0,
            grid_mode: WavelengthGridMode::Preview,
            use_osa_lens: true,
            use_osa_ideal: false,
            focal_scan: false,
            focal_scan_adaptive_osa: true,
            compare_ideal: false,
            normalize_brightness: false,
            show_schematic: false,
            exposure: 1.5,
            tonemap_choice: TonemapChoice::Asinh,
            asinh_alpha: 12.0,
            cam_cx_rad: 0.0,
            cam_cy_rad: 0.0,
            cam_half_rad: 45.0 * ARCSEC_TO_RAD,
            l3_lens: None,
            l3_ideal: None,
            active_job: None,
            next_gpu_allowed_at: None,
            hdr_dirty: true,
            texture_dirty: true,
            cached_hdr_xyz: Vec::new(),
            cached_hdr_w: 0,
            cached_hdr_h: 0,
            cached_hdr_half_rad: 0.0,
            cached_hdr_cx_rad: 0.0,
            cached_hdr_cy_rad: 0.0,
            texture: None,
            save_status: None,
            last_render_ms: 0.0,
            last_error: None,
            failed_l3_key: None,
        }
    }
}

impl TelescopeState {
    pub fn on_lens_changed(&mut self, lens: &Lens) {
        if let Some(f0) = lens.focal_length {
            self.z_focus_mm = f0 * 1e3;
        }
        self.l3_lens = None;
        self.l3_ideal = None;
        self.active_job = None;
        self.last_error = None;
        self.failed_l3_key = None;
        self.hdr_dirty = true;
    }

    fn current_filter(&self) -> TelescopeFilter {
        match self.filter_choice {
            FilterChoice::Broadband => TelescopeFilter::Broadband,
            FilterChoice::HAlpha => TelescopeFilter::HAlpha,
            FilterChoice::Oiii => TelescopeFilter::OIII,
            FilterChoice::SolarContinuum => TelescopeFilter::SolarContinuum,
            FilterChoice::Custom => TelescopeFilter::Custom {
                center_nm: self.custom_filter_center_nm,
                fwhm_nm: self.custom_filter_fwhm_nm,
            },
        }
    }

    fn current_tonemap(&self) -> ToneMappingMode {
        match self.tonemap_choice {
            TonemapChoice::Linear => ToneMappingMode::Linear,
            TonemapChoice::Reinhard => ToneMappingMode::Reinhard,
            TonemapChoice::Asinh => ToneMappingMode::Asinh {
                alpha: self.asinh_alpha,
            },
        }
    }

    fn reset_view(&mut self, lens: &Lens) {
        self.cam_cx_rad = 0.0;
        self.cam_cy_rad = 0.0;
        let obj_half = match self.object_kind {
            TelescopeObjectKind::BrightDisk => 1.1 * self.disk_theta_arcsec * ARCSEC_TO_RAD,
            TelescopeObjectKind::ResolutionTarget => 1.0 * self.target_theta_arcsec * ARCSEC_TO_RAD,
            TelescopeObjectKind::Planet => 1.0 * self.planet_theta_arcsec * ARCSEC_TO_RAD,
            TelescopeObjectKind::Stars => {
                let rayleigh_as =
                    1.22 * lens.lambda_0 / (2.0 * lens.radius).max(1e-6) * RAD_TO_ARCSEC;
                let span_as = (self.star_sep_arcsec * 1.4).max(rayleigh_as * 8.0);
                0.5 * span_as * ARCSEC_TO_RAD
            }
        };
        self.cam_half_rad = obj_half.max(1e-6);
        self.hdr_dirty = true;
    }

    fn ensure_active_rgb_object_loaded(&mut self) {
        match self.object_kind {
            TelescopeObjectKind::BrightDisk | TelescopeObjectKind::Stars => {
                self.disk_img.get_or_insert_with(|| generate_bright_disk(256));
            }
            TelescopeObjectKind::ResolutionTarget => {
                self.target_img
                    .get_or_insert_with(|| generate_resolution_target(256));
            }
            TelescopeObjectKind::Planet => match self.planet_preset {
                PlanetPreset::Jupiter => {
                    self.jupiter_img
                        .get_or_insert_with(|| generate_jupiter_preset(512));
                }
                PlanetPreset::Mars => {
                    self.mars_img
                        .get_or_insert_with(|| generate_mars_preset(512));
                }
                PlanetPreset::Moon => {
                    self.moon_img
                        .get_or_insert_with(|| generate_moon_preset(512));
                }
                PlanetPreset::Custom => {
                    if self.custom_img.is_none() {
                        self.jupiter_img
                            .get_or_insert_with(|| generate_jupiter_preset(512));
                    }
                }
            },
        }
    }

    fn active_rgb_object(&self) -> (&RgbImageData, f64) {
        match self.object_kind {
            TelescopeObjectKind::BrightDisk => (
                self.disk_img.as_ref().expect("disk_img loaded"),
                self.disk_theta_arcsec * ARCSEC_TO_RAD,
            ),
            TelescopeObjectKind::ResolutionTarget => (
                self.target_img.as_ref().expect("target_img loaded"),
                self.target_theta_arcsec * ARCSEC_TO_RAD,
            ),
            TelescopeObjectKind::Planet => {
                let img = match self.planet_preset {
                    PlanetPreset::Jupiter => self.jupiter_img.as_ref().expect("jupiter_img loaded"),
                    PlanetPreset::Mars => self.mars_img.as_ref().expect("mars_img loaded"),
                    PlanetPreset::Moon => self.moon_img.as_ref().expect("moon_img loaded"),
                    PlanetPreset::Custom => self
                        .custom_img
                        .as_ref()
                        .unwrap_or_else(|| self.jupiter_img.as_ref().expect("jupiter_img loaded")),
                };
                (img, self.planet_theta_arcsec * ARCSEC_TO_RAD)
            }
            TelescopeObjectKind::Stars => (
                self.disk_img.as_ref().expect("disk_img loaded"),
                10.0 * ARCSEC_TO_RAD,
            ),
        }
    }

    fn current_stars(&self) -> Vec<StarSpec> {
        let mut stars = vec![StarSpec {
            theta_x_rad: if self.double_star {
                -0.5 * self.star_sep_arcsec * ARCSEC_TO_RAD * (self.star_pa_deg.to_radians()).cos()
            } else {
                0.0
            },
            theta_y_rad: if self.double_star {
                -0.5 * self.star_sep_arcsec * ARCSEC_TO_RAD * (self.star_pa_deg.to_radians()).sin()
            } else {
                0.0
            },
            magnitude: 0.0,
            temp_k: self.star_temp1_k,
        }];
        if self.double_star {
            stars.push(StarSpec {
                theta_x_rad: -stars[0].theta_x_rad,
                theta_y_rad: -stars[0].theta_y_rad,
                magnitude: self.star_delta_mag,
                temp_k: self.star_temp2_k,
            });
        }
        stars
    }

    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        engine: &GpuDiffractionEngine,
        lens: &Lens,
        lens_version: u64,
        bench_osa: Option<(f64, f64, f64)>,
        gpu_load_limit_pct: u32,
    ) {
        let z_focus = (self.z_focus_mm * 1e-3).max(1e-3);
        let gamma_mag = z_focus / (self.eyepiece_f_mm.max(0.5) * 1e-3);
        let d_lens = 2.0 * lens.radius;
        let d_exit = d_lens / gamma_mag.max(1e-6);
        let d_eye = 6e-3_f64;
        let d_eff = if self.apply_eye_pupil {
            d_lens.min(gamma_mag * d_eye)
        } else {
            d_lens
        };
        let max_ap_radius = 0.5 * d_eff;
        let tfov_rad = self.afov_deg.to_radians() / gamma_mag.max(1e-6);

        let active_use_osa = if self.compare_ideal {
            self.use_osa_ideal
        } else {
            self.use_osa_lens
        };
        let osa_cfg = if active_use_osa
            && let Some((z_osa, r_osa, r_cs)) = bench_osa
        {
            TelescopeOsaConfig {
                enabled: true,
                z_osa,
                r_osa,
                r_cs,
            }
        } else {
            TelescopeOsaConfig::default()
        };

        let filter = self.current_filter();

        egui::Panel::left("telescope_controls")
            .resizable(true)
            .default_size(315.0)
            .min_size(270.0)
            .show(ui, |ui| {
                ScrollArea::vertical().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.heading("Телескоп (L3/L4)");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.toggle_value(&mut self.show_schematic, "Схема")
                                .on_hover_text("Открыть оптическую схему телескопа (объект -> объектив -> окуляр)");
                        });
                    });
                    ui.separator();

                    // --- Object ---
                    egui::ComboBox::from_label("Объект")
                        .selected_text(self.object_kind.label())
                        .show_ui(ui, |ui| {
                            for kind in [
                                TelescopeObjectKind::Planet,
                                TelescopeObjectKind::Stars,
                                TelescopeObjectKind::BrightDisk,
                                TelescopeObjectKind::ResolutionTarget,
                            ] {
                                if ui
                                    .selectable_value(&mut self.object_kind, kind, kind.label())
                                    .changed()
                                {
                                    self.reset_view(lens);
                                }
                            }
                        })
                        .response
                        .on_hover_text("Выбор наблюдаемого астрономического или тестового объекта");

                    match self.object_kind {
                        TelescopeObjectKind::BrightDisk => {
                            ui.horizontal(|ui| {
                                ui.label("Диаметр Θ (\"):");
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut self.disk_theta_arcsec)
                                            .speed(0.5)
                                            .range(0.5..=3600.0),
                                    )
                                    .on_hover_text("Угловой диаметр светлого диска в угловых секундах")
                                    .changed()
                                {
                                    self.hdr_dirty = true;
                                }
                            });
                            self.hdr_dirty |= ui
                                .checkbox(&mut self.disk_pure_white, "Белый свет (D65)")
                                .on_hover_text("Использовать стандартный дневной спектр D65 вместо спектра Планка")
                                .changed();
                            if !self.disk_pure_white {
                                ui.horizontal(|ui| {
                                    ui.label("T (К):");
                                    self.hdr_dirty |= ui
                                        .add(
                                            egui::DragValue::new(&mut self.disk_temp_k)
                                                .speed(50.0)
                                                .range(1500.0..=30000.0),
                                        )
                                        .on_hover_text("Цветовая температура абсолютно чёрного тела (К)")
                                        .changed();
                                });
                            }
                        }
                        TelescopeObjectKind::ResolutionTarget => {
                            ui.horizontal(|ui| {
                                ui.label("Размер Θ (\"):");
                                self.hdr_dirty |= ui
                                    .add(
                                        egui::DragValue::new(&mut self.target_theta_arcsec)
                                            .speed(0.5)
                                            .range(1.0..=3600.0),
                                    )
                                    .on_hover_text("Угловой размер тестовой миры со штрихами и звездой Сименса")
                                    .changed();
                            });
                        }
                        TelescopeObjectKind::Stars => {
                            ui.horizontal(|ui| {
                                ui.label("T1 (К):");
                                self.hdr_dirty |= ui
                                    .add(
                                        egui::DragValue::new(&mut self.star_temp1_k)
                                            .speed(100.0)
                                            .range(2000.0..=35000.0),
                                    )
                                    .on_hover_text("Температура фотосферы главной звезды (К)")
                                    .changed();
                            });
                            self.hdr_dirty |= ui
                                .checkbox(&mut self.double_star, "Двойная звезда")
                                .on_hover_text("Включить второй компонент для проверки углового разрешения")
                                .changed();
                            if self.double_star {
                                ui.horizontal(|ui| {
                                    ui.label("T2 (К):");
                                    self.hdr_dirty |= ui
                                        .add(
                                            egui::DragValue::new(&mut self.star_temp2_k)
                                                .speed(100.0)
                                                .range(2000.0..=35000.0),
                                        )
                                        .on_hover_text("Температура фотосферы второй звезды (К)")
                                        .changed();
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Разделение (\"):");
                                    self.hdr_dirty |= ui
                                        .add(
                                            egui::DragValue::new(&mut self.star_sep_arcsec)
                                                .speed(0.2)
                                                .range(0.05..=600.0),
                                        )
                                        .on_hover_text("Угловое расстояние между компонентами двойной звезды")
                                        .changed();
                                });
                                ui.horizontal(|ui| {
                                    ui.label("Угол PA (°):");
                                    self.hdr_dirty |= ui
                                        .add(
                                            egui::DragValue::new(&mut self.star_pa_deg)
                                                .speed(1.0)
                                                .range(0.0..=360.0),
                                        )
                                        .on_hover_text("Позиционный угол пары звёзд (градусы)")
                                        .changed();
                                    ui.label("Δm:");
                                    self.hdr_dirty |= ui
                                        .add(
                                            egui::DragValue::new(&mut self.star_delta_mag)
                                                .speed(0.05)
                                                .range(-5.0..=10.0),
                                        )
                                        .on_hover_text("Разница звёздных величин (Δm > 0 — вторая звезда тусклее)")
                                        .changed();
                                });
                            }
                        }
                        TelescopeObjectKind::Planet => {
                            egui::ComboBox::from_label("Пресет")
                                .selected_text(self.planet_preset.label())
                                .show_ui(ui, |ui| {
                                    for p in [
                                        PlanetPreset::Jupiter,
                                        PlanetPreset::Mars,
                                        PlanetPreset::Moon,
                                        PlanetPreset::Custom,
                                    ] {
                                        if ui
                                            .selectable_value(&mut self.planet_preset, p, p.label())
                                            .changed()
                                        {
                                            if p != PlanetPreset::Custom {
                                                self.planet_theta_arcsec = p.default_theta_arcsec();
                                            }
                                            self.reset_view(lens);
                                        }
                                    }
                                })
                                .response
                                .on_hover_text("Выбор планеты, Луны или собственного изображения PNG/JPG");
                            ui.horizontal(|ui| {
                                ui.label("Диаметр Θ (\"):");
                                self.hdr_dirty |= ui
                                    .add(
                                        egui::DragValue::new(&mut self.planet_theta_arcsec)
                                            .speed(0.5)
                                            .range(1.0..=5000.0),
                                    )
                                    .on_hover_text("Видимый угловой размер объекта на небесной сфере")
                                    .changed();
                            });
                            if self.planet_preset == PlanetPreset::Custom {
                                ui.horizontal(|ui| {
                                    if ui
                                        .button("Выбрать файл…")
                                        .on_hover_text("Открыть системное окно выбора изображения PNG или JPG")
                                        .clicked()
                                        && let Some(path) = rfd::FileDialog::new()
                                            .add_filter("Изображения", &["png", "jpg", "jpeg"])
                                            .pick_file()
                                    {
                                        let p_str = path.display().to_string();
                                        self.custom_image_path = p_str.clone();
                                        match RgbImageData::from_file(&p_str) {
                                            Ok(img) => {
                                                self.custom_img = Some(img);
                                                self.custom_image_error = None;
                                                self.hdr_dirty = true;
                                            }
                                            Err(e) => self.custom_image_error = Some(e),
                                        }
                                    }
                                    if !self.custom_image_path.is_empty() {
                                        let fname = std::path::Path::new(&self.custom_image_path)
                                            .file_name()
                                            .and_then(|s| s.to_str())
                                            .unwrap_or(&self.custom_image_path);
                                        ui.small(fname);
                                    }
                                });
                                if let Some(err) = &self.custom_image_error {
                                    ui.colored_label(Color32::RED, err);
                                }
                            }
                        }
                    }

                    ui.separator();
                    // --- Eyepiece & Focuser ---
                    ui.strong("Окуляр и фокусёр");
                    let f0_mm = lens.focal_length.map_or(100.0, |f| f * 1e3);
                    ui.horizontal(|ui| {
                        ui.label("z_focus (мм):");
                        ui.add(
                            egui::Slider::new(
                                &mut self.z_focus_mm,
                                (0.4 * f0_mm).max(1.0)..=(1.6 * f0_mm).max(10.0),
                            ),
                        )
                        .on_hover_text("Положение фокальной плоскости окуляра/датчика относительно объектива");
                        if ui.small_button("В фокус f0").on_hover_text("Совместить фокусёр с расчётным фокусом f0").clicked() {
                            self.z_focus_mm = f0_mm;
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Окуляр f_e (мм):");
                        if ui
                            .add(
                                egui::DragValue::new(&mut self.eyepiece_f_mm)
                                    .speed(0.2)
                                    .range(1.0..=200.0),
                            )
                            .on_hover_text("Фокусное расстояние окуляра (определяет увеличение Γ = z_focus / f_e)")
                            .changed()
                            && self.show_eyepiece_mask
                        {
                            self.texture_dirty = true;
                        }
                        ui.label("AFOV (°):");
                        if ui
                            .add(
                                egui::DragValue::new(&mut self.afov_deg)
                                    .speed(1.0)
                                    .range(20.0..=110.0),
                            )
                            .on_hover_text("Видимое поле зрения окуляра в градусах")
                            .changed()
                            && self.show_eyepiece_mask
                        {
                            self.texture_dirty = true;
                        }
                    });
                    self.texture_dirty |= ui
                        .checkbox(&mut self.show_eyepiece_mask, "Окулярный вырез (круг)")
                        .on_hover_text("Показать полевую диафрагму окуляра (истинное поле зрения TFOV)")
                        .changed();
                    ui.checkbox(&mut self.apply_eye_pupil, "Учитывать зрачок глаза (6 мм)")
                        .on_hover_text("Обрезать действующую апертуру объектива, если выходной зрачок больше 6 мм");
                    ui.small(format!(
                        "Γ = {:.1}× | D_exit = {:.2} мм | D_eff = {:.2} мм | TFOV = {}",
                        gamma_mag,
                        d_exit * 1e3,
                        d_eff * 1e3,
                        format_angle(tfov_rad),
                    ));

                    ui.separator();
                    // --- Filter & Wavelength Grid & OSA ---
                    ui.strong("Фильтр, сетка λ и OSA");
                    egui::ComboBox::from_label("Фильтр")
                        .selected_text(self.filter_choice.label())
                        .show_ui(ui, |ui| {
                            for fc in [
                                FilterChoice::Broadband,
                                FilterChoice::HAlpha,
                                FilterChoice::Oiii,
                                FilterChoice::SolarContinuum,
                                FilterChoice::Custom,
                            ] {
                                if ui
                                    .selectable_value(&mut self.filter_choice, fc, fc.label())
                                    .changed()
                                {
                                    self.hdr_dirty = true;
                                }
                            }
                        })
                        .response
                        .on_hover_text("Спектральный фильтр телескопа (узкополосные фильтры устраняют хроматизм FZP/сита)");
                    if self.filter_choice == FilterChoice::Custom {
                        ui.horizontal(|ui| {
                            ui.label("λc (нм):");
                            self.hdr_dirty |= ui
                                .add(
                                    egui::DragValue::new(&mut self.custom_filter_center_nm)
                                        .speed(1.0)
                                        .range(10.0..=1500.0),
                                )
                                .on_hover_text("Центральная длина волны фильтра (от 10 нм рентген/EUV до 1500 нм)")
                                .changed();
                            ui.label("Δλ (нм):");
                            self.hdr_dirty |= ui
                                .add(
                                    egui::DragValue::new(&mut self.custom_filter_fwhm_nm)
                                        .speed(0.25)
                                        .range(0.0..=200.0),
                                )
                                .on_hover_text("Ширина полосы пропускания FWHM (0 нм — строго монохроматический режим)")
                                .changed();
                        });
                    }
                    egui::ComboBox::from_label("Сетка длин волн")
                        .selected_text(self.grid_mode.label())
                        .show_ui(ui, |ui| {
                            for gm in [
                                WavelengthGridMode::Preview,
                                WavelengthGridMode::Quality,
                                WavelengthGridMode::Narrowband,
                            ] {
                                ui.selectable_value(&mut self.grid_mode, gm, gm.label());
                            }
                        })
                        .response
                        .on_hover_text("Число монохроматических длин волн для расчёта полихроматической PSF");
                    let osa_flag = if self.compare_ideal {
                        &mut self.use_osa_ideal
                    } else {
                        &mut self.use_osa_lens
                    };
                    ui.checkbox(osa_flag, "Использовать OSA со стенда")
                        .on_hover_text("Применить центральный экран и диафрагму порядков OSA с вкладки «Оптический стенд»");
                    if *osa_flag {
                        if let Some((z_osa, r_osa, r_cs)) = bench_osa {
                            ui.small(format!(
                                "OSA активна: z={:.1} мм, D_OSA={:.2} мм, центр.экран={:.2} мм",
                                z_osa * 1e3,
                                2.0 * r_osa * 1e3,
                                2.0 * r_cs * 1e3,
                            ));
                            if z_osa >= z_focus {
                                ui.colored_label(
                                    Color32::from_rgb(255, 165, 60),
                                    "⚠ OSA находится за плоскостью фокуса и неактивна.",
                                );
                            } else if r_osa < max_ap_radius * (1.0 - z_osa / z_focus) * 0.98 {
                                ui.colored_label(
                                    Color32::from_rgb(255, 195, 90),
                                    "⚠ D_OSA обрезает конус m=+1 (уменьшает эффективную апертуру).",
                                );
                            }
                        } else {
                            ui.small("На стенде OSA сейчас выключена.");
                        }
                    }

                    ui.checkbox(
                        &mut self.focal_scan,
                        "Фокальное сканирование (z_k = f(λ_k))",
                    )
                    .on_hover_text(
                        "Считает каждую λ_k в её собственном фокусе с пересчётом масштаба (апохроматическая склейка для FZP / фотонного сита)",
                    );
                    if self.focal_scan {
                        ui.indent("focal_scan_osa_indent", |ui| {
                            ui.checkbox(
                                &mut self.focal_scan_adaptive_osa,
                                "Подстраивать OSA под каждую λ_k",
                            )
                            .on_hover_text(
                                "Автоматически сдвигает z_OSA и D_OSA под оптимальный порядок m=+1 для каждой длины волны λ_k",
                            );
                        });
                    }

                    if ui
                        .checkbox(
                            &mut self.compare_ideal,
                            "Сравнить с идеальной линзой (того же D, f0)",
                        )
                        .on_hover_text("Мгновенно переключить объектив на эталонную безаберрационную линзу")
                        .changed()
                    {
                        self.hdr_dirty = true;
                    }
                    self.texture_dirty |= ui
                        .checkbox(
                            &mut self.normalize_brightness,
                            "Нормализовать яркость (сравнение качества)",
                        )
                        .on_hover_text(
                            "Выравнивает пиковую яркость кадра, чтобы сравнивать чистоту и контраст деталей, а не потери света",
                        )
                        .changed();

                    ui.separator();
                    // --- Tonemapping & Exposure (L4) ---
                    ui.strong("Экспозиция и тонмаппинг (L4)");
                    self.texture_dirty |= ui
                        .add(
                            egui::Slider::new(&mut self.exposure, 1e-3..=1e4)
                                .logarithmic(true)
                                .text("Экспозиция"),
                        )
                        .on_hover_text("Множитель яркости изображения")
                        .changed();
                    ui.horizontal(|ui| {
                        for tm in [
                            TonemapChoice::Linear,
                            TonemapChoice::Reinhard,
                            TonemapChoice::Asinh,
                        ] {
                            self.texture_dirty |= ui
                                .selectable_value(&mut self.tonemap_choice, tm, tm.label())
                                .on_hover_text("Кривая тональной компрессии HDR -> sRGB")
                                .changed();
                        }
                    });
                    if self.tonemap_choice == TonemapChoice::Asinh {
                        self.texture_dirty |= ui
                            .add(
                                egui::Slider::new(&mut self.asinh_alpha, 0.5..=200.0)
                                    .logarithmic(true)
                                    .text("α (asinh)"),
                            )
                            .on_hover_text("Крутизна астрономической кривой asinh")
                            .changed();
                    }

                    ui.add_space(6.0);
                    if ui.button("Reset View").on_hover_text("Сбросить масштаб и центр поля зрения").clicked() {
                        self.reset_view(lens);
                    }
                    if let Some((_, job)) = &self.active_job {
                        ui.add_space(6.0);
                        ui.add(egui::ProgressBar::new(job.progress()).text(job.status_text()));
                    } else if self.last_render_ms > 0.0 {
                        ui.add_space(4.0);
                        ui.small(format!("Кадр L4: {:.1} мс", self.last_render_ms));
                    }
                    if let Some((ok, msg)) = &self.save_status {
                        let col = if *ok {
                            Color32::from_rgb(120, 220, 140)
                        } else {
                            Color32::RED
                        };
                        ui.small(egui::RichText::new(msg).color(col));
                    }
                    if let Some(err) = &self.last_error {
                        ui.colored_label(Color32::RED, err);
                    }
                });
            });

        // Determine L3 grid step dx_grid satisfying Nyquist for the object / FOV
        let dx_grid = if self.object_kind == TelescopeObjectKind::Stars {
            (0.25 * lens.lambda_0 * z_focus / d_eff.max(1e-6)).max(1e-7)
        } else {
            let fov_span_rad = match self.object_kind {
                TelescopeObjectKind::BrightDisk => {
                    (1.5 * self.disk_theta_arcsec * ARCSEC_TO_RAD).max(2e-6)
                }
                TelescopeObjectKind::ResolutionTarget => {
                    (1.4 * self.target_theta_arcsec * ARCSEC_TO_RAD).max(2e-6)
                }
                TelescopeObjectKind::Planet => {
                    (1.4 * self.planet_theta_arcsec * ARCSEC_TO_RAD).max(2e-6)
                }
                TelescopeObjectKind::Stars => unreachable!(),
            };
            (z_focus * fov_span_rad / (N_OBJ_GRID as f64)).max(1e-8)
        };

        let want_ideal = self.compare_ideal;
        let effective_lens: Lens = if want_ideal {
            let f0 = lens.focal_length.unwrap_or(z_focus);
            Lens::ideal_lens(2.0 * lens.radius, f0, lens.lambda_0)
        } else {
            lens.clone()
        };

        let target_key = compute_l3_key(
            lens_version,
            want_ideal,
            z_focus,
            dx_grid,
            max_ap_radius,
            osa_cfg,
            self.grid_mode,
            filter,
            self.focal_scan,
            self.focal_scan_adaptive_osa,
        );

        let cache_ready = if want_ideal {
            self.l3_ideal.as_ref().is_some_and(|c| c.key == target_key)
        } else {
            self.l3_lens.as_ref().is_some_and(|c| c.key == target_key)
        };

        let now = Instant::now();
        let gpu_throttled = if gpu_load_limit_pct >= 100 {
            self.next_gpu_allowed_at = None;
            false
        } else if let Some(allowed_at) = self.next_gpu_allowed_at
            && now < allowed_at
        {
            ui.ctx().request_repaint_after(allowed_at - now);
            true
        } else {
            false
        };

        if cache_ready {
            if self.active_job.as_ref().is_some_and(|(is_id, _)| *is_id == want_ideal) {
                self.active_job = None;
            }
        } else if !gpu_throttled && self.failed_l3_key != Some(target_key) {
            let job_matches = self
                .active_job
                .as_ref()
                .is_some_and(|(is_id, j)| *is_id == want_ideal && j.key == target_key);
            if !job_matches {
                self.last_error = None;
                let job = L3BuildJob::new(
                    target_key,
                    effective_lens,
                    z_focus,
                    dx_grid,
                    N_OBJ_GRID,
                    N_PSF_GRID,
                    max_ap_radius,
                    osa_cfg,
                    self.grid_mode,
                    filter,
                    self.focal_scan,
                    self.focal_scan_adaptive_osa,
                );
                self.active_job = Some((want_ideal, job));
            }
            if let Some((is_id, mut job)) = self.active_job.take() {
                let budget = if gpu_load_limit_pct >= 100 {
                    Duration::from_millis(45)
                } else {
                    let ms = (30 * gpu_load_limit_pct / 100).clamp(8, 28) as u64;
                    Duration::from_millis(ms)
                };
                let t_gpu = Instant::now();
                let mut built_opt: Option<L3PsfCache> = None;
                let mut had_err: Option<String> = None;
                loop {
                    match job.step_work(engine, 2) {
                        Ok(Some(built)) => {
                            built_opt = Some(built);
                            break;
                        }
                        Ok(None) => {
                            if t_gpu.elapsed() >= budget {
                                break;
                            }
                        }
                        Err(e) => {
                            had_err = Some(e);
                            break;
                        }
                    }
                }

                if let Some(e) = had_err {
                    self.last_error = Some(e);
                    self.failed_l3_key = Some(target_key);
                } else if let Some(built) = built_opt {
                    self.last_error = None;
                    self.failed_l3_key = None;
                    if is_id {
                        self.l3_ideal = Some(built);
                    } else {
                        self.l3_lens = Some(built);
                    }
                    self.hdr_dirty = true;
                    if gpu_load_limit_pct < 100 {
                        let cooldown = compute_gpu_cooldown(t_gpu.elapsed(), gpu_load_limit_pct);
                        self.next_gpu_allowed_at = Some(Instant::now() + cooldown);
                    }
                } else {
                    self.active_job = Some((is_id, job));
                    if gpu_load_limit_pct < 100 {
                        let _ = engine.wait_idle();
                        let cooldown = compute_gpu_cooldown(t_gpu.elapsed(), gpu_load_limit_pct);
                        self.next_gpu_allowed_at = Some(Instant::now() + cooldown);
                        ui.ctx().request_repaint_after(cooldown);
                    } else {
                        ui.ctx().request_repaint();
                    }
                }
            }
        }

        // Recompute HDR XYZ buffer from L3 cache if dirty
        if self.hdr_dirty && self.object_kind != TelescopeObjectKind::Stars {
            self.ensure_active_rgb_object_loaded();
        }
        let active_cache = if want_ideal {
            self.l3_ideal.as_ref()
        } else {
            self.l3_lens.as_ref()
        };
        if self.hdr_dirty
            && let Some(cache) = active_cache
        {
            self.hdr_dirty = false;
            let t0 = Instant::now();
            if self.object_kind == TelescopeObjectKind::Stars {
                let stars = self.current_stars();
                let res_n = 512usize;
                let tx0 = self.cam_cx_rad - self.cam_half_rad;
                let tx1 = self.cam_cx_rad + self.cam_half_rad;
                let ty0 = self.cam_cy_rad - self.cam_half_rad;
                let ty1 = self.cam_cy_rad + self.cam_half_rad;
                self.cached_hdr_xyz =
                    render_stars_xyz(cache, &stars, filter, res_n, res_n, tx0, tx1, ty0, ty1);
                self.cached_hdr_w = res_n;
                self.cached_hdr_h = res_n;
                self.cached_hdr_half_rad = self.cam_half_rad;
                self.cached_hdr_cx_rad = self.cam_cx_rad;
                self.cached_hdr_cy_rad = self.cam_cy_rad;
            } else {
                let disk_pure_white = self.disk_pure_white;
                let disk_temp_k = self.disk_temp_k;
                let obj_kind = self.object_kind;
                let (obj_rgb, obj_theta_rad) = self.active_rgb_object();
                let full_xyz = render_extended_scene_xyz(
                    cache,
                    obj_rgb,
                    obj_theta_rad,
                    |l_nm| {
                        if obj_kind == TelescopeObjectKind::BrightDisk && !disk_pure_white {
                            planck_radiance(l_nm * 1e-9, disk_temp_k)
                                / planck_radiance(555e-9, disk_temp_k).max(1e-30)
                        } else {
                            solar_spectrum(l_nm)
                        }
                    },
                    filter,
                );
                let full_half_rad = 0.5 * (cache.n_obj as f64) * cache.dx_grid / cache.z_focus;
                self.cached_hdr_xyz = full_xyz;
                self.cached_hdr_w = cache.n_obj;
                self.cached_hdr_h = cache.n_obj;
                self.cached_hdr_half_rad = full_half_rad;
                self.cached_hdr_cx_rad = 0.0;
                self.cached_hdr_cy_rad = 0.0;
            }
            self.last_render_ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.texture_dirty = true;
        }

        // Rebuild texture if L4 parameters changed
        let disp_n = 512usize;
        let build_display_image = |state: &Self| -> ColorImage {
            let eye_r = if state.show_eyepiece_mask {
                let r_norm = (0.5 * tfov_rad / state.cam_half_rad.max(1e-9)).clamp(0.1, 1.0);
                Some(r_norm as f32)
            } else {
                None
            };
            let eff_exposure = if state.normalize_brightness {
                let max_y = state
                    .cached_hdr_xyz
                    .iter()
                    .map(|c| c[1])
                    .fold(0.0_f64, f64::max);
                if max_y > 1e-18 {
                    state.exposure / max_y
                } else {
                    state.exposure
                }
            } else {
                state.exposure
            };
            let direct_stars = state.object_kind == TelescopeObjectKind::Stars
                && state.cached_hdr_w == disp_n
                && (state.cached_hdr_half_rad - state.cam_half_rad).abs() < 1e-12
                && (state.cached_hdr_cx_rad - state.cam_cx_rad).abs() < 1e-12
                && (state.cached_hdr_cy_rad - state.cam_cy_rad).abs() < 1e-12;
            if direct_stars {
                hdr_xyz_to_color_image(
                    disp_n,
                    disp_n,
                    &state.cached_hdr_xyz,
                    eff_exposure,
                    state.current_tonemap(),
                    eye_r,
                )
            } else {
                let disp_xyz = resample_hdr_xyz(
                    &state.cached_hdr_xyz,
                    state.cached_hdr_w,
                    state.cached_hdr_h,
                    state.cached_hdr_cx_rad,
                    state.cached_hdr_cy_rad,
                    state.cached_hdr_half_rad,
                    state.cam_cx_rad,
                    state.cam_cy_rad,
                    state.cam_half_rad,
                    disp_n,
                );
                hdr_xyz_to_color_image(
                    disp_n,
                    disp_n,
                    &disp_xyz,
                    eff_exposure,
                    state.current_tonemap(),
                    eye_r,
                )
            }
        };

        if self.texture_dirty && !self.cached_hdr_xyz.is_empty() {
            self.texture_dirty = false;
            let img = build_display_image(self);
            match &mut self.texture {
                Some(tex) => tex.set(img, TextureOptions::LINEAR),
                None => {
                    self.texture = Some(ui.ctx().load_texture(
                        "telescope_tex",
                        img,
                        TextureOptions::LINEAR,
                    ));
                }
            }
        }

        // Central Viewport
        let mut full_vp_rect = Rect::NOTHING;
        egui::CentralPanel::default().show(ui, |ui| {
            let avail = ui.available_size();
            let side = avail.x.min(avail.y).max(64.0);
            let (rect, response) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());
            full_vp_rect = rect;
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 0.0, Color32::from_rgb(6, 7, 10));

            let view_rect = Rect::from_center_size(rect.center(), egui::vec2(side, side));
            if let Some(tex) = &self.texture {
                painter.image(
                    tex.id(),
                    view_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }

            // Zoom to cursor
            if response.hovered() {
                let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll_y.abs() > 0.01 {
                    let factor = (-scroll_y as f64 * 0.0025).exp();
                    self.cam_half_rad = (self.cam_half_rad * factor).clamp(1e-8, 0.2);
                    if self.object_kind == TelescopeObjectKind::Stars {
                        self.hdr_dirty = true;
                    } else {
                        self.texture_dirty = true;
                    }
                }
            }
            // Pan
            if response.dragged_by(egui::PointerButton::Primary) {
                let d = response.drag_delta();
                if d.length_sq() > 0.0 {
                    let scale = (2.0 * self.cam_half_rad) / (side as f64);
                    self.cam_cx_rad -= (d.x as f64) * scale;
                    self.cam_cy_rad += (d.y as f64) * scale;
                    if self.object_kind == TelescopeObjectKind::Stars {
                        self.hdr_dirty = true;
                    } else {
                        self.texture_dirty = true;
                    }
                }
            }

            // Angular scale bar
            let target_rad = 2.0 * self.cam_half_rad * 0.18;
            let bar_rad = nice_angle(target_rad);
            let bar_px = ((bar_rad / (2.0 * self.cam_half_rad)) as f32) * side;
            if bar_px > 12.0 && bar_px < side * 0.6 {
                let p0 = Pos2::new(view_rect.left() + 14.0, view_rect.bottom() - 16.0);
                let p1 = Pos2::new(p0.x + bar_px, p0.y);
                let stroke = Stroke::new(2.0, Color32::WHITE);
                painter.line_segment([p0, p1], stroke);
                painter.line_segment([Pos2::new(p0.x, p0.y - 4.0), Pos2::new(p0.x, p0.y + 4.0)], stroke);
                painter.line_segment([Pos2::new(p1.x, p1.y - 4.0), Pos2::new(p1.x, p1.y + 4.0)], stroke);
                painter.text(
                    Pos2::new(0.5 * (p0.x + p1.x), p0.y - 6.0),
                    Align2::CENTER_BOTTOM,
                    format_angle(bar_rad),
                    FontId::proportional(12.0),
                    Color32::WHITE,
                );
            }
        });

        // Top-left PNG Save button over viewport
        if !self.cached_hdr_xyz.is_empty() && full_vp_rect.width() > 80.0 {
            egui::Area::new(ui.scope_id().with("telescope_save_png_btn"))
                .order(egui::Order::Foreground)
                .fixed_pos(full_vp_rect.left_top() + egui::vec2(10.0, 10.0))
                .show(ui.ctx(), |ui| {
                    if ui
                        .small_button("Сохранить")
                        .on_hover_text("Сохранить изображение телескопа без потерь в формате PNG")
                        .clicked()
                    {
                        let img = build_display_image(self);
                        match save_color_image_png_dialog(&img, "diffraction_telescope.png") {
                            Ok(Some(path)) => {
                                self.save_status = Some((true, format!("Сохранено: {path}")));
                            }
                            Ok(None) => {}
                            Err(e) => {
                                self.save_status = Some((false, e));
                            }
                        }
                    }
                });
        }

        if self.show_schematic {
            let lens_kind_label = if self.compare_ideal {
                "Идеальная линза (эталон)"
            } else {
                lens.kind.label()
            };
            let object_label = match self.object_kind {
                TelescopeObjectKind::Planet => self.planet_preset.label().to_owned(),
                _ => self.object_kind.label().to_owned(),
            };
            let info = SchematicTelescopeInfo {
                lens_kind_label,
                object_label,
                objective_d_m: 2.0 * lens.radius,
                objective_f_m: lens.focal_length.unwrap_or(z_focus),
                z_focus_m: z_focus,
                eyepiece_f_m: self.eyepiece_f_mm * 1e-3,
                gamma_mag,
                d_exit_m: d_exit,
                tfov_label: format_angle(tfov_rad),
                filter_label: self.filter_choice.label().to_owned(),
                is_pinholes: !self.compare_ideal && matches!(lens.geometry, LensGeometry::Pinholes(_)),
                is_rect: !self.compare_ideal && matches!(lens.geometry, LensGeometry::Rect { .. }),
                osa_z: osa_cfg.enabled.then_some(osa_cfg.z_osa),
                osa_cs_ratio: if osa_cfg.enabled {
                    (osa_cfg.r_cs / lens.radius.max(1e-9)).clamp(0.0, 0.9)
                } else {
                    0.0
                },
                focal_scan: self.focal_scan,
            };
            show_telescope_schematic_window(ui.ctx(), &mut self.show_schematic, &info);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resample_hdr_xyz(
    src: &[[f64; 3]],
    w: usize,
    h: usize,
    src_cx: f64,
    src_cy: f64,
    src_half: f64,
    dst_cx: f64,
    dst_cy: f64,
    dst_half: f64,
    dst_n: usize,
) -> Vec<[f64; 3]> {
    let mut out = vec![[0.0_f64; 3]; dst_n * dst_n];
    if w == 0 || h == 0 || src_half <= 0.0 {
        return out;
    }
    let src_min_x = src_cx - src_half;
    let src_min_y = src_cy - src_half;
    let inv_span = 1.0 / (2.0 * src_half);
    let dst_span = 2.0 * dst_half;

    out.par_chunks_mut(dst_n)
        .enumerate()
        .for_each(|(iy, out_row)| {
            let ty = (dst_cy - dst_half) + ((iy as f64) + 0.5) / (dst_n as f64) * dst_span;
            let v = (ty - src_min_y) * inv_span;
            if !(0.0..=1.0).contains(&v) {
                return;
            }
            let fy = v * ((h - 1) as f64);
            let y0 = (fy.floor() as usize).min(h - 1);
            let y1 = (y0 + 1).min(h - 1);
            let wy = fy - (y0 as f64);

            for (ix, out_cell) in out_row.iter_mut().enumerate() {
                let tx = (dst_cx - dst_half) + ((ix as f64) + 0.5) / (dst_n as f64) * dst_span;
                let u = (tx - src_min_x) * inv_span;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let fx = u * ((w - 1) as f64);
                let x0 = (fx.floor() as usize).min(w - 1);
                let x1 = (x0 + 1).min(w - 1);
                let wx = fx - (x0 as f64);

                let c00 = src[y0 * w + x0];
                let c10 = src[y0 * w + x1];
                let c01 = src[y1 * w + x0];
                let c11 = src[y1 * w + x1];
                let mut acc = [0.0_f64; 3];
                for k in 0..3 {
                    let top = c00[k] * (1.0 - wx) + c10[k] * wx;
                    let bot = c01[k] * (1.0 - wx) + c11[k] * wx;
                    acc[k] = top * (1.0 - wy) + bot * wy;
                }
                *out_cell = acc;
            }
        });
    out
}

fn nice_angle(rad: f64) -> f64 {
    if rad <= 0.0 || !rad.is_finite() {
        return ARCSEC_TO_RAD;
    }
    let exp = rad.log10().floor();
    let base = 10.0_f64.powf(exp);
    let f = rad / base;
    let nice = if f < 1.5 {
        1.0
    } else if f < 3.5 {
        2.0
    } else if f < 7.5 {
        5.0
    } else {
        10.0
    };
    nice * base
}
