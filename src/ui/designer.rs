use std::collections::hash_map::DefaultHasher;
use std::f64::consts::PI;
use std::hash::{Hash, Hasher};

use egui::{Align2, Color32, ColorImage, FontId, Pos2, Rect, ScrollArea, Stroke, TextureHandle, TextureOptions, Vec2};
use rayon::prelude::*;

use crate::core::lens::{
    AmplitudeFzpConfig, AngularDistribution, Apodization, Conjugate, FzpPolarity, Lens,
    LensGeometry, LensKind, MAX_SAFE_PINHOLES, MAX_SAFE_ZONES, PhaseFzpConfig, PhotonSieveConfig,
    estimate_fresnel_zones, estimate_photon_sieve_holes,
};

use super::colormap::{format_angle, format_length, phase_to_rgb};
use super::viewport::nice_scale_length;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DesignerElementKind {
    AmplitudeFzp,
    PhaseFzp,
    PhotonSieve,
    Circle,
    Rect,
    IdealLens,
}

impl DesignerElementKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::AmplitudeFzp => "Амплитудная ЗПФ",
            Self::PhaseFzp => "Фазовая ЗПФ / Киноформ",
            Self::PhotonSieve => "Фотонное сито",
            Self::Circle => "Круглая апертура",
            Self::Rect => "Прямоугольная апертура",
            Self::IdealLens => "Идеальная тонкая линза",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ApodizationKind {
    Flat,
    EdgeTaper,
    Gaussian,
    Cosine,
}

impl ApodizationKind {
    fn label(self) -> &'static str {
        match self {
            Self::Flat => "Равномерная (Flat)",
            Self::EdgeTaper => "Степенной спад (EdgeTaper)",
            Self::Gaussian => "Гауссова (Gaussian)",
            Self::Cosine => "Косинус / Ханна (Cosine)",
        }
    }
}

/// Interactive state for the Lens Designer (Mode 1).
pub struct LensDesignerState {
    kind: DesignerElementKind,
    diameter_mm: f64,
    focal_length_mm: f64,
    lambda_0_nm: f64,
    finite_conjugate: bool,
    s_o_mm: f64,
    s_i_mm: f64,
    polarity: FzpPolarity,
    phase_levels: usize,
    d_over_w: f64,
    include_center: bool,
    apod_kind: ApodizationKind,
    edge_alpha: f64,
    gauss_sigma_mm: f64,
    k_sep: f64,
    count_factor: f64,
    angular_dist: AngularDistribution,
    seed: u64,
    cap_hole_diameter: bool,
    max_hole_diameter_um: f64,
    rect_wx_mm: f64,
    rect_wy_mm: f64,
    dlens_path: String,
    io_status: Option<(bool, String)>,
    params_dirty: bool,
    design_warning: Option<String>,
    preview_zoom: f32,
    preview_pan_m: [f64; 2],
    rings_preview_key: u64,
    rings_preview_tex: Option<TextureHandle>,
    pinhole_preview_key: u64,
    pinhole_preview_tex: Option<TextureHandle>,
    cached_pinhole_key: u64,
    cached_pinhole_indices: Vec<usize>,
    cached_pinhole_total_vis: usize,
    cached_pinhole_cutoff_r: f64,
    pub lens: Lens,
    pub lens_version: u64,
}

impl Default for LensDesignerState {
    fn default() -> Self {
        let mut state = Self {
            kind: DesignerElementKind::AmplitudeFzp,
            diameter_mm: 6.0,
            focal_length_mm: 100.0,
            lambda_0_nm: 550.0,
            finite_conjugate: false,
            s_o_mm: 200.0,
            s_i_mm: 200.0,
            polarity: FzpPolarity::Positive,
            phase_levels: 4,
            d_over_w: 1.53,
            include_center: true,
            apod_kind: ApodizationKind::Flat,
            edge_alpha: 2.0,
            gauss_sigma_mm: 2.0,
            k_sep: 1.05,
            count_factor: 1.0,
            angular_dist: AngularDistribution::UniformRandomOffset,
            seed: 42,
            cap_hole_diameter: false,
            max_hole_diameter_um: 50.0,
            rect_wx_mm: 4.0,
            rect_wy_mm: 4.0,
            dlens_path: "lens.dlens".to_owned(),
            io_status: None,
            params_dirty: false,
            design_warning: None,
            preview_zoom: 1.0,
            preview_pan_m: [0.0, 0.0],
            rings_preview_key: 0,
            rings_preview_tex: None,
            pinhole_preview_key: 0,
            pinhole_preview_tex: None,
            cached_pinhole_key: 0,
            cached_pinhole_indices: Vec::new(),
            cached_pinhole_total_vis: 0,
            cached_pinhole_cutoff_r: 0.0,
            lens: Lens::circle(6e-3, 550e-9),
            lens_version: 0,
        };
        state.try_rebuild_lens();
        state
    }
}

impl LensDesignerState {
    fn current_conjugate(&self) -> Conjugate {
        if self.finite_conjugate {
            Conjugate::Finite {
                s_o: self.s_o_mm.max(1e-3) * 1e-3,
                s_i: self.s_i_mm.max(1e-3) * 1e-3,
            }
        } else {
            Conjugate::Infinite
        }
    }

    fn build_apodization(&self) -> Apodization {
        match self.apod_kind {
            ApodizationKind::Flat => Apodization::Flat,
            ApodizationKind::EdgeTaper => Apodization::EdgeTaper {
                alpha: self.edge_alpha.max(0.1),
            },
            ApodizationKind::Gaussian => Apodization::Gaussian {
                sigma: self.gauss_sigma_mm.max(0.01) * 1e-3,
            },
            ApodizationKind::Cosine => Apodization::Cosine,
        }
    }

    fn build_photon_sieve_config(&self, diameter: f64, focal_length: f64, lambda_0: f64, conjugate: Conjugate) -> PhotonSieveConfig {
        PhotonSieveConfig {
            diameter,
            focal_length,
            lambda_0,
            d_over_w: self.d_over_w.clamp(0.1, 4.0),
            polarity: self.polarity,
            include_center: self.include_center,
            apodization: self.build_apodization(),
            k_sep: self.k_sep.max(1.05),
            count_factor: self.count_factor.clamp(0.05, 1.0),
            angular_distribution: self.angular_dist,
            seed: self.seed,
            conjugate,
            max_hole_diameter: self
                .cap_hole_diameter
                .then(|| self.max_hole_diameter_um.max(0.5) * 1e-6),
        }
    }

    /// Validate zone/hole budgets and rebuild the active `Lens` if within safe limits.
    pub fn try_rebuild_lens(&mut self) -> bool {
        let diameter = self.diameter_mm.max(0.05) * 1e-3;
        let focal_length = self.focal_length_mm.max(0.1) * 1e-3;
        let lambda_0 = self.lambda_0_nm.clamp(10.0, 2000.0) * 1e-9;
        let conjugate = self.current_conjugate();

        if matches!(
            self.kind,
            DesignerElementKind::AmplitudeFzp
                | DesignerElementKind::PhaseFzp
                | DesignerElementKind::PhotonSieve
        ) {
            let est_zones = estimate_fresnel_zones(diameter, focal_length, lambda_0, conjugate);
            if est_zones > MAX_SAFE_ZONES {
                self.design_warning = Some(format!(
                    "Слишком много зон Френеля (~{est_zones} > лимита {MAX_SAFE_ZONES}). Увеличьте f0 или уменьшите D."
                ));
                return false;
            }
        }

        if self.kind == DesignerElementKind::PhotonSieve {
            let cfg = self.build_photon_sieve_config(diameter, focal_length, lambda_0, conjugate);
            let est_holes = estimate_photon_sieve_holes(&cfg);
            if est_holes > MAX_SAFE_PINHOLES {
                self.design_warning = Some(format!(
                    "Слишком много отверстий (>{MAX_SAFE_PINHOLES}). Увеличьте f0, уменьшите D или снизьте c_fill."
                ));
                return false;
            }
        }

        self.design_warning = None;
        self.rebuild_lens();
        true
    }

    pub fn rebuild_lens(&mut self) {
        let diameter = self.diameter_mm.max(0.05) * 1e-3;
        let focal_length = self.focal_length_mm.max(0.1) * 1e-3;
        let lambda_0 = self.lambda_0_nm.clamp(10.0, 2000.0) * 1e-9;
        let conjugate = self.current_conjugate();

        self.lens = match self.kind {
            DesignerElementKind::AmplitudeFzp => Lens::amplitude_fzp(AmplitudeFzpConfig {
                diameter,
                focal_length,
                lambda_0,
                polarity: self.polarity,
                conjugate,
            }),
            DesignerElementKind::PhaseFzp => Lens::phase_fzp(PhaseFzpConfig {
                diameter,
                focal_length,
                lambda_0,
                levels: self.phase_levels.max(2),
                conjugate,
            }),
            DesignerElementKind::PhotonSieve => {
                Lens::photon_sieve(self.build_photon_sieve_config(diameter, focal_length, lambda_0, conjugate))
            }
            DesignerElementKind::Circle => Lens::circle(diameter, lambda_0),
            DesignerElementKind::Rect => Lens::rect(
                self.rect_wx_mm.max(0.05) * 1e-3,
                self.rect_wy_mm.max(0.05) * 1e-3,
                lambda_0,
            ),
            DesignerElementKind::IdealLens => Lens::ideal_lens(diameter, focal_length, lambda_0),
        };
        self.lens_version = self.lens_version.wrapping_add(1);
    }

    fn sync_params_from_loaded(&mut self, lens: Lens) {
        self.diameter_mm = 2.0 * lens.radius * 1e3;
        if let Some(f0) = lens.focal_length {
            self.focal_length_mm = f0 * 1e3;
        }
        self.lambda_0_nm = lens.lambda_0 * 1e9;
        self.finite_conjugate = false;
        self.design_warning = None;
        self.params_dirty = false;
        self.preview_zoom = 1.0;
        self.preview_pan_m = [0.0, 0.0];
        self.rings_preview_key = 0;
        self.pinhole_preview_key = 0;
        self.cached_pinhole_key = 0;
        self.kind = match lens.kind {
            LensKind::AmplitudeFzp => DesignerElementKind::AmplitudeFzp,
            LensKind::PhaseFzp { levels } => {
                self.phase_levels = levels;
                DesignerElementKind::PhaseFzp
            }
            LensKind::PhotonSieve => DesignerElementKind::PhotonSieve,
            LensKind::Circle => DesignerElementKind::Circle,
            LensKind::Rect => {
                if let LensGeometry::Rect { width_x, width_y } = lens.geometry {
                    self.rect_wx_mm = width_x * 1e3;
                    self.rect_wy_mm = width_y * 1e3;
                }
                DesignerElementKind::Rect
            }
            LensKind::IdealLens => DesignerElementKind::IdealLens,
        };
        self.lens = lens;
        self.lens_version = self.lens_version.wrapping_add(1);
    }

    /// Render the Lens Designer UI; returns `true` when the active `Lens` changes.
    pub fn show(&mut self, ui: &mut egui::Ui) -> bool {
        let mut changed = false;

        egui::Panel::left("designer_controls")
            .default_size(330.0)
            .min_size(270.0)
            .resizable(true)
            .show(ui, |ui| {
                ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Конструктор линзы");
                    ui.add_space(6.0);

                    let mut editing_active = false;

                    egui::ComboBox::from_label("Тип элемента")
                        .selected_text(self.kind.label())
                        .show_ui(ui, |ui| {
                            for k in [
                                DesignerElementKind::AmplitudeFzp,
                                DesignerElementKind::PhaseFzp,
                                DesignerElementKind::PhotonSieve,
                                DesignerElementKind::Circle,
                                DesignerElementKind::Rect,
                                DesignerElementKind::IdealLens,
                            ] {
                                self.params_dirty |=
                                    ui.selectable_value(&mut self.kind, k, k.label()).changed();
                            }
                        })
                        .response
                        .on_hover_text("Выбор типа дифракционного или рефракционного оптического элемента");

                    ui.separator();
                    ui.label("Базовая геометрия");

                    if self.kind == DesignerElementKind::Rect {
                        ui.horizontal(|ui| {
                            ui.label("Ширина Wx (мм):");
                            let r = ui.add(
                                egui::DragValue::new(&mut self.rect_wx_mm)
                                    .speed(0.1)
                                    .range(0.05..=2000.0),
                            )
                            .on_hover_text("Горизонтальный размер прямоугольной щели/апертуры (до 2000 мм)");
                            self.params_dirty |= r.changed();
                            editing_active |= r.has_focus() || r.dragged();
                        });
                        ui.horizontal(|ui| {
                            ui.label("Высота Wy (мм):");
                            let r = ui.add(
                                egui::DragValue::new(&mut self.rect_wy_mm)
                                    .speed(0.1)
                                    .range(0.05..=2000.0),
                            )
                            .on_hover_text("Вертикальный размер прямоугольной щели/апертуры (до 2000 мм)");
                            self.params_dirty |= r.changed();
                            editing_active |= r.has_focus() || r.dragged();
                        });
                    } else {
                        ui.horizontal(|ui| {
                            ui.label("Диаметр D (мм):");
                            let r = ui.add(
                                egui::DragValue::new(&mut self.diameter_mm)
                                    .speed(0.1)
                                    .range(0.05..=2000.0),
                            )
                            .on_hover_text("Внешний диаметр апертуры / линзы (от 0.05 мм до 2000 мм = 2 м)");
                            self.params_dirty |= r.changed();
                            editing_active |= r.has_focus() || r.dragged();
                        });
                    }

                    if matches!(
                        self.kind,
                        DesignerElementKind::AmplitudeFzp
                            | DesignerElementKind::PhaseFzp
                            | DesignerElementKind::PhotonSieve
                            | DesignerElementKind::IdealLens
                    ) {
                        ui.horizontal(|ui| {
                            ui.label("Фокус f0 (мм):");
                            let r = ui.add(
                                egui::DragValue::new(&mut self.focal_length_mm)
                                    .speed(0.5)
                                    .range(0.5..=100_000.0),
                            )
                            .on_hover_text("Расчётное фокусное расстояние на длине волны λ0 (до 100 000 мм = 100 м)");
                            self.params_dirty |= r.changed();
                            editing_active |= r.has_focus() || r.dragged();
                        });
                    }

                    ui.horizontal(|ui| {
                        ui.label("Расчётная λ0 (нм):");
                        let r = ui.add(
                            egui::DragValue::new(&mut self.lambda_0_nm)
                                .speed(1.0)
                                .range(10.0..=2000.0),
                        )
                        .on_hover_text("Расчётная длина волны (от 10 нм — мягкий рентген/EUV — до 2000 нм)");
                        self.params_dirty |= r.changed();
                        editing_active |= r.has_focus() || r.dragged();
                    });

                    if matches!(
                        self.kind,
                        DesignerElementKind::AmplitudeFzp
                            | DesignerElementKind::PhaseFzp
                            | DesignerElementKind::PhotonSieve
                    ) {
                        self.params_dirty |= ui
                            .checkbox(&mut self.finite_conjugate, "Конечное расстояние (so -> si)")
                            .on_hover_text("Расчёт радиусов зон Френеля для точечного источника на расстоянии so и изображения на si")
                            .changed();
                        if self.finite_conjugate {
                            ui.horizontal(|ui| {
                                ui.label("so (мм):");
                                let r1 = ui.add(
                                    egui::DragValue::new(&mut self.s_o_mm)
                                        .speed(1.0)
                                        .range(1.0..=200_000.0),
                                )
                                .on_hover_text("Расстояние от точечного источника до линзы");
                                self.params_dirty |= r1.changed();
                                editing_active |= r1.has_focus() || r1.dragged();
                                ui.label("si (мм):");
                                let r2 = ui.add(
                                    egui::DragValue::new(&mut self.s_i_mm)
                                        .speed(1.0)
                                        .range(1.0..=200_000.0),
                                )
                                .on_hover_text("Расстояние от линзы до сопряжённого фокуса");
                                self.params_dirty |= r2.changed();
                                editing_active |= r2.has_focus() || r2.dragged();
                            });
                        }
                    }

                    match self.kind {
                        DesignerElementKind::AmplitudeFzp => {
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.label("Полярность:");
                                self.params_dirty |= ui
                                    .selectable_value(
                                        &mut self.polarity,
                                        FzpPolarity::Positive,
                                        "Позитивная",
                                    )
                                    .on_hover_text("Открыты нечётные зоны Френеля (центр открыт)")
                                    .changed();
                                self.params_dirty |= ui
                                    .selectable_value(
                                        &mut self.polarity,
                                        FzpPolarity::Negative,
                                        "Негативная",
                                    )
                                    .on_hover_text("Открыты чётные зоны Френеля (центр закрыт)")
                                    .changed();
                            });
                        }
                        DesignerElementKind::PhaseFzp => {
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.label("Уровни фазы M:");
                                for m in [2usize, 4, 8, 16] {
                                    self.params_dirty |= ui
                                        .selectable_value(&mut self.phase_levels, m, format!("{m}"))
                                        .on_hover_text("Число ступенек фазового профиля в пределах 2π (M=2 бинарная, M≥4 киноформ)")
                                        .changed();
                                }
                            });
                        }
                        DesignerElementKind::PhotonSieve => {
                            ui.separator();
                            ui.label("Параметры фотонного сита");
                            ui.horizontal(|ui| {
                                ui.label("Отношение d/w:");
                                let r = ui.add(
                                    egui::DragValue::new(&mut self.d_over_w)
                                        .speed(0.01)
                                        .range(0.3..=4.0),
                                )
                                .on_hover_text("Отношение диаметра отверстий d к ширине зоны w (1.53 — оптимум подавления высших порядков)");
                                self.params_dirty |= r.changed();
                                editing_active |= r.has_focus() || r.dragged();
                            });
                            ui.horizontal(|ui| {
                                ui.label("Зазор k_sep:");
                                let r = ui.add(
                                    egui::DragValue::new(&mut self.k_sep)
                                        .speed(0.01)
                                        .range(1.05..=3.0),
                                )
                                .on_hover_text("Минимальное расстояние между центрами соседних отверстий в единицах диаметра d");
                                self.params_dirty |= r.changed();
                                editing_active |= r.has_focus() || r.dragged();
                            });
                            ui.horizontal(|ui| {
                                ui.label("Заполнение c_fill:");
                                let r = ui.add(egui::Slider::new(&mut self.count_factor, 0.1..=1.0))
                                    .on_hover_text("Коэффициент заполнения колец отверстиями (меньше -> меньше отверстий и быстрее расчёт)");
                                self.params_dirty |= r.changed();
                                editing_active |= r.has_focus() || r.dragged();
                            });
                            self.params_dirty |= ui
                                .checkbox(&mut self.include_center, "Открытый центр (n=1)")
                                .on_hover_text("Размещать ли центральное отверстие в 1-й зоне Френеля")
                                .changed();
                            ui.horizontal(|ui| {
                                ui.label("Полярность:");
                                self.params_dirty |= ui
                                    .selectable_value(
                                        &mut self.polarity,
                                        FzpPolarity::Positive,
                                        "Позит.",
                                    )
                                    .on_hover_text("Отверстия в нечётных зонах")
                                    .changed();
                                self.params_dirty |= ui
                                    .selectable_value(
                                        &mut self.polarity,
                                        FzpPolarity::Negative,
                                        "Негат.",
                                    )
                                    .on_hover_text("Отверстия в чётных зонах")
                                    .changed();
                            });
                            egui::ComboBox::from_label("Аподизация")
                                .selected_text(self.apod_kind.label())
                                .show_ui(ui, |ui| {
                                    for a in [
                                        ApodizationKind::Flat,
                                        ApodizationKind::EdgeTaper,
                                        ApodizationKind::Gaussian,
                                        ApodizationKind::Cosine,
                                    ] {
                                        self.params_dirty |= ui
                                            .selectable_value(&mut self.apod_kind, a, a.label())
                                            .changed();
                                    }
                                })
                                .response
                                .on_hover_text("Плавное уменьшение плотности отверстий к краю линзы для подавления боковых лепестков");
                            match self.apod_kind {
                                ApodizationKind::EdgeTaper => {
                                    ui.horizontal(|ui| {
                                        ui.label("Степень α:");
                                        let r = ui.add(
                                            egui::DragValue::new(&mut self.edge_alpha)
                                                .speed(0.1)
                                                .range(0.2..=8.0),
                                        )
                                        .on_hover_text("Показатель степени спада плотности 1 - (r/R)^α");
                                        self.params_dirty |= r.changed();
                                        editing_active |= r.has_focus() || r.dragged();
                                    });
                                }
                                ApodizationKind::Gaussian => {
                                    ui.horizontal(|ui| {
                                        ui.label("σ (мм):");
                                        let r = ui.add(
                                            egui::DragValue::new(&mut self.gauss_sigma_mm)
                                                .speed(0.05)
                                                .range(0.05..=1000.0),
                                        )
                                        .on_hover_text("Радиус гауссова окна аподизации");
                                        self.params_dirty |= r.changed();
                                        editing_active |= r.has_focus() || r.dragged();
                                    });
                                }
                                _ => {}
                            }
                            ui.horizontal(|ui| {
                                ui.label("Углы:");
                                self.params_dirty |= ui
                                    .selectable_value(
                                        &mut self.angular_dist,
                                        AngularDistribution::UniformRandomOffset,
                                        "Сдвиг кольца",
                                    )
                                    .on_hover_text("Равномерный шаг по углу со случайным сдвигом фазы на каждом кольце")
                                    .changed();
                                self.params_dirty |= ui
                                    .selectable_value(
                                        &mut self.angular_dist,
                                        AngularDistribution::Jittered,
                                        "Джиттер",
                                    )
                                    .on_hover_text("Случайное смещение угла каждого отверстия без перекрытий (подавляет кольца дифракции)")
                                    .changed();
                            });
                            ui.horizontal(|ui| {
                                ui.label("Seed:");
                                let r = ui.add(egui::DragValue::new(&mut self.seed).speed(1))
                                    .on_hover_text("Начальное зерно генератора случайных углов отверстий");
                                self.params_dirty |= r.changed();
                                editing_active |= r.has_focus() || r.dragged();
                            });
                            self.params_dirty |= ui
                                .checkbox(&mut self.cap_hole_diameter, "Ограничить макс. d отверстий")
                                .on_hover_text("Разбивает крупные внутренние зоны на подкольца одинаковых мелких отверстий ≤ d_max")
                                .changed();
                            if self.cap_hole_diameter {
                                ui.horizontal(|ui| {
                                    ui.label("d_max (мкм):");
                                    let r = ui.add(
                                        egui::DragValue::new(&mut self.max_hole_diameter_um)
                                            .speed(0.5)
                                            .range(0.5..=50_000.0),
                                    )
                                    .on_hover_text("Максимальный допустимый диаметр отверстия (мкм)");
                                    self.params_dirty |= r.changed();
                                    editing_active |= r.has_focus() || r.dragged();
                                    if let Some(min_d) = self.lens.metrics.min_hole_diameter
                                        && ui.small_button("= min d").on_hover_text("Сделать все отверстия одинаковыми и равными минимальному").clicked()
                                    {
                                        self.max_hole_diameter_um = (min_d * 1e6).clamp(0.5, 50_000.0);
                                        self.params_dirty = true;
                                    }
                                });
                            }
                        }
                        _ => {}
                    }

                    if self.params_dirty && !editing_active {
                        self.params_dirty = false;
                        changed = self.try_rebuild_lens();
                    } else if self.params_dirty {
                        ui.horizontal(|ui| {
                            ui.colored_label(
                                Color32::from_rgb(240, 200, 100),
                                "Ввод параметра…",
                            );
                            if ui.button("Применить (Enter)").clicked() {
                                self.params_dirty = false;
                                changed = self.try_rebuild_lens();
                            }
                        });
                    }

                    if let Some(warn) = &self.design_warning {
                        ui.colored_label(Color32::from_rgb(255, 130, 90), warn);
                    }

                    ui.separator();
                    ui.label("Паспортные характеристики (L1)");
                    let m = &self.lens.metrics;
                    egui::Grid::new("lens_metrics_grid")
                        .num_columns(2)
                        .striped(true)
                        .show(ui, |ui| {
                            ui.label("Зон Френеля:");
                            ui.label(format!("{}", m.num_zones));
                            ui.end_row();
                            ui.label("Колец / Отверстий:");
                            ui.label(format!("{} / {}", m.num_rings, m.num_holes));
                            ui.end_row();
                            ui.label("Мин. ширина зоны w_min:");
                            ui.label(m.min_zone_width.map_or("—".into(), format_length));
                            ui.end_row();
                            ui.label("Мин. отверстие d_min:");
                            ui.label(m.min_hole_diameter.map_or("—".into(), format_length));
                            ui.end_row();
                            ui.label("Числовая апертура NA:");
                            ui.label(
                                m.numerical_aperture
                                    .map_or("—".into(), |v| format!("{v:.5}")),
                            );
                            ui.end_row();
                            ui.label("Светосила F/#");
                            ui.label(m.f_number.map_or("—".into(), |v| format!("f/{v:.2}")));
                            ui.end_row();
                            ui.label("Предел Рэлея δ:");
                            ui.label(m.rayleigh_linear.map_or("—".into(), format_length));
                            ui.end_row();
                            ui.label("Угл. предел θ:");
                            ui.label(format_angle(m.rayleigh_angular));
                            ui.end_row();
                            ui.label("Глубина резкости DoF:");
                            ui.label(
                                m.dof_half_width
                                    .map_or("—".into(), |v| format!("±{}", format_length(v))),
                            );
                            ui.end_row();
                            ui.label("Пропускание τ_geom:");
                            ui.label(format!("{:.2}%", m.fill_factor * 100.0));
                            ui.end_row();
                        });

                    ui.separator();
                    ui.label("Кэш геометрии (.dlens)");
                    ui.add(egui::TextEdit::singleline(&mut self.dlens_path).desired_width(f32::INFINITY));
                    ui.horizontal(|ui| {
                        if ui.button("Сохранить…").on_hover_text("Экспортировать геометрию линзы в .dlens через системный диалог").clicked()
                            && let Some(mut path) = rfd::FileDialog::new()
                                .add_filter("DiffractionLab Lens", &["dlens"])
                                .set_file_name("lens.dlens")
                                .save_file()
                        {
                            if path.extension().is_none() {
                                path.set_extension("dlens");
                            }
                            let path_str = path.display().to_string();
                            match self.lens.save_dlens(&path) {
                                Ok(()) => {
                                    self.dlens_path = path_str.clone();
                                    self.io_status = Some((true, format!("Сохранено: {path_str}")));
                                }
                                Err(e) => {
                                    self.io_status = Some((false, format!("Ошибка: {e}")));
                                }
                            }
                        }
                        if ui.button("Загрузить…").on_hover_text("Загрузить сохранённую геометрию линзы из файла .dlens").clicked()
                            && let Some(path) = rfd::FileDialog::new()
                                .add_filter("DiffractionLab Lens", &["dlens"])
                                .pick_file()
                        {
                            let path_str = path.display().to_string();
                            match Lens::load_dlens(&path) {
                                Ok(loaded) => {
                                    self.dlens_path = path_str.clone();
                                    self.sync_params_from_loaded(loaded);
                                    changed = true;
                                    self.io_status = Some((true, format!("Загружено: {path_str}")));
                                }
                                Err(e) => {
                                    self.io_status = Some((false, format!("Ошибка: {e}")));
                                }
                            }
                        }
                    });
                    if let Some((ok, msg)) = &self.io_status {
                        let color = if *ok {
                            Color32::from_rgb(120, 220, 140)
                        } else {
                            Color32::from_rgb(240, 110, 110)
                        };
                        ui.colored_label(color, msg);
                    }
                });
            });

        egui::CentralPanel::default().show(ui, |ui| {
            self.draw_schematic_preview(ui);
        });

        changed
    }

    fn draw_schematic_preview(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size().max(Vec2::new(64.0, 64.0));
        let (rect, response) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, Color32::from_rgb(14, 17, 24));

        let base_px_radius = 0.42 * rect.width().min(rect.height());
        let base_scale = base_px_radius / (self.lens.radius.max(1e-9) as f32);

        // Wheel zoom toward cursor
        if response.hovered() {
            let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll_y.abs() > 0.01 {
                let hover_pos = ui.input(|i| i.pointer.hover_pos()).unwrap_or(rect.center());
                let old_scale = base_scale * self.preview_zoom;
                let phys_x = self.preview_pan_m[0] + ((hover_pos.x - rect.center().x) / old_scale) as f64;
                let phys_y = self.preview_pan_m[1] - ((hover_pos.y - rect.center().y) / old_scale) as f64;

                let factor = (scroll_y * 0.0025).exp();
                self.preview_zoom = (self.preview_zoom * factor).clamp(0.25, 20_000.0);
                let new_scale = base_scale * self.preview_zoom;
                self.preview_pan_m[0] = phys_x - ((hover_pos.x - rect.center().x) / new_scale) as f64;
                self.preview_pan_m[1] = phys_y + ((hover_pos.y - rect.center().y) / new_scale) as f64;
            }
        }

        // LMB drag pan
        if response.dragged_by(egui::PointerButton::Primary) {
            let delta = response.drag_delta();
            if delta.length_sq() > 0.0 {
                let scale_now = base_scale * self.preview_zoom;
                self.preview_pan_m[0] -= (delta.x / scale_now) as f64;
                self.preview_pan_m[1] += (delta.y / scale_now) as f64;
            }
        }

        if response.double_clicked() {
            self.preview_zoom = 1.0;
            self.preview_pan_m = [0.0, 0.0];
        }

        let scale = base_scale * self.preview_zoom;
        let center = Pos2::new(
            rect.center().x - (self.preview_pan_m[0] as f32) * scale,
            rect.center().y + (self.preview_pan_m[1] as f32) * scale,
        );
        let px_radius = (self.lens.radius as f32) * scale;

        // Visible physical bounds for culling
        let vis_x_min = self.preview_pan_m[0] - (0.5 * rect.width() / scale) as f64;
        let vis_x_max = self.preview_pan_m[0] + (0.5 * rect.width() / scale) as f64;
        let vis_y_min = self.preview_pan_m[1] - (0.5 * rect.height() / scale) as f64;
        let vis_y_max = self.preview_pan_m[1] + (0.5 * rect.height() / scale) as f64;

        // Outer lens boundary (Rings draws its own border over the opaque texture)
        if !matches!(&self.lens.geometry, LensGeometry::Rings(_)) {
            painter.circle_stroke(
                center,
                px_radius,
                Stroke::new(1.5, Color32::from_rgb(90, 110, 140)),
            );
        }

        let ppp = ui.ctx().pixels_per_point().max(1.0);
        let mut note = String::new();
        match &self.lens.geometry {
            LensGeometry::Rings(rings) => {
                let tex_w = ((rect.width() * ppp).round() as usize).clamp(256, 1024);
                let tex_h = ((rect.height() * ppp).round() as usize).clamp(256, 1024);
                let mut h = DefaultHasher::new();
                self.lens_version.hash(&mut h);
                self.preview_zoom.to_bits().hash(&mut h);
                self.preview_pan_m[0].to_bits().hash(&mut h);
                self.preview_pan_m[1].to_bits().hash(&mut h);
                tex_w.hash(&mut h);
                tex_h.hash(&mut h);
                let key = h.finish().max(1);

                if self.rings_preview_tex.is_none() || self.rings_preview_key != key {
                    let img = rasterize_rings_aa_image(
                        rings,
                        self.lens.radius,
                        self.preview_pan_m[0],
                        self.preview_pan_m[1],
                        rect.width() as f64 / (scale as f64),
                        rect.height() as f64 / (scale as f64),
                        tex_w,
                        tex_h,
                    );
                    match &mut self.rings_preview_tex {
                        Some(tex) => tex.set(img, TextureOptions::LINEAR),
                        None => {
                            self.rings_preview_tex = Some(ui.ctx().load_texture(
                                "designer_rings_aa",
                                img,
                                TextureOptions::LINEAR,
                            ));
                        }
                    }
                    self.rings_preview_key = key;
                }
                if let Some(tex) = &self.rings_preview_tex {
                    painter.image(
                        tex.id(),
                        rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }
                painter.circle_stroke(
                    center,
                    px_radius,
                    Stroke::new(1.5, Color32::from_rgb(90, 110, 140)),
                );
            }
            LensGeometry::Pinholes(holes) => {
                let max_draw = 20_000usize;
                let mut h = DefaultHasher::new();
                self.lens_version.hash(&mut h);
                self.preview_zoom.to_bits().hash(&mut h);
                self.preview_pan_m[0].to_bits().hash(&mut h);
                self.preview_pan_m[1].to_bits().hash(&mut h);
                (rect.width() as i32).hash(&mut h);
                (rect.height() as i32).hash(&mut h);
                let key = h.finish().max(1);

                if self.cached_pinhole_key != key {
                    let mut vis: Vec<usize> = holes
                        .iter()
                        .enumerate()
                        .filter_map(|(i, hole)| {
                            (hole.x + hole.radius >= vis_x_min
                                && hole.x - hole.radius <= vis_x_max
                                && hole.y + hole.radius >= vis_y_min
                                && hole.y - hole.radius <= vis_y_max)
                                .then_some(i)
                        })
                        .collect();
                    let total_vis = vis.len();
                    let mut cutoff_r = self.lens.radius;
                    if vis.len() > max_draw {
                        vis.select_nth_unstable_by(max_draw, |&a, &b| {
                            holes[b].radius.total_cmp(&holes[a].radius)
                        });
                        for &idx in &vis[max_draw..] {
                            let r = holes[idx].x.hypot(holes[idx].y);
                            if r < cutoff_r {
                                cutoff_r = r;
                            }
                        }
                        vis.truncate(max_draw);
                    }
                    self.cached_pinhole_indices = vis;
                    self.cached_pinhole_total_vis = total_vis;
                    self.cached_pinhole_cutoff_r = cutoff_r;
                    self.cached_pinhole_key = key;
                }

                if self.cached_pinhole_total_vis > max_draw
                    && self.cached_pinhole_cutoff_r < self.lens.radius
                {
                    let r_in_px = (self.cached_pinhole_cutoff_r as f32) * scale;
                    let r_out_px = px_radius;
                    let mid_px = 0.5 * (r_in_px + r_out_px);
                    let width_px = (r_out_px - r_in_px).max(1.0);
                    painter.circle_stroke(
                        center,
                        mid_px,
                        Stroke::new(width_px, Color32::from_rgba_unmultiplied(95, 165, 210, 40)),
                    );
                }

                if self.cached_pinhole_indices.len() >= 1000 {
                    let tex_w = ((rect.width() * ppp).round() as usize).clamp(256, 1024);
                    let tex_h = ((rect.height() * ppp).round() as usize).clamp(256, 1024);
                    let mut pkey_h = DefaultHasher::new();
                    key.hash(&mut pkey_h);
                    tex_w.hash(&mut pkey_h);
                    tex_h.hash(&mut pkey_h);
                    let pkey = pkey_h.finish().max(1);
                    if self.pinhole_preview_tex.is_none() || self.pinhole_preview_key != pkey {
                        let img = rasterize_pinholes_image(
                            holes,
                            &self.cached_pinhole_indices,
                            self.preview_pan_m[0],
                            self.preview_pan_m[1],
                            rect.width() as f64 / (scale as f64),
                            rect.height() as f64 / (scale as f64),
                            tex_w,
                            tex_h,
                        );
                        match &mut self.pinhole_preview_tex {
                            Some(tex) => tex.set(img, TextureOptions::LINEAR),
                            None => {
                                self.pinhole_preview_tex = Some(ui.ctx().load_texture(
                                    "designer_pinholes_preview",
                                    img,
                                    TextureOptions::LINEAR,
                                ));
                            }
                        }
                        self.pinhole_preview_key = pkey;
                    }
                    if let Some(tex) = &self.pinhole_preview_tex {
                        painter.image(
                            tex.id(),
                            rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    }
                    painter.circle_stroke(
                        center,
                        px_radius,
                        Stroke::new(1.5, Color32::from_rgb(90, 110, 140)),
                    );
                } else {
                    let fill = Color32::from_rgba_unmultiplied(130, 215, 255, 215);
                    for &idx in &self.cached_pinhole_indices {
                        let hole = &holes[idx];
                        let pos = Pos2::new(
                            center.x + (hole.x as f32) * scale,
                            center.y - (hole.y as f32) * scale,
                        );
                        let r_px = ((hole.radius as f32) * scale).max(0.9);
                        painter.circle_filled(pos, r_px, fill);
                    }
                }
                if self.cached_pinhole_total_vis > max_draw
                    || self.cached_pinhole_total_vis < holes.len()
                {
                    note = format!(
                        "Показаны {} крупнейших видимых из {} (всего {})",
                        self.cached_pinhole_indices.len(),
                        self.cached_pinhole_total_vis,
                        holes.len()
                    );
                }
            }
            LensGeometry::IdealLens { .. } => {
                for i in 1..=24 {
                    let frac = (i as f32) / 24.0;
                    let phase = -2.0 * PI * (frac as f64) * 3.0;
                    let rgb = phase_to_rgb(phase);
                    let c = Color32::from_rgba_unmultiplied(
                        (rgb[0] * 180.0) as u8,
                        (rgb[1] * 180.0) as u8,
                        (rgb[2] * 180.0) as u8,
                        110,
                    );
                    painter.circle_stroke(
                        center,
                        frac * px_radius,
                        Stroke::new(px_radius / 24.0, c),
                    );
                }
                note = "Непрерывный безаберрационный фазовый профиль".to_owned();
            }
            LensGeometry::Rect { width_x, width_y } => {
                let half_w = 0.5 * (*width_x as f32) * scale;
                let half_h = 0.5 * (*width_y as f32) * scale;
                let r = Rect::from_center_size(center, Vec2::new(2.0 * half_w, 2.0 * half_h));
                painter.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(120, 200, 255, 160));
                painter.rect_stroke(
                    r,
                    0.0,
                    Stroke::new(1.5, Color32::WHITE),
                    egui::StrokeKind::Inside,
                );
            }
        }

        // Crosshair axes
        let axis_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 40));
        painter.line_segment(
            [
                Pos2::new(center.x - px_radius - 12.0, center.y),
                Pos2::new(center.x + px_radius + 12.0, center.y),
            ],
            axis_stroke,
        );
        painter.line_segment(
            [
                Pos2::new(center.x, center.y - px_radius - 12.0),
                Pos2::new(center.x, center.y + px_radius + 12.0),
            ],
            axis_stroke,
        );

        // Header overlay
        let header = format!(
            "{} | D = {} | Зум: {:.1}× | {} (2× клик: сброс)",
            self.kind.label(),
            format_length(2.0 * self.lens.radius),
            self.preview_zoom,
            if note.is_empty() {
                "1:1 геометрия".to_owned()
            } else {
                note
            }
        );
        painter.text(
            Pos2::new(rect.left() + 14.0, rect.top() + 12.0),
            Align2::LEFT_TOP,
            header,
            FontId::proportional(13.0),
            Color32::from_rgb(210, 220, 235),
        );

        // Scale bar in bottom-left
        let target_bar_m = (rect.width() / scale) as f64 * 0.18;
        if target_bar_m > 0.0 && target_bar_m.is_finite() {
            let bar_m = nice_scale_length(target_bar_m);
            let bar_px = (bar_m as f32) * scale;
            if bar_px >= 12.0 && bar_px <= rect.width() * 0.45 {
                let start_x = rect.left() + 16.0;
                let base_y = rect.bottom() - 16.0;
                let end_x = start_x + bar_px;
                painter.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(start_x - 8.0, base_y - 26.0),
                        Pos2::new(end_x + 8.0, base_y + 8.0),
                    ),
                    4.0,
                    Color32::from_rgba_unmultiplied(0, 0, 0, 175),
                );
                let s = Stroke::new(2.0, Color32::WHITE);
                painter.line_segment([Pos2::new(start_x, base_y), Pos2::new(end_x, base_y)], s);
                painter.text(
                    Pos2::new(0.5 * (start_x + end_x), base_y - 8.0),
                    Align2::CENTER_BOTTOM,
                    format_length(bar_m),
                    FontId::proportional(12.0),
                    Color32::WHITE,
                );
            }
        }
    }
}

/// Rasterize visible pinholes into a crisp `ColorImage` so huge photon sieves don't re-tessellate
/// tens of thousands of vector circles on CPU every frame.
#[allow(clippy::too_many_arguments)]
fn rasterize_pinholes_image(
    holes: &[crate::core::lens::Pinhole],
    indices: &[usize],
    pan_x: f64,
    pan_y: f64,
    vis_w_m: f64,
    vis_h_m: f64,
    tex_w: usize,
    tex_h: usize,
) -> ColorImage {
    let mut pixels = vec![Color32::TRANSPARENT; tex_w * tex_h];
    if tex_w == 0 || tex_h == 0 || vis_w_m <= 0.0 || vis_h_m <= 0.0 {
        return ColorImage::filled([1, 1], Color32::TRANSPARENT);
    }
    let x_min = pan_x - 0.5 * vis_w_m;
    let y_max = pan_y + 0.5 * vis_h_m;
    let px_per_m_x = (tex_w as f64) / vis_w_m;
    let px_per_m_y = (tex_h as f64) / vis_h_m;
    let fill = Color32::from_rgba_unmultiplied(130, 215, 255, 220);

    for &idx in indices {
        let h = &holes[idx];
        let cx = (h.x - x_min) * px_per_m_x;
        let cy = (y_max - h.y) * px_per_m_y;
        let rx = (h.radius * px_per_m_x).max(0.8);
        let ry = (h.radius * px_per_m_y).max(0.8);
        let r_sq_inv_x = 1.0 / (rx * rx);
        let r_sq_inv_y = 1.0 / (ry * ry);

        let ix0 = ((cx - rx - 0.5).floor() as isize).max(0) as usize;
        let ix1 = ((cx + rx + 0.5).ceil() as isize).min((tex_w - 1) as isize) as usize;
        let iy0 = ((cy - ry - 0.5).floor() as isize).max(0) as usize;
        let iy1 = ((cy + ry + 0.5).ceil() as isize).min((tex_h - 1) as isize) as usize;

        for iy in iy0..=iy1 {
            let dy = (iy as f64 + 0.5) - cy;
            let dy_norm = dy * dy * r_sq_inv_y;
            let row = iy * tex_w;
            for ix in ix0..=ix1 {
                let dx = (ix as f64 + 0.5) - cx;
                if dx * dx * r_sq_inv_x + dy_norm <= 1.0 {
                    pixels[row + ix] = fill;
                }
            }
        }
    }
    ColorImage::new([tex_w, tex_h], pixels)
}

/// Moire-free analytical radial-coverage rasterizer for concentric rings / zone plates.
#[allow(clippy::too_many_arguments)]
fn rasterize_rings_aa_image(
    rings: &[crate::core::lens::Ring],
    lens_radius: f64,
    pan_x: f64,
    pan_y: f64,
    vis_w_m: f64,
    vis_h_m: f64,
    tex_w: usize,
    tex_h: usize,
) -> ColorImage {
    let bg = [14.0_f32, 17.0, 24.0];
    let px_m = (vis_w_m / (tex_w as f64)).max(vis_h_m / (tex_h as f64));
    let half_px_m = 0.5 * px_m;
    let is_phase = rings.iter().any(|r| r.phase_design.abs() > 1e-4);

    let ring_rgb = |r: &crate::core::lens::Ring| -> [f32; 3] {
        if r.phase_design.abs() > 1e-4 {
            let c = phase_to_rgb(r.phase_design as f64);
            [c[0] * 220.0, c[1] * 220.0, c[2] * 220.0]
        } else {
            [120.0, 200.0, 255.0]
        }
    };

    let pixels: Vec<Color32> = (0..(tex_w * tex_h))
        .into_par_iter()
        .map(|idx| {
            let ix = idx % tex_w;
            let iy = idx / tex_w;
            let x = pan_x + (((ix as f64) + 0.5) / (tex_w as f64) - 0.5) * vis_w_m;
            let y = pan_y - (((iy as f64) + 0.5) / (tex_h as f64) - 0.5) * vis_h_m;
            let r = x.hypot(y);
            if r - half_px_m > lens_radius {
                return Color32::from_rgb(bg[0] as u8, bg[1] as u8, bg[2] as u8);
            }

            let r_lo = (r - half_px_m).max(0.0);
            let r_hi = (r + half_px_m).min(lens_radius);
            let span = (r_hi - r_lo).max(1e-18);
            let start = rings.partition_point(|ring| ring.r_out <= r_lo);

            let mut end = start;
            while end < rings.len() && rings[end].r_in < r_hi {
                end += 1;
            }
            let overlap_count = end - start;

            let (c_r, c_g, c_b) = if overlap_count == 0 {
                (bg[0], bg[1], bg[2])
            } else if overlap_count > 12 {
                // Sub-pixel zone regime: analytical area average (zero Moire)
                if is_phase {
                    let avg = 140.0_f32;
                    (avg * 0.72, avg * 0.80, avg * 0.90)
                } else {
                    (
                        0.5 * bg[0] + 0.5 * 120.0,
                        0.5 * bg[1] + 0.5 * 200.0,
                        0.5 * bg[2] + 0.5 * 255.0,
                    )
                }
            } else {
                let mut acc = [0.0_f32; 3];
                let mut covered = 0.0_f64;
                for ring in &rings[start..end] {
                    if ring.amp == 0.0 {
                        continue;
                    }
                    let lo = ring.r_in.max(r_lo);
                    let hi = ring.r_out.min(r_hi);
                    if hi > lo {
                        let frac = ((hi - lo) / span) as f32;
                        let col = ring_rgb(ring);
                        acc[0] += col[0] * frac;
                        acc[1] += col[1] * frac;
                        acc[2] += col[2] * frac;
                        covered += hi - lo;
                    }
                }
                let bg_frac = (1.0 - (covered / span).clamp(0.0, 1.0)) as f32;
                (
                    acc[0] + bg[0] * bg_frac,
                    acc[1] + bg[1] * bg_frac,
                    acc[2] + bg[2] * bg_frac,
                )
            };

            Color32::from_rgb(
                c_r.round().clamp(0.0, 255.0) as u8,
                c_g.round().clamp(0.0, 255.0) as u8,
                c_b.round().clamp(0.0, 255.0) as u8,
            )
        })
        .collect();

    ColorImage::new([tex_w, tex_h], pixels)
}
