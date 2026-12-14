use std::sync::Arc;

use eframe::egui;

use crate::gpu::GpuDiffractionEngine;

use super::bench::{BenchFrameStatus, OpticalBenchState};
use super::colormap::{format_eta, format_length};
use super::designer::LensDesignerState;
use super::telescope::TelescopeState;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppTab {
    Designer,
    Bench,
    Telescope,
}

pub struct DiffractionApp {
    gpu_info: String,
    gpu_load_limit_pct: u32,
    engine: GpuDiffractionEngine,
    active_tab: AppTab,
    designer: LensDesignerState,
    bench: OpticalBenchState,
    telescope: TelescopeState,
    last_bench_status: Option<BenchFrameStatus>,
}

impl DiffractionApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let (gpu_info, engine) = if let Some(rs) = &cc.wgpu_render_state {
            let info = rs.adapter.get_info();
            log::info!("Initialized wgpu adapter: {} ({:?})", info.name, info.backend);
            let engine = GpuDiffractionEngine::new_with_device_type(
                Arc::new(rs.device.clone()),
                Arc::new(rs.queue.clone()),
                info.device_type,
            )?;
            (format!("{} ({:?})", info.name, info.backend), engine)
        } else {
            log::warn!("wgpu_render_state unavailable, falling back to headless engine");
            let engine = GpuDiffractionEngine::new_headless()?;
            ("headless fallback".to_owned(), engine)
        };

        let designer = LensDesignerState::default();
        let mut bench = OpticalBenchState::default();
        bench.init_for_lens(&designer.lens);
        let mut telescope = TelescopeState::default();
        telescope.on_lens_changed(&designer.lens);

        Ok(Self {
            gpu_info,
            gpu_load_limit_pct: 50,
            engine,
            active_tab: AppTab::Bench,
            designer,
            bench,
            telescope,
            last_bench_status: None,
        })
    }
}

impl eframe::App for DiffractionApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("top_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("DiffractionLab");
                ui.separator();
                ui.selectable_value(&mut self.active_tab, AppTab::Designer, "Конструктор линзы")
                    .on_hover_text("Проектирование зонных пластинок, фотонных сит и апертур");
                ui.selectable_value(&mut self.active_tab, AppTab::Bench, "Оптический стенд")
                    .on_hover_text("Моделирование волнового поля в плоскостях XY и XZ");
                ui.selectable_value(&mut self.active_tab, AppTab::Telescope, "Телескоп")
                    .on_hover_text("Полихроматическая визуализация звёзд, планет и тестовых мир");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let f_str = self
                        .designer
                        .lens
                        .focal_length
                        .map_or("—".to_owned(), format_length);
                    ui.label(format!(
                        "D = {} | f0 = {} | λ0 = {:.0} нм",
                        format_length(2.0 * self.designer.lens.radius),
                        f_str,
                        self.designer.lens.lambda_0 * 1e9
                    ));
                });
            });
        });

        egui::Panel::bottom("status_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(format!("GPU: {}", self.gpu_info));
                ui.separator();
                ui.label("Нагрузка GPU:");
                ui.scope(|ui| {
                    ui.spacing_mut().slider_width = 75.0;
                    ui.add(
                        egui::Slider::new(&mut self.gpu_load_limit_pct, 10..=100)
                            .suffix("%")
                            .step_by(5.0),
                    )
                    .on_hover_text(
                        "Ограничение нагрузки на GPU (скважность вызовов) для снижения шума и нагрева",
                    );
                });
                ui.separator();

                if self.active_tab == AppTab::Bench
                    && let Some(st) = &self.last_bench_status
                {
                    if !st.solver_label.is_empty() {
                        let color = if st.solver_label.starts_with("FFT") {
                            egui::Color32::from_rgb(100, 220, 160)
                        } else {
                            egui::Color32::from_rgb(140, 195, 255)
                        };
                        ui.colored_label(color, format!("Метод: {}", st.solver_label))
                            .on_hover_text(
                                "FFT (2D ASM) — чистый 2D-спектр без спекл-шума и колец jinc.\nRS (2D GPU) — прямое суммирование с джиттером (может давать слабый спекл-фон в Log).",
                            );
                        ui.separator();
                    }

                    if let Some((prog, done, total, eta)) = st.job_progress {
                        let eta_str = eta.map_or_else(String::new, |s| format!(" (~{})", format_eta(s)));
                        ui.add(
                            egui::ProgressBar::new(prog)
                                .desired_width(220.0)
                                .text(format!("{done}/{total} отв.{eta_str}")),
                        );
                        ui.separator();
                    } else {
                        let tag = if st.is_preview { "LOD 1/4" } else { "Full" };
                        ui.label(format!("{tag}: {:.1} мс", st.render_ms));
                        ui.separator();
                    }

                    if let Some(c) = st.cursor {
                        let (lbl_x, lbl_y) = if st.is_xz { ("z", "x") } else { ("x", "y") };
                        ui.label(format!(
                            "{lbl_x} = {}, {lbl_y} = {} | I/Imax = {:.3e} | φ = {:.2} рад",
                            format_length(c.phys_x),
                            format_length(c.phys_y),
                            c.rel_intensity,
                            c.phase,
                        ));
                    } else {
                        ui.label("Колесо мыши: зум к курсору | ЛКМ: пан");
                    }

                    if let Some(err) = &st.error {
                        ui.separator();
                        ui.colored_label(egui::Color32::RED, err);
                    }
                }
            });
        });

        match self.active_tab {
            AppTab::Designer => {
                if self.designer.show(ui) {
                    self.bench.on_lens_changed(&self.designer.lens);
                    self.telescope.on_lens_changed(&self.designer.lens);
                }
            }
            AppTab::Bench => {
                let status = self.bench.show(
                    ui,
                    &self.engine,
                    &self.designer.lens,
                    self.designer.lens_version,
                    self.gpu_load_limit_pct,
                );
                self.last_bench_status = Some(status);
            }
            AppTab::Telescope => {
                let bench_osa = self.bench.current_osa_config(&self.designer.lens);
                self.telescope.show(
                    ui,
                    &self.engine,
                    &self.designer.lens,
                    self.designer.lens_version,
                    bench_osa,
                    self.gpu_load_limit_pct,
                );
            }
        }
    }
}
