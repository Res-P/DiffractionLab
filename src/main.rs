#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::Arc;

use diffraction_lab_rust::ui::app::DiffractionApp;
use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};

fn load_app_icon() -> Option<egui::IconData> {
    let img = image::load_from_memory(include_bytes!("../resources/icon.png")).ok()?;
    let rgba = img.to_rgba8();
    let (width, height) = rgba.dimensions();
    Some(egui::IconData {
        rgba: rgba.into_raw(),
        width,
        height,
    })
}

fn show_error_dialog(message: &str) {
    eprintln!("{message}");
    rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title("DiffractionLab — Ошибка запуска")
        .set_description(message)
        .show();
}

fn select_adapter(
    adapters: &[wgpu::Adapter],
    surface: Option<&wgpu::Surface<'_>>,
    force_software: bool,
) -> Result<wgpu::Adapter, String> {
    let compatible: Vec<&wgpu::Adapter> = adapters
        .iter()
        .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
        .collect();

    let pool: Vec<&wgpu::Adapter> = if compatible.is_empty() {
        adapters.iter().collect()
    } else {
        compatible
    };

    let priority = if force_software {
        [
            wgpu::DeviceType::Cpu,
            wgpu::DeviceType::IntegratedGpu,
            wgpu::DeviceType::DiscreteGpu,
            wgpu::DeviceType::VirtualGpu,
            wgpu::DeviceType::Other,
        ]
    } else {
        [
            wgpu::DeviceType::DiscreteGpu,
            wgpu::DeviceType::IntegratedGpu,
            wgpu::DeviceType::VirtualGpu,
            wgpu::DeviceType::Cpu,
            wgpu::DeviceType::Other,
        ]
    };

    for kind in priority {
        if let Some(adapter) = pool.iter().find(|a| a.get_info().device_type == kind) {
            return Ok((*adapter).clone());
        }
    }

    Err("Не найден совместимый графический адаптер (GPU или программный рендерер WARP/CPU).".to_owned())
}

fn main() {
    std::panic::set_hook(Box::new(|info| {
        let location = info
            .location()
            .map(|l| format!(" ({}:{}:{})", l.file(), l.line(), l.column()))
            .unwrap_or_default();
        let payload = if let Some(s) = info.payload().downcast_ref::<&str>() {
            (*s).to_owned()
        } else if let Some(s) = info.payload().downcast_ref::<String>() {
            s.clone()
        } else {
            "Неизвестная ошибка".to_owned()
        };
        show_error_dialog(&format!(
            "Критическая ошибка приложения{location}:\n{payload}\n\nПопробуйте запустить с флагом --software."
        ));
    }));

    env_logger::init();

    let force_software = std::env::args().any(|a| a == "--software");

    let mut viewport = egui::ViewportBuilder::default().with_inner_size([1280.0, 800.0]);
    if let Some(icon) = load_app_icon() {
        viewport = viewport.with_icon(Arc::new(icon));
    }

    let wgpu_options = egui_wgpu::WgpuConfiguration {
        wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(egui_wgpu::WgpuSetupCreateNew {
            instance_descriptor: wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
            display_handle: None,
            power_preference: if force_software {
                wgpu::PowerPreference::LowPower
            } else {
                wgpu::PowerPreference::HighPerformance
            },
            native_adapter_selector: Some(Arc::new(move |adapters, surface| {
                select_adapter(adapters, surface, force_software)
            })),
            device_descriptor: Arc::new(|adapter| wgpu::DeviceDescriptor {
                label: Some("diffraction_lab_device"),
                required_limits: wgpu::Limits::downlevel_defaults()
                    .using_resolution(adapter.limits()),
                ..Default::default()
            }),
        }),
        ..Default::default()
    };

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport,
        wgpu_options,
        ..Default::default()
    };

    if let Err(err) = eframe::run_native(
        "DiffractionLab",
        options,
        Box::new(|cc| Ok(Box::new(DiffractionApp::new(cc)))),
    ) {
        show_error_dialog(&format!(
            "Не удалось инициализировать графический интерфейс:\n{err}\n\nПопробуйте обновить драйвер видеокарты или запустить программу с флагом --software."
        ));
        std::process::exit(1);
    }
}
