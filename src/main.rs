#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::future::Future;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread, ThreadId};

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => thread::park(),
        }
    }
}

use diffraction_lab_rust::gpu::{GpuDiffractionEngine, is_compute_capable, recommended_device_limits};
use diffraction_lab_rust::ui::app::DiffractionApp;
use eframe::egui;
use eframe::egui_wgpu::{self, wgpu};

static MAIN_THREAD_ID: OnceLock<ThreadId> = OnceLock::new();
static ERROR_DIALOG_SHOWN: AtomicBool = AtomicBool::new(false);
static SUPPRESS_PANIC_DIALOG: AtomicBool = AtomicBool::new(false);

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
    if SUPPRESS_PANIC_DIALOG.load(Ordering::SeqCst) {
        return;
    }
    let is_main = MAIN_THREAD_ID
        .get()
        .is_none_or(|&id| std::thread::current().id() == id);
    if !is_main || ERROR_DIALOG_SHOWN.swap(true, Ordering::SeqCst) {
        return;
    }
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

    let surface_pool: Vec<&wgpu::Adapter> = if compatible.is_empty() {
        adapters.iter().collect()
    } else {
        compatible
    };

    let compute_pool: Vec<&wgpu::Adapter> = surface_pool
        .iter()
        .copied()
        .filter(|a| is_compute_capable(a))
        .collect();
    let pool = if compute_pool.is_empty() {
        surface_pool
    } else {
        compute_pool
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

    let backend_rank = |b: wgpu::Backend| -> u8 {
        if cfg!(target_os = "windows") {
            match b {
                wgpu::Backend::Dx12 => 0,
                wgpu::Backend::Vulkan => 1,
                wgpu::Backend::Metal | wgpu::Backend::BrowserWebGpu => 2,
                wgpu::Backend::Gl => 3,
                wgpu::Backend::Noop => 4,
            }
        } else {
            match b {
                wgpu::Backend::Vulkan | wgpu::Backend::Metal => 0,
                wgpu::Backend::Dx12 => 1,
                wgpu::Backend::BrowserWebGpu => 2,
                wgpu::Backend::Gl => 3,
                wgpu::Backend::Noop => 4,
            }
        }
    };

    for kind in priority {
        if let Some(adapter) = pool
            .iter()
            .filter(|a| a.get_info().device_type == kind)
            .min_by_key(|a| backend_rank(a.get_info().backend))
        {
            return Ok((*adapter).clone());
        }
    }

    Err("Не найден совместимый графический адаптер (GPU или программный рендерер WARP/CPU).".to_owned())
}

fn main() {
    let _ = MAIN_THREAD_ID.set(std::thread::current().id());

    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("DiffractionLab {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("DiffractionLab {}\nИспользование: diffraction_lab [--software] [--version]", env!("CARGO_PKG_VERSION"));
        return;
    }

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

    let mut force_software = args.iter().any(|a| a == "--software");

    // Pre-flight probe: on Windows 10 / older iGPUs, verify the selected hardware adapter can
    // actually create a device and compile compute pipelines before opening the main window.
    if !force_software {
        let probe_ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> bool {
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
            let adapters = block_on(instance.enumerate_adapters(wgpu::Backends::all()));
            let Ok(adapter) = select_adapter(&adapters, None, false) else {
                return false;
            };
            let info = adapter.get_info();
            if info.device_type == wgpu::DeviceType::Cpu {
                return true;
            }
            let Ok((device, queue)) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("diffraction_lab_probe_device"),
                required_limits: recommended_device_limits(&adapter),
                ..Default::default()
            })) else {
                return false;
            };
            GpuDiffractionEngine::new_with_device_type(
                Arc::new(device),
                Arc::new(queue),
                info.device_type,
            )
            .is_ok()
        }))
        .unwrap_or(false);

        if !probe_ok {
            log::warn!("Hardware GPU pre-flight probe failed; switching to --software");
            force_software = true;
        }
    }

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
                required_limits: recommended_device_limits(adapter),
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

    let can_fallback =
        !force_software && std::env::var_os("DIFFRACTION_LAB_FALLBACK_TRIED").is_none();
    if can_fallback {
        SUPPRESS_PANIC_DIALOG.store(true, Ordering::SeqCst);
    }

    let run_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        eframe::run_native(
            "DiffractionLab",
            options,
            Box::new(|cc| Ok(Box::new(DiffractionApp::new(cc)?))),
        )
    }));

    SUPPRESS_PANIC_DIALOG.store(false, Ordering::SeqCst);

    let err_msg: Option<String> = match run_res {
        Ok(Ok(())) => None,
        Ok(Err(err)) => Some(err.to_string()),
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_owned()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "Неизвестная ошибка при инициализации GPU".to_owned()
            };
            Some(msg)
        }
    };

    if let Some(err) = err_msg {
        if can_fallback
            && let Ok(exe) = std::env::current_exe()
            && std::process::Command::new(exe)
                .args(args.iter().skip(1))
                .arg("--software")
                .env("DIFFRACTION_LAB_FALLBACK_TRIED", "1")
                .spawn()
                .is_ok()
        {
            return;
        }
        show_error_dialog(&format!(
            "Не удалось инициализировать графический интерфейс:\n{err}\n\nПопробуйте обновить драйвер видеокарты или запустить программу с флагом --software."
        ));
        std::process::exit(1);
    }
}
