use diffraction_lab_rust::ui::app::DiffractionApp;
use eframe::egui;

fn main() -> eframe::Result {
    env_logger::init();

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 800.0]),
        ..Default::default()
    };

    eframe::run_native(
        "DiffractionLab",
        options,
        Box::new(|cc| Ok(Box::new(DiffractionApp::new(cc)))),
    )
}
