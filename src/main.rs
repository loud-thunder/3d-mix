mod app;
mod export;
mod geometry;
mod project;
mod renderer;
mod video;

use app::MixApp;
use eframe::egui;
use std::path::PathBuf;

fn main() -> eframe::Result<()> {
    let initial_path = std::env::args_os().nth(1).map(PathBuf::from);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("3D Mix")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([900.0, 600.0]),
        depth_buffer: 32,
        ..Default::default()
    };

    eframe::run_native(
        "3D Mix",
        options,
        Box::new(|cc| Ok(Box::new(MixApp::new(cc, initial_path)))),
    )
}
