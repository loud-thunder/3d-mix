use eframe::egui;
use std::path::PathBuf;

pub struct MixApp {
    initial_path: Option<PathBuf>,
}

impl Default for MixApp {
    fn default() -> Self {
        Self { initial_path: None }
    }
}

impl MixApp {
    pub fn new(initial_path: Option<PathBuf>) -> Self {
        Self { initial_path }
    }

    pub fn is_ready(&self) -> bool {
        true
    }

    fn render_top_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("top_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("3D Mix");
                if let Some(path) = &self.initial_path {
                    ui.separator();
                    ui.label(path.display().to_string());
                }
            });
        });
    }

    fn render_central_panel(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.centered_and_justified(|ui| {
                ui.label("Welcome to 3D Mix.");
            });
        });
    }
}

impl eframe::App for MixApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.render_top_bar(ui);
        self.render_central_panel(ui);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_state_is_valid() {
        let app = MixApp::default();
        assert!(app.is_ready());
        assert!(app.initial_path.is_none());
    }

    #[test]
    fn new_stores_initial_path() {
        let path = PathBuf::from("example.mix");
        let app = MixApp::new(Some(path.clone()));
        assert_eq!(app.initial_path, Some(path));
    }
}
