use crate::geometry::{build_mesh, MeshData};
use crate::project::{
    auto_assign_faces, load_project, save_project, CurvedWrapMode, FitMode, ProjectFile, ShapeKind,
};
use crate::renderer::{DrawGroupSpec, FrameUpdate, SceneCallback, SceneRenderer};
use crate::video::{check_ffmpeg_available, VideoStream};
use eframe::egui;
use eframe::egui_wgpu;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub struct MixApp {
    shape: ShapeKind,
    fit_mode: FitMode,
    wrap_mode: CurvedWrapMode,
    auto_rotate: bool,
    playing: bool,
    yaw: f32,
    pitch: f32,
    next_video_id: u64,
    videos: Vec<VideoStream>,
    face_assignments: Vec<Option<usize>>,
    mesh: Arc<MeshData>,
    mesh_version: u64,
    ffmpeg_available: bool,
    status_message: Option<String>,
    initial_path: Option<PathBuf>,
}

impl MixApp {
    pub fn new(cc: &eframe::CreationContext<'_>, initial_path: Option<PathBuf>) -> Self {
        if let Some(wgpu_state) = &cc.wgpu_render_state {
            let renderer = SceneRenderer::new(
                &wgpu_state.device,
                &wgpu_state.queue,
                wgpu_state.target_format,
            );
            wgpu_state
                .renderer
                .write()
                .callback_resources
                .insert(renderer);
        }

        let shape = ShapeKind::Cube;
        let wrap_mode = CurvedWrapMode::Tiles;
        let mesh = Arc::new(build_mesh(shape, 1, wrap_mode));
        let face_assignments = vec![None; mesh.groups.len()];
        let ffmpeg_available = check_ffmpeg_available();

        let mut app = Self {
            shape,
            fit_mode: FitMode::Cover,
            wrap_mode,
            auto_rotate: true,
            playing: true,
            yaw: 0.65,
            pitch: 0.35,
            next_video_id: 1,
            videos: Vec::new(),
            face_assignments,
            mesh,
            mesh_version: 1,
            ffmpeg_available,
            status_message: if ffmpeg_available {
                None
            } else {
                Some("ffmpeg / ffprobe not found in PATH — video playback unavailable.".into())
            },
            initial_path: initial_path.clone(),
        };

        if let Some(path) = initial_path {
            if path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("mix"))
                .unwrap_or(false)
            {
                app.load_project_file(&path, &cc.egui_ctx);
            } else if path.exists() {
                app.add_video_paths(&[path], &cc.egui_ctx);
            }
        }

        app
    }

    pub fn is_ready(&self) -> bool {
        true
    }

    fn rebuild_mesh(&mut self, auto_cycle: bool) {
        let curved_segs = if self.shape.is_curved() {
            self.videos.len().max(1)
        } else {
            1
        };
        let mesh = Arc::new(build_mesh(self.shape, curved_segs, self.wrap_mode));
        let group_count = mesh.groups.len();
        self.mesh = mesh;
        self.mesh_version += 1;

        if auto_cycle || self.face_assignments.len() != group_count {
            self.face_assignments = auto_assign_faces(group_count, self.videos.len());
        } else {
            for slot in &mut self.face_assignments {
                if let Some(idx) = *slot {
                    if idx >= self.videos.len() {
                        *slot = None;
                    }
                }
            }
        }
    }

    fn add_video_paths(&mut self, paths: &[PathBuf], ctx: &egui::Context) {
        let mut added = 0usize;
        for path in paths {
            let id = self.next_video_id;
            self.next_video_id += 1;
            match VideoStream::open(id, path.clone(), ctx.clone(), self.playing) {
                Ok(stream) => {
                    self.videos.push(stream);
                    added += 1;
                }
                Err(err) => {
                    self.status_message = Some(err);
                }
            }
        }
        if added > 0 {
            self.status_message = Some(format!("Loaded {added} video(s)."));
            self.rebuild_mesh(true);
        }
    }

    fn remove_video(&mut self, idx: usize) {
        if idx >= self.videos.len() {
            return;
        }
        self.videos.remove(idx);
        for slot in &mut self.face_assignments {
            *slot = match *slot {
                Some(i) if i == idx => None,
                Some(i) if i > idx => Some(i - 1),
                other => other,
            };
        }
        if self.shape.is_curved() {
            self.rebuild_mesh(true);
        }
    }

    fn toggle_playing(&mut self) {
        self.playing = !self.playing;
        for v in &self.videos {
            v.set_playing(self.playing);
        }
    }

    fn current_project(&self) -> ProjectFile {
        ProjectFile {
            version: 1,
            shape: self.shape,
            fit_mode: self.fit_mode,
            wrap_mode: self.wrap_mode,
            auto_rotate: self.auto_rotate,
            videos: self.videos.iter().map(|v| v.path.clone()).collect(),
            face_assignments: self.face_assignments.clone(),
        }
    }

    fn load_project_file(&mut self, path: &Path, ctx: &egui::Context) {
        match load_project(path) {
            Ok(project) => {
                self.shape = project.shape;
                self.fit_mode = project.fit_mode;
                self.wrap_mode = project.wrap_mode;
                self.auto_rotate = project.auto_rotate;
                self.videos.clear();
                let mut missing = 0usize;
                for vpath in &project.videos {
                    if vpath.exists() {
                        let id = self.next_video_id;
                        self.next_video_id += 1;
                        if let Ok(stream) =
                            VideoStream::open(id, vpath.clone(), ctx.clone(), self.playing)
                        {
                            self.videos.push(stream);
                        } else {
                            missing += 1;
                        }
                    } else {
                        missing += 1;
                    }
                }
                self.rebuild_mesh(false);
                let len = self.mesh.groups.len();
                self.face_assignments = (0..len)
                    .map(|i| {
                        project
                            .face_assignments
                            .get(i)
                            .copied()
                            .flatten()
                            .filter(|&vi| vi < self.videos.len())
                    })
                    .collect();
                self.status_message = if missing > 0 {
                    Some(format!(
                        "Opened {} ({missing} video(s) missing or unreadable).",
                        path.display()
                    ))
                } else {
                    Some(format!("Opened {}.", path.display()))
                };
            }
            Err(err) => {
                self.status_message = Some(err);
            }
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if dropped.is_empty() {
            return;
        }
        let mut video_paths = Vec::new();
        for file in dropped {
            let path = file.path().to_path_buf();
            if path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("mix"))
                .unwrap_or(false)
            {
                self.load_project_file(&path, ctx);
            } else {
                video_paths.push(path);
            }
        }
        if !video_paths.is_empty() {
            self.add_video_paths(&video_paths, ctx);
        }
    }

    fn render_top_bar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        egui::Panel::top("top_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("3D Mix");
                ui.separator();

                let mut new_shape = self.shape;
                egui::ComboBox::from_id_salt("shape_selector")
                    .selected_text(self.shape.display_name())
                    .show_ui(ui, |ui| {
                        for kind in ShapeKind::ALL {
                            ui.selectable_value(&mut new_shape, kind, kind.display_name());
                        }
                    });
                if new_shape != self.shape {
                    self.shape = new_shape;
                    self.rebuild_mesh(true);
                }

                ui.separator();

                if ui.button("Add Videos...").clicked() {
                    if let Some(files) = rfd::FileDialog::new()
                        .add_filter("Video", &["mp4", "mov", "webm", "mkv", "avi", "m4v", "gif"])
                        .pick_files()
                    {
                        self.add_video_paths(&files, &ctx);
                    }
                }

                if ui.button("Open .mix").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("3D Mix Project", &["mix"])
                        .pick_file()
                    {
                        self.load_project_file(&path, &ctx);
                    }
                }

                if ui.button("Save .mix").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("3D Mix Project", &["mix"])
                        .set_file_name("project.mix")
                        .save_file()
                    {
                        let proj = self.current_project();
                        self.status_message = match save_project(&path, &proj) {
                            Ok(()) => Some(format!("Saved {}.", path.display())),
                            Err(e) => Some(e),
                        };
                    }
                }

                ui.separator();

                let play_label = if self.playing { "Pause" } else { "Play" };
                if ui.button(play_label).clicked() {
                    self.toggle_playing();
                }

                ui.checkbox(&mut self.auto_rotate, "Auto-Rotate");

                if ui.button("Reset View").clicked() {
                    self.yaw = 0.65;
                    self.pitch = 0.35;
                }
            });
        });
    }

    fn render_sidebar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("inspector_panel")
            .default_size(270.0)
            .resizable(true)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Videos");
                    if !self.ffmpeg_available {
                        ui.colored_label(
                            egui::Color32::from_rgb(240, 120, 100),
                            "ffmpeg / ffprobe missing from PATH",
                        );
                    }
                    if self.videos.is_empty() {
                        ui.label("Drop video files onto the window or click Add Videos.");
                    } else {
                        let mut remove_idx = None;
                        for (i, v) in self.videos.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(format!(
                                    "{}: {} ({}x{}, {:.0} fps)",
                                    i + 1,
                                    v.label,
                                    v.metadata.width,
                                    v.metadata.height,
                                    v.metadata.fps
                                ));
                                if ui.small_button("✕").clicked() {
                                    remove_idx = Some(i);
                                }
                            });
                        }
                        if let Some(idx) = remove_idx {
                            self.remove_video(idx);
                        }
                    }

                    ui.separator();
                    ui.heading("Mapping");

                    ui.horizontal(|ui| {
                        ui.label("Fit:");
                        for mode in [FitMode::Cover, FitMode::Contain, FitMode::Stretch] {
                            ui.selectable_value(&mut self.fit_mode, mode, mode.display_name());
                        }
                    });

                    if self.shape.is_curved() {
                        let mut new_wrap = self.wrap_mode;
                        ui.horizontal(|ui| {
                            ui.label("Wrap:");
                            for w in [CurvedWrapMode::Tiles, CurvedWrapMode::Bands] {
                                ui.selectable_value(&mut new_wrap, w, w.display_name());
                            }
                        });
                        if new_wrap != self.wrap_mode {
                            self.wrap_mode = new_wrap;
                            self.rebuild_mesh(true);
                        }
                    }

                    if !self.videos.is_empty() && ui.button("Auto-Cycle Videos").clicked() {
                        self.face_assignments =
                            auto_assign_faces(self.mesh.groups.len(), self.videos.len());
                    }

                    ui.add_space(6.0);
                    ui.label("Face / Surface Assignments:");
                    for (gi, group) in self.mesh.groups.iter().enumerate() {
                        if let Some(slot) = self.face_assignments.get_mut(gi) {
                            let selected_label = match *slot {
                                Some(vi) => self
                                    .videos
                                    .get(vi)
                                    .map(|v| format!("{}: {}", vi + 1, v.label))
                                    .unwrap_or_else(|| "None".into()),
                                None => "None (Grid)".into(),
                            };
                            ui.horizontal(|ui| {
                                ui.label(&group.label);
                                egui::ComboBox::from_id_salt(("face_assign", gi))
                                    .selected_text(selected_label)
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(slot, None, "None (Grid)");
                                        for (vi, v) in self.videos.iter().enumerate() {
                                            ui.selectable_value(
                                                slot,
                                                Some(vi),
                                                format!("{}: {}", vi + 1, v.label),
                                            );
                                        }
                                    });
                            });
                        }
                    }

                    if let Some(msg) = &self.status_message {
                        ui.separator();
                        ui.small(msg);
                    }
                });
            });
    }

    fn render_viewport(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        egui::CentralPanel::default().show(ui, |ui| {
            let (rect, response) =
                ui.allocate_exact_size(ui.available_size(), egui::Sense::click_and_drag());

            if response.dragged() {
                let delta = response.drag_delta();
                self.yaw += delta.x * 0.01;
                self.pitch = (self.pitch + delta.y * 0.01).clamp(-1.48, 1.48);
            } else if self.auto_rotate {
                let dt = ctx.input(|i| i.stable_dt).min(0.1);
                self.yaw += dt * 0.45;
                ctx.request_repaint();
            }

            if self.playing && !self.videos.is_empty() {
                ctx.request_repaint();
            }

            let mut frame_updates = Vec::new();
            if let Some(wgpu_state) = frame.wgpu_render_state() {
                let guard = wgpu_state.renderer.read();
                let last_gens: Vec<u64> = guard
                    .callback_resources
                    .get::<SceneRenderer>()
                    .map(|r| {
                        self.videos
                            .iter()
                            .map(|v| r.last_generation(v.id))
                            .collect()
                    })
                    .unwrap_or_else(|| vec![0; self.videos.len()]);
                drop(guard);

                for (v, &last_gen) in self.videos.iter().zip(last_gens.iter()) {
                    if let Some(f) = v.take_if_newer(last_gen) {
                        frame_updates.push(FrameUpdate {
                            video_id: v.id,
                            frame: f,
                        });
                    }
                }
            }

            let group_specs: Vec<DrawGroupSpec> = self
                .mesh
                .groups
                .iter()
                .enumerate()
                .map(|(i, g)| {
                    let assigned = self.face_assignments.get(i).copied().flatten();
                    let (video_id, video_aspect) = match assigned.and_then(|vi| self.videos.get(vi))
                    {
                        Some(v) => (Some(v.id), v.metadata.aspect()),
                        None => (None, 1.0),
                    };
                    DrawGroupSpec {
                        index_start: g.index_start,
                        index_count: g.index_count,
                        video_id,
                        video_aspect,
                        surface_aspect: g.surface_aspect,
                    }
                })
                .collect();

            let ppp = ctx.pixels_per_point();
            let viewport_px = [
                (rect.width() * ppp).round().max(1.0) as u32,
                (rect.height() * ppp).round().max(1.0) as u32,
            ];

            let callback = SceneCallback {
                yaw: self.yaw,
                pitch: self.pitch,
                fit_mode: self.fit_mode,
                mesh: Some(Arc::clone(&self.mesh)),
                mesh_version: self.mesh_version,
                group_specs,
                frame_updates,
                active_video_ids: self.videos.iter().map(|v| v.id).collect(),
                viewport_px,
            };

            ui.painter()
                .add(egui_wgpu::Callback::new_paint_callback(rect, callback));

            if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
                ui.painter().rect_stroke(
                    rect.shrink(6.0),
                    8.0,
                    egui::Stroke::new(3.0, egui::Color32::from_rgb(90, 170, 255)),
                    egui::StrokeKind::Inside,
                );
            }
        });
    }
}

impl eframe::App for MixApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_dropped_files(&ctx);
        self.render_top_bar(ui);
        self.render_sidebar(ui);
        self.render_viewport(ui, frame);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_mesh_default_assignments_match_groups() {
        let shape = ShapeKind::Cube;
        let mesh = build_mesh(shape, 1, CurvedWrapMode::Tiles);
        assert_eq!(mesh.groups.len(), shape.default_face_count());
    }
}
