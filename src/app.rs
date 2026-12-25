use crate::export::{
    start_export, ExportConfig, ExportHandle, ExportQuality, ExportVideoInput,
    MAX_EXPORT_DURATION_SECS, MIN_EXPORT_DURATION_SECS,
};
use crate::geometry::{build_mesh, MeshData};
use crate::project::{
    auto_assign_faces, load_project, oscillate_angle, save_project, BackgroundKind, CurvedWrapMode,
    EffectsSettings, FitMode, LightingSettings, OscillationCurve, ProjectFile, ShapeKind,
    SpinDirection, ToneMappingMode, DEFAULT_CAMERA_DISTANCE, DEFAULT_SPIN_SPEED,
    MAX_CAMERA_DISTANCE, MIN_CAMERA_DISTANCE,
};
use crate::renderer::{DrawGroupSpec, FrameUpdate, SceneCallback, SceneRenderer};
use crate::video::{
    check_ffmpeg_available, clear_hdr_cache, load_image_frame, DecodedFrame, VideoMetadata,
    VideoStream,
};
use eframe::egui;
use eframe::egui_wgpu;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

type BgLoadResult = (u64, PathBuf, Result<(DecodedFrame, VideoMetadata), String>, f64);

struct ExportUiState {
    width: u32,
    height: u32,
    fps: u32,
    duration_secs: f32,
    quality: ExportQuality,
}

impl Default for ExportUiState {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            fps: 30,
            duration_secs: 5.0,
            quality: ExportQuality::Balanced,
        }
    }
}

const MIN_BG_ZOOM: f32 = 0.25;
const MAX_BG_ZOOM: f32 = 4.0;

pub struct MixApp {
    shape: ShapeKind,
    fit_mode: FitMode,
    wrap_mode: CurvedWrapMode,
    auto_rotate: bool,
    auto_rotate_speed: f32,
    auto_rotate_direction: SpinDirection,
    auto_rotate_y: bool,
    auto_rotate_y_speed: f32,
    auto_rotate_y_direction: SpinDirection,
    obj_oscillate_x: bool,
    obj_oscillate_x_min_deg: f32,
    obj_oscillate_x_max_deg: f32,
    obj_oscillate_x_curve: OscillationCurve,
    obj_oscillate_y: bool,
    obj_oscillate_y_min_deg: f32,
    obj_oscillate_y_max_deg: f32,
    obj_oscillate_y_curve: OscillationCurve,
    obj_phase_x: f32,
    obj_phase_y: f32,
    inside_view: bool,
    playing: bool,
    yaw: f32,
    pitch: f32,
    camera_distance: f32,
    lighting: LightingSettings,
    effects: EffectsSettings,
    bg_kind: BackgroundKind,
    bg_path: Option<PathBuf>,
    bg_brightness: f32,
    bg_zoom: f32,
    spin_hdr: bool,
    hdr_spin_speed: f32,
    hdr_spin_direction: SpinDirection,
    hdr_yaw: f32,
    spin_hdr_y: bool,
    hdr_spin_y_speed: f32,
    hdr_spin_y_direction: SpinDirection,
    hdr_pitch: f32,
    hdr_oscillate_x: bool,
    hdr_oscillate_x_min_deg: f32,
    hdr_oscillate_x_max_deg: f32,
    hdr_oscillate_x_curve: OscillationCurve,
    hdr_oscillate_y: bool,
    hdr_oscillate_y_min_deg: f32,
    hdr_oscillate_y_max_deg: f32,
    hdr_oscillate_y_curve: OscillationCurve,
    hdr_phase_x: f32,
    hdr_phase_y: f32,
    bg_video: Option<VideoStream>,
    bg_image: Option<(DecodedFrame, f32)>,
    bg_image_pending_upload: bool,
    bg_load_rx: Option<Receiver<BgLoadResult>>,
    bg_load_request_seq: u64,
    bg_loading: bool,
    bg_generation_seq: u64,
    next_video_id: u64,
    videos: Vec<VideoStream>,
    face_assignments: Vec<Option<usize>>,
    mesh: Arc<MeshData>,
    mesh_version: u64,
    ffmpeg_available: bool,
    show_export_dialog: bool,
    export_settings: ExportUiState,
    export_job: Option<ExportHandle>,
    status_message: Option<String>,
    #[allow(dead_code)]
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
            auto_rotate_speed: DEFAULT_SPIN_SPEED,
            auto_rotate_direction: SpinDirection::Right,
            auto_rotate_y: false,
            auto_rotate_y_speed: DEFAULT_SPIN_SPEED,
            auto_rotate_y_direction: SpinDirection::Right,
            obj_oscillate_x: false,
            obj_oscillate_x_min_deg: -90.0,
            obj_oscillate_x_max_deg: 90.0,
            obj_oscillate_x_curve: OscillationCurve::Sine,
            obj_oscillate_y: false,
            obj_oscillate_y_min_deg: -45.0,
            obj_oscillate_y_max_deg: 45.0,
            obj_oscillate_y_curve: OscillationCurve::Sine,
            obj_phase_x: 0.0,
            obj_phase_y: 0.0,
            inside_view: false,
            playing: true,
            yaw: 0.65,
            pitch: 0.35,
            camera_distance: DEFAULT_CAMERA_DISTANCE,
            lighting: LightingSettings::default(),
            effects: EffectsSettings::default(),
            bg_kind: BackgroundKind::None,
            bg_path: None,
            bg_brightness: 1.0,
            bg_zoom: 1.0,
            spin_hdr: false,
            hdr_spin_speed: DEFAULT_SPIN_SPEED,
            hdr_spin_direction: SpinDirection::Right,
            hdr_yaw: 0.0,
            spin_hdr_y: false,
            hdr_spin_y_speed: DEFAULT_SPIN_SPEED,
            hdr_spin_y_direction: SpinDirection::Right,
            hdr_pitch: 0.0,
            hdr_oscillate_x: false,
            hdr_oscillate_x_min_deg: -90.0,
            hdr_oscillate_x_max_deg: 90.0,
            hdr_oscillate_x_curve: OscillationCurve::Sine,
            hdr_oscillate_y: false,
            hdr_oscillate_y_min_deg: -45.0,
            hdr_oscillate_y_max_deg: 45.0,
            hdr_oscillate_y_curve: OscillationCurve::Sine,
            hdr_phase_x: 0.0,
            hdr_phase_y: 0.0,
            bg_video: None,
            bg_image: None,
            bg_image_pending_upload: false,
            bg_load_rx: None,
            bg_load_request_seq: 0,
            bg_loading: false,
            bg_generation_seq: 1,
            next_video_id: 1,
            videos: Vec::new(),
            face_assignments,
            mesh,
            mesh_version: 1,
            ffmpeg_available,
            show_export_dialog: false,
            export_settings: ExportUiState::default(),
            export_job: None,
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

    #[allow(dead_code)]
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
        if let Some(bg) = &self.bg_video {
            bg.set_playing(self.playing);
        }
    }

    fn set_background_image(&mut self, path: PathBuf, ctx: &egui::Context) {
        self.bg_load_request_seq += 1;
        let req_id = self.bg_load_request_seq;
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image")
            .to_string();
        let (tx, rx) = mpsc::channel();
        self.bg_load_rx = Some(rx);
        self.bg_loading = true;
        self.status_message = Some(format!("Loading HDR / image: {name}..."));

        let ctx_clone = ctx.clone();
        thread::spawn(move || {
            let start = Instant::now();
            let result = load_image_frame(&path);
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            let _ = tx.send((req_id, path, result, elapsed_ms));
            ctx_clone.request_repaint();
        });
    }

    fn poll_background_load(&mut self) {
        let Some(rx) = &self.bg_load_rx else {
            return;
        };
        let Ok((req_id, path, result, elapsed_ms)) = rx.try_recv() else {
            return;
        };
        self.bg_load_rx = None;
        if req_id != self.bg_load_request_seq {
            return;
        }
        self.bg_loading = false;
        match result {
            Ok((mut frame, meta)) => {
                self.bg_generation_seq += 1;
                frame.generation = self.bg_generation_seq;
                self.bg_video = None;
                self.bg_image = Some((frame, meta.aspect()));
                self.bg_image_pending_upload = true;
                self.bg_kind = BackgroundKind::Image;
                self.bg_path = Some(path.clone());
                self.status_message = Some(format!(
                    "Background image loaded: {} ({elapsed_ms:.0} ms)",
                    path.file_name().and_then(|n| n.to_str()).unwrap_or("image")
                ));
            }
            Err(err) => {
                self.status_message = Some(format!("Failed to load background image: {err}"));
            }
        }
    }

    fn set_background_video(&mut self, path: PathBuf, ctx: &egui::Context) {
        let id = self.next_video_id;
        self.next_video_id += 1;
        match VideoStream::open(id, path.clone(), ctx.clone(), self.playing) {
            Ok(stream) => {
                self.bg_image = None;
                self.bg_image_pending_upload = false;
                self.bg_video = Some(stream);
                self.bg_kind = BackgroundKind::Video;
                self.bg_path = Some(path.clone());
                self.status_message = Some(format!(
                    "Background video loaded: {}",
                    path.file_name().and_then(|n| n.to_str()).unwrap_or("video")
                ));
            }
            Err(err) => {
                self.status_message = Some(format!("Failed to load background video: {err}"));
            }
        }
    }

    fn clear_background(&mut self) {
        self.bg_kind = BackgroundKind::None;
        self.bg_path = None;
        self.bg_video = None;
        self.bg_image = None;
        self.bg_image_pending_upload = false;
    }

    fn current_project(&self) -> ProjectFile {
        ProjectFile {
            version: 1,
            shape: self.shape,
            fit_mode: self.fit_mode,
            wrap_mode: self.wrap_mode,
            auto_rotate: self.auto_rotate,
            auto_rotate_speed: self.auto_rotate_speed,
            auto_rotate_direction: self.auto_rotate_direction,
            auto_rotate_y: self.auto_rotate_y,
            auto_rotate_y_speed: self.auto_rotate_y_speed,
            auto_rotate_y_direction: self.auto_rotate_y_direction,
            obj_oscillate_x: self.obj_oscillate_x,
            obj_oscillate_x_min_deg: self.obj_oscillate_x_min_deg,
            obj_oscillate_x_max_deg: self.obj_oscillate_x_max_deg,
            obj_oscillate_x_curve: self.obj_oscillate_x_curve,
            obj_oscillate_y: self.obj_oscillate_y,
            obj_oscillate_y_min_deg: self.obj_oscillate_y_min_deg,
            obj_oscillate_y_max_deg: self.obj_oscillate_y_max_deg,
            obj_oscillate_y_curve: self.obj_oscillate_y_curve,
            inside_view: self.inside_view,
            camera_distance: self.camera_distance,
            lighting: self.lighting,
            effects: self.effects,
            background_kind: self.bg_kind,
            background_path: self.bg_path.clone(),
            background_brightness: self.bg_brightness,
            background_zoom: self.bg_zoom,
            spin_hdr: self.spin_hdr,
            hdr_spin_speed: self.hdr_spin_speed,
            hdr_spin_direction: self.hdr_spin_direction,
            spin_hdr_y: self.spin_hdr_y,
            hdr_spin_y_speed: self.hdr_spin_y_speed,
            hdr_spin_y_direction: self.hdr_spin_y_direction,
            hdr_oscillate_x: self.hdr_oscillate_x,
            hdr_oscillate_x_min_deg: self.hdr_oscillate_x_min_deg,
            hdr_oscillate_x_max_deg: self.hdr_oscillate_x_max_deg,
            hdr_oscillate_x_curve: self.hdr_oscillate_x_curve,
            hdr_oscillate_y: self.hdr_oscillate_y,
            hdr_oscillate_y_min_deg: self.hdr_oscillate_y_min_deg,
            hdr_oscillate_y_max_deg: self.hdr_oscillate_y_max_deg,
            hdr_oscillate_y_curve: self.hdr_oscillate_y_curve,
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
                self.auto_rotate_speed = project.auto_rotate_speed;
                self.auto_rotate_direction = project.auto_rotate_direction;
                self.auto_rotate_y = project.auto_rotate_y;
                self.auto_rotate_y_speed = project.auto_rotate_y_speed;
                self.auto_rotate_y_direction = project.auto_rotate_y_direction;
                self.obj_oscillate_x = project.obj_oscillate_x;
                self.obj_oscillate_x_min_deg = project.obj_oscillate_x_min_deg;
                self.obj_oscillate_x_max_deg = project.obj_oscillate_x_max_deg;
                self.obj_oscillate_x_curve = project.obj_oscillate_x_curve;
                self.obj_oscillate_y = project.obj_oscillate_y;
                self.obj_oscillate_y_min_deg = project.obj_oscillate_y_min_deg;
                self.obj_oscillate_y_max_deg = project.obj_oscillate_y_max_deg;
                self.obj_oscillate_y_curve = project.obj_oscillate_y_curve;
                self.inside_view = project.inside_view;
                self.camera_distance = project
                    .camera_distance
                    .clamp(MIN_CAMERA_DISTANCE, MAX_CAMERA_DISTANCE);
                self.lighting = project.lighting;
                self.effects = project.effects;
                self.bg_brightness = project.background_brightness;
                self.bg_zoom = project.background_zoom.clamp(MIN_BG_ZOOM, MAX_BG_ZOOM);
                self.spin_hdr = project.spin_hdr;
                self.hdr_spin_speed = project.hdr_spin_speed;
                self.hdr_spin_direction = project.hdr_spin_direction;
                self.spin_hdr_y = project.spin_hdr_y;
                self.hdr_spin_y_speed = project.hdr_spin_y_speed;
                self.hdr_spin_y_direction = project.hdr_spin_y_direction;
                self.hdr_oscillate_x = project.hdr_oscillate_x;
                self.hdr_oscillate_x_min_deg = project.hdr_oscillate_x_min_deg;
                self.hdr_oscillate_x_max_deg = project.hdr_oscillate_x_max_deg;
                self.hdr_oscillate_x_curve = project.hdr_oscillate_x_curve;
                self.hdr_oscillate_y = project.hdr_oscillate_y;
                self.hdr_oscillate_y_min_deg = project.hdr_oscillate_y_min_deg;
                self.hdr_oscillate_y_max_deg = project.hdr_oscillate_y_max_deg;
                self.hdr_oscillate_y_curve = project.hdr_oscillate_y_curve;
                self.clear_background();
                if let Some(bg_path) = &project.background_path {
                    if bg_path.exists() {
                        match project.background_kind {
                            BackgroundKind::Image => self.set_background_image(bg_path.clone(), ctx),
                            BackgroundKind::Video => self.set_background_video(bg_path.clone(), ctx),
                            BackgroundKind::None => {}
                        }
                    }
                }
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

                ui.separator();

                let export_enabled = self.ffmpeg_available && self.export_job.is_none();
                if ui
                    .add_enabled(export_enabled, egui::Button::new("Export Video..."))
                    .clicked()
                {
                    self.show_export_dialog = true;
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

                    ui.separator();
                    ui.heading("Camera");
                    ui.horizontal(|ui| {
                        ui.label("Distance:");
                        ui.add(
                            egui::Slider::new(
                                &mut self.camera_distance,
                                MIN_CAMERA_DISTANCE..=MAX_CAMERA_DISTANCE,
                            )
                            .step_by(0.1),
                        );
                    });
                    ui.checkbox(&mut self.inside_view, "Inside View");
                    if ui.button("Reset View").clicked() {
                        self.yaw = 0.65;
                        self.pitch = 0.35;
                        self.hdr_yaw = 0.0;
                        self.hdr_pitch = 0.0;
                        self.hdr_phase_x = 0.0;
                        self.hdr_phase_y = 0.0;
                        self.obj_phase_x = 0.0;
                        self.obj_phase_y = 0.0;
                        self.bg_zoom = 1.0;
                        self.camera_distance = DEFAULT_CAMERA_DISTANCE;
                    }

                    ui.separator();
                    ui.heading("Object Motion");
                    ui.checkbox(&mut self.auto_rotate, "Auto-Rotate Object X");
                    ui.add(
                        egui::Slider::new(&mut self.auto_rotate_speed, 0.0..=3.0)
                            .suffix(" rad/s")
                            .text("Object X Speed"),
                    );
                    ui.horizontal(|ui| {
                        ui.label("Object X Dir:");
                        for dir in [SpinDirection::Left, SpinDirection::Right] {
                            ui.selectable_value(
                                &mut self.auto_rotate_direction,
                                dir,
                                dir.display_name(),
                            );
                        }
                    });
                    ui.checkbox(&mut self.obj_oscillate_x, "Oscillate X");
                    if self.obj_oscillate_x {
                        ui.add(
                            egui::Slider::new(&mut self.obj_oscillate_x_min_deg, -360.0..=360.0)
                                .suffix("°")
                                .text("Min X"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.obj_oscillate_x_max_deg, -360.0..=360.0)
                                .suffix("°")
                                .text("Max X"),
                        );
                        ui.horizontal(|ui| {
                            ui.label("Curve X:");
                            for curve in [OscillationCurve::Sine, OscillationCurve::Linear] {
                                ui.selectable_value(
                                    &mut self.obj_oscillate_x_curve,
                                    curve,
                                    curve.display_name(),
                                );
                            }
                        });
                    }
                    ui.add_space(4.0);
                    ui.checkbox(&mut self.auto_rotate_y, "Auto-Rotate Object Y");
                    ui.add(
                        egui::Slider::new(&mut self.auto_rotate_y_speed, 0.0..=3.0)
                            .suffix(" rad/s")
                            .text("Object Y Speed"),
                    );
                    ui.horizontal(|ui| {
                        ui.label("Object Y Dir:");
                        ui.selectable_value(
                            &mut self.auto_rotate_y_direction,
                            SpinDirection::Left,
                            "Up",
                        );
                        ui.selectable_value(
                            &mut self.auto_rotate_y_direction,
                            SpinDirection::Right,
                            "Down",
                        );
                    });
                    ui.checkbox(&mut self.obj_oscillate_y, "Oscillate Y");
                    if self.obj_oscillate_y {
                        ui.add(
                            egui::Slider::new(&mut self.obj_oscillate_y_min_deg, -360.0..=360.0)
                                .suffix("°")
                                .text("Min Y"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.obj_oscillate_y_max_deg, -360.0..=360.0)
                                .suffix("°")
                                .text("Max Y"),
                        );
                        ui.horizontal(|ui| {
                            ui.label("Curve Y:");
                            for curve in [OscillationCurve::Sine, OscillationCurve::Linear] {
                                ui.selectable_value(
                                    &mut self.obj_oscillate_y_curve,
                                    curve,
                                    curve.display_name(),
                                );
                            }
                        });
                    }
                    ui.separator();
                    ui.heading("HDR Motion");
                    ui.checkbox(&mut self.spin_hdr, "Spin HDR X");
                    ui.add(
                        egui::Slider::new(&mut self.hdr_spin_speed, 0.0..=3.0)
                            .suffix(" rad/s")
                            .text("HDR Speed"),
                    );
                    ui.horizontal(|ui| {
                        ui.label("HDR Dir:");
                        for dir in [SpinDirection::Left, SpinDirection::Right] {
                            ui.selectable_value(
                                &mut self.hdr_spin_direction,
                                dir,
                                dir.display_name(),
                            );
                        }
                    });
                    ui.checkbox(&mut self.hdr_oscillate_x, "Oscillate X");
                    if self.hdr_oscillate_x {
                        ui.add(
                            egui::Slider::new(&mut self.hdr_oscillate_x_min_deg, -360.0..=360.0)
                                .suffix("°")
                                .text("Min X"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.hdr_oscillate_x_max_deg, -360.0..=360.0)
                                .suffix("°")
                                .text("Max X"),
                        );
                        ui.horizontal(|ui| {
                            ui.label("Curve X:");
                            for curve in [OscillationCurve::Sine, OscillationCurve::Linear] {
                                ui.selectable_value(
                                    &mut self.hdr_oscillate_x_curve,
                                    curve,
                                    curve.display_name(),
                                );
                            }
                        });
                    }
                    ui.add_space(4.0);
                    ui.checkbox(&mut self.spin_hdr_y, "Spin HDR Y");
                    ui.add(
                        egui::Slider::new(&mut self.hdr_spin_y_speed, 0.0..=3.0)
                            .suffix(" rad/s")
                            .text("HDR Y Speed"),
                    );
                    ui.horizontal(|ui| {
                        ui.label("HDR Y Dir:");
                        ui.selectable_value(&mut self.hdr_spin_y_direction, SpinDirection::Left, "Up");
                        ui.selectable_value(
                            &mut self.hdr_spin_y_direction,
                            SpinDirection::Right,
                            "Down",
                        );
                    });
                    ui.checkbox(&mut self.hdr_oscillate_y, "Oscillate Y");
                    if self.hdr_oscillate_y {
                        ui.add(
                            egui::Slider::new(&mut self.hdr_oscillate_y_min_deg, -360.0..=360.0)
                                .suffix("°")
                                .text("Min Y"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.hdr_oscillate_y_max_deg, -360.0..=360.0)
                                .suffix("°")
                                .text("Max Y"),
                        );
                        ui.horizontal(|ui| {
                            ui.label("Curve Y:");
                            for curve in [OscillationCurve::Sine, OscillationCurve::Linear] {
                                ui.selectable_value(
                                    &mut self.hdr_oscillate_y_curve,
                                    curve,
                                    curve.display_name(),
                                );
                            }
                        });
                    }

                    ui.separator();
                    ui.heading("Lighting");
                    ui.add(egui::Slider::new(&mut self.lighting.ambient, 0.0..=1.5).text("Ambient"));
                    ui.add(
                        egui::Slider::new(&mut self.lighting.diffuse, 0.0..=2.0).text("Diffuse"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.lighting.azimuth_deg, -180.0..=180.0)
                            .suffix("°")
                            .text("Azimuth"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.lighting.elevation_deg, -90.0..=90.0)
                            .suffix("°")
                            .text("Elevation"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.lighting.specular_strength, 0.0..=1.5)
                            .text("Specular"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.lighting.shininess, 4.0..=128.0)
                            .text("Shininess"),
                    );
                    ui.horizontal(|ui| {
                        ui.label("Light Color:");
                        ui.color_edit_button_rgb(&mut self.lighting.light_color);
                    });
                    if ui.button("Reset Lighting").clicked() {
                        self.lighting = LightingSettings::default();
                    }

                    ui.separator();
                    ui.heading("Effects");
                    ui.checkbox(&mut self.effects.bloom_enabled, "Bloom");
                    if self.effects.bloom_enabled {
                        ui.add(
                            egui::Slider::new(&mut self.effects.bloom_threshold, 0.0..=3.0)
                                .text("Threshold"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.effects.bloom_intensity, 0.0..=3.0)
                                .text("Intensity"),
                        );
                        ui.add(
                            egui::Slider::new(&mut self.effects.bloom_radius, 0.0..=1.0)
                                .text("Radius"),
                        );
                    }
                    ui.checkbox(&mut self.effects.blur_enabled, "Glow / Blur");
                    if self.effects.blur_enabled {
                        ui.add(
                            egui::Slider::new(&mut self.effects.blur_strength, 0.0..=1.0)
                                .text("Strength"),
                        );
                    }
                    egui::ComboBox::from_label("Tone Mapping")
                        .selected_text(self.effects.tone_mapping.display_name())
                        .show_ui(ui, |ui| {
                            for mode in ToneMappingMode::ALL {
                                ui.selectable_value(
                                    &mut self.effects.tone_mapping,
                                    mode,
                                    mode.display_name(),
                                );
                            }
                        });
                    ui.add(
                        egui::Slider::new(&mut self.effects.exposure, -3.0..=3.0)
                            .suffix(" EV")
                            .text("Exposure"),
                    );
                    if ui.button("Reset Effects").clicked() {
                        self.effects = EffectsSettings::default();
                    }

                    ui.separator();
                    ui.heading("Background");
                    match &self.bg_path {
                        Some(p) => {
                            let kind_label = match self.bg_kind {
                                BackgroundKind::Image => "HDR / Image",
                                BackgroundKind::Video => "Video",
                                BackgroundKind::None => "None",
                            };
                            let fname = p
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or("background");
                            ui.label(format!("{kind_label}: {fname}"));
                        }
                        None => {
                            ui.label("Default solid background");
                        }
                    }
                    if self.bg_loading {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label("Loading...");
                        });
                    }
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled(
                                !self.bg_loading,
                                egui::Button::new("Upload HDR / Image..."),
                            )
                            .clicked()
                        {
                            if let Some(path) = rfd::FileDialog::new()
                                .add_filter(
                                    "HDR / Image",
                                    &["hdr", "exr", "png", "jpg", "jpeg", "webp"],
                                )
                                .pick_file()
                            {
                                self.set_background_image(path, ui.ctx());
                            }
                        }
                        if ui
                            .add_enabled(!self.bg_loading, egui::Button::new("Upload Video..."))
                            .clicked()
                        {
                            if let Some(path) = rfd::FileDialog::new()
                                .add_filter(
                                    "Video",
                                    &["mp4", "mov", "webm", "mkv", "avi", "m4v", "gif"],
                                )
                                .pick_file()
                            {
                                self.set_background_video(path, ui.ctx());
                            }
                        }
                    });
                    if self.bg_kind != BackgroundKind::None && ui.button("Clear Background").clicked() {
                        self.clear_background();
                    }
                    if ui
                        .add_enabled(!self.bg_loading, egui::Button::new("Clear HDR Cache"))
                        .clicked()
                    {
                        self.status_message = Some(match clear_hdr_cache() {
                            Ok((0, _)) => "HDR cache is already empty.".to_string(),
                            Ok((count, bytes)) => format!(
                                "Cleared {count} cached HDR file(s) ({:.1} MB freed).",
                                bytes as f64 / (1024.0 * 1024.0)
                            ),
                            Err(err) => format!("Failed to clear HDR cache: {err}"),
                        });
                    }
                    ui.add(
                        egui::Slider::new(&mut self.bg_brightness, 0.0..=3.0).text("Brightness"),
                    );
                    ui.add(
                        egui::Slider::new(&mut self.bg_zoom, MIN_BG_ZOOM..=MAX_BG_ZOOM)
                            .suffix("x")
                            .text("Zoom"),
                    );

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

            let shift_down = ctx.input(|i| i.modifiers.shift);
            if response.hovered() {
                let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
                if scroll_y.abs() > 0.01 {
                    if shift_down {
                        self.bg_zoom = (self.bg_zoom * (1.0 + scroll_y * 0.002))
                            .clamp(MIN_BG_ZOOM, MAX_BG_ZOOM);
                    } else {
                        self.camera_distance = (self.camera_distance - scroll_y * 0.008)
                            .clamp(MIN_CAMERA_DISTANCE, MAX_CAMERA_DISTANCE);
                    }
                }
                let zoom_delta = ctx.input(|i| i.zoom_delta());
                if (zoom_delta - 1.0).abs() > 0.001 {
                    if shift_down {
                        self.bg_zoom =
                            (self.bg_zoom * zoom_delta).clamp(MIN_BG_ZOOM, MAX_BG_ZOOM);
                    } else {
                        self.camera_distance = (self.camera_distance / zoom_delta)
                            .clamp(MIN_CAMERA_DISTANCE, MAX_CAMERA_DISTANCE);
                    }
                }
            }

            if response.dragged() {
                let delta = response.drag_delta();
                if shift_down {
                    self.hdr_yaw += delta.x * 0.01;
                    self.hdr_pitch += delta.y * 0.01;
                } else {
                    self.yaw += delta.x * 0.01;
                    self.pitch = (self.pitch + delta.y * 0.01).clamp(-1.48, 1.48);
                }
            }
            let dt = ctx.input(|i| i.stable_dt).min(0.1);
            let mut animating = false;
            if self.auto_rotate && !(response.dragged() && !shift_down) {
                let delta_phase = dt * self.auto_rotate_speed * self.auto_rotate_direction.sign();
                if self.obj_oscillate_x {
                    self.obj_phase_x += delta_phase;
                    self.yaw = oscillate_angle(
                        self.obj_phase_x,
                        self.obj_oscillate_x_min_deg,
                        self.obj_oscillate_x_max_deg,
                        self.obj_oscillate_x_curve,
                    );
                } else {
                    self.yaw += delta_phase;
                }
                animating = true;
            }
            if self.auto_rotate_y && !(response.dragged() && !shift_down) {
                let delta_phase =
                    dt * self.auto_rotate_y_speed * self.auto_rotate_y_direction.sign();
                if self.obj_oscillate_y {
                    self.obj_phase_y += delta_phase;
                    self.pitch = oscillate_angle(
                        self.obj_phase_y,
                        self.obj_oscillate_y_min_deg,
                        self.obj_oscillate_y_max_deg,
                        self.obj_oscillate_y_curve,
                    );
                } else {
                    self.pitch += delta_phase;
                }
                animating = true;
            }
            if self.spin_hdr && !(response.dragged() && shift_down) {
                let delta_phase = dt * self.hdr_spin_speed * self.hdr_spin_direction.sign();
                if self.hdr_oscillate_x {
                    self.hdr_phase_x += delta_phase;
                    self.hdr_yaw = oscillate_angle(
                        self.hdr_phase_x,
                        self.hdr_oscillate_x_min_deg,
                        self.hdr_oscillate_x_max_deg,
                        self.hdr_oscillate_x_curve,
                    );
                } else {
                    self.hdr_yaw += delta_phase;
                }
                animating = true;
            }
            if self.spin_hdr_y && !(response.dragged() && shift_down) {
                let delta_phase = dt * self.hdr_spin_y_speed * self.hdr_spin_y_direction.sign();
                if self.hdr_oscillate_y {
                    self.hdr_phase_y += delta_phase;
                    self.hdr_pitch = oscillate_angle(
                        self.hdr_phase_y,
                        self.hdr_oscillate_y_min_deg,
                        self.hdr_oscillate_y_max_deg,
                        self.hdr_oscillate_y_curve,
                    );
                } else {
                    self.hdr_pitch += delta_phase;
                }
                animating = true;
            }
            if animating {
                ctx.request_repaint();
            }

            if self.playing && (!self.videos.is_empty() || self.bg_video.is_some()) {
                ctx.request_repaint();
            }

            let mut frame_updates = Vec::new();
            let mut last_bg_gen = 0u64;
            if let Some(wgpu_state) = frame.wgpu_render_state() {
                let guard = wgpu_state.renderer.read();
                let (last_gens, bg_gen): (Vec<u64>, u64) = guard
                    .callback_resources
                    .get::<SceneRenderer>()
                    .map(|r| {
                        (
                            self.videos
                                .iter()
                                .map(|v| r.last_generation(v.id))
                                .collect(),
                            r.last_bg_generation(),
                        )
                    })
                    .unwrap_or_else(|| (vec![0; self.videos.len()], 0));
                last_bg_gen = bg_gen;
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

            let (bg_enabled, bg_tex_aspect, bg_frame_update) = match self.bg_kind {
                BackgroundKind::Image => {
                    if let Some((frame, aspect)) = &self.bg_image {
                        let upd = if self.bg_image_pending_upload {
                            self.bg_image_pending_upload = false;
                            Some(DecodedFrame {
                                width: frame.width,
                                height: frame.height,
                                rgba: frame.rgba.clone(),
                                generation: frame.generation,
                            })
                        } else {
                            None
                        };
                        (true, *aspect, upd)
                    } else {
                        (false, 1.0, None)
                    }
                }
                BackgroundKind::Video => {
                    if let Some(bg_v) = &self.bg_video {
                        let upd = bg_v.take_if_newer(last_bg_gen);
                        (true, bg_v.metadata.aspect(), upd)
                    } else {
                        (false, 1.0, None)
                    }
                }
                BackgroundKind::None => (false, 1.0, None),
            };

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
                camera_distance: self.camera_distance,
                lighting: self.lighting,
            effects: self.effects,
                inside_view: self.inside_view,
                fit_mode: self.fit_mode,
                mesh: Some(Arc::clone(&self.mesh)),
                mesh_version: self.mesh_version,
                group_specs,
                frame_updates,
                active_video_ids: self.videos.iter().map(|v| v.id).collect(),
                viewport_px,
                bg_enabled,
                bg_tex_aspect,
                bg_brightness: self.bg_brightness,
                bg_offset_u: self.hdr_yaw / std::f32::consts::TAU,
                bg_offset_v: self.hdr_pitch / std::f32::consts::TAU,
                bg_zoom: self.bg_zoom,
                bg_frame_update,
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
    fn render_export_dialog(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if let Some(job) = &self.export_job {
            let p = job.progress();
            let mut close = false;
            egui::Window::new("Exporting Video")
                .collapsible(false)
                .resizable(false)
                .show(ctx, |ui| {
                    let frac = if p.total_frames > 0 {
                        p.current_frame as f32 / p.total_frames as f32
                    } else {
                        0.0
                    };
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .text(format!("Frame {} / {}", p.current_frame, p.total_frames)),
                    );
                    if !p.done && ui.button("Cancel").clicked() {
                        job.cancel();
                    }
                    if p.done {
                        close = true;
                    }
                });
            if close {
                let p = job.progress();
                self.status_message = if p.cancelled {
                    Some("Export cancelled.".into())
                } else if let Some(err) = p.error {
                    Some(format!("Export failed: {err}"))
                } else {
                    Some(format!("Exported video to {}.", p.output_path.display()))
                };
                self.export_job = None;
            }
            return;
        }

        if !self.show_export_dialog {
            return;
        }

        let mut open = self.show_export_dialog;
        let mut start_clicked = false;
        egui::Window::new("Export Video")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Resolution:");
                    for (label, w, h) in [
                        ("720p", 1280, 720),
                        ("1080p", 1920, 1080),
                        ("Square", 1080, 1080),
                    ] {
                        let selected =
                            self.export_settings.width == w && self.export_settings.height == h;
                        if ui.selectable_label(selected, label).clicked() {
                            self.export_settings.width = w;
                            self.export_settings.height = h;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Size:");
                    ui.add(egui::DragValue::new(&mut self.export_settings.width).range(128..=3840));
                    ui.label("x");
                    ui.add(egui::DragValue::new(&mut self.export_settings.height).range(128..=2160));
                });
                ui.horizontal(|ui| {
                    ui.label("FPS:");
                    for fps in [24u32, 30, 60] {
                        ui.selectable_value(&mut self.export_settings.fps, fps, format!("{fps}"));
                    }
                });
                ui.add(
                    egui::Slider::new(
                        &mut self.export_settings.duration_secs,
                        MIN_EXPORT_DURATION_SECS..=MAX_EXPORT_DURATION_SECS,
                    )
                    .logarithmic(true)
                    .suffix(" s")
                    .text("Duration"),
                );
                ui.horizontal(|ui| {
                    ui.label("Quality:");
                    egui::ComboBox::from_id_salt("export_quality")
                        .selected_text(self.export_settings.quality.display_name())
                        .show_ui(ui, |ui| {
                            for q in ExportQuality::ALL {
                                ui.selectable_value(
                                    &mut self.export_settings.quality,
                                    q,
                                    q.display_name(),
                                );
                            }
                        });
                });
                ui.add_space(8.0);
                if ui.button("Choose File & Export").clicked() {
                    start_clicked = true;
                }
            });
        self.show_export_dialog = open;

        if start_clicked {
            if let Some(output_path) = rfd::FileDialog::new()
                .add_filter("MP4 Video", &["mp4"])
                .set_file_name("3d-mix-export.mp4")
                .save_file()
            {
                if let Some(wgpu_state) = frame.wgpu_render_state() {
                    let config = ExportConfig {
                        output_path,
                        width: self.export_settings.width,
                        height: self.export_settings.height,
                        fps: self.export_settings.fps,
                        duration_secs: self.export_settings.duration_secs,
                        quality: self.export_settings.quality,
                        shape: self.shape,
                        fit_mode: self.fit_mode,
                        wrap_mode: self.wrap_mode,
                        auto_rotate: self.auto_rotate,
                        auto_rotate_speed: self.auto_rotate_speed,
                        auto_rotate_direction: self.auto_rotate_direction,
                        auto_rotate_y: self.auto_rotate_y,
                        auto_rotate_y_speed: self.auto_rotate_y_speed,
                        auto_rotate_y_direction: self.auto_rotate_y_direction,
                        obj_oscillate_x: self.obj_oscillate_x,
                        obj_oscillate_x_min_deg: self.obj_oscillate_x_min_deg,
                        obj_oscillate_x_max_deg: self.obj_oscillate_x_max_deg,
                        obj_oscillate_x_curve: self.obj_oscillate_x_curve,
                        obj_oscillate_y: self.obj_oscillate_y,
                        obj_oscillate_y_min_deg: self.obj_oscillate_y_min_deg,
                        obj_oscillate_y_max_deg: self.obj_oscillate_y_max_deg,
                        obj_oscillate_y_curve: self.obj_oscillate_y_curve,
                        inside_view: self.inside_view,
                        initial_yaw: self.yaw,
                        pitch: self.pitch,
                        camera_distance: self.camera_distance,
                        lighting: self.lighting,
            effects: self.effects,
                        bg_kind: self.bg_kind,
                        bg_path: self.bg_path.clone(),
                        bg_brightness: self.bg_brightness,
                        bg_zoom: self.bg_zoom,
                        spin_hdr: self.spin_hdr,
                        hdr_spin_speed: self.hdr_spin_speed,
                        hdr_spin_direction: self.hdr_spin_direction,
                        initial_hdr_yaw: self.hdr_yaw,
                        spin_hdr_y: self.spin_hdr_y,
                        hdr_spin_y_speed: self.hdr_spin_y_speed,
                        hdr_spin_y_direction: self.hdr_spin_y_direction,
                        initial_hdr_pitch: self.hdr_pitch,
                        hdr_oscillate_x: self.hdr_oscillate_x,
                        hdr_oscillate_x_min_deg: self.hdr_oscillate_x_min_deg,
                        hdr_oscillate_x_max_deg: self.hdr_oscillate_x_max_deg,
                        hdr_oscillate_x_curve: self.hdr_oscillate_x_curve,
                        hdr_oscillate_y: self.hdr_oscillate_y,
                        hdr_oscillate_y_min_deg: self.hdr_oscillate_y_min_deg,
                        hdr_oscillate_y_max_deg: self.hdr_oscillate_y_max_deg,
                        hdr_oscillate_y_curve: self.hdr_oscillate_y_curve,
                        bg_video_width: self.bg_video.as_ref().map(|v| v.decode_width).unwrap_or(1280),
                        bg_video_height: self.bg_video.as_ref().map(|v| v.decode_height).unwrap_or(720),
                        bg_video_aspect: self.bg_video.as_ref().map(|v| v.metadata.aspect()).unwrap_or(16.0 / 9.0),
                        videos: self
                            .videos
                            .iter()
                            .map(|v| ExportVideoInput {
                                id: v.id,
                                path: v.path.clone(),
                                width: v.decode_width,
                                height: v.decode_height,
                                aspect: v.metadata.aspect(),
                            })
                            .collect(),
                        face_assignments: self.face_assignments.clone(),
                    };
                    self.export_job = Some(start_export(
                        wgpu_state.device.clone(),
                        wgpu_state.queue.clone(),
                        config,
                        ctx.clone(),
                    ));
                    self.show_export_dialog = false;
                } else {
                    self.status_message = Some("Export unavailable: wgpu state missing.".into());
                }
            }
        }
    }
}

impl eframe::App for MixApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_background_load();
        self.handle_dropped_files(&ctx);
        self.render_top_bar(ui);
        self.render_sidebar(ui);
        self.render_viewport(ui, frame);
        self.render_export_dialog(&ctx, frame);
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
