use crate::geometry::build_mesh;
use crate::project::{
    oscillate_angle, BackgroundKind, CurvedWrapMode, EffectsSettings, FitMode, LightingSettings,
    OscillationCurve, ShapeKind, SpinDirection,
};
use crate::renderer::{DrawGroupSpec, FrameUpdate, SceneRenderer};
use crate::video::{load_image_frame, DecodedFrame};
use eframe::egui;
use eframe::egui_wgpu::wgpu;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

pub const MIN_EXPORT_DURATION_SECS: f32 = 1.0;
pub const MAX_EXPORT_DURATION_SECS: f32 = 3600.0;

pub fn compute_total_frames(duration_secs: f32, fps: u32) -> u32 {
    let clamped = duration_secs.clamp(0.1, MAX_EXPORT_DURATION_SECS);
    (clamped * fps.max(1) as f32).round().max(1.0) as u32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportQuality {
    High,
    Balanced,
    Compact,
}

impl ExportQuality {
    pub const ALL: [ExportQuality; 3] = [
        ExportQuality::High,
        ExportQuality::Balanced,
        ExportQuality::Compact,
    ];

    pub fn display_name(self) -> &'static str {
        match self {
            ExportQuality::High => "High (CRF 18)",
            ExportQuality::Balanced => "Balanced (CRF 23)",
            ExportQuality::Compact => "Compact (CRF 28)",
        }
    }

    pub fn crf(self) -> &'static str {
        match self {
            ExportQuality::High => "18",
            ExportQuality::Balanced => "23",
            ExportQuality::Compact => "28",
        }
    }

    pub fn preset(self) -> &'static str {
        match self {
            ExportQuality::High => "slow",
            ExportQuality::Balanced => "medium",
            ExportQuality::Compact => "medium",
        }
    }
}

#[derive(Clone)]
pub struct ExportVideoInput {
    pub id: u64,
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub aspect: f32,
}

#[derive(Clone)]
pub struct ExportConfig {
    pub output_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub duration_secs: f32,
    pub quality: ExportQuality,
    pub shape: ShapeKind,
    pub fit_mode: FitMode,
    pub wrap_mode: CurvedWrapMode,
    pub auto_rotate: bool,
    pub auto_rotate_speed: f32,
    pub auto_rotate_direction: SpinDirection,
    pub auto_rotate_y: bool,
    pub auto_rotate_y_speed: f32,
    pub auto_rotate_y_direction: SpinDirection,
    pub obj_oscillate_x: bool,
    pub obj_oscillate_x_min_deg: f32,
    pub obj_oscillate_x_max_deg: f32,
    pub obj_oscillate_x_curve: OscillationCurve,
    pub obj_oscillate_y: bool,
    pub obj_oscillate_y_min_deg: f32,
    pub obj_oscillate_y_max_deg: f32,
    pub obj_oscillate_y_curve: OscillationCurve,
    pub inside_view: bool,
    pub initial_yaw: f32,
    pub pitch: f32,
    pub camera_distance: f32,
    pub lighting: LightingSettings,
    pub effects: EffectsSettings,
    pub bg_kind: BackgroundKind,
    pub bg_path: Option<PathBuf>,
    pub bg_brightness: f32,
    pub bg_zoom: f32,
    pub spin_hdr: bool,
    pub hdr_spin_speed: f32,
    pub hdr_spin_direction: SpinDirection,
    pub initial_hdr_yaw: f32,
    pub spin_hdr_y: bool,
    pub hdr_spin_y_speed: f32,
    pub hdr_spin_y_direction: SpinDirection,
    pub initial_hdr_pitch: f32,
    pub hdr_oscillate_x: bool,
    pub hdr_oscillate_x_min_deg: f32,
    pub hdr_oscillate_x_max_deg: f32,
    pub hdr_oscillate_x_curve: OscillationCurve,
    pub hdr_oscillate_y: bool,
    pub hdr_oscillate_y_min_deg: f32,
    pub hdr_oscillate_y_max_deg: f32,
    pub hdr_oscillate_y_curve: OscillationCurve,
    pub bg_video_width: u32,
    pub bg_video_height: u32,
    pub bg_video_aspect: f32,
    pub videos: Vec<ExportVideoInput>,
    pub face_assignments: Vec<Option<usize>>,
}

#[derive(Debug, Clone)]
pub struct ExportProgress {
    pub current_frame: u32,
    pub total_frames: u32,
    pub done: bool,
    pub cancelled: bool,
    pub error: Option<String>,
    pub output_path: PathBuf,
}

pub struct ExportHandle {
    progress: Arc<Mutex<ExportProgress>>,
    cancel: Arc<AtomicBool>,
}

impl ExportHandle {
    pub fn progress(&self) -> ExportProgress {
        self.progress
            .lock()
            .map(|p| p.clone())
            .unwrap_or_else(|_| ExportProgress {
                current_frame: 0,
                total_frames: 0,
                done: true,
                cancelled: false,
                error: Some("Export state lock poisoned".into()),
                output_path: PathBuf::new(),
            })
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

pub fn align_even(dim: u32) -> u32 {
    let clamped = dim.max(2);
    clamped - (clamped % 2)
}

pub fn padded_bytes_per_row(width: u32) -> u32 {
    let unpadded = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    unpadded.div_ceil(align) * align
}

pub fn ffmpeg_encoder_args(config: &ExportConfig) -> Vec<String> {
    let w = align_even(config.width);
    let h = align_even(config.height);
    let fps = config.fps.max(1);
    vec![
        "-y".into(),
        "-f".into(),
        "rawvideo".into(),
        "-pix_fmt".into(),
        "rgba".into(),
        "-s".into(),
        format!("{w}x{h}"),
        "-r".into(),
        fps.to_string(),
        "-i".into(),
        "pipe:0".into(),
        "-an".into(),
        "-c:v".into(),
        "libx264".into(),
        "-pix_fmt".into(),
        "yuv420p".into(),
        "-preset".into(),
        config.quality.preset().into(),
        "-crf".into(),
        config.quality.crf().into(),
        "-movflags".into(),
        "+faststart".into(),
        config.output_path.to_string_lossy().into_owned(),
    ]
}

struct ExportDecoder {
    id: u64,
    width: u32,
    height: u32,
    child: Child,
    stdout: ChildStdout,
    buf: Vec<u8>,
}

impl ExportDecoder {
    fn spawn(input: &ExportVideoInput, fps: u32) -> Result<Self, String> {
        let w = align_even(input.width);
        let h = align_even(input.height);
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-stream_loop", "-1", "-i"])
            .arg(&input.path)
            .args([
                "-an",
                "-vf",
                &format!("fps={fps},scale={w}:{h}"),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgba",
                "pipe:1",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to spawn decoder for {}: {e}", input.path.display()))?;

        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("No stdout pipe for decoder {}", input.path.display()))?;
        let buf = vec![0u8; (w as usize) * (h as usize) * 4];
        Ok(Self {
            id: input.id,
            width: w,
            height: h,
            child,
            stdout,
            buf,
        })
    }

    fn read_frame(&mut self, generation: u64) -> Option<FrameUpdate> {
        if self.stdout.read_exact(&mut self.buf).is_err() {
            return None;
        }
        Some(FrameUpdate {
            video_id: self.id,
            frame: DecodedFrame {
                width: self.width,
                height: self.height,
                rgba: self.buf.clone(),
                generation,
            },
        })
    }
}

impl Drop for ExportDecoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn start_export(
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: ExportConfig,
    ctx: egui::Context,
) -> ExportHandle {
    let total_frames = compute_total_frames(config.duration_secs, config.fps);
    let progress = Arc::new(Mutex::new(ExportProgress {
        current_frame: 0,
        total_frames,
        done: false,
        cancelled: false,
        error: None,
        output_path: config.output_path.clone(),
    }));
    let cancel = Arc::new(AtomicBool::new(false));

    let p_clone = Arc::clone(&progress);
    let c_clone = Arc::clone(&cancel);

    thread::Builder::new()
        .name("video-export".into())
        .spawn(move || {
            let result = run_export(&device, &queue, &config, total_frames, &p_clone, &c_clone, &ctx);
            if let Ok(mut p) = p_clone.lock() {
                p.done = true;
                if c_clone.load(Ordering::Relaxed) {
                    p.cancelled = true;
                } else if let Err(err) = result {
                    p.error = Some(err);
                }
            }
            ctx.request_repaint();
        })
        .expect("spawn video-export thread");

    ExportHandle { progress, cancel }
}

fn run_export(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    config: &ExportConfig,
    total_frames: u32,
    progress: &Arc<Mutex<ExportProgress>>,
    cancel: &Arc<AtomicBool>,
    ctx: &egui::Context,
) -> Result<(), String> {
    let width = align_even(config.width);
    let height = align_even(config.height);
    let fps = config.fps.max(1);
    let target_format = wgpu::TextureFormat::Rgba8Unorm;

    let mut renderer = SceneRenderer::new(device, queue, target_format);
    let curved_segs = if config.shape.is_curved() {
        config.videos.len().max(1)
    } else {
        1
    };
    let mesh = build_mesh(config.shape, curved_segs, config.wrap_mode);
    let group_specs: Vec<DrawGroupSpec> = mesh
        .groups
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let assigned = config.face_assignments.get(i).copied().flatten();
            let (video_id, video_aspect) = match assigned.and_then(|vi| config.videos.get(vi)) {
                Some(v) => (Some(v.id), v.aspect),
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
    let active_video_ids: Vec<u64> = config.videos.iter().map(|v| v.id).collect();

    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("export_color"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let padded_row = padded_bytes_per_row(width);
    let unpadded_row = (width * 4) as usize;
    let buffer_size = (padded_row as u64) * (height as u64);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("export_staging"),
        size: buffer_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut decoders = Vec::with_capacity(config.videos.len());
    for v in &config.videos {
        decoders.push(ExportDecoder::spawn(v, fps)?);
    }

    let viewport_aspect = (width as f32) / (height.max(1) as f32);
    let mut bg_tex_aspect = config.bg_video_aspect;
    let mut bg_decoder: Option<ExportDecoder> = None;
    if let Some(bg_path) = &config.bg_path {
        match config.bg_kind {
            BackgroundKind::Image => {
                let (bg_frame, bg_meta) = load_image_frame(bg_path)?;
                bg_tex_aspect = bg_meta.aspect();
                renderer.upload_bg_frame(device, queue, &bg_frame);
            }
            BackgroundKind::Video => {
                let bg_input = ExportVideoInput {
                    id: 0,
                    path: bg_path.clone(),
                    width: config.bg_video_width.max(2),
                    height: config.bg_video_height.max(2),
                    aspect: config.bg_video_aspect.max(0.01),
                };
                bg_decoder = Some(ExportDecoder::spawn(&bg_input, fps)?);
            }
            BackgroundKind::None => {}
        }
    }

    let args = ffmpeg_encoder_args(config);
    let mut encoder_child = Command::new("ffmpeg")
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Failed to spawn ffmpeg encoder: {e}"))?;
    let mut encoder_stdin = encoder_child
        .stdin
        .take()
        .ok_or_else(|| "Failed to open ffmpeg stdin".to_string())?;

    let mut rgba_out = vec![0u8; unpadded_row * (height as usize)];

    for frame_idx in 0..total_frames {
        if cancel.load(Ordering::Relaxed) {
            break;
        }

        let mut frame_updates = Vec::with_capacity(decoders.len());
        let generation = (frame_idx as u64) + 1;
        for dec in &mut decoders {
            if let Some(upd) = dec.read_frame(generation) {
                frame_updates.push(upd);
            }
        }
        if let Some(bg_dec) = &mut bg_decoder {
            if let Some(upd) = bg_dec.read_frame(generation) {
                renderer.upload_bg_frame(device, queue, &upd.frame);
            }
        }

        let t = (frame_idx as f32) / (fps as f32);
        let yaw = if config.auto_rotate {
            let phase = t * config.auto_rotate_speed * config.auto_rotate_direction.sign();
            if config.obj_oscillate_x {
                oscillate_angle(
                    phase,
                    config.obj_oscillate_x_min_deg,
                    config.obj_oscillate_x_max_deg,
                    config.obj_oscillate_x_curve,
                )
            } else {
                config.initial_yaw + phase
            }
        } else {
            config.initial_yaw
        };
        let pitch = if config.auto_rotate_y {
            let phase = t * config.auto_rotate_y_speed * config.auto_rotate_y_direction.sign();
            if config.obj_oscillate_y {
                oscillate_angle(
                    phase,
                    config.obj_oscillate_y_min_deg,
                    config.obj_oscillate_y_max_deg,
                    config.obj_oscillate_y_curve,
                )
            } else {
                config.pitch + phase
            }
        } else {
            config.pitch
        };
        let hdr_yaw = if config.spin_hdr {
            let phase = t * config.hdr_spin_speed * config.hdr_spin_direction.sign();
            if config.hdr_oscillate_x {
                oscillate_angle(
                    phase,
                    config.hdr_oscillate_x_min_deg,
                    config.hdr_oscillate_x_max_deg,
                    config.hdr_oscillate_x_curve,
                )
            } else {
                config.initial_hdr_yaw + phase
            }
        } else {
            config.initial_hdr_yaw
        };
        let hdr_pitch = if config.spin_hdr_y {
            let phase = t * config.hdr_spin_y_speed * config.hdr_spin_y_direction.sign();
            if config.hdr_oscillate_y {
                oscillate_angle(
                    phase,
                    config.hdr_oscillate_y_min_deg,
                    config.hdr_oscillate_y_max_deg,
                    config.hdr_oscillate_y_curve,
                )
            } else {
                config.initial_hdr_pitch + phase
            }
        } else {
            config.initial_hdr_pitch
        };
        if config.bg_kind != BackgroundKind::None {
            renderer.set_bg_uniform(
                queue,
                bg_tex_aspect,
                viewport_aspect,
                config.bg_brightness,
                hdr_yaw / std::f32::consts::TAU,
                hdr_pitch / std::f32::consts::TAU,
                config.bg_zoom,
            );
        }

        renderer.prepare_frame(
            device,
            queue,
            [width, height],
            yaw,
            pitch,
            config.camera_distance,
            &config.lighting,
            config.inside_view,
            config.fit_mode,
            Some(&mesh),
            1,
            &group_specs,
            &frame_updates,
            &active_video_ids,
        );
        renderer.set_effects(queue, config.effects);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("export_encoder"),
        });

        renderer.render_offscreen_passes(&mut encoder);

        {
            let depth_view = renderer.depth_view().expect("depth view initialized");
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("export_rpass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.08,
                            g: 0.09,
                            b: 0.11,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            renderer.draw(&mut rpass);
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()
            .map_err(|_| "GPU readback channel closed".to_string())?
            .map_err(|e| format!("GPU buffer map failed: {e}"))?;

        {
            let data = slice
                .get_mapped_range()
                .map_err(|e| format!("Failed to get mapped range: {e}"))?;
            let stride = padded_row as usize;
            for y in 0..(height as usize) {
                let src_start = y * stride;
                let dst_start = y * unpadded_row;
                rgba_out[dst_start..dst_start + unpadded_row]
                    .copy_from_slice(&data[src_start..src_start + unpadded_row]);
            }
        }
        staging.unmap();

        encoder_stdin
            .write_all(&rgba_out)
            .map_err(|e| format!("Failed writing frame to ffmpeg: {e}"))?;

        if let Ok(mut p) = progress.lock() {
            p.current_frame = frame_idx + 1;
        }
        ctx.request_repaint();
    }

    drop(encoder_stdin);
    drop(decoders);

    let status = encoder_child
        .wait()
        .map_err(|e| format!("Failed waiting for ffmpeg encoder: {e}"))?;
    if !cancel.load(Ordering::Relaxed) && !status.success() {
        return Err(format!("ffmpeg encoder exited with status {status}"));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_even_rounds_down_odd_dimensions() {
        assert_eq!(align_even(1280), 1280);
        assert_eq!(align_even(1281), 1280);
        assert_eq!(align_even(1), 2);
        assert_eq!(align_even(0), 2);
    }

    #[test]
    fn padded_bytes_per_row_aligns_to_256() {
        assert_eq!(padded_bytes_per_row(64), 256);
        assert_eq!(padded_bytes_per_row(65), 512);
        assert_eq!(padded_bytes_per_row(1280) % 256, 0);
    }

    #[test]
    fn ffmpeg_encoder_args_include_quality_preset_and_faststart() {
        let cfg = ExportConfig {
            effects: EffectsSettings::default(),
            output_path: PathBuf::from("out.mp4"),
            width: 1281,
            height: 721,
            fps: 30,
            duration_secs: 5.0,
            quality: ExportQuality::Compact,
            shape: ShapeKind::Cube,
            fit_mode: FitMode::Cover,
            wrap_mode: CurvedWrapMode::Tiles,
            auto_rotate: true,
            auto_rotate_speed: 0.45,
            auto_rotate_direction: SpinDirection::Right,
            auto_rotate_y: false,
            auto_rotate_y_speed: 0.45,
            auto_rotate_y_direction: SpinDirection::Right,
            obj_oscillate_x: false,
            obj_oscillate_x_min_deg: -90.0,
            obj_oscillate_x_max_deg: 90.0,
            obj_oscillate_x_curve: OscillationCurve::Sine,
            obj_oscillate_y: false,
            obj_oscillate_y_min_deg: -45.0,
            obj_oscillate_y_max_deg: 45.0,
            obj_oscillate_y_curve: OscillationCurve::Sine,
            inside_view: false,
            initial_yaw: 0.0,
            pitch: 0.0,
            camera_distance: 4.2,
            lighting: LightingSettings::default(),
            bg_kind: BackgroundKind::None,
            bg_path: None,
            bg_brightness: 1.0,
            bg_zoom: 1.0,
            spin_hdr: false,
            hdr_spin_speed: 0.45,
            hdr_spin_direction: SpinDirection::Right,
            initial_hdr_yaw: 0.0,
            spin_hdr_y: false,
            hdr_spin_y_speed: 0.45,
            hdr_spin_y_direction: SpinDirection::Right,
            initial_hdr_pitch: 0.0,
            hdr_oscillate_x: false,
            hdr_oscillate_x_min_deg: -90.0,
            hdr_oscillate_x_max_deg: 90.0,
            hdr_oscillate_x_curve: OscillationCurve::Sine,
            hdr_oscillate_y: false,
            hdr_oscillate_y_min_deg: -45.0,
            hdr_oscillate_y_max_deg: 45.0,
            hdr_oscillate_y_curve: OscillationCurve::Sine,
            bg_video_width: 1280,
            bg_video_height: 720,
            bg_video_aspect: 16.0 / 9.0,
            videos: Vec::new(),
            face_assignments: Vec::new(),
        };
        let args = ffmpeg_encoder_args(&cfg);
        assert!(args.contains(&"1280x720".to_string()));
        assert!(args.contains(&"libx264".to_string()));
        assert!(args.contains(&"yuv420p".to_string()));
        assert!(args.contains(&"28".to_string()));
        assert!(args.contains(&"+faststart".to_string()));
        assert_eq!(args.last().map(String::as_str), Some("out.mp4"));
    }

    #[test]
    fn compute_total_frames_supports_one_hour_and_clamps() {
        assert_eq!(compute_total_frames(3600.0, 30), 108_000);
        assert_eq!(compute_total_frames(3600.0, 60), 216_000);
        assert_eq!(compute_total_frames(5000.0, 30), 108_000);
        assert!(compute_total_frames(0.0, 30) >= 1);
    }
}
