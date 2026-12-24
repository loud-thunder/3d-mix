use eframe::egui;
use serde::Deserialize;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_DECODE_DIM: u32 = 720;
const MAX_BG_IMAGE_DIM: u32 = 1920;

#[derive(Debug, Clone)]
pub struct VideoMetadata {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_secs: Option<f64>,
}

impl VideoMetadata {
    pub fn aspect(&self) -> f32 {
        if self.height == 0 {
            1.0
        } else {
            self.width as f32 / self.height as f32
        }
    }
}

pub struct DecodedFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub generation: u64,
}

pub struct VideoStream {
    pub id: u64,
    pub path: PathBuf,
    pub label: String,
    pub metadata: VideoMetadata,
    pub decode_width: u32,
    pub decode_height: u32,
    latest_frame: Arc<Mutex<Option<DecodedFrame>>>,
    playing: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

#[derive(Deserialize)]
struct FfprobeOutput {
    streams: Vec<FfprobeStream>,
}

#[derive(Deserialize)]
struct FfprobeStream {
    width: Option<u32>,
    height: Option<u32>,
    r_frame_rate: Option<String>,
    duration: Option<String>,
}

pub fn check_ffmpeg_available() -> bool {
    let ffmpeg_ok = Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    let ffprobe_ok = Command::new("ffprobe")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    ffmpeg_ok && ffprobe_ok
}

pub fn parse_fps(raw: &str) -> f64 {
    let trimmed = raw.trim();
    if let Some((num_s, den_s)) = trimmed.split_once('/') {
        let num = num_s.parse::<f64>().unwrap_or(0.0);
        let den = den_s.parse::<f64>().unwrap_or(0.0);
        if num > 0.0 && den > 0.0 {
            let fps = num / den;
            return fps.clamp(1.0, 120.0);
        }
    } else if let Ok(fps) = trimmed.parse::<f64>() {
        if fps > 0.0 {
            return fps.clamp(1.0, 120.0);
        }
    }
    30.0
}

pub fn compute_decode_dimensions(width: u32, height: u32) -> (u32, u32) {
    compute_scaled_dimensions(width, height, MAX_DECODE_DIM)
}

pub fn compute_scaled_dimensions(width: u32, height: u32, max_dim: u32) -> (u32, u32) {
    let w = width.max(2);
    let h = height.max(2);
    let max_side = w.max(h);
    let (sw, sh) = if max_side > max_dim {
        let scale = max_dim as f32 / max_side as f32;
        (
            ((w as f32 * scale).round() as u32).max(2),
            ((h as f32 * scale).round() as u32).max(2),
        )
    } else {
        (w, h)
    };
    // Ensure even dimensions for codecs/filters.
    let ew = (sw / 2 * 2).max(2);
    let eh = (sh / 2 * 2).max(2);
    (ew, eh)
}

fn linear_hdr_to_srgb_u8(c: f32) -> u8 {
    let c = c.max(0.0);
    let mapped = c / (1.0 + c);
    let srgb = if mapped <= 0.003_130_8 {
        12.92 * mapped
    } else {
        1.055 * mapped.powf(1.0 / 2.4) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Decodes a single image (including HDR, EXR, PNG, JPG, WebP) into an RGBA frame.
/// Uses the pure-Rust `image` crate for HDR/EXR (with Reinhard tone mapping + sRGB transfer)
/// so OpenEXR compressions unsupported by ffmpeg still decode properly.
pub fn load_image_frame(path: &Path) -> Result<(DecodedFrame, VideoMetadata), String> {
    let is_hdr = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("hdr") || e.eq_ignore_ascii_case("exr"))
        .unwrap_or(false);

    if is_hdr {
        let img = image::ImageReader::open(path)
            .map_err(|e| format!("Failed to open {}: {e}", path.display()))?
            .with_guessed_format()
            .map_err(|e| format!("Failed to detect format for {}: {e}", path.display()))?
            .decode()
            .map_err(|e| format!("Failed to decode {}: {e}", path.display()))?;

        let orig_w = img.width();
        let orig_h = img.height();
        let (width, height) = compute_scaled_dimensions(orig_w, orig_h, MAX_BG_IMAGE_DIM);
        let rgb = img.into_rgb32f();
        let resized = if rgb.width() != width || rgb.height() != height {
            image::imageops::resize(&rgb, width, height, image::imageops::FilterType::Triangle)
        } else {
            rgb
        };

        let mut rgba = Vec::with_capacity((width as usize) * (height as usize) * 4);
        for p in resized.pixels() {
            rgba.push(linear_hdr_to_srgb_u8(p[0]));
            rgba.push(linear_hdr_to_srgb_u8(p[1]));
            rgba.push(linear_hdr_to_srgb_u8(p[2]));
            rgba.push(255);
        }

        let frame = DecodedFrame {
            width,
            height,
            rgba,
            generation: 1,
        };
        let metadata = VideoMetadata {
            width: orig_w,
            height: orig_h,
            fps: 1.0,
            duration_secs: None,
        };
        return Ok((frame, metadata));
    }

    let metadata = probe_video(path)?;
    let (width, height) = compute_scaled_dimensions(metadata.width, metadata.height, MAX_BG_IMAGE_DIM);
    let vf = format!("scale={width}:{height}");
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            &vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ])
        .output()
        .map_err(|e| format!("Failed to run ffmpeg: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("ffmpeg failed to decode {}: {stderr}", path.display()));
    }

    let expected = (width as usize) * (height as usize) * 4;
    if output.stdout.len() < expected {
        return Err(format!(
            "Decoded image {} too small (got {} bytes, expected {expected})",
            path.display(),
            output.stdout.len()
        ));
    }

    let frame = DecodedFrame {
        width,
        height,
        rgba: output.stdout[..expected].to_vec(),
        generation: 1,
    };
    Ok((frame, metadata))
}

pub fn probe_video(path: &Path) -> Result<VideoMetadata, String> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,duration",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("Failed to run ffprobe: {e}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("ffprobe failed on {}: {stderr}", path.display()));
    }

    let parsed: FfprobeOutput = serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("Failed to parse ffprobe output: {e}"))?;
    let stream = parsed
        .streams
        .into_iter()
        .next()
        .ok_or_else(|| format!("No video stream found in {}", path.display()))?;

    let width = stream
        .width
        .ok_or_else(|| format!("Missing video width in {}", path.display()))?;
    let height = stream
        .height
        .ok_or_else(|| format!("Missing video height in {}", path.display()))?;
    let fps = stream
        .r_frame_rate
        .as_deref()
        .map(parse_fps)
        .unwrap_or(30.0);
    let duration_secs = stream
        .duration
        .as_deref()
        .and_then(|s| s.parse::<f64>().ok());

    Ok(VideoMetadata {
        width,
        height,
        fps,
        duration_secs,
    })
}

impl VideoStream {
    pub fn open(
        id: u64,
        path: PathBuf,
        ctx: egui::Context,
        initial_playing: bool,
    ) -> Result<Self, String> {
        let metadata = probe_video(&path)?;
        let (decode_width, decode_height) =
            compute_decode_dimensions(metadata.width, metadata.height);
        let label = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("video")
            .to_string();

        let latest_frame = Arc::new(Mutex::new(None));
        let playing = Arc::new(AtomicBool::new(initial_playing));
        let stop = Arc::new(AtomicBool::new(false));

        let thread_frame = Arc::clone(&latest_frame);
        let thread_playing = Arc::clone(&playing);
        let thread_stop = Arc::clone(&stop);
        let thread_path = path.clone();
        let fps = metadata.fps;

        let worker = thread::Builder::new()
            .name(format!("video-dec-{id}"))
            .spawn(move || {
                decode_loop(
                    &thread_path,
                    decode_width,
                    decode_height,
                    fps,
                    thread_frame,
                    thread_playing,
                    thread_stop,
                    ctx,
                );
            })
            .map_err(|e| format!("Failed to spawn decoder thread: {e}"))?;

        Ok(Self {
            id,
            path,
            label,
            metadata,
            decode_width,
            decode_height,
            latest_frame,
            playing,
            stop,
            worker: Some(worker),
        })
    }

    pub fn set_playing(&self, is_playing: bool) {
        self.playing.store(is_playing, Ordering::Relaxed);
    }

    pub fn take_if_newer(&self, last_gen: u64) -> Option<DecodedFrame> {
        let guard = self.latest_frame.lock().ok()?;
        let frame = guard.as_ref()?;
        if frame.generation > last_gen {
            Some(DecodedFrame {
                width: frame.width,
                height: frame.height,
                rgba: frame.rgba.clone(),
                generation: frame.generation,
            })
        } else {
            None
        }
    }
}

impl Drop for VideoStream {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn spawn_ffmpeg(path: &Path, width: u32, height: u32) -> std::io::Result<Child> {
    Command::new("ffmpeg")
        .args(["-v", "error", "-stream_loop", "-1", "-i"])
        .arg(path)
        .args([
            "-an",
            "-vf",
            &format!("scale={width}:{height}"),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
}

#[allow(clippy::too_many_arguments)]
fn decode_loop(
    path: &Path,
    width: u32,
    height: u32,
    fps: f64,
    latest_frame: Arc<Mutex<Option<DecodedFrame>>>,
    playing: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    ctx: egui::Context,
) {
    let mut child = match spawn_ffmpeg(path, width, height) {
        Ok(c) => c,
        Err(_) => return,
    };

    let mut stdout = match child.stdout.take() {
        Some(s) => s,
        None => {
            let _ = child.kill();
            let _ = child.wait();
            return;
        }
    };

    let frame_bytes = (width as usize) * (height as usize) * 4;
    let frame_interval = Duration::from_secs_f64((1.0 / fps).clamp(1.0 / 120.0, 1.0));
    let mut buffer = vec![0u8; frame_bytes];
    let mut generation: u64 = 0;
    let mut next_tick = Instant::now();

    while !stop.load(Ordering::Relaxed) {
        if generation > 0 && !playing.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(33));
            next_tick = Instant::now();
            continue;
        }

        if stdout.read_exact(&mut buffer).is_err() {
            break;
        }

        generation += 1;
        if let Ok(mut slot) = latest_frame.lock() {
            *slot = Some(DecodedFrame {
                width,
                height,
                rgba: buffer.clone(),
                generation,
            });
        }
        ctx.request_repaint();

        next_tick += frame_interval;
        let now = Instant::now();
        if next_tick > now {
            thread::sleep(next_tick - now);
        } else {
            next_tick = now;
        }
    }

    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_fps_handles_common_formats() {
        assert!((parse_fps("30/1") - 30.0).abs() < 1e-6);
        assert!((parse_fps("30000/1001") - 29.97002997).abs() < 1e-4);
        assert!((parse_fps("24") - 24.0).abs() < 1e-6);
        assert!((parse_fps("0/0") - 30.0).abs() < 1e-6);
        assert!((parse_fps("bad") - 30.0).abs() < 1e-6);
    }

    #[test]
    fn compute_decode_dimensions_caps_and_aligns() {
        assert_eq!(compute_decode_dimensions(1920, 1080), (720, 404));
        assert_eq!(compute_decode_dimensions(1080, 1920), (404, 720));
        assert_eq!(compute_decode_dimensions(640, 360), (640, 360));
        let (w, h) = compute_decode_dimensions(501, 333);
        assert_eq!(w % 2, 0);
        assert_eq!(h % 2, 0);
    }
}
