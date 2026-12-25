use eframe::egui;
use serde::Deserialize;
use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

const MAX_DECODE_DIM: u32 = 720;
const MAX_BG_IMAGE_DIM: u32 = 1920;

#[derive(Debug, Clone)]
pub struct VideoMetadata {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    #[allow(dead_code)]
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

const SRGB_LUT_SIZE: usize = 4096;
const HDR_CACHE_MAGIC: &[u8; 4] = b"THDR";
const HDR_CACHE_VERSION: u32 = 1;
const HDR_CACHE_HEADER_LEN: usize = 24;

fn linear_to_srgb_lut() -> &'static [u8; SRGB_LUT_SIZE] {
    static LUT: OnceLock<[u8; SRGB_LUT_SIZE]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0u8; SRGB_LUT_SIZE];
        let max_idx = (SRGB_LUT_SIZE - 1) as f32;
        for (i, slot) in table.iter_mut().enumerate() {
            let mapped = i as f32 / max_idx;
            let srgb = if mapped <= 0.003_130_8 {
                12.92 * mapped
            } else {
                1.055 * mapped.powf(1.0 / 2.4) - 0.055
            };
            *slot = (srgb.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        table
    })
}

#[inline]
fn linear_hdr_to_srgb_u8(c: f32) -> u8 {
    let c = c.max(0.0);
    let mapped = c / (1.0 + c);
    let idx = (mapped * (SRGB_LUT_SIZE - 1) as f32).round() as usize;
    linear_to_srgb_lut()[idx.min(SRGB_LUT_SIZE - 1)]
}

fn downsample_and_tonemap_rgb32f(
    src: &[f32],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let mut rgba = Vec::with_capacity((dst_w as usize) * (dst_h as usize) * 4);
    let sw = src_w as usize;
    let sh = src_h as usize;

    if src_w == dst_w && src_h == dst_h {
        for chunk in src.chunks_exact(3) {
            rgba.push(linear_hdr_to_srgb_u8(chunk[0]));
            rgba.push(linear_hdr_to_srgb_u8(chunk[1]));
            rgba.push(linear_hdr_to_srgb_u8(chunk[2]));
            rgba.push(255);
        }
        return rgba;
    }

    let x_scale = src_w as f32 / dst_w as f32;
    let y_scale = src_h as f32 / dst_h as f32;
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;

    for y in 0..dst_h {
        let sy = ((y as f32 + 0.5) * y_scale - 0.5).clamp(0.0, max_y);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        let inv_fy = 1.0 - fy;
        let row0 = y0 * sw;
        let row1 = y1 * sw;

        for x in 0..dst_w {
            let sx = ((x as f32 + 0.5) * x_scale - 0.5).clamp(0.0, max_x);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            let inv_fx = 1.0 - fx;

            let i00 = (row0 + x0) * 3;
            let i10 = (row0 + x1) * 3;
            let i01 = (row1 + x0) * 3;
            let i11 = (row1 + x1) * 3;

            let w00 = inv_fx * inv_fy;
            let w10 = fx * inv_fy;
            let w01 = inv_fx * fy;
            let w11 = fx * fy;

            let r = src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11;
            let g = src[i00 + 1] * w00
                + src[i10 + 1] * w10
                + src[i01 + 1] * w01
                + src[i11 + 1] * w11;
            let b = src[i00 + 2] * w00
                + src[i10 + 2] * w10
                + src[i01 + 2] * w01
                + src[i11 + 2] * w11;

            rgba.push(linear_hdr_to_srgb_u8(r));
            rgba.push(linear_hdr_to_srgb_u8(g));
            rgba.push(linear_hdr_to_srgb_u8(b));
            rgba.push(255);
        }
    }

    rgba
}

fn hdr_cache_dir() -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let home = std::env::var_os("HOME")?;
        Some(PathBuf::from(home).join("Library/Caches/three-d-mix/hdr-cache"))
    }
    #[cfg(target_os = "windows")]
    {
        let local = std::env::var_os("LOCALAPPDATA")?;
        return Some(PathBuf::from(local).join("three-d-mix/hdr-cache"));
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
            return Some(PathBuf::from(xdg).join("three-d-mix/hdr-cache"));
        }
        let home = std::env::var_os("HOME")?;
        Some(PathBuf::from(home).join(".cache/three-d-mix/hdr-cache"))
    }
}

fn hdr_cache_key(path: &Path, max_dim: u32) -> Option<String> {
    let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let meta = fs::metadata(path).ok()?;
    let modified = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
        .unwrap_or_default();

    let mut hasher = DefaultHasher::new();
    canonical.hash(&mut hasher);
    meta.len().hash(&mut hasher);
    modified.as_secs().hash(&mut hasher);
    modified.subsec_nanos().hash(&mut hasher);
    max_dim.hash(&mut hasher);
    Some(format!("{:016x}.thdr", hasher.finish()))
}

fn encode_hdr_cache(orig_w: u32, orig_h: u32, frame: &DecodedFrame) -> Vec<u8> {
    let mut out = Vec::with_capacity(HDR_CACHE_HEADER_LEN + frame.rgba.len());
    out.extend_from_slice(HDR_CACHE_MAGIC);
    out.extend_from_slice(&HDR_CACHE_VERSION.to_le_bytes());
    out.extend_from_slice(&orig_w.to_le_bytes());
    out.extend_from_slice(&orig_h.to_le_bytes());
    out.extend_from_slice(&frame.width.to_le_bytes());
    out.extend_from_slice(&frame.height.to_le_bytes());
    out.extend_from_slice(&frame.rgba);
    out
}

fn decode_hdr_cache(bytes: &[u8]) -> Option<(DecodedFrame, VideoMetadata)> {
    if bytes.len() < HDR_CACHE_HEADER_LEN || &bytes[0..4] != HDR_CACHE_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if version != HDR_CACHE_VERSION {
        return None;
    }
    let orig_w = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    let orig_h = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
    let width = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
    let height = u32::from_le_bytes(bytes[20..24].try_into().ok()?);
    let expected = (width as usize).checked_mul(height as usize)?.checked_mul(4)?;
    let rgba_slice = &bytes[HDR_CACHE_HEADER_LEN..];
    if rgba_slice.len() != expected {
        return None;
    }
    Some((
        DecodedFrame {
            width,
            height,
            rgba: rgba_slice.to_vec(),
            generation: 1,
        },
        VideoMetadata {
            width: orig_w,
            height: orig_h,
            fps: 1.0,
            duration_secs: None,
        },
    ))
}

fn read_hdr_cache(path: &Path, max_dim: u32) -> Option<(DecodedFrame, VideoMetadata)> {
    let dir = hdr_cache_dir()?;
    let key = hdr_cache_key(path, max_dim)?;
    let cache_path = dir.join(key);
    let bytes = fs::read(cache_path).ok()?;
    decode_hdr_cache(&bytes)
}

fn write_hdr_cache(path: &Path, max_dim: u32, orig_w: u32, orig_h: u32, frame: &DecodedFrame) {
    let (Some(dir), Some(key)) = (hdr_cache_dir(), hdr_cache_key(path, max_dim)) else {
        return;
    };
    if fs::create_dir_all(&dir).is_err() {
        return;
    }
    let cache_path = dir.join(&key);
    let tmp_path = dir.join(format!("{key}.tmp"));
    let data = encode_hdr_cache(orig_w, orig_h, frame);
    if fs::write(&tmp_path, data).is_ok() {
        let _ = fs::rename(&tmp_path, &cache_path);
    }
}

fn clear_hdr_cache_in_dir(dir: &Path) -> Result<(usize, u64), String> {
    if !dir.exists() {
        return Ok((0, 0));
    }
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("Failed to read HDR cache dir {}: {e}", dir.display()))?;
    let mut removed_count = 0usize;
    let mut removed_bytes = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let is_cache_file = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("thdr") || e.eq_ignore_ascii_case("tmp"))
            .unwrap_or(false);
        if !is_cache_file {
            continue;
        }
        let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
        if fs::remove_file(&path).is_ok() {
            removed_count += 1;
            removed_bytes += len;
        }
    }
    Ok((removed_count, removed_bytes))
}

pub fn clear_hdr_cache() -> Result<(usize, u64), String> {
    let Some(dir) = hdr_cache_dir() else {
        return Ok((0, 0));
    };
    clear_hdr_cache_in_dir(&dir)
}

/// Decodes a single image (including HDR, EXR, PNG, JPG, WebP) into an RGBA frame.
/// Uses the pure-Rust `image` crate for HDR/EXR (with Reinhard tone mapping + sRGB LUT)
/// so OpenEXR compressions unsupported by ffmpeg still decode properly, with raw RGBA disk caching.
pub fn load_image_frame(path: &Path) -> Result<(DecodedFrame, VideoMetadata), String> {
    let is_hdr = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("hdr") || e.eq_ignore_ascii_case("exr"))
        .unwrap_or(false);

    if is_hdr {
        if let Some(cached) = read_hdr_cache(path, MAX_BG_IMAGE_DIM) {
            return Ok(cached);
        }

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
        let rgba = downsample_and_tonemap_rgb32f(rgb.as_raw(), orig_w, orig_h, width, height);

        let frame = DecodedFrame {
            width,
            height,
            rgba,
            generation: 1,
        };
        write_hdr_cache(path, MAX_BG_IMAGE_DIM, orig_w, orig_h, &frame);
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

    #[test]
    fn linear_hdr_lut_matches_exact_formula() {
        for i in 0..=1000 {
            let c = i as f32 * 0.02;
            let mapped = c / (1.0 + c);
            let srgb = if mapped <= 0.003_130_8 {
                12.92 * mapped
            } else {
                1.055 * mapped.powf(1.0 / 2.4) - 0.055
            };
            let exact = (srgb.clamp(0.0, 1.0) * 255.0).round() as i32;
            let lut = linear_hdr_to_srgb_u8(c) as i32;
            assert!((exact - lut).abs() <= 1, "mismatch at c={c}: exact={exact}, lut={lut}");
        }
    }

    #[test]
    fn hdr_cache_roundtrip_and_rejects_corrupt() {
        let frame = DecodedFrame {
            width: 2,
            height: 2,
            rgba: vec![
                255, 0, 0, 255,
                0, 255, 0, 255,
                0, 0, 255, 255,
                128, 128, 128, 255,
            ],
            generation: 1,
        };
        let encoded = encode_hdr_cache(4096, 2048, &frame);
        let (decoded, meta) = decode_hdr_cache(&encoded).expect("valid cache should decode");
        assert_eq!(meta.width, 4096);
        assert_eq!(meta.height, 2048);
        assert_eq!(decoded.width, 2);
        assert_eq!(decoded.height, 2);
        assert_eq!(decoded.rgba, frame.rgba);

        let mut truncated = encoded.clone();
        truncated.pop();
        assert!(decode_hdr_cache(&truncated).is_none());

        let mut bad_magic = encoded;
        bad_magic[0] = b'X';
        assert!(decode_hdr_cache(&bad_magic).is_none());
    }

    #[test]
    fn clear_hdr_cache_removes_only_cache_files() {
        let dir = std::env::temp_dir().join(format!(
            "three-d-mix-hdr-cache-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.thdr"), vec![1u8; 10]).unwrap();
        fs::write(dir.join("b.tmp"), vec![2u8; 5]).unwrap();
        fs::write(dir.join("keep.txt"), vec![3u8; 7]).unwrap();

        let (count, bytes) = clear_hdr_cache_in_dir(&dir).unwrap();
        assert_eq!(count, 2);
        assert_eq!(bytes, 15);
        assert!(dir.join("keep.txt").exists());
        assert!(!dir.join("a.thdr").exists());
        assert!(!dir.join("b.tmp").exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
