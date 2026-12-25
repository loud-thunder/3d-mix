<div align="center">

# 3D Mix

**A native Rust desktop app for mapping videos and images onto 3D shapes with HDR backgrounds, real-time post-processing, and MP4 export.**

[![Version](https://img.shields.io/badge/version-0.1.0-emerald.svg?style=flat-square)](https://github.com/loud-thunder/3d-mix/releases)
[![Rust](https://img.shields.io/badge/Rust-1.85%2B-orange.svg?style=flat-square)](https://www.rust-lang.org/)
[![egui](https://img.shields.io/badge/eframe%2Fegui-0.38-blue.svg?style=flat-square)](https://github.com/emilk/egui)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](#license)

![3D Mix](docs/screenshot.png)

</div>

---

## Why 3D Mix?

Compositing videos onto rotating 3D geometry usually means firing up a heavy NLE or a full 3D suite just to wrap clips onto a cube or sphere and render out an MP4. **3D Mix** gives you a fast, lightweight native viewport built with `eframe`/`egui` where you can drop media onto 7 built-in shapes, dial in HDR environments, lighting, motion, and bloom/tone-mapping in real time, save `.mix` projects, and export directly via `ffmpeg`.

## At a Glance

| Capability | Details |
| --- | --- |
| **3D Shapes** | Cube (6 faces), Sphere (1), Cylinder (3), Pyramid (5), Triangular Prism (5), Hexagonal Prism (8), Icosahedron (20) |
| **Media Inputs** | Video (`mp4`, `mov`, `webm`, `mkv`, `avi`, `m4v`, `gif`) and images (`hdr`, `exr`, `png`, `jpeg`, `webp`) |
| **Fit & Wrap Modes** | `Cover`, `Contain`, `Stretch`; curved shapes support `Side-by-side Tiles` and `Horizontal Bands` |
| **Post-Processing** | Bloom (threshold, intensity, radius), Glow/Blur, Tone Mapping (`None`, `ACES Filmic`, `Reinhard`, `AgX`), Exposure |
| **Motion & Camera** | Auto-rotate (`Left`/`Right` + speed), Object X/Y motion, HDR spin oscillation (`Sine`/`Linear`), Inside View toggle, camera distance (`1.8`–`12.0`), background zoom |
| **Project Format** | JSON `.mix` project files (load directly via CLI argument or UI) |
| **Export** | MP4 video via `ffmpeg` with configurable quality preset and `faststart` |

## Key Features

- **7 Built-In Shapes with Per-Face Mapping:** Assign video or image media to Cube, Sphere, Cylinder, Pyramid, Triangular Prism, Hexagonal Prism, or Icosahedron, with `Cover`, `Contain`, and `Stretch` fit modes and `Tiles` / `Bands` wrapping for curved surfaces.
- **Fast HDR & EXR Backgrounds:** Decodes OpenEXR and HDR environments with `rayon` parallelism, a LUT, and raw RGBA disk caching so backgrounds stay responsive while you tweak brightness, zoom, and spin.
- **Lighting & Post-Processing:** Tune ambient, diffuse, specular strength, shininess, light color, and azimuth/elevation direction. Stack Bloom, Glow/Blur, Exposure, and `ACES Filmic`, `Reinhard`, or `AgX` tone mapping right in the viewport.
- **Motion & Inside View:** Combine continuous spin (`Left`/`Right`) with `Sine` or `Linear` oscillation across min/max angles, Object X/Y motion controls, and an **Inside View** toggle to view the scene from inside the geometry.
- **MP4 Export & `.mix` Projects:** Save and reopen complete scene states as `.mix` files and render out MP4 videos directly through `ffmpeg`.

## Prerequisites

- **Rust 1.85+** (`edition = "2024"`) for building from source
- **`ffmpeg` and `ffprobe`** available in `$PATH` (required for video playback and MP4 export)

## Installation

### macOS (Pre-built Binary)

> [!NOTE]
> No GitHub release has been published yet. Once `v0.1.0` is tagged and released, replace the URL below with the published asset URL:

```bash
mkdir -p ~/.local/bin && \
curl -fsSL https://github.com/loud-thunder/3d-mix/releases/download/v0.1.0/three-d-mix -o ~/.local/bin/three-d-mix && \
chmod +x ~/.local/bin/three-d-mix
```

Ensure `~/.local/bin` is in your `$PATH`:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

> [!NOTE]
> If macOS blocks the unsigned binary on first run, run:
> ```bash
> xattr -d com.apple.provenance ~/.local/bin/three-d-mix
> codesign -s - --force ~/.local/bin/three-d-mix
> xattr -d com.apple.quarantine ~/.local/bin/three-d-mix
> ```

### From Source

```bash
cargo install --path .
```

Or build and run locally during development:

```bash
cargo check
cargo test
cargo run
cargo build --release
```

## Quick Start

```bash
# Launch with an empty scene
three-d-mix

# Or open an existing .mix project directly
three-d-mix path/to/scene.mix
```

## Related / Ecosystem

- **[loud-thunder/3d-mix](https://github.com/loud-thunder/3d-mix)** — Source repository, issues, and upcoming releases.

## License

MIT — see `Cargo.toml` for package metadata.
