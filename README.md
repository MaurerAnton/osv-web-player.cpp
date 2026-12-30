# osv-web-player.cpp

A high-performance, **C++23 / WebAssembly + WebGPU** web video player for streaming and interactively playing raw **DJI Osmo 360** & **DJI Osmo 360 II** 360° **8K 60fps 10-bit** `.OSV` files directly on your website — with zero server-side transcoding.

Drop your raw `.OSV` files onto any static web host (Nginx, Caddy, Cloudflare R2, S3, Apache) — or point directly at a public HuggingFace dataset (`hf-dataset="drivesim/city_8k60_360"`) — and visitors can scrub one continuous multi-hour 8K60 10-bit stream straight from CDN over CORS HTTP 206 with zero server traffic.

- **Live Deployment:** [https://drivesim.org/osv](https://drivesim.org/osv) (seamless chronological 8K60 10-bit DJI Osmo 360 II stream from `drivesim/city_8k60_360`)

> **License:** [GNU Affero General Public License v3.0 only (`AGPL-3.0-only`)](./LICENSE)

---

## Highlights

- **C++23 Core Compiled Directly to Bare-Metal WebAssembly (`~141 KiB`)**:
  - Compiled freestanding with `clang++ --target=wasm32` + `wasm-ld` (zero Emscripten runtime bloat, zero external dependencies).
  - Full **64-bit streaming ISOBMFF (`.OSV` / `.LRF`) demuxer** supporting multi-gigabyte 8K60 files via **HTTP Byte-Range requests (`206 Partial Content`)** — starts playback in 2 range requests (~100 KiB) even when `moov` and `camd` sit at the end of a 10 GB clip.
  - Hand-rolled **Protocol Buffers (`proto3`) decoder** for DJI `djmd` and `camd` tracks supporting **DJI Osmo 360 (`dvtm_oq101.proto`)**, **DJI Osmo 360 II (`dvtm_oq102.proto`)**, **DJI Avata 360 (`dvtm_avata360.proto`)**, plus structural layout auto-detection for future firmware revisions.
  - Exact **5-term Kannala-Brandt fisheye lens math**, sensor-to-stream scaling (8K `3840²`, 6K `3000²` via `digital_focal_length`, 4K `1920²`, and `.LRF` `2048×1024`), DJI Transparent Lens Protector field-angle compensation, and 24-slot calibration selector.
  - **1 kHz IMU Stabilization Engine** running in C++ WASM: **Horizon Lock (HorizonSteady)**, **Full World Lock**, **Smooth Follow**, and **Off**.
  - **Interactive Virtual 360° Camera** in C++ with inertial drag physics, pinch/wheel zoom, keyboard flight, and smooth transitions between **Rectilinear**, **Wide**, **Ultra Wide**, **Crystal Ball**, **Tiny Planet / Asteroid**, **360° Equirectangular**, and **Dual Fisheye Raw** views.
  - **10-bit Color Science**: Analytic 7-parameter **DJI D-Log M → Scene-Linear** decoding (18% grey pinned at code `0.40 → 0.18`), **Rec.2100 HLG**, **Rec.709 Filmic (DJI Look)**, **HDR Extended Linear** (for HDR displays), and **D-Log M Raw Passthrough**.
  - Built-in **C++ Fragmented MP4 (fMP4) remuxer** for automatic MSE `<video>` fallback when WebCodecs HEVC Main 10 is unavailable.
- **Zero-Copy Hardware Video Decode & GPU Stitching**:
  - Dual synchronized **WebCodecs `VideoDecoder`** instances configured from exact RFC 6381 HEVC Main 10 codec strings (`hvc1.2.4.L156.B0` / `L180`) + raw `hvcC` records, with HEVC IRAP NAL verification to guard against Track-2 `stss` drift after dropped frames.
  - **WebGPU renderer** (`osv_stitch.wgsl`) with zero-copy `importExternalTexture(VideoFrame)` and automatic **`rgba16float` Extended HDR** canvas on HDR monitors.
  - Automatic **WebGL2 (`osv_stitch.frag.glsl`)** fallback with identical 32-bit float stitching math.
  - Optional companion **`.LRF` proxy** (`lrf="clip.lrf"`) toggle for visitors on lower-powered mobile devices.
- **Native C++ CLI Tools & Verification Suite**:
  - `osv_probe`: Inspect any `.OSV` / `.LRF` file's tracks, HEVC Main 10 codec strings, calibration slots, and IMU data using minimal range reads.
  - `osv_gen_sample`: Generates genuine 10-bit HEVC Main 10 dual-fisheye `.OSV` clips (with embedded 1 kHz IMU + Kannala-Brandt calibration + D-Log M + `camd`) for automated testing and demos.

---

## Quick Embed on Your Website

1. Copy the `dist/` directory (`osv_core.wasm`, `osv-player.js`, JS modules, WGSL/GLSL shaders, and `styles.css`) to your static web server (e.g. `/osv/`).
2. Upload your raw `.OSV` file (and optionally its companion `.LRF` proxy) anywhere on your static host or object storage (R2, S3, CDN) with **HTTP Range Requests (`Accept-Ranges: bytes`)** enabled.
3. Embed the `<osv-player>` Web Component in your HTML:

```html
<link rel="stylesheet" href="/osv/styles.css">
<script type="module" src="/osv/osv-player.js"></script>

<div style="width: 100%; height: 70vh; min-height: 480px;">
    <osv-player
        src="/videos/DJI_20261230_0001_D.OSV"
        lrf="/videos/DJI_20261230_0001_D.LRF"
        stab="horizon"
        preset="wide"
        hdr="auto"
        autoplay
        muted
        loop>
    </osv-player>
</div>
```

See [docs/EMBEDDING.md](./docs/EMBEDDING.md) for Nginx, Caddy, Apache, Cloudflare R2, and AWS S3 configuration snippets (Range headers, CORS, MIME types, and 8K60 bandwidth tips).

### `<osv-player>` Attributes

| Attribute | Values | Default | Description |
|---|---|---|---|
| `src` | URL | — | Primary `.OSV` (or `.LRF` / 360 `.MP4`) video URL |
| `lrf` | URL | — | Optional companion `.LRF` low-bitrate proxy URL (adds quality toggle) |
| `hf-dataset` | `owner/dataset` | — | Stream and seamlessly concatenate all `.OSV` clips in a HuggingFace dataset in chronological order via direct browser CORS HTTP 206 (zero VPS media traffic!) |
| `hf-branch` | string | `main` | Branch/revision for `hf-dataset` |
| `stab` | `horizon` \| `full` \| `smooth` \| `off` | `horizon` | Initial IMU stabilization mode |
| `preset` | `rectilinear` \| `wide` \| `ultrawide` \| `crystal` \| `planet` \| `equirect` \| `raw` | `wide` | Initial 360° viewing projection |
| `hdr` | `auto` \| `hdr` \| `sdr` \| `passthrough` | `auto` | Output color pipeline (`auto` activates WebGPU `rgba16float` HDR on HDR displays) |
| `wasm-url` | URL | auto | Explicit path to `osv_core.wasm` |
| `shader-base` | URL | auto | Explicit directory containing `.wgsl` / `.glsl` shaders |
| `autoplay` | boolean | `false` | Start playback immediately on load |
| `loop` | `true` \| `false` | `true` | Loop playback |
| `muted` | `true` \| `false` | `true` | Start muted (required by browser autoplay policies) |

### Controls & Shortcuts

- **Mouse / Touch**: Drag to look around 360°, scroll or pinch to zoom FOV, double-click to reset view, or drag-and-drop any local `.OSV` / `.LRF` file onto the player.
- **Keyboard**: `Space` Play/Pause, `W A S D` Pan/Tilt, `Q / E` Roll, `+ / -` Zoom, `← / →` Seek ±2 s, `, / .` Frame step, `1–7` Projection presets, `R` Reset view, `M` Mute, `F` Fullscreen, `H` Toggle HUD.

---

## Building from Source

### Prerequisites

- **WASM build**: Clang with `wasm32` target + `wasm-ld` (LLVM 17+), **or** Emscripten (`em++`).
- **Native tools & C++ tests**: CMake 3.20+, Ninja (or Make), and a C++23 compiler (GCC 13+ / Clang 17+ / MSVC 2022).
- **WASM Node tests & local demo server**: Node.js 20+.
- **Synthetic 10-bit `.OSV` demo generator** (optional): `ffmpeg` compiled with `libx265` (10-bit `yuv420p10le`) and `aac`.

### 1. Build Native Library, CLI Tools & Run C++ Unit Tests

```bash
cmake -B build-native -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-native
./build-native/osv_tests
```

### 2. Compile C++23 Core to WebAssembly (`dist/osv_core.wasm`)

```bash
./scripts/build-wasm.sh
```

This builds the freestanding `dist/osv_core.wasm` (~141 KiB) and bundles the ES modules, WGSL/GLSL shaders, and stylesheet into `dist/`.

### 3. Run End-to-End WASM Tests (Node.js)

```bash
node tests/test_wasm.mjs
```

### 4. Inspect Any Real `.OSV` File from the CLI

```bash
./build-native/osv_probe /path/to/DJI_20261230_0001_D.OSV
```

### 5. Run the Local Demo Website (HTTP Byte-Range Server)

```bash
node scripts/serve-demo.mjs
# Open http://127.0.0.1:8089/web/index.html
```

To regenerate the included 10-bit HEVC Main 10 `.OSV` test clip (or synthesize an 8K60 benchmark clip):

```bash
# Lightweight demo clip (1024x1024 x2, 30fps, 10-bit D-Log M)
./scripts/build-demo-osv.sh

# Full 8K60 10-bit synthetic clip (3840x3840 x2, 60fps, 10-bit D-Log M)
OSV_DEMO_SIZE=3840 OSV_DEMO_FRAMES=60 OSV_DEMO_FPS=60 ./scripts/build-demo-osv.sh /tmp/osmo360ii_8k60.osv
```

---

## Architecture Overview

See [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) for the complete technical breakdown of:
- Freestanding C++23 WebAssembly architecture & memory layout
- 64-bit streaming `.OSV` / `camd` / `djmd` container parsing
- Kannala-Brandt 5-term optical calibration & generalized eye-offset projection
- 1 kHz IMU Horizon Lock quaternion math
- 10-bit D-Log M → Scene-Linear → WebGPU `rgba16float` HDR pipeline

---

## License

Copyright © 2026 Anton Maurer.

This project is licensed exclusively under the **GNU Affero General Public License v3.0 only (`AGPL-3.0-only`)**. See [LICENSE](./LICENSE) for the full license text.
