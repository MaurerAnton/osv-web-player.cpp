# Architecture of `osv-web-player.cpp`

`osv-web-player.cpp` places all container parsing, protobuf decoding, optical geometry, IMU stabilization, color science, camera physics, and fMP4 remuxing inside a **freestanding C++23 WebAssembly core** (`dist/osv_core.wasm`), leaving JavaScript strictly for thin browser API bindings (`fetch` Range I/O, WebCodecs hardware decoding, and WebGPU/WebGL2 command submission).

---

## 1. Freestanding C++23 Core (`cpp/`)

| Module | Files | Responsibility |
|---|---|---|
| **Platform & Math** | `platform.hpp/.cpp`, `math.hpp` | Bare-metal coalescing heap allocator in WASM linear memory (`__heap_base` + `memory.grow`), RAII `Vec<T>`, `FixedStr<N>`, big-endian readers, and IEEE-754 double-precision math (`sin`, `cos`, `atan2`, `asin`, `acos`, `exp2`, `log2`, `pow` accurate to `< 1e-9`) with zero `libc`/`libm` dependency. |
| **Protobuf Wire Engine** | `protobuf.hpp/.cpp` | Zero-dependency `proto3` wire decoder and encoder handling varint, fixed32/64, length-delimited submessages, and packed/unpacked repeated scalars. |
| **DJI Metadata (`djmd`/`camd`)** | `djmd.hpp/.cpp` | Decodes `ProductMeta` (`ClipMeta`, `StreamMeta`, `FrameMeta`), all 24 `PanoDewarpParams` slots, `extri_lens_mode`, `color_mode`, `digital_focal_length`, and 1 kHz `DeviceAttitude` quaternion batches across Osmo 360 (`OQ101`), Osmo 360 II (`OQ102`), Avata 360, plus structural fallback scanning. |
| **Streaming ISOBMFF Demuxer** | `isobmff.hpp/.cpp` | 64-bit (`largesize`, `co64`) stateful pull-based box walker. Parses `ftyp`, DJI's `free` index table, `moov` sample tables, `camd` nested MP4, generates exact RFC 6381 `hvc1`/`avc1`/`mp4a` codec strings, inspects HEVC NAL units for true IRAP frames, and plans coalesced GOP byte ranges. |
| **fMP4 Remuxer** | `fmp4.hpp/.cpp` | Synthesizes ISO BMFF `ftyp`+`moov`/`mvex` init segments and `moof`+`mdat` media fragments in C++ for MSE `<video>` fallback. |
| **VFR Timeline** | `timeline.hpp/.cpp` | Computes modal nominal FPS and tracks dropped frames (`stts` gap detection) across lens tracks and `djmd`. |
| **Optical Geometry** | `geometry.hpp/.cpp` | 5-term Kannala-Brandt fisheye forward/inverse model (`r = f·θ·(1 + k₁θ² + ... + k₅θ¹⁰)`), sensor-to-stream scaling (8K / 6K central crop / 4K / LRF), DJI Lens Protector refraction curve, and generalized eye-offset projection. |
| **IMU Stabilizer** | `stabilizer.hpp/.cpp` | Maps DJI's stored IMU quaternions to rig body-to-world (`world up = +Z`) and computes per-frame stabilization matrices for `HorizonLock`, `FullLock`, `SmoothFollow`, and `Off`. |
| **10-bit Color Science** | `color.hpp/.cpp` | Analytic 7-parameter Osmo 360 / II D-Log M → scene-linear transfer curve (`0.40 → 0.18` grey anchor), inverse encoder, Rec.709 / Rec.2020 gamut matrices, and 1024-entry LUT builder. |
| **Camera & Engine ABI** | `camera.hpp/.cpp`, `player_engine.hpp/.cpp`, `wasm_abi.hpp/.cpp` | Inertial 360° camera controller, preset interpolation, and 400-byte (`25 × vec4<f32>`) std140/WGSL uniform packer exposed through a clean C ABI. |

---

## 2. Data Flow per Frame

```
[Static HTTP Server / Local File]
       │  HTTP 206 Byte-Range (GOP-aligned)
       ▼
[C++ WASM OsvDemuxer + DjmdDecoder]
   ├──► Track 0 (Slave HEVC Main 10)  ──► WebCodecs VideoDecoder #0 ──► VideoFrame 0 ─┐
   ├──► Track 1 (Master HEVC Main 10) ──► WebCodecs VideoDecoder #1 ──► VideoFrame 1 ─┼─► [WebGPU / WebGL2 Shader]
   ├──► Track 2 (AAC-LC 48 kHz)       ──► WebCodecs AudioDecoder    ──► Web Audio     │       ▲
   └──► Track 3 (djmd 1 kHz IMU)      ──► C++ ImuStabilizer + VirtualCamera ──────────┘       │
                                              └──► 400-byte Uniform Block (zero-copy f32) ────┘
```

### GPU Uniform Block Layout (`400 bytes = 25 × vec4<f32>`)

Both `web/shaders/osv_stitch.wgsl` and `web/shaders/osv_stitch.frag.glsl` read the exact same 16-byte-aligned `vec4<f32>` array directly from WASM linear memory:

- `u[0]`: `(viewport_w, viewport_h, focal_px, eye_offset_d)`
- `u[1]`: `(projection_mode, video_layout, color_input_mode, color_output_mode)`
- `u[2]`: `(theta_max_rad, feather_rad, lens_protector_on, seam_bias_rad)`
- `u[3]`: `(exposure_mult, saturation, gain_lens0, gain_lens1)`
- `u[4..6]`: `R_total` (`view → body`, composing IMU stabilization and user camera orientation)
- `u[7..9]`, `u[10..12]`: `R_lens0`, `R_lens1` (`body → lens` extrinsic rotation matrices)
- `u[13..15]`, `u[16..18]`: Normalized Kannala-Brandt intrinsics `(fx/W, fy/H, cx/W, cy/H)`, `(k1..k4)`, `(k5, p1, p2, aspect)`
- `u[19..20]`: Analytic 7-parameter D-Log M curve coefficients
- `u[21..23]`: 3×3 linear gamut matrix (Native → Rec.709 / Rec.2020)
- `u[24]`: `(debug_seam, debug_grid, hdr_peak_nits, time_sec)`

All lens blending occurs strictly in **scene-linear light** after decoding D-Log M / HLG / Rec.709, eliminating dark seam bands in high-contrast skies.
