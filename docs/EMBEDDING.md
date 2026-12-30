# Hosting & Embedding 8K 60fps 10-bit `.OSV` Videos

A raw 8K 60fps 10-bit `.OSV` recording from the **DJI Osmo 360 II** runs up to **220 Mbps (~27.5 MB/s)** and commonly spans **1–10+ GB per clip**. Because `osv-web-player.cpp` uses a **64-bit HTTP Range-request demuxer in C++ WASM**, visitors never download the entire file up front — playback starts after fetching ~100–500 KiB of container headers (`ftyp`, `moov`, and `camd`), then streams only the GOPs being watched.

---

## 1. Deployment Files

Copy the compiled `dist/` directory onto your web server (e.g. `/assets/osv/`):

```
/assets/osv/
  osv_core.wasm
  osv-player.js
  wasm-bridge.js
  range-source.js
  decoder-pipeline.js
  gpu-renderer.js
  osv_stitch.wgsl
  osv_stitch.vert.glsl
  osv_stitch.frag.glsl
  styles.css
```

Embed on any HTML page:

```html
<link rel="stylesheet" href="/assets/osv/styles.css">
<script type="module" src="/assets/osv/osv-player.js"></script>

<div class="osv-container" style="width: 100%; aspect-ratio: 16 / 9;">
    <osv-player
        src="https://media.example.com/clips/DJI_20261230_0001_D.OSV"
        lrf="https://media.example.com/clips/DJI_20261230_0001_D.LRF"
        stab="horizon"
        preset="wide"
        hdr="auto">
    </osv-player>
</div>
```

> **Tip:** Upload the camera's companion `.LRF` file alongside the `.OSV` and set the `lrf` attribute. Visitors on desktop GPUs (Apple Silicon, RTX/Radeon/Intel Arc) get full native 8K60 10-bit playback, while mobile or low-bandwidth viewers can toggle to the lightweight `.LRF` proxy with the same C++ calibration and IMU Horizon Lock.

---

## 2. Static Server Configuration

Your server or object storage **must**:
1. Support **HTTP Byte-Range requests** (`Accept-Ranges: bytes` and `HTTP 206 Partial Content`).
2. Serve `.wasm` with `application/wasm` and `.osv`/`.lrf` with `video/mp4` (or `application/octet-stream`).
3. If hosting `.OSV` files on a separate CDN/bucket domain, expose `Content-Range`, `Content-Length`, and `Accept-Ranges` via CORS.

### Nginx

```nginx
types {
    application/wasm wasm;
    video/mp4        osv lrf mp4;
}

location /videos/ {
    add_header Accept-Ranges bytes;
    add_header Access-Control-Allow-Origin "*";
    add_header Access-Control-Expose-Headers "Content-Length, Content-Range, Accept-Ranges";
    sendfile on;
    aio on;
    directio 4m;
    gzip off; # Never gzip video binaries — breaks Range offsets
}
```

### Caddy

```caddyfile
media.example.com {
    root * /srv/osv-videos
    header {
        Access-Control-Allow-Origin *
        Access-Control-Expose-Headers "Content-Length, Content-Range, Accept-Ranges"
    }
    file_server
}
```

### Cloudflare R2 / AWS S3 CORS Rule

```json
[
  {
    "AllowedOrigins": ["https://your-site.example.com"],
    "AllowedMethods": ["GET", "HEAD"],
    "AllowedHeaders": ["Range"],
    "ExposeHeaders": ["Content-Range", "Content-Length", "Accept-Ranges"],
    "MaxAgeSeconds": 86400
  }
]
```

---

## 3. Browser & Hardware Decode Requirements

| Capability | Recommended Browsers |
|---|---|
| **Dual 3840×3840 60fps 10-bit HEVC (`hvc1` Main 10)** | Chrome / Edge (macOS Apple Silicon, Windows with RTX 30/40/50, RX 6000+, Intel Xe/Arc), Safari 17+ on Apple Silicon |
| **WebGPU `rgba16float` Extended HDR** | Chrome 129+ / Edge 129+ on HDR displays (macOS XDR / Windows HDR) |
| **WebGL2 Float32 Fallback** | All modern desktop & mobile browsers (Chrome, Safari, Firefox, Edge) |
| **MSE fMP4 Fallback** | Activated automatically via the C++ WASM fMP4 remuxer if WebCodecs HEVC is unsupported |

---

## 4. Programmatic JavaScript API

```js
const player = document.querySelector('osv-player');

await player.loadUrl('/videos/snowboard_8k60.osv');
player.setStabMode('horizon');   // 'horizon' | 'full' | 'smooth' | 'off'
player.setPreset('ultrawide');   // 'rectilinear' | 'wide' | 'ultrawide' | 'crystal' | 'planet' | 'equirect' | 'raw'
player.play();
player.seek(12.5);               // seconds
```
