# SOG Studio

https://github.com/user-attachments/assets/45c664c6-f15d-4263-bda0-ebe307a0e45f

**100% Offline, On-Device Android 3D Gaussian Splatting (`.sog`) Scanner, Trainer & Viewer**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Android%20arm64--v8a%20(API%2028%2B)-3DDC84.svg)]()
[![Engine](https://img.shields.io/badge/Engine-Rust%20%2B%20Vulkan%20%2F%20CubeCL-orange.svg)]()
[![Format](https://img.shields.io/badge/Format-PlayCanvas%20SOG%20v3-F5A623.svg)]()

SOG Studio turns any modern Android phone (`arm64-v8a`, Vulkan-capable, API 28+) into a self-contained 3D Gaussian Splatting studio. Capture real-world **360° Objects** or **Rooms / Spaces** from live handheld video, gallery photo sets, or existing videos, reconstruct camera poses and dense geometry completely offline in pure Rust, train 3D Gaussians directly on the mobile Vulkan GPU, pack directly into **PlayCanvas SOG v3 (`.sog`)**, and inspect or export scenes at high frame rates — with **no cloud servers, no internet connection, no COLMAP, no ARCore, and no monocular depth neural networks**.

---

## Key Achievements

- **Unconstrained Handheld Capture (Zero ARCore):** Uses CameraX + hardware IMU sensor fusion instead of ARCore, eliminating tracking loss during fast arcs, 15 cm macro close-ups, and 180° upside-down phone flips.
- **Causal Streaming Feature Ingestion During Filming:** While recording, a Rust JNI worker extracts and caches scale/rotation-invariant DoG-RootSIFT features (`.sft`) directly from raw NV21 luma frames, displaying real-time visual-link tracking bars and loop-closure alerts — so post-capture SfM starts with zero JPEG decoding.
- **Pure-Rust, Zero-External-Solver On-Device SfM + Geometric MVS (`~8,100 LOC`):** Implements DoG-RootSIFT, u8-quantized cosine matching, 5-DoF `SO(3) × S²` IMU-anchored Essential manifold polish, incremental PnP RANSAC, `Sim(3)` loop-closure pose graph optimization, exact Schur-Complement Levenberg-Marquardt Bundle Adjustment (with gravity-down horizon prior and shared focal refinement), and 384px 5×5 ZNCC geometric Multi-View Stereo with free-space ray carving and closed-form 3D tangent-disk initialization.
- **Mobile-First Vulkan / CubeCL 3DGS Trainer (Custom Brush Fork):**
  - **Joint Differentiable `SE(3)` Pose & Zero-Mean RGB Exposure Refinement** (`view_refine.rs`) that absorbs handheld rolling-shutter/OIS jitter and CameraX auto-exposure/WB drift without requiring custom viewer shaders.
  - **Custom Mobile GPU Kernels:** Zero-halo L1-only forward/backward kernels (skipping 26×26 halo & 13.7 KiB shared memory during coarse/L1 steps), shared-memory Charbonnier image-gradient edge loss, single-workgroup radix sort scan fast path (`≤ 524,288` keys: 3 dispatches → 1), `tasks_max = 192` Vulkan dispatch batching, background GPU shader pre-warming while filming, and GPU-resident stage batch caching.
  - **PhysGS & InstantGS-Inspired Regularization and Pruning:** 1D-needle scale anisotropy penalty, ARGS/POPSpa surface-disk flatness regularizer, inline multi-view gradient evidence pruning, concave-up splat budget ramp (`frac^0.85`), and angular-coverage-balanced view sampling.
- **Zero-Copy GPU → PlayCanvas SOG v3 Codec + Instant Post-Hoc Cache:** Extracts splats straight from GPU tensors into a flat binary cache (`raw.sogcache`) and encodes PlayCanvas SOG v3 using perceptual visibility×area^0.25 weighting, exact Divide-and-Conquer DP 1D codebooks, visibility-weighted SH k-means with `splitEntries`, 3D Morton + 32×32 2D Hilbert-tiled boustrophedon texture layout, 24-fold chiral octahedral PRAS quaternion smoothing, and Rayon-parallel lossless WebP encoding. Enables millisecond post-hoc Fisher-confidence cleaning and spherical radius cropping without retraining.
- **Offline PlayCanvas SuperSplat Viewer & 4-Way Export:** Bundled offline viewer (WebGL2, WebGPU HD, WebGPU Turbo) with **Orbit** and **Free Fly** dual-thumb navigation, gyroscope spatial parallax, persistent 90° model alignment, **360° H.264 MP4** Vulkan turntable rendering, **standalone single-file offline `.html`**, and native `.sog` export/share.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Inputs["1. Capture & Import (Kotlin / Android)"]
        A1["Live CameraX + 64-Sample IMU Ring<br/>Gyro Blur Gate · 95ms Peak Sharpness · 12-Sector HUD"]
        A2["Multi-Photo Importer (3–64 Photos)<br/>ImageDecoder (JPEG/UltraHDR/HEIC/AVIF) + EXIF Focal"]
        A3["Hardware Video Keyframe Extractor<br/>MediaCodec Single Pass · 78% Motion-Arc + 22% Time-Arc"]
    end

    subgraph Stream["2. Causal Streaming Cache (Rust JNI)"]
        B1["Raw NV21 Y-Plane -> DoG-RootSIFT (.sft)<br/>Live Tracking Quality Bars & Loop Revisit Detection"]
    end

    subgraph SfM["3. Pure-Rust On-Device SfM + Geometric MVS (sfm.rs)"]
        C1["Pair Selection (Object Exhaustive / Space Sequential+IMU Loop)<br/>u8 Cosine Mutual-NN + Lowe Ratio"]
        C2["8-Pt Essential LO-RANSAC + 5-DoF SO(3)xS² IMU Manifold Polish"]
        C3["Incremental PnP + Multi-View Triangulation<br/>Sim(3) Pose Graph Loop Reconsolidation"]
        C4["Exact Schur-Complement LM Bundle Adjustment<br/>Huber Loss · Gravity Horizon Prior · Shared Focal Refinement"]
        C5["384px 5x5 ZNCC Stereo + Depth Cross-Check (<=4.8%)<br/>Free-Space Carving + Analytic 3D Tangent Disks -> init.ply"]
    end

    subgraph Train["4. Progressive Vulkan / CubeCL 3DGS (trainer.rs + Brush Fork)"]
        D1["Background Vulkan Shader Pre-Warmup (warmup_gpu)<br/>GPU-Resident Packed GT Cache · Persistent SplatTrainer"]
        D2["Stage 1 Coarse (0.58x, Zero-Halo L1) -> Stage 2 Fine (1.0x, L1+SSIM)<br/>Single-WG Radix Sort · PhysGS Needle + Flatness Reg"]
        D3["Joint Differentiable SE(3) Pose & Zero-Mean RGB Exposure Refinement<br/>InstantGS Evidence Pruning · Live Upright Preview Stream"]
    end

    subgraph Codec["5. Zero-Copy SOG v3 Codec & Post-Hoc Engine (sog.rs)"]
        E1["GPU Tensors -> Multi-View 3D Fisher Confidence (Cardano 3x3)"]
        E2["Flat Binary Cache (raw.sogcache)<br/>Instant Post-Hoc Cleaning · Spherical Crop · 360° Vulkan Turntable"]
        E3["Perceptual D&C DP 1D Codebooks + SH K-Means<br/>3D Morton + 32x32 Hilbert WebP -> PKZIP STORE scene.sog"]
    end

    subgraph UI["6. Offline Viewer & Export (Jetpack Compose + SuperSplat)"]
        F1["Offline WebViewAssetLoader SuperSplat Viewer<br/>WebGL2 / WebGPU HD / Turbo · Orbit & Free Fly · Gyro Parallax"]
        F2["Export Suite: 360° H.264 MP4 · Standalone Offline .html · .sog"]
    end

    A1 --> B1
    B1 --> C1
    A2 --> C1
    A3 --> C1
    C1 --> C2 --> C3 --> C4 --> C5 --> D1
    D1 --> D2 --> D3 --> E1
    E1 --> E2
    E1 --> E3
    E2 -. "Millisecond Repack (No Retrain)" .-> E3
    E2 --> F2
    E3 --> F1
    E3 --> F2
```

---

## How It Works

### 1. Unconstrained Capture & Multi-Source Input
- **Live CameraX + Hardware IMU Fusion (`FreeformCaptureEngine.kt`, `ImuTracker.kt`):**
  - Captures native sensor-space YUV frames (consistent intrinsics even if the phone flips 180° upside down) with tap-to-lock AF/AE and zero ARCore dependency.
  - Runs a lock-protected, zero-allocation **64-sample IMU ring buffer** on a dedicated `HandlerThread`, pairing `TYPE_GAME_ROTATION_VECTOR` with hardware `BOOTTIME` / `MONOTONIC` timestamps to interpolate `R_cam_from_imu` to exact camera exposure timestamps and Gram-Schmidt orthonormalize on `SO(3)`.
  - Rejects motion blur via gyro angular velocity gating (`> 1.15 rad/s`), picks crisp keyframes with a **95 ms peak-sharpness micro-window**, tracks azimuthal coverage on a 12-sector HUD ring, and thins long captures along a hybrid **78% motion-arc + 22% time-arc** curve.
  - Streams each saved NV21 Y-plane directly to Rust (`ingestStreamingKeyframe`) to extract & cache `.sft` features during filming, powering live 3-bar visual tracking quality telemetry and loop-closure detection.
- **Multi-Photo Import (`PhotoDatasetImporter.kt`):** Decodes 3–64 photos concurrently via Android `ImageDecoder` (JPEG, 10-bit UltraHDR, HEIC/HEIF, AVIF, WebP, PNG), auto-applies EXIF orientation and sRGB conversion, and extracts median 35 mm equivalent focal length into `capture_meta.json`.
- **Gallery Video Import (`VideoFrameExtractor.kt`):** Performs a single sequential hardware `MediaExtractor` + `MediaCodec` pass (with `MediaMetadataRetriever` fallback for 10-bit HDR/exotic containers), dynamically scaling keyframe count (`18–96`) with duration and selecting sharp frames along the 78%/22% motion/time arc.

### 2. Dedicated Scenario Pipelines (`Object` vs `Space`)

SOG Studio tailors every stage — from feature matching to MVS, training regularization, and viewer framing — to the capture scenario:

| Stage | **Object (360° Subject)** | **Space (Room / Walkthrough)** |
| --- | --- | --- |
| **SfM Matching** | Exhaustive all-pairs matching (up to 32 frames) + global descriptor pairs | Fast `O(N)` sequential + IMU-cone loop-closure pairs |
| **Scene Alignment** | Optical-axis focus centering + tight subject framing | Camera-0 forward alignment + gravity horizon stabilization |
| **Geometric MVS** | Tight subject-focused depth band + free-space carving | Wide-depth wall/floor stereo + walking-path-scaled surfel cap (up to 76K) |
| **Training Hyperparams** | `split_at_screen_size = 0.028`, `background_noise = 0.35`, `flat_reg = 0.015`, `evidence_prune_opacity = 0.032`, `lr_sh_scale = 2.5`, higher res (`+64 px`) | `split_at_screen_size = 0.042`, `background_noise = 0.12`, `flat_reg = 0.0`, `lr_sh_scale = 4.0`, dynamic splat/step boost for multi-zone walks |
| **Viewer Default** | **Orbit** mode, `58°` portrait / `70°` landscape FOV | **Free** walkthrough mode (thumbstick + altitude), `68°` portrait / `82°` landscape FOV |

### 3. Pure-Rust On-Device SfM & Neural-Free MVS (`sfm.rs`)
1. **DoG-RootSIFT Features:** Parallel scale- & 360°-rotation-invariant keypoints with L1-normalized square-rooted (`RootSIFT`) `u8` descriptors and 128-D rotation-invariant global descriptors (reusing `.sft` caches from capture when available).
2. **Two-View Verification:** Mutual nearest-neighbor matching with Lowe's ratio test (`0.80`), normalized 8-point Essential Matrix LO-RANSAC, SVD cheirality decomposition, and a **5-DoF `SO(3) × S²` Gauss-Newton manifold polish** softly anchored to the hardware IMU rotation prior — eliminating planar-wall and forward-walk focus-of-expansion degeneracies while absorbing 1–4° IMU/camera latency.
3. **Incremental Registration & Loop Closure:** Best-parallax seed pair selection, 6-point DLT + Huber Levenberg-Marquardt PnP RANSAC, multi-view triangulation, and `Sim(3)` pose-graph optimization with loop track merging so long room loops close cleanly without scale drift.
4. **Exact Schur-Complement Bundle Adjustment:** Custom `f64` dense Cholesky + Schur-complement LM solver optimizing camera poses, 3D landmarks, shared focal length `f`, and an optional soft gravity-down tilt anchor so open-ended corridors never bow vertically or twist in roll.
5. **Neural-Free Geometric MVS (`HiResGeometricMvs`):** Roll-invariant 5×5 ZNCC stereo at `384 px` conditioned on BA sparse anchors with PatchMatch propagation, multi-view geometric depth cross-checking (`|z_proj - z_nbr| ≤ 4.8%`), free-space ray carving (`z_proj < 0.89 · z_nbr`), and closed-form 3D Jacobian surface-tangent Gaussian disks (`init.ply`).

### 4. Mobile Vulkan / CubeCL 3DGS Training (`trainer.rs`, `view_refine.rs`, `crates/brush-*`)
- **Persistent Progressive 2-Stage Schedule:** Trains coarse structure at `0.58×` resolution (24% of steps, fast zero-halo L1-only kernel) followed by full `1.0×` resolution (76% of steps, L1 + SSIM) inside a **single `SplatTrainer`**, preserving 100% of Adam momentum across the resolution jump.
- **Background Shader Pre-Warmup & GPU Caching:** While the user films or imports media, `warmup_gpu()` pre-compiles all CubeCL/Vulkan compute pipelines on a tiny 64-splat synthetic scene. Packed ground-truth images are decoded once in parallel and cached directly in Vulkan VRAM (`StageBatchPayload::Gpu`), with `tasks_max = 192` and `ExclusivePages` reducing `vkQueueSubmit` flushes per step.
- **Joint Differentiable `SE(3)` Pose & Exposure Refinement (`view_refine.rs`):** Computes exact analytical rigid-body Lie-algebra `se(3)` gradients from `v_transforms` plus exact spherical-harmonics view-direction VJPs across SH bands 1–4, alongside per-view diagonal RGB gain + bias projected onto the zero-mean gauge (`mean(g) = 0`, `mean(b) = 0`). Uses `SNR²`-damped Adam and batched GPU→CPU transactions (`FLUSH_EVERY = 2`, `<0.4%` overhead).
- **Geometric Regularization & Mobile GPU Speedups:**
  - Zero-halo L1-only forward/backward kernels (`16×16` workgroups, zero shared memory, zero barriers) when `ssim_weight == 0`.
  - Single-workgroup radix sort scan fast path for `≤ 524,288` keys (collapses 3 dispatches into 1).
  - PhysGS 1D-needle scale anisotropy & max-extent penalty (every 8th step) + ARGS/POPSpa surface-disk flatness penalty using an exact 3-comparator sorting network.
  - InstantGS-inspired inline multi-view evidence accumulation pruning low-visibility ghosts & oversized semi-transparent floaters without extra render passes.
  - Angular-coverage-balanced view sampling giving 2× epoch weight to sparse rear/top viewpoints.

### 5. Zero-Copy PlayCanvas SOG v3 Encoder & `raw.sogcache` (`sog.rs`)
- Reads trained splat tensors straight from Vulkan VRAM into `SogCloud` — zero PLY disk round-trips.
- Scores per-splat reconstruction reliability via **occlusion-aware multi-view 3D Fisher information** (exact analytical 3×3 Cardano eigenvalues) and prunes walking-corridor, near-camera, and far outliers.
- Writes a flat binary cache (`raw.sogcache`, magic `SOGC0002`) alongside `scene.sog`, enabling **millisecond post-hoc confidence threshold adjustment, spherical radius cropping, and 60-frame Vulkan turntable MP4 rendering** directly from the viewer without retraining.
- Encodes standard **PlayCanvas SOG v3** (`meta.json` + lossless WebP textures in an uncompressed PKZIP STORE bundle):
  - Perceptual `visibility × area^0.25` weighting + exact Divide-and-Conquer DP 1D codebooks (256 entries for log-scales and SH0).
  - Visibility-weighted 8-round SH k-means with `splitEntries` recovery (up to 2048 centroids) for view-dependent SH1+ coefficients.
  - Recursive 3D Morton spatial sorting + 32×32 2D Hilbert-tiled boustrophedon texture packing for high lossless WebP compression.
  - Rounded 16-bit log-space coordinates + KISS-GS / SOG-XT 24-fold chiral octahedral PRAS quaternion smoothing.
  - Rayon-parallel lossless WebP encoding + LUT-accelerated CRC32 ZIP assembly.

### 6. Offline Viewer & Export Suite (`ViewerScreen.kt`, `index.html`, `SceneExporter.kt`)
- Hosts PlayCanvas SuperSplat Viewer completely offline via `WebViewAssetLoader` with `WebGL2`, `WebGPU HD`, and `WebGPU Turbo` (stochastic mobile) modes and automatic WebGL2 fallback.
- Dual-mode camera navigation: **Orbit** (1-finger orbit, 2-finger pinch/pan, double-tap surface pivot pick) and **Free** (non-linear fine-control left thumbstick, right vertical altitude elevator, 0.5×/1×/2× speed presets, 1-finger look, 2-finger fly/pan, double-tap fly-to-point).
- Hardware **gyroscope spatial parallax** (`TYPE_GAME_ROTATION_VECTOR` with soft `tanh` clamping), persistent 90° Pitch/Yaw/Roll alignment, and auto-captured gallery thumbnails.
- **4 Export Paths:**
  1. **360° Video (`.mp4`)** — 60-frame `544×720` @ 30 fps orbit rendered on the Vulkan GPU and encoded via hardware `video/avc` MediaCodec directly to `Movies/Sog`.
  2. **Standalone Interactive 3D (`.html`)** — single self-contained offline HTML file embedding the viewer runtime and Base64 `.sog` payload saved to `Downloads/Sog`.
  3. **Save `.sog`** — native PlayCanvas SOG v3 archive saved to `Downloads/Sog`.
  4. **Share `.sog`** — Android `FileProvider` share intent (plus `ACTION_VIEW` intent filter to open external `.sog` files directly in SOG Studio).

---

## Quality Presets

| Preset | Base Steps | Max Resolution (Space / Object) | Max Splats (Base) | SH Degree | Refine Cadence |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Fast** (`turbo`) | 500 | 896 px / 960 px | 110,000 | 1 | Every 65 steps |
| **Sharp** (`balanced`) | 780 | 1088 px / 1152 px | 185,000 | 1 | Every 75 steps |
| **Ultra** (`studio`) | 1,280 | 1312 px / 1376 px | 290,000 | 1 | Every 95 steps |

> For large **Space** walkthroughs (`≥ 36` frames or long normalized walking paths), SOG Studio automatically scales the initial MVS surfel cap (up to `76K`), splat budget (up to `1.55×`), and step budget (up to `1.75×`) so multi-zone rooms retain crisp detail throughout the trajectory.

---

## Results & Verified Benchmarks

The Rust engine ships with an automated end-to-end verification and benchmark suite in `third_party/brush/apps/sog-android/src/lib.rs` (plus unit tests in `sfm.rs`, `sog.rs`, and `trainer.rs`). The numbers below were measured directly from `cargo test -p sog-android --lib --release` on desktop Vulkan/wgpu:

| Benchmark | Scenario / What It Verifies | Measured Result |
| --- | --- | --- |
| **SOG v3 Codec & Cache (150K splats)** | `raw.sogcache` save/load + spherical crop + PlayCanvas SOG v3 encode (`benchmark_150k_splats_binary_cache_and_sog_v3`) | Save **11 ms**, Load **10 ms**, Encode **48 ms** → `110,267` splats (**726 KB**, ~6.7 B/splat) |
| **Built-in Demo Sculpture** | Procedural anisotropic trefoil knot (`generates_valid_demo_sog_v3`) | `14,604` splats → **155 KB** in **19 ms** |
| **End-to-End SfM + MVS + 3DGS** | 14 views with **180° upside-down flips** & **15%-wrong initial focal** (`238` vs true `280 px`) (`sfm_freeform_with_upside_down_flips_into_brush_3dgs`) | **14/14** registered, **0.28 px** reproj, recovered `f = 278.3 px`, **44,173** MVS surfels in **510 ms**; total E2E **4.46 s** → `18,133` splats (**263 KB**) |
| **Freeform Room Walkthrough SfM** | Forward motion with flat walls & standing-pan corner (`sfm::tests`) | Forward: **20/20** reg, **0.302 px** reproj, `1.5%` scale drift; Corner pan: **22/22** reg, **0.301 px** reproj, `3.7%` scale ratio |
| **Holdout Quality — Object 360° (`SH1`, 600 steps)** | Novel-view PSNR / SSIM / Edge-PSNR & SOG v3 quantization fidelity (`holdout_quality_benchmark_object_and_space`) | Raw `25.66 dB` → SOG v3 **`25.55 dB`** (`-0.11 dB` delta), **Codec `42.97 dB`**, **SSIM `0.8359`**, **Edge `20.31 dB`**, `13,401` splats (**216.3 KB**, train `6.88 s`, enc `57 ms`) |
| **Holdout Quality — Space Room (`SH1`, 600 steps)** | Novel-view PSNR / SSIM / Edge-PSNR & SOG v3 quantization fidelity (`holdout_quality_benchmark_object_and_space`) | Raw `26.32 dB` → SOG v3 **`26.27 dB`** (`-0.05 dB` delta), **Codec `45.05 dB`**, **SSIM `0.8436`**, **Edge `22.34 dB`**, `12,975` splats (**199.8 KB**, train `5.00 s`, enc `48 ms`) |
| **Noisy Handheld Poses + Exposure Drift** | Joint `SE(3)` pose + zero-mean RGB exposure refinement vs frozen poses (`noisy_handheld_poses_and_exposure_refinement_improves_holdout_psnr`) | **PSNR `22.39 → 24.10 dB` (`+1.71 dB`)**, **SSIM `0.7172 → 0.7853`**, **Edge `17.54 → 19.01 dB` (`+1.47 dB`)**, pos err **`0.0203 → 0.0096` (`-53%`)**, rot err `0.596° → 0.520°` |

You can reproduce all tests and benchmarks locally with `cargo test` (see [Verification & Benchmarks](#verification--benchmarks)).

---

## Repository Structure

```text
sog-studio/
├── android/                             # Android app (Kotlin, Jetpack Compose, CameraX, WebView)
│   └── app/src/main/
│       ├── assets/viewer/               # Offline PlayCanvas SuperSplat Viewer (index.html + index.js)
│       └── java/com/sogscanner/app/
│           ├── MainActivity.kt          # Navigation, photo/video/.sog import intents
│           ├── capture/                 # FreeformCaptureEngine, ImuTracker, PhotoDatasetImporter, VideoFrameExtractor
│           ├── data/                    # SceneStore, ThumbnailCache
│           ├── engine/                  # NativeSogEngine JNI bindings & quality presets
│           ├── export/                  # SceneExporter (360° MP4, standalone HTML, .sog)
│           ├── service/                 # SogTrainingService (ForegroundService + live preview)
│           └── ui/screens/              # GalleryScreen, ScannerScreen, TrainingScreen, ViewerScreen
├── third_party/brush/                   # Custom mobile-optimized fork of Brush (Apache-2.0)
│   ├── apps/sog-android/src/
│   │   ├── lib.rs                       # JNI entrypoints + E2E/benchmark test suite
│   │   ├── sfm.rs                       # Pure-Rust DoG-RootSIFT, IMU SfM, Sim(3), Schur LM BA, Geometric MVS
│   │   ├── trainer.rs                   # Progressive Vulkan 3DGS trainer, GPU warmup, turntable renderer
│   │   ├── sog.rs                       # Fisher confidence, raw.sogcache, PlayCanvas SOG v3 encoder/decoder
│   │   └── demo.rs                      # Built-in procedural Torus Knot SOG generator
│   └── crates/                          # Trimmed Brush core crates (brush-train + view_refine.rs, brush-render, brush-loss, brush-sort, ...)
├── scripts/
│   ├── build_all.ps1                    # Windows build script (Rust arm64-v8a + Gradle APK + optional ADB install)
│   ├── build_all.sh                     # Linux/macOS build script
│   └── verify_sog.mjs                   # Standalone Node.js validator for PlayCanvas SOG v3 bundles
├── viewer-pkg/                          # Reference manifest for @playcanvas/supersplat-viewer
├── LICENSE                              # Apache License 2.0
└── THIRD_PARTY_NOTICES.md               # Upstream attributions and license notices
```

---

## Building from Source

### Prerequisites
- **Android SDK** (API 35/36, Build Tools `35.0.0`) and **Android NDK** (r27+ / r28 recommended)
- **JDK 17**
- **Rust toolchain** (edition 2024, `rustup` 1.88+) with Android ARM64 target:
  ```bash
  rustup target add aarch64-linux-android
  cargo install cargo-ndk
  ```
- Set `ANDROID_HOME` (or `ANDROID_SDK_ROOT`) and optionally `ANDROID_NDK_HOME`.

### Windows (PowerShell)
```powershell
# Full build: Rust arm64-v8a release .so + Android release APK
powershell -ExecutionPolicy Bypass -File scripts\build_all.ps1

# Build & install immediately to a connected Android device over ADB
powershell -ExecutionPolicy Bypass -File scripts\build_all.ps1 -Install

# Fast Kotlin/UI-only rebuild (reuses existing libsog_engine.so)
powershell -ExecutionPolicy Bypass -File scripts\build_all.ps1 -SkipRust -Install

# Debug APK build
powershell -ExecutionPolicy Bypass -File scripts\build_all.ps1 -DebugBuild
```

### Linux / macOS (Bash)
```bash
chmod +x scripts/build_all.sh

# Full build: Rust arm64-v8a release .so + Android release APK
./scripts/build_all.sh

# Build & install via ADB
./scripts/build_all.sh --install

# Kotlin/UI-only rebuild
./scripts/build_all.sh --skip-rust --install
```

> **Note:** Compiled binaries (`*.apk` and `android/app/src/main/jniLibs/arm64-v8a/libsog_engine.so`) are intentionally excluded from Git and built locally on demand.

---

## Verification & Benchmarks

### Run Rust Engine Tests & Benchmarks (Desktop Vulkan / WebGPU)
```bash
cd third_party/brush

# Fast unit + codec + 150K benchmark tests
cargo test -p sog-android --release -- --nocapture

# Holdout quality benchmark (Object 360° & Space Room) + noisy handheld SE(3) refinement benchmark
cargo test -p sog-android --release -- --ignored --nocapture
```

### Validate Any Exported `.sog` File
```bash
node scripts/verify_sog.mjs path/to/scene.sog
```

Checks PKZIP STORE compliance, SOG v3 `meta.json` schema, 256-entry codebooks, and RIFF/WEBP lossless chunk headers across every packed texture.

---

## Acknowledgements & License

SOG Studio is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

This project builds on outstanding open-source work:
- **[Brush](https://github.com/ArthurBrussee/brush)** by Arthur Brussee (Apache-2.0) — cross-platform Burn/CubeCL/wgpu 3D Gaussian Splatting engine.
- **[PlayCanvas SuperSplat Viewer](https://github.com/playcanvas/supersplat-viewer)** & the **SOG v3** format by PlayCanvas Ltd. (MIT) — high-performance WebGL2/WebGPU Gaussian Splat renderer and open `.sog` format.
- **[Burn](https://github.com/tracel-ai/burn)** & **[CubeCL](https://github.com/tracel-ai/cubecl)** — pure-Rust deep learning and portable GPU compute kernel stack.
