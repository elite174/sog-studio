# Third-Party Notices

SOG Studio builds upon the following open-source projects:

---

## Brush (`third_party/brush`)
- **Upstream:** https://github.com/ArthurBrussee/brush (base commit `d43bd1e`)
- **Author:** Arthur Brussee and contributors
- **License:** Apache License 2.0 (see `third_party/brush/LICENSE`)
- **Modifications in this repository:**
  - Added mobile Android JNI engine crate `apps/sog-android` (pure-Rust DoG-RootSIFT + IMU-aided incremental SfM, Schur-complement LM Bundle Adjustment, geometric MVS, progressive Vulkan trainer, zero-copy PlayCanvas SOG v3 encoder, flat `raw.sogcache`, and Vulkan turntable renderer).
  - Added `crates/brush-train/src/view_refine.rs` for differentiable per-view SE(3) camera pose and canonical zero-mean affine RGB exposure/white-balance refinement.
  - Added mobile Vulkan/CubeCL kernel and training optimizations across `brush-loss`, `brush-render`, `brush-sort`, `brush-train`, `brush-dataset`, and `brush-vfs` (zero-halo L1-only kernels, shared-memory Charbonnier edge loss, single-workgroup radix sort scan fast path, PhysGS 1D-needle & ARGS/POPSpa surface-disk flatness regularizers, InstantGS-inspired evidence-guided density control, and selective Adam updates).
  - Trimmed unused desktop/WASM apps and LPIPS/benchmark test blobs to keep the mobile fork self-contained and compact.

---

## PlayCanvas SuperSplat Viewer (`android/app/src/main/assets/viewer/index.js`, `viewer-pkg/`)
- **Upstream:** https://github.com/playcanvas/supersplat-viewer (`@playcanvas/supersplat-viewer`)
- **Copyright:** Copyright (c) 2011-2026 PlayCanvas Ltd.
- **License:** MIT License

```
MIT License

Copyright (c) 2011-2026 PlayCanvas Ltd.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## AndroidX, CameraX, Jetpack Compose & Rust Crates
Transitive Kotlin/Android dependencies are declared in `android/app/build.gradle.kts`, and transitive Rust dependencies are pinned in `third_party/brush/Cargo.lock` (including Burn, CubeCL, wgpu, glam, rayon, image, tokio, and serde), each governed by their respective open-source licenses.
