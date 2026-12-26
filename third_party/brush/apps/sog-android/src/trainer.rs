use crate::sfm::{ScanMode, SfmBuildOptions, SfmReport, run_sfm_with_options};
use crate::sog::{
    ConfidenceView, SogCloud, SogEncodeReport, SphereCrop, sigmoid, splat_data_to_cloud,
    write_sog_v3_with_confidence,
};
use anyhow::{Context, Result, bail};
use brush_dataset::config::LoadDatasetConfig;
use brush_dataset::load_dataset;
use brush_dataset::scene::{Scene, SceneBatch, view_to_packed_data};
use brush_render::AlphaMode;
use brush_render::camera::Camera;
use brush_render::gaussian_splats::{SplatRenderMode, Splats, TextureMode, render_splats};
use brush_render::kernels::camera_model::CameraModel;
use brush_render::sh::sh_coeffs_for_degree;
use brush_train::config::TrainConfig;
use brush_train::train::{BOUND_PERCENTILE, SplatTrainer, get_splat_bounds};
use brush_train::{RandomSplatsConfig, create_random_splats, to_init_splats};
use brush_vfs::BrushVfs;
use burn::module::Module;
use burn::tensor::{Device as ProcessDevice, Int, Tensor, TensorData, Transaction};
use burn_wgpu::{RuntimeOptions, WgpuDevice, graphics::AutoGraphicsApi};
use glam::Vec3;
use image::DynamicImage;
use image::codecs::jpeg::JpegEncoder;
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;
use tokio::sync::OnceCell;

pub(crate) static DEVICE: OnceCell<ProcessDevice> = OnceCell::const_new();
pub(crate) static GPU_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
static TRAINING_PENDING: AtomicUsize = AtomicUsize::new(0);
static PIPELINES_WARMED: AtomicBool = AtomicBool::new(false);
static CANCEL_FLAG: AtomicBool = AtomicBool::new(false);
static CANCEL_EPOCH: AtomicUsize = AtomicUsize::new(0);

pub(crate) async fn burn_init_setup() -> ProcessDevice {
    let device: ProcessDevice = WgpuDevice::default().into();
    // Raise tasks_max from 64 -> 192 so an entire 3DGS training step (~80-90 dispatches)
    // batches into fewer vkQueueSubmit flushes on Android Vulkan.
    let opts = RuntimeOptions {
        tasks_max: 192,
        memory_config: burn_wgpu::MemoryConfiguration::ExclusivePages,
    };
    burn_wgpu::init_setup_async::<AutoGraphicsApi>(&WgpuDevice::default(), opts).await;
    device
}

pub fn request_cancel() {
    CANCEL_EPOCH.fetch_add(1, Ordering::AcqRel);
    CANCEL_FLAG.store(true, Ordering::SeqCst);
}

pub fn clear_cancel() {
    CANCEL_FLAG.store(false, Ordering::SeqCst);
}

/// Pre-initializes the Vulkan/wgpu Burn runtime AND pre-compiles all CubeCL/Vulkan
/// training & preview compute pipelines on a tiny 64-splat / 64x64 synthetic scene.
/// Serialized with `GPU_LOCK` and yields immediately if real training is queued.
pub fn warmup_gpu() -> bool {
    if PIPELINES_WARMED.load(Ordering::Acquire) || TRAINING_PENDING.load(Ordering::Acquire) > 0 {
        return true;
    }
    let Ok(_gpu_guard) = GPU_LOCK.try_lock() else {
        // Real training or another warmup already owns the GPU.
        return true;
    };
    if PIPELINES_WARMED.load(Ordering::Acquire) || TRAINING_PENDING.load(Ordering::Acquire) > 0 {
        return true;
    }
    let res = std::panic::catch_unwind(|| {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .ok()?;
        rt.block_on(async {
            let device = DEVICE.get_or_init(burn_init_setup).await.clone();
            if TRAINING_PENDING.load(Ordering::Acquire) > 0 {
                return Some(true);
            }

            let cam = Camera::new(
                Vec3::new(0.0, 0.0, -2.0),
                glam::Quat::IDENTITY,
                0.9,
                0.9,
                glam::vec2(0.5, 0.5),
                CameraModel::Pinhole,
            );
            let mut rng = rand::rngs::StdRng::seed_from_u64(7);
            let rcfg = RandomSplatsConfig::new().with_init_count(64);
            let mut splats = create_random_splats(
                &rcfg,
                &[cam],
                None,
                &mut rng,
                SplatRenderMode::Default,
                &device,
            )
            .with_sh_degree(1);

            let mut tcfg = TrainConfig::default();
            tcfg.total_train_iters = 16;
            tcfg.max_splats = 96;
            tcfg.growth_grad_threshold = 0.0;
            tcfg.ssim_weight = 0.0;
            tcfg.mean_noise_weight = 10.0;
            let bounds = get_splat_bounds(splats.clone(), BOUND_PERCENTILE).await;
            let mut trainer = SplatTrainer::new_seeded(&tcfg, &device, bounds, 7);
            trainer.set_view_cams(vec![(Vec3::new(0.0, 0.0, -2.0), 45.0)]);

            let dummy_pixels = vec![0xFF80_8080_u32 as i32; 32 * 32];
            let gt_data = TensorData::new(dummy_pixels, [32, 32]);
            let gt_gpu: Tensor<2, Int> = Tensor::from_data(gt_data, &device.clone().inner());

            // Step 1: pre-compile SH1 L1-only fwd/bwd + MCMC noise + full rasterize/sort/Adam
            let (diff_splats, _) = trainer
                .step_gpu(gt_gpu.clone(), false, AlphaMode::default(), cam, splats.train())
                .await;
            splats = diff_splats.valid();
            if TRAINING_PENDING.load(Ordering::Acquire) > 0 {
                drop(splats);
                drop(trainer);
                device.memory_cleanup();
                return Some(true);
            }

            // Refine once (refine_count > 0) to pre-compile split/cat/select_assign AND attach min_scale
            let (refined, _) = trainer.refine(1, splats).await;
            splats = refined;
            if TRAINING_PENDING.load(Ordering::Acquire) > 0 {
                drop(splats);
                drop(trainer);
                device.memory_cleanup();
                return Some(true);
            }

            // Steps 2..=8: pre-compile has_min_scale=true + SSIM + PhysGS Needle-Reg + Flat-Reg (step 8!)
            trainer.set_ssim_weight(0.22);
            trainer.set_needle_reg_weight(0.050);
            trainer.set_flat_reg_weight(0.015);
            trainer.set_mean_noise_weight(0.0);
            for _ in 2..=8 {
                let (diff_splats, _) = trainer
                    .step_gpu(gt_gpu.clone(), false, AlphaMode::default(), cam, splats.train())
                    .await;
                splats = diff_splats.valid();
                if TRAINING_PENDING.load(Ordering::Acquire) > 0 {
                    drop(splats);
                    drop(trainer);
                    device.memory_cleanup();
                    return Some(true);
                }
            }

            // Final pass: pre-compile forward-only TextureMode::Packed live preview pipeline
            let _ = render_splats(
                splats,
                &cam,
                glam::uvec2(64, 64),
                Vec3::ZERO,
                None,
                TextureMode::Packed,
            )
            .await;

            drop(trainer);
            device.memory_cleanup();
            PIPELINES_WARMED.store(true, Ordering::Release);
            Some(true)
        })
    });
    matches!(res, Ok(Some(true)))
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrainRequest {
    pub dataset_dir: String,
    pub output_sog_path: String,
    pub raw_cache_path: String,
    #[serde(default = "default_iters")]
    pub total_train_steps: u32,
    #[serde(default = "default_max_res")]
    pub max_resolution: u32,
    #[serde(default = "default_max_splats")]
    pub max_splats: u32,
    #[serde(default = "default_sh_degree")]
    pub sh_degree: u32,
    #[serde(default = "default_refine_every")]
    pub refine_every: u32,
    #[serde(default)]
    pub crop: Option<SphereCrop>,
    #[serde(default = "default_min_opacity")]
    pub min_opacity: f32,
    #[serde(default)]
    pub min_confidence: f32,
    #[serde(default = "default_true")]
    pub progressive: bool,
    #[serde(default = "default_true")]
    pub live_preview: bool,
    #[serde(default)]
    pub run_sfm: bool,
    #[serde(default)]
    pub scan_mode: ScanMode,
}

fn default_iters() -> u32 {
    1100
}
fn default_max_res() -> u32 {
    768
}
fn default_max_splats() -> u32 {
    85_000
}
fn default_sh_degree() -> u32 {
    0
}
fn default_refine_every() -> u32 {
    100
}
fn default_min_opacity() -> f32 {
    0.02
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
pub struct TrainProgress {
    pub stage: String,
    pub iter: u32,
    pub total_iters: u32,
    pub splat_count: u32,
    pub elapsed_ms: u64,
    pub steps_per_sec: f32,
    pub preview_jpeg: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TrainOutcome {
    pub ok: bool,
    pub cancelled: bool,
    pub error: Option<String>,
    pub report: Option<SogEncodeReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sfm_report: Option<SfmReport>,
    pub total_ms: u64,
}

/// Share packed pixel bytes behind an Arc so cloning a SceneBatch out of our lock-free Vec is O(1).
fn share_packed(data: TensorData) -> TensorData {
    let (bytes, shape, dtype) = data.into_parts();
    TensorData::from_bytes(bytes.shared(), shape, dtype)
}

struct DecodedView {
    image: DynamicImage,
    alpha_mode: AlphaMode,
    camera: Camera,
}

enum StageBatchPayload {
    /// Cached directly in Vulkan VRAM (O(1) Arc clone per step, zero CPU->GPU copies!).
    Gpu(Tensor<2, Int>),
    /// Fallback when total stage pixels exceed the mobile VRAM budget.
    Cpu(TensorData),
}

struct PreparedBatch {
    payload: StageBatchPayload,
    has_alpha: bool,
    alpha_mode: AlphaMode,
    camera: Camera,
}

/// Decode all dataset views ONCE at full target resolution on all CPU cores via `rayon`
/// (eliminating async Tokio thread starvation + 3x disk reads across stages).
async fn decode_views_once(
    dataset_path: &Path,
    max_resolution: u32,
    scene: &Scene,
) -> Result<Vec<DecodedView>> {
    let dataset_path_owned = dataset_path.to_path_buf();
    let images_dir = dataset_path_owned.join("images");
    let scene_views: Vec<_> = scene.views.iter().cloned().collect();

    let has_masked_alpha = scene
        .views
        .iter()
        .any(|v| v.image.alpha_mode() == AlphaMode::Masked);
    if !has_masked_alpha {
        // Fast path: parallel multi-core rayon decode + resize directly from local files (~8-15x faster!)
        let fast_decoded: Vec<Option<DecodedView>> = tokio::task::spawn_blocking(move || {
            scene_views
                .par_iter()
                .map(|view| {
                    if CANCEL_FLAG.load(Ordering::Relaxed) {
                        return None;
                    }
                    let img_name = view.image.img_name();
                    let cand1 = images_dir.join(&img_name);
                    let local_path = if cand1.exists() {
                        cand1
                    } else {
                        let cand2 = dataset_path_owned.join(&img_name);
                        if cand2.exists() {
                            cand2
                        } else {
                            return None;
                        }
                    };
                    let mut raw = image::open(&local_path).ok()?;
                    let long_edge = raw.width().max(raw.height());
                    if long_edge > max_resolution && max_resolution > 0 {
                        let s = max_resolution as f32 / long_edge as f32;
                        let nw = (raw.width() as f32 * s).round().max(1.0) as u32;
                        let nh = (raw.height() as f32 * s).round().max(1.0) as u32;
                        raw = raw.resize_exact(nw, nh, image::imageops::FilterType::Triangle);
                    }
                    Some(DecodedView {
                        image: raw,
                        alpha_mode: view.image.alpha_mode(),
                        camera: view.camera,
                    })
                })
                .collect()
        })
        .await?;

        if CANCEL_FLAG.load(Ordering::Relaxed) {
            return Ok(Vec::new());
        }
        if fast_decoded.iter().all(|v| v.is_some()) {
            let views: Vec<DecodedView> = fast_decoded.into_iter().flatten().collect();
            if views.is_empty() {
                bail!("No readable frames in dataset");
            }
            return Ok(views);
        }
    }

    // Fallback for masked or VFS-only datasets
    let sem = Arc::new(tokio::sync::Semaphore::new(16));
    let mut handles = Vec::with_capacity(scene.views.len());
    for view in scene.views.iter().cloned() {
        let sem = sem.clone();
        handles.push(tokio::spawn(async move {
            if CANCEL_FLAG.load(Ordering::Relaxed) {
                return Ok::<Option<DecodedView>, anyhow::Error>(None);
            }
            let _permit = sem.acquire_owned().await?;
            let alpha_mode = view.image.alpha_mode();
            let raw = view.image.load().await?;
            Ok(Some(DecodedView {
                image: raw,
                alpha_mode,
                camera: view.camera,
            }))
        }));
    }

    let mut views = Vec::with_capacity(handles.len());
    for h in handles {
        match h.await {
            Ok(Ok(Some(v))) => views.push(v),
            Ok(Ok(None)) => {}
            Ok(Err(e)) => log::warn!("Skipped frame during decode: {e:#}"),
            Err(e) => log::warn!("Decode join error: {e:#}"),
        }
    }
    if views.is_empty() && !CANCEL_FLAG.load(Ordering::Relaxed) {
        bail!("No readable frames in dataset");
    }
    Ok(views)
}

/// Build stage batches by downsampling decoded views on all CPU cores, then upload up to
/// 280 MiB into Vulkan VRAM once per stage. When `consume` is true (last stage), views are
/// consumed by value with ZERO full-res image cloning to prevent peak unified-RAM spikes!
fn prepare_stage_batches(
    decoded: &mut Vec<DecodedView>,
    scale: f32,
    consume: bool,
    device: &ProcessDevice,
) -> Vec<PreparedBatch> {
    const MAX_STAGE_VRAM_BYTES: usize = 280 * 1024 * 1024;
    let inner_dev = device.clone().inner();
    let mut used_vram = 0usize;

    let to_prepared = |b: SceneBatch, used: &mut usize| {
        let [h, w] = b.img_size();
        let byte_size = h * w * 4;
        let payload = if *used + byte_size <= MAX_STAGE_VRAM_BYTES {
            *used += byte_size;
            StageBatchPayload::Gpu(Tensor::from_data(b.img_packed, &inner_dev))
        } else {
            StageBatchPayload::Cpu(b.img_packed)
        };
        PreparedBatch {
            payload,
            has_alpha: b.has_alpha,
            alpha_mode: b.alpha_mode,
            camera: b.camera,
        }
    };

    if consume {
        // Last stage (scale == 1.0): stream each view directly to GPU & drop its CPU DynamicImage immediately!
        let owned = std::mem::take(decoded);
        owned
            .into_iter()
            .map(|v| {
                let img = if (scale - 1.0).abs() > 1e-3 {
                    let new_w = ((v.image.width() as f32) * scale).round().max(1.0) as u32;
                    let new_h = ((v.image.height() as f32) * scale).round().max(1.0) as u32;
                    v.image
                        .resize_exact(new_w, new_h, image::imageops::FilterType::Triangle)
                } else {
                    v.image
                };
                let (packed, has_alpha) = view_to_packed_data(img, v.alpha_mode);
                let b = SceneBatch {
                    img_packed: share_packed(packed),
                    has_alpha,
                    alpha_mode: v.alpha_mode,
                    camera: v.camera,
                };
                to_prepared(b, &mut used_vram)
            })
            .collect()
    } else {
        let cpu_batches: Vec<SceneBatch> = decoded
            .par_iter()
            .map(|v| {
                let new_w = ((v.image.width() as f32) * scale).round().max(1.0) as u32;
                let new_h = ((v.image.height() as f32) * scale).round().max(1.0) as u32;
                let img = v
                    .image
                    .resize_exact(new_w, new_h, image::imageops::FilterType::Triangle);
                let (packed, has_alpha) = view_to_packed_data(img, v.alpha_mode);
                SceneBatch {
                    img_packed: share_packed(packed),
                    has_alpha,
                    alpha_mode: v.alpha_mode,
                    camera: v.camera,
                }
            })
            .collect();

        cpu_batches
            .into_iter()
            .map(|b| to_prepared(b, &mut used_vram))
            .collect()
    }
}

/// Zero-copy GPU tensor read directly into `SogCloud` — skips PLY serialization + disk round-trip!
pub(crate) async fn extract_cloud_from_gpu(splats: Splats) -> Result<SogCloud> {
    let splats = splats.bake_min_scale();
    let n = splats.num_splats() as usize;
    if n == 0 {
        bail!("Trained model has 0 splats");
    }
    let sh_degree = splats.sh_degree();
    let coeffs_per_ch = sh_coeffs_for_degree(sh_degree) as usize;
    let rest_per_ch = coeffs_per_ch.saturating_sub(1);
    let rest_count = rest_per_ch * 3;
    let sh_bands = sh_degree.min(3) as u8;

    let data = Transaction::default()
        .register(splats.transforms.val())
        .register(splats.raw_opacities.val())
        .register(splats.sh_coeffs.val().permute([0, 2, 1]))
        .execute_async()
        .await
        .map_err(|_| anyhow::anyhow!("Failed to read splat tensors from GPU"))?;

    let mut vecs: Vec<Vec<f32>> = data
        .into_iter()
        .map(|td| {
            td.try_into_vec::<f32>()
                .map_err(|_| anyhow::anyhow!("Failed to convert tensor data to f32"))
        })
        .collect::<Result<Vec<_>>>()?;

    let sh_coeffs = vecs.pop().unwrap();
    let raw_opacities = vecs.pop().unwrap();
    let transforms = vecs.pop().unwrap();

    let mut positions = Vec::with_capacity(n * 3);
    let mut rotations = Vec::with_capacity(n * 4);
    let mut log_scales = Vec::with_capacity(n * 3);
    let mut opacities = Vec::with_capacity(n);
    let mut sh0 = Vec::with_capacity(n * 3);
    let mut sh_rest = Vec::with_capacity(n * rest_count);

    for i in 0..n {
        let t = i * 10;
        positions.push(transforms[t]);
        positions.push(transforms[t + 1]);
        positions.push(transforms[t + 2]);

        let (r0, r1, r2, r3) = (
            transforms[t + 3],
            transforms[t + 4],
            transforms[t + 5],
            transforms[t + 6],
        );
        let r_max = r0.abs().max(r1.abs()).max(r2.abs()).max(r3.abs());
        if r_max.is_finite() && r_max > 1e-20 {
            let (s0, s1, s2, s3) = (r0 / r_max, r1 / r_max, r2 / r_max, r3 / r_max);
            let rn = (s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3).sqrt();
            if rn.is_finite() && rn > 1e-8 {
                rotations.push(s0 / rn);
                rotations.push(s1 / rn);
                rotations.push(s2 / rn);
                rotations.push(s3 / rn);
            } else {
                rotations.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
            }
        } else {
            rotations.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        }

        log_scales.push(transforms[t + 7]);
        log_scales.push(transforms[t + 8]);
        log_scales.push(transforms[t + 9]);

        let raw_op = raw_opacities[i];
        opacities.push(if raw_op.is_finite() { sigmoid(raw_op) } else { 0.0 });

        let sbase = i * coeffs_per_ch * 3;
        let r_slice = &sh_coeffs[sbase..sbase + coeffs_per_ch];
        let g_slice = &sh_coeffs[sbase + coeffs_per_ch..sbase + coeffs_per_ch * 2];
        let b_slice = &sh_coeffs[sbase + coeffs_per_ch * 2..sbase + coeffs_per_ch * 3];

        sh0.push(if r_slice[0].is_finite() { r_slice[0] } else { 0.0 });
        sh0.push(if g_slice[0].is_finite() { g_slice[0] } else { 0.0 });
        sh0.push(if b_slice[0].is_finite() { b_slice[0] } else { 0.0 });

        if rest_per_ch > 0 && sh_bands > 0 {
            sh_rest.extend(r_slice[1..=rest_per_ch].iter().map(|&v| if v.is_finite() { v } else { 0.0 }));
            sh_rest.extend(g_slice[1..=rest_per_ch].iter().map(|&v| if v.is_finite() { v } else { 0.0 }));
            sh_rest.extend(b_slice[1..=rest_per_ch].iter().map(|&v| if v.is_finite() { v } else { 0.0 }));
        }
    }

    Ok(SogCloud {
        positions,
        rotations,
        log_scales,
        opacities,
        sh0,
        sh_bands,
        sh_rest,
        confidences: vec![1.0; n],
    })
}

/// Build a gravity-upright (zero-roll) preview camera from any captured camera pose.
/// If the raw sensor was portrait-rolled (`rotationDegrees = 90` / `270`), swaps `fov_x`/`fov_y`;
/// preserves true aspect ratio for both native landscape sensors and upright portrait videos!
pub(crate) fn build_upright_preview_camera(cam: &Camera) -> (Camera, u32, u32) {
    let fwd_raw = cam.rotation * Vec3::Z;
    let fwd = if fwd_raw.length_squared() > 1e-4 {
        fwd_raw.normalize()
    } else {
        Vec3::Z
    };
    let up_ref = if fwd.y.abs() < 0.96 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let right = up_ref.cross(fwd).normalize();
    let down = fwd.cross(right).normalize();
    let upright_rot = glam::Quat::from_mat3(&glam::Mat3::from_cols(right, down, fwd));
    let is_portrait_rolled =
        (cam.rotation * Vec3::X).y.abs() > (cam.rotation * Vec3::Y).y.abs();
    let (fov_x, fov_y) = if is_portrait_rolled {
        (cam.fov_y, cam.fov_x)
    } else {
        (cam.fov_x, cam.fov_y)
    };
    let tan_x = (fov_x * 0.5).tan().max(1e-3);
    let tan_y = (fov_y * 0.5).tan().max(1e-3);
    let (w, h) = if tan_y >= tan_x {
        let h_px = 320u32;
        let w_px = (((320.0 * (tan_x / tan_y)).round() as u32) / 4 * 4).clamp(160, 320);
        (w_px, h_px)
    } else {
        let w_px = 320u32;
        let h_px = (((320.0 * (tan_y / tan_x)).round() as u32) / 4 * 4).clamp(160, 320);
        (w_px, h_px)
    };
    let upright_cam = Camera::new(
        cam.position,
        upright_rot,
        fov_x,
        fov_y,
        glam::vec2(0.5, 0.5),
        cam.camera_model,
    );
    (upright_cam, w, h)
}

/// Forward-only (`TextureMode::Packed` -> `RasterPass::Forward`) live 3D GPU preview!
/// ~2.5x faster than Float mode and avoids backward bookkeeping buffers completely.
pub(crate) async fn render_live_preview_jpeg(
    splats: Splats,
    cam: &brush_render::camera::Camera,
) -> Option<Vec<u8>> {
    let (upright_cam, w, h) = build_upright_preview_camera(cam);
    let (img_tensor, _aux) = render_splats(
        splats,
        &upright_cam,
        glam::uvec2(w, h),
        Vec3::ZERO,
        None,
        TextureMode::Packed,
    )
    .await;

    let data = img_tensor.into_data_async().await.ok()?;
    let raw = data.as_bytes();
    let expected = (w * h * 4) as usize;
    if raw.len() < expected {
        return None;
    }

    // Strip alpha channel from packed [r, g, b, a] bytes into tight RGB
    let mut rgb = vec![0u8; (w * h * 3) as usize];
    for p in 0..(w * h) as usize {
        rgb[p * 3] = raw[p * 4];
        rgb[p * 3 + 1] = raw[p * 4 + 1];
        rgb[p * 3 + 2] = raw[p * 4 + 2];
    }

    let mut jpeg = Vec::with_capacity(16 * 1024);
    let mut enc = JpegEncoder::new_with_quality(&mut jpeg, 80);
    enc.encode(&rgb, w, h, image::ExtendedColorType::Rgb8).ok()?;
    Some(jpeg)
}

/// Convert a slice of Brush `Camera`s into `ConfidenceView` descriptors for Fisher scoring.
pub(crate) fn cameras_to_confidence_views(cameras: &[Camera]) -> Vec<ConfidenceView> {
    cameras
        .iter()
        .map(|cam| {
            let m = cam.world_to_local().matrix3;
            ConfidenceView {
                pos: [cam.position.x, cam.position.y, cam.position.z],
                r_cw: [
                    [m.x_axis.x, m.y_axis.x, m.z_axis.x],
                    [m.x_axis.y, m.y_axis.y, m.z_axis.y],
                    [m.x_axis.z, m.y_axis.z, m.z_axis.z],
                ],
                tan_half_fov_x: (cam.fov_x * 0.5).tan().max(1e-4) as f32,
                tan_half_fov_y: (cam.fov_y * 0.5).tan().max(1e-4) as f32,
                center_uv: [cam.center_uv.x, cam.center_uv.y],
            }
        })
        .collect()
}

/// Upload an in-memory `SogCloud` to a Brush `Splats` GPU representation.
fn cloud_to_splats(cloud: &SogCloud, device: &ProcessDevice) -> Result<Splats> {
    let n = cloud.len();
    if n == 0 {
        bail!("Cloud has 0 splats");
    }
    let coeffs_per_ch = sh_coeffs_for_degree(cloud.sh_bands as u32) as usize;
    let rest_per_ch = coeffs_per_ch.saturating_sub(1);
    let rest_count = rest_per_ch * 3;
    let mut coeffs_data = Vec::with_capacity(n * coeffs_per_ch * 3);
    let mut opac_data = Vec::with_capacity(n);
    for i in 0..n {
        coeffs_data.push(cloud.sh0[i * 3]);
        coeffs_data.push(cloud.sh0[i * 3 + 1]);
        coeffs_data.push(cloud.sh0[i * 3 + 2]);
        if cloud.sh_bands > 0 && rest_per_ch > 0 && cloud.sh_rest.len() == n * rest_count {
            let base = i * rest_count;
            for k in 0..rest_per_ch {
                coeffs_data.push(cloud.sh_rest[base + k]);
                coeffs_data.push(cloud.sh_rest[base + rest_per_ch + k]);
                coeffs_data.push(cloud.sh_rest[base + rest_per_ch * 2 + k]);
            }
        }
        let op = cloud.opacities[i].clamp(1e-4, 0.9999);
        opac_data.push((op / (1.0 - op)).ln());
    }
    Ok(Splats::from_raw(
        cloud.positions.clone(),
        cloud.rotations.clone(),
        cloud.log_scales.clone(),
        coeffs_data,
        opac_data,
        SplatRenderMode::Default,
        device,
    ))
}

/// Hyper-optimized mobile Vulkan 3DGS trainer:
/// - Single persistent SplatTrainer (never wipes Adam momentum across resolution stages!)
/// - Progressive resolution with lock-free pre-packed VRAM batches
/// - Forward-only Packed live GPU previews
/// - Zero-copy GPU -> SOG v3 + binary cache
pub fn run_train_and_pack<F>(req: TrainRequest, mut on_progress: F) -> TrainOutcome
where
    F: FnMut(TrainProgress),
{
    let wall_start = Instant::now();

    // Signal warmup_gpu() to yield immediately (refcounted for overlapping callers) and serialize GPU access.
    TRAINING_PENDING.fetch_add(1, Ordering::AcqRel);
    struct PendingReset;
    impl Drop for PendingReset {
        fn drop(&mut self) {
            TRAINING_PENDING.fetch_sub(1, Ordering::AcqRel);
            clear_cancel();
        }
    }
    let _pending_reset = PendingReset;
    let start_cancel_epoch = CANCEL_EPOCH.load(Ordering::Acquire);
    let _gpu_guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if CANCEL_FLAG.load(Ordering::SeqCst)
        || CANCEL_EPOCH.load(Ordering::Acquire) != start_cancel_epoch
    {
        return TrainOutcome {
            ok: false,
            cancelled: true,
            error: Some("Cancelled by user".to_owned()),
            report: None,
            sfm_report: None,
            total_ms: wall_start.elapsed().as_millis() as u64,
        };
    }

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<TrainOutcome> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()
            .context("Failed to initialize tokio runtime")?;

        rt.block_on(async move {
            let mut total_iters = req.total_train_steps.max(200);

            let dataset_path = Path::new(&req.dataset_dir);
            let images_dir = dataset_path.join("images");
            let mut image_files: Vec<PathBuf> = std::fs::read_dir(&images_dir)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png"))
                })
                .collect();
            image_files.sort();

            let needs_sfm = req.run_sfm || !dataset_path.join("transforms.json").exists();
            if needs_sfm && image_files.len() < 3 {
                bail!("3D reconstruction requires at least 3 overlapping frames from different angles");
            }
            let sfm_report = if needs_sfm {
                let sfm_opts = SfmBuildOptions {
                    scan_mode: req.scan_mode,
                    ..SfmBuildOptions::default()
                };
                let sfm_res = run_sfm_with_options(dataset_path, &sfm_opts, &CANCEL_FLAG, |sp| {
                    on_progress(TrainProgress {
                        stage: sp.stage.to_owned(),
                        iter: sp.done as u32,
                        total_iters: sp.total.max(1) as u32,
                        splat_count: 0,
                        elapsed_ms: wall_start.elapsed().as_millis() as u64,
                        steps_per_sec: 0.0,
                        preview_jpeg: None,
                    });
                });
                let rep = match sfm_res {
                    Ok(r) => r,
                    Err(e) => {
                        if CANCEL_FLAG.load(Ordering::SeqCst) {
                            return Ok(TrainOutcome {
                                ok: false,
                                cancelled: true,
                                error: Some("Cancelled by user".to_owned()),
                                report: None,
                                sfm_report: None,
                                total_ms: wall_start.elapsed().as_millis() as u64,
                            });
                        }
                        return Err(e).context("Structure-from-Motion reconstruction failed");
                    }
                };
                if CANCEL_FLAG.load(Ordering::SeqCst) {
                    return Ok(TrainOutcome {
                        ok: false,
                        cancelled: true,
                        error: Some("Cancelled by user".to_owned()),
                        report: None,
                        sfm_report: Some(rep),
                        total_ms: wall_start.elapsed().as_millis() as u64,
                    });
                }
                Some(rep)
            } else {
                None
            };

            on_progress(TrainProgress {
                stage: "init_gpu".to_owned(),
                iter: 0,
                total_iters,
                splat_count: 0,
                elapsed_ms: wall_start.elapsed().as_millis() as u64,
                steps_per_sec: 0.0,
                preview_jpeg: None,
            });

            let device = DEVICE.get_or_init(burn_init_setup).await.clone();
            let seed = 42u64;
            device.seed(seed);
            let mut rng = rand::rngs::StdRng::seed_from_u64(seed);

            on_progress(TrainProgress {
                stage: "loading_dataset".to_owned(),
                iter: 0,
                total_iters,
                splat_count: 0,
                elapsed_ms: wall_start.elapsed().as_millis() as u64,
                steps_per_sec: 0.0,
                preview_jpeg: None,
            });

            let load_cfg = LoadDatasetConfig {
                max_frames: None,
                max_resolution: req.max_resolution,
                eval_split_every: None,
                subsample_frames: None,
                subsample_points: None,
                alpha_mode: None,
                invert_masks: false,
                units_per_meter: 1.0,
                max_scene_batch_cache_size: 2 * 1024 * 1024 * 1024,
            };

            let vfs = Arc::new(
                BrushVfs::from_path(Path::new(&req.dataset_dir))
                    .await
                    .context("Failed to open capture dataset folder")?,
            );
            let load_result = load_dataset(vfs, &load_cfg)
                .await
                .context("Failed to load captured dataset")?;
            if CANCEL_FLAG.load(Ordering::SeqCst) {
                return Ok(TrainOutcome {
                    ok: false,
                    cancelled: true,
                    error: Some("Cancelled by user".to_owned()),
                    report: None,
                    sfm_report,
                    total_ms: wall_start.elapsed().as_millis() as u64,
                });
            }
            let dataset = load_result.dataset;

            // Decode all frames ONCE at target resolution across all CPU cores via rayon!
            let mut decoded_views =
                decode_views_once(dataset_path, req.max_resolution, &dataset.train).await?;
            if CANCEL_FLAG.load(Ordering::SeqCst) || decoded_views.is_empty() {
                return Ok(TrainOutcome {
                    ok: false,
                    cancelled: true,
                    error: Some("Cancelled by user".to_owned()),
                    report: None,
                    sfm_report,
                    total_ms: wall_start.elapsed().as_millis() as u64,
                });
            }

            let mut preview_cameras: Vec<Camera> = decoded_views.iter().map(|v| v.camera).collect();
            let max_splats = req.max_splats.max(64);
            let sh_degree = req.sh_degree.min(3);

            // Measure normalized 3D walking trajectory length across Space walkthroughs so multi-zone
            // freeform room/apartment walks automatically receive adequate initial MVS surfels and
            // per-zone optimization steps (offset by our ~2x faster Fused Selective Adam + interleaved SSIM!).
            let walk_path_len: f32 = if req.scan_mode == ScanMode::Space && preview_cameras.len() >= 2 {
                preview_cameras
                    .windows(2)
                    .map(|w| w[0].position.distance(w[1].position).min(1.1))
                    .sum()
            } else {
                0.0
            };
            if req.scan_mode == ScanMode::Space
                && sfm_report.is_some()
                && preview_cameras.len() >= 24
                && walk_path_len >= 1.45
            {
                let path_boost = (1.0 + (walk_path_len - 1.2).max(0.0) * 0.14).clamp(1.0, 1.65);
                let view_floor = (preview_cameras.len() as u32).saturating_mul(15);
                let boosted = ((total_iters as f32 * path_boost).round() as u32).max(view_floor);
                total_iters = boosted.min(req.total_train_steps.saturating_mul(7) / 4).max(total_iters);
            }

            let has_init_splat = load_result
                .init_splat
                .as_ref()
                .is_some_and(|m| m.data.num_splats() > 0);
            let base_init_cap = if req.scan_mode == ScanMode::Space && walk_path_len >= 1.45 {
                ((46_000.0 * (1.0 + (walk_path_len - 1.2).max(0.0) * 0.18)).round() as usize)
                    .clamp(46_000, 76_000)
            } else {
                46_000usize
            };
            let init_cap = base_init_cap.min(max_splats as usize);
            let init_splats = if let Some(msg) = load_result.init_splat
                && msg.data.num_splats() > 0
            {
                let data = msg.data.subsample(init_cap);
                to_init_splats(data, SplatRenderMode::Default, &device)
            } else {
                let cfg = RandomSplatsConfig::new()
                    .with_init_count(10_000usize.min(max_splats as usize));
                create_random_splats(&cfg, &preview_cameras, None, &mut rng, SplatRenderMode::Default, &device)
            };
            let mut splats = init_splats.with_sh_degree(sh_degree);
            let init_count = splats.num_splats();

            let view_cams: Vec<(Vec3, f32)> = decoded_views
                .iter()
                .map(|v| {
                    let focal = v
                        .camera
                        .focal(glam::uvec2(v.image.width().max(1), v.image.height().max(1)))
                        .x;
                    (v.camera.position, focal)
                })
                .collect();

            let mut cam_center = Vec3::ZERO;
            for v in &decoded_views {
                cam_center += v.camera.position;
            }
            if !decoded_views.is_empty() {
                cam_center /= decoded_views.len() as f32;
            }
            let mut preview_order: Vec<usize> = (0..decoded_views.len()).collect();
            preview_order.sort_by(|&a, &b| {
                let pa = decoded_views[a].camera.position - cam_center;
                let pb = decoded_views[b].camera.position - cam_center;
                pa.z.atan2(pa.x).total_cmp(&pb.z.atan2(pb.x))
            });

            // Single persistent SplatTrainer across ALL stages -> preserves 100% of Adam momentum!
            // Metric-validated scenario-specific hyperparams (`ScanMode::Object` vs `ScanMode::Space`)
            // + joint differentiable SE(3) pose & canonical zero-mean exposure refinement:
            let mut tcfg = TrainConfig::default();
            tcfg.total_train_iters = total_iters;
            tcfg.max_splats = max_splats;
            tcfg.refine_every = req.refine_every.max(60);
            tcfg.growth_start_iter = 0;
            // Include the final refine at `(total_iters * 80) / 100` (in_growth uses strict `<`).
            tcfg.growth_stop_iter = ((total_iters * 80) / 100).saturating_add(1).min(total_iters);
            tcfg.growth_select_fraction = 0.50;
            tcfg.lr_mean *= 1.30;
            // Keep lr_mean alive in full-res Stage 2 instead of decaying early.
            tcfg.lr_mean_end *= 5.5;
            tcfg.lr_coeffs_dc *= 1.45;
            tcfg.lr_scale *= 1.35;
            tcfg.ssim_every = 1;
            tcfg.refine_poses = true;
            tcfg.refine_exposure = true;

            match req.scan_mode {
                ScanMode::Object => {
                    tcfg.split_at_screen_size = 0.028;
                    tcfg.growth_grad_threshold = 0.00085;
                    tcfg.background_noise_strength = 0.35;
                    tcfg.opac_decay = if total_iters <= 650 { 0.0085 } else { 0.0056 };
                    tcfg.needle_reg_weight = 0.050;
                    tcfg.flat_reg_weight = 0.015;
                    tcfg.lr_coeffs_sh_scale = 2.5;
                    tcfg.evidence_prune_opacity = 0.032;
                    tcfg.evidence_prune_max_vis = 1.6;
                    tcfg.evidence_floater_screen = 0.095;
                }
                ScanMode::Space => {
                    tcfg.split_at_screen_size = 0.042;
                    tcfg.growth_grad_threshold = 0.0010;
                    tcfg.background_noise_strength = 0.12;
                    tcfg.opac_decay = if total_iters <= 650 { 0.0062 } else { 0.0038 };
                    tcfg.needle_reg_weight = 0.055;
                    tcfg.flat_reg_weight = 0.0;
                    tcfg.lr_coeffs_sh_scale = 4.0;
                    tcfg.evidence_prune_opacity = 0.0;
                }
            }
            const SSIM_W_FINE: f32 = 0.22;
            let init_noise = if has_init_splat { 0.0 } else { 25.0 };
            tcfg.ssim_weight = if req.progressive { 0.0 } else { SSIM_W_FINE };
            tcfg.mean_noise_weight = init_noise;

            let bounds = get_splat_bounds(splats.clone(), BOUND_PERCENTILE).await;
            let mut trainer = SplatTrainer::new_seeded(&tcfg, &device, bounds, seed);
            trainer.set_view_cams(view_cams);
            trainer.init_view_refinement(&preview_cameras);

            struct StageSpec {
                name: &'static str,
                steps: u32,
                scale: f32,
                ssim_weight: f32,
                mean_noise_weight: f32,
            }

            let stages: Vec<StageSpec> = if req.progressive {
                let s0 = ((total_iters as f32 * 0.24).round() as u32)
                    .min(total_iters.saturating_sub(1));
                let s1 = total_iters - s0;
                vec![
                    StageSpec {
                        name: "stage_coarse",
                        steps: s0,
                        scale: 0.58,
                        ssim_weight: 0.0,
                        mean_noise_weight: init_noise,
                    },
                    StageSpec {
                        name: "stage_fine",
                        steps: s1,
                        scale: 1.00,
                        ssim_weight: SSIM_W_FINE,
                        mean_noise_weight: 0.0,
                    },
                ]
            } else {
                vec![StageSpec {
                    name: "training",
                    steps: total_iters,
                    scale: 1.0,
                    ssim_weight: SSIM_W_FINE,
                    mean_noise_weight: init_noise,
                }]
            };

            let train_start = Instant::now();
            let mut global_iter = 0u32;
            let mut preview_idx = 0usize;
            let mut cancelled = false;
            let preview_every = (total_iters / 4).max(110);
            let last_refine_iter = (total_iters * 80) / 100;
            let inner_dev = device.clone().inner();

            // Build angular-coverage-balanced view indices (Surround sparse-view balancing):
            // isolated viewpoints (e.g. a few shots reached behind/above the object) appear 2x per
            // epoch so dense front shots don't drown out gradients for sparse rear/top angles!
            let base_view_order: Vec<usize> = if preview_cameras.len() >= 6 {
                let mut nn_dists: Vec<f32> = Vec::with_capacity(preview_cameras.len());
                for (i, ci) in preview_cameras.iter().enumerate() {
                    let f_i = ci.rotation * Vec3::Z;
                    let mut best = f32::INFINITY;
                    for (j, cj) in preview_cameras.iter().enumerate() {
                        if i != j {
                            let f_j = cj.rotation * Vec3::Z;
                            let d = (ci.position.distance_squared(cj.position)
                                + 0.42 * f_i.distance_squared(f_j))
                            .sqrt();
                            if d < best {
                                best = d;
                            }
                        }
                    }
                    nn_dists.push(best);
                }
                let mut sorted_nn = nn_dists.clone();
                sorted_nn.sort_by(|a, b| a.total_cmp(b));
                let med_nn = sorted_nn[sorted_nn.len() / 2].max(1e-4);
                let mut weighted = Vec::with_capacity(preview_cameras.len() * 2);
                for (i, &d) in nn_dists.iter().enumerate() {
                    weighted.push(i);
                    if d > med_nn * 1.35 {
                        weighted.push(i);
                    }
                }
                weighted
            } else {
                (0..preview_cameras.len()).collect()
            };

            for (stage_idx, stage) in stages.iter().enumerate() {
                if stage.steps == 0 || cancelled {
                    continue;
                }
                if CANCEL_FLAG.load(Ordering::SeqCst) {
                    cancelled = true;
                    break;
                }

                // Dynamically switch loss & noise weights without wiping Adam momentum!
                trainer.set_ssim_weight(stage.ssim_weight);
                trainer.set_mean_noise_weight(stage.mean_noise_weight);

                let is_last_stage = stage_idx + 1 == stages.len();

                // Downsample in RAM on all CPU cores + cache packed GT tensors directly in Vulkan VRAM.
                // On the last stage, consume `decoded_views` by value (zero full-res cloning!).
                let stage_batches =
                    prepare_stage_batches(&mut decoded_views, stage.scale, is_last_stage, &device);
                let mut order: Vec<usize> = base_view_order
                    .iter()
                    .copied()
                    .filter(|&idx| idx < stage_batches.len())
                    .collect();
                if order.is_empty() {
                    order = (0..stage_batches.len()).collect();
                }
                let order_len = order.len();
                order.shuffle(&mut rng);
                let mut order_pos = 0usize;

                for _ in 0..stage.steps {
                    if CANCEL_FLAG.load(Ordering::SeqCst) {
                        cancelled = true;
                        break;
                    }

                    if order_pos >= order_len {
                        order.shuffle(&mut rng);
                        order_pos = 0;
                    }
                    let view_idx = order[order_pos];
                    let batch = &stage_batches[view_idx];
                    order_pos += 1;

                    let gt_packed = match &batch.payload {
                        StageBatchPayload::Gpu(t) => t.clone(),
                        StageBatchPayload::Cpu(td) => Tensor::from_data(td.clone(), &inner_dev),
                    };

                    let diff_splats = splats.train();
                    let (new_diff_splats, _stats) = trainer
                        .step_gpu_view(
                            Some(view_idx),
                            gt_packed,
                            batch.has_alpha,
                            batch.alpha_mode,
                            batch.camera,
                            diff_splats,
                        )
                        .await;
                    splats = new_diff_splats.valid();

                    // Refine across both coarse and full-res stages with fast convex budget ramp
                    if global_iter > 0
                        && global_iter.is_multiple_of(tcfg.refine_every)
                        && global_iter <= last_refine_iter
                    {
                        let frac = (global_iter as f32 / tcfg.growth_stop_iter.max(1) as f32)
                            .clamp(0.0, 1.0);
                        let budget = (init_count
                            + ((max_splats.saturating_sub(init_count)) as f32
                                * frac.powf(0.85)) as u32)
                            .clamp(init_count.min(max_splats), max_splats);
                        trainer.set_max_splats(budget);
                        let (refined, _) = trainer.refine(global_iter, splats).await;
                        splats = refined;
                    }

                    global_iter += 1;
                    if global_iter > last_refine_iter {
                        trainer.set_collect_refine_stats(false);
                    }

                    let emit_preview = req.live_preview
                        && !preview_order.is_empty()
                        && (global_iter == 80 || global_iter.is_multiple_of(preview_every));

                    if emit_preview || global_iter.is_multiple_of(25) || global_iter == total_iters {
                        let secs = train_start.elapsed().as_secs_f32().max(0.05);
                        let sps = global_iter as f32 / secs;

                        let preview_jpeg = if emit_preview {
                            let cam_i = preview_order[preview_idx % preview_order.len()];
                            preview_idx += 1;
                            let live_cam = trainer.active_camera(cam_i, preview_cameras[cam_i]);
                            render_live_preview_jpeg(
                                splats.clone(),
                                &live_cam,
                            )
                            .await
                        } else {
                            None
                        };

                        on_progress(TrainProgress {
                            stage: stage.name.to_owned(),
                            iter: global_iter,
                            total_iters,
                            splat_count: splats.num_splats(),
                            elapsed_ms: wall_start.elapsed().as_millis() as u64,
                            steps_per_sec: sps,
                            preview_jpeg,
                        });
                    }
                }

                // Release this stage's GPU GT cache before uploading the next resolution stage.
                drop(stage_batches);
                device.memory_cleanup();
            }

            if let Some(refined_cams) = trainer.finish_view_refinement().await {
                preview_cameras = refined_cams;
            }
            // Free Adam optimizer momentum (~40-45 MB VRAM) before live preview/readback/SOG packing!
            drop(trainer);

            let mut emitted_packing = false;
            if !cancelled
                && !CANCEL_FLAG.load(Ordering::SeqCst)
                && req.live_preview
                && !preview_cameras.is_empty()
                && !preview_order.is_empty()
            {
                let cam_i = preview_order[0];
                if let Some(preview_jpeg) =
                    render_live_preview_jpeg(splats.clone(), &preview_cameras[cam_i]).await
                {
                    emitted_packing = true;
                    on_progress(TrainProgress {
                        stage: "packing_sog".to_owned(),
                        iter: global_iter,
                        total_iters,
                        splat_count: splats.num_splats(),
                        elapsed_ms: wall_start.elapsed().as_millis() as u64,
                        steps_per_sec: 0.0,
                        preview_jpeg: Some(preview_jpeg),
                    });
                }
            }

            // Free decoded CPU images before GPU readback + WebP packing to minimize peak RAM.
            drop(decoded_views);

            if cancelled || CANCEL_FLAG.load(Ordering::SeqCst) {
                drop(splats);
                device.memory_cleanup();
                return Ok(TrainOutcome {
                    ok: false,
                    cancelled: true,
                    error: Some("Cancelled by user".to_owned()),
                    report: None,
                    sfm_report,
                    total_ms: wall_start.elapsed().as_millis() as u64,
                });
            }

            if !emitted_packing {
                on_progress(TrainProgress {
                    stage: "packing_sog".to_owned(),
                    iter: global_iter,
                    total_iters,
                    splat_count: splats.num_splats(),
                    elapsed_ms: wall_start.elapsed().as_millis() as u64,
                    steps_per_sec: 0.0,
                    preview_jpeg: None,
                });
            }

            let mut cloud = extract_cloud_from_gpu(splats).await?;
            device.memory_cleanup();

            let cam_positions_arr: Vec<[f32; 3]> = preview_cameras
                .iter()
                .map(|c| [c.position.x, c.position.y, c.position.z])
                .collect();

            // Scenario-aware near-lens floater suppression
            let near_cam_radius = match req.scan_mode {
                ScanMode::Object => 0.06,
                ScanMode::Space => 0.052,
            };
            cloud.prune_near_cameras(&cam_positions_arr, near_cam_radius);

            // Compute occlusion-aware multi-view 3D Fisher + sharpness confidence
            let conf_views = cameras_to_confidence_views(&preview_cameras);
            cloud.compute_multiview_fisher_confidence(&conf_views);

            // Carve mid-air curtain floaters hanging across the user's physical walking trajectory in Space mode
            if req.scan_mode == ScanMode::Space {
                cloud.prune_walking_corridor(&cam_positions_arr, 0.052, 0.115, 0.75);
            }

            // Hard-only far-outlier clipping (`soft_r = 0.0`) anchored on the actual scene center so
            // SOG v3 16-bit log-position quantization preserves sub-millimeter precision without
            // turning unmasked background walls into half-pruned confetti!
            let outlier_center = if let Some(c) = req.crop {
                c.center
            } else if sfm_report.is_some() {
                [0.0, 0.0, 0.0]
            } else {
                [cam_center.x, cam_center.y, cam_center.z]
            };
            let center_vec = Vec3::from_array(outlier_center);
            let cam_span = preview_cameras
                .iter()
                .map(|c| c.position.distance(center_vec))
                .fold(1.0f32, f32::max);
            match req.scan_mode {
                ScanMode::Object => {
                    // During training, surrounding room walls stay active in VRAM so unmasked background
                    // pixels never pull floaters onto the subject. After training completes, if the
                    // cameras genuinely form an inward-facing orbit/arc (>=75% inward & >=55° spread),
                    // smoothly strip the outer room-wall shell beyond the camera ring so walls behind
                    // the photographer's back never occlude the 3D object in the viewer!
                    let mut radii: Vec<f32> = Vec::with_capacity(preview_cameras.len());
                    let mut dirs: Vec<Vec3> = Vec::with_capacity(preview_cameras.len());
                    let mut inward_n = 0usize;
                    for c in &preview_cameras {
                        let offset = c.position - center_vec;
                        let r = offset.length();
                        if r.is_finite() && r > 1e-3 {
                            radii.push(r);
                            let out_dir = offset / r;
                            dirs.push(out_dir);
                            let fwd = (c.rotation * Vec3::Z).normalize_or_zero();
                            if (-out_dir).dot(fwd) >= 0.45 {
                                inward_n += 1;
                            }
                        }
                    }
                    let mut min_pair_dot = 1.0f32;
                    for i in 0..dirs.len() {
                        for j in (i + 1)..dirs.len() {
                            min_pair_dot = min_pair_dot.min(dirs[i].dot(dirs[j]));
                        }
                    }
                    radii.sort_by(|a, b| a.total_cmp(b));
                    let med_cam_r = radii.get(radii.len() / 2).copied().unwrap_or(1.0);
                    let is_inward_orbit = req.crop.is_none()
                        && preview_cameras.len() >= 4
                        && inward_n * 4 >= preview_cameras.len() * 3
                        && min_pair_dot <= 0.80
                        && med_cam_r >= 0.30;
                    if is_inward_orbit {
                        cloud.prune_far_outliers(outlier_center, med_cam_r * 0.76, med_cam_r * 0.94);
                    } else if req.crop.is_none() && sfm_report.is_some() {
                        // Narrow front-arc Object scan: still strip distant room walls behind the subject!
                        let hard_r = (med_cam_r * 1.65).clamp(1.35, 3.20);
                        cloud.prune_far_outliers(outlier_center, med_cam_r * 1.15, hard_r);
                    } else {
                        let hard_r = (24.0f32).max(cam_span * 5.0);
                        cloud.prune_far_outliers(outlier_center, 0.0, hard_r);
                    }
                }
                ScanMode::Space => {
                    let hard_r = (28.5f32).max(cam_span * 4.0);
                    cloud.prune_far_outliers(outlier_center, 0.0, hard_r);
                }
            }

            let cache_path = PathBuf::from(&req.raw_cache_path);
            let sog_path = PathBuf::from(&req.output_sog_path);
            let crop = req.crop;
            let min_op = req.min_opacity;
            let min_conf = req.min_confidence;

            let (cache_res, sog_res) = rayon::join(
                || cloud.save_binary_cache(&cache_path),
                || write_sog_v3_with_confidence(&cloud, &sog_path, crop, min_op, min_conf),
            );
            if let Err(e) = cache_res {
                log::warn!("Failed to write fast binary cache: {e:#}");
            }
            let report = sog_res?;

            on_progress(TrainProgress {
                stage: "done".to_owned(),
                iter: total_iters,
                total_iters,
                splat_count: report.splat_count as u32,
                elapsed_ms: wall_start.elapsed().as_millis() as u64,
                steps_per_sec: 0.0,
                preview_jpeg: None,
            });

            Ok(TrainOutcome {
                ok: true,
                cancelled: false,
                error: None,
                report: Some(report),
                sfm_report,
                total_ms: wall_start.elapsed().as_millis() as u64,
            })
        })
    }));

    match res {
        Ok(Ok(outcome)) => outcome,
        Ok(Err(err)) => TrainOutcome {
            ok: false,
            cancelled: false,
            error: Some(format!("{err:#}")),
            report: None,
            sfm_report: None,
            total_ms: wall_start.elapsed().as_millis() as u64,
        },
        Err(_) => TrainOutcome {
            ok: false,
            cancelled: false,
            error: Some("Unexpected panic inside Rust engine".to_owned()),
            report: None,
            sfm_report: None,
            total_ms: wall_start.elapsed().as_millis() as u64,
        },
    }
}

pub fn load_sog_cloud_from_source(raw_source_path: &Path) -> Result<SogCloud> {
    if let Ok(cloud) = SogCloud::load_binary_cache(raw_source_path) {
        return Ok(cloud);
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let file = tokio::fs::File::open(raw_source_path)
            .await
            .with_context(|| format!("Failed to open {}", raw_source_path.display()))?;
        let msg = brush_serde::load_splat_from_ply(file, None)
            .await
            .context("Failed to parse PLY")?;
        splat_data_to_cloud(&msg.data)
    })
}

pub fn repack_to_sog(
    raw_source_path: &Path,
    output_sog_path: &Path,
    crop: Option<SphereCrop>,
    min_opacity: f32,
    min_confidence: f32,
) -> Result<SogEncodeReport> {
    let cloud = load_sog_cloud_from_source(raw_source_path)?;
    write_sog_v3_with_confidence(&cloud, output_sog_path, crop, min_opacity, min_confidence)
}

/// Render a smooth 360-degree upright turntable orbit of `raw_source_path` on Vulkan GPU,
/// streaming tightly packed RGBA8 frames (`width * height * 4` bytes) one at a time to `on_frame`.
#[allow(clippy::too_many_arguments)]
pub fn render_turntable_rgba_frames<F>(
    raw_source_path: &Path,
    crop: Option<SphereCrop>,
    min_opacity: f32,
    min_confidence: f32,
    num_frames: u32,
    width: u32,
    height: u32,
    mut on_frame: F,
) -> Result<()>
where
    F: FnMut(u32, u32, &[u8]) -> bool,
{
    let cloud = load_sog_cloud_from_source(raw_source_path)?;
    let filtered = cloud.filtered_with_confidence(crop, min_opacity, min_confidence);
    let n = filtered.len();
    if n == 0 {
        bail!("No valid splats left to render turntable video");
    }

    let (target, dist) = if let Some(c) = crop {
        (
            Vec3::new(c.center[0], c.center[1], c.center[2]),
            (c.radius * 1.45).clamp(1.1, 2.8),
        )
    } else {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut zs = Vec::new();
        for i in 0..n {
            if filtered.opacities[i] > 0.20 {
                let x = filtered.positions[i * 3];
                let y = filtered.positions[i * 3 + 1];
                let z = filtered.positions[i * 3 + 2];
                if x.is_finite() && y.is_finite() && z.is_finite() {
                    xs.push(x);
                    ys.push(y);
                    zs.push(z);
                }
            }
        }
        let center = if xs.len() >= 8 {
            xs.sort_by(|a, b| a.total_cmp(b));
            ys.sort_by(|a, b| a.total_cmp(b));
            zs.sort_by(|a, b| a.total_cmp(b));
            let mid = xs.len() / 2;
            Vec3::new(xs[mid], ys[mid], zs[mid])
        } else {
            Vec3::ZERO
        };
        let mut rads: Vec<f32> = (0..n)
            .filter(|&i| filtered.opacities[i] > 0.20)
            .map(|i| {
                let p = Vec3::new(
                    filtered.positions[i * 3],
                    filtered.positions[i * 3 + 1],
                    filtered.positions[i * 3 + 2],
                );
                p.distance(center)
            })
            .filter(|r| r.is_finite())
            .collect();
        let d = if rads.is_empty() {
            1.65
        } else {
            rads.sort_by(|a, b| a.total_cmp(b));
            let p75 = rads[(rads.len() * 3) / 4];
            (p75 * 1.85).clamp(1.20, 2.65)
        };
        (center, d)
    };

    let _gpu_guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;

    rt.block_on(async move {
        let device = DEVICE.get_or_init(burn_init_setup).await.clone();
        let splats = cloud_to_splats(&filtered, &device)?;

        let fov_y = 58.0_f64.to_radians();
        let fov_x = 2.0 * ((fov_y * 0.5).tan() * (width as f64 / height.max(1) as f64)).atan();
        let elev = -0.22_f32;
        let expected_bytes = (width as usize) * (height as usize) * 4;
        let total = num_frames.max(1);

        for fi in 0..total {
            let theta = (fi as f32 / total as f32) * std::f32::consts::TAU;
            let cam_pos = target
                + Vec3::new(
                    dist * elev.cos() * theta.sin(),
                    dist * elev.sin(),
                    dist * elev.cos() * theta.cos(),
                );
            let fwd = (target - cam_pos).normalize();
            let right = Vec3::Y.cross(fwd).normalize();
            let down = fwd.cross(right).normalize();
            let rot = glam::Quat::from_mat3(&glam::Mat3::from_cols(right, down, fwd));
            let cam = Camera::new(
                cam_pos,
                rot,
                fov_x,
                fov_y,
                glam::vec2(0.5, 0.5),
                CameraModel::Pinhole,
            );

            let (img_tensor, _) = render_splats(
                splats.clone(),
                &cam,
                glam::uvec2(width, height),
                Vec3::ZERO,
                None,
                TextureMode::Packed,
            )
            .await;

            let data = img_tensor
                .into_data_async()
                .await
                .map_err(|_| anyhow::anyhow!("Failed to read turntable frame from GPU"))?;
            let raw = data.as_bytes();
            if raw.len() < expected_bytes {
                bail!("Turntable frame size mismatch");
            }
            if !on_frame(fi, total, &raw[..expected_bytes]) {
                break;
            }
        }

        drop(splats);
        device.memory_cleanup();
        Ok(())
    })
}

/// Render multiple arbitrary camera views `(Camera, width, height)` of an in-memory `SogCloud`
/// (e.g. raw FP32 trained cloud OR decoded `.sog` v3 bundle) on the shared Vulkan GPU device.
#[cfg(test)]
pub fn render_sog_cloud_views_rgb(
    cloud: &SogCloud,
    views: &[(Camera, u32, u32)],
) -> Result<Vec<Vec<u8>>> {
    let _gpu_guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        let device = DEVICE.get_or_init(burn_init_setup).await.clone();
        let splats = cloud_to_splats(cloud, &device)?;
        let mut outs = Vec::with_capacity(views.len());
        for &(ref cam, w, h) in views {
            let (img_t, _) = render_splats(
                splats.clone(),
                cam,
                glam::uvec2(w, h),
                Vec3::ZERO,
                None,
                TextureMode::Packed,
            )
            .await;
            let td = img_t
                .into_data_async()
                .await
                .map_err(|_| anyhow::anyhow!("GPU readback failed"))?;
            let raw = td.as_bytes();
            let mut rgb = vec![0u8; (w * h * 3) as usize];
            for p in 0..(w * h) as usize {
                rgb[p * 3] = raw[p * 4];
                rgb[p * 3 + 1] = raw[p * 4 + 1];
                rgb[p * 3 + 2] = raw[p * 4 + 2];
            }
            outs.push(rgb);
        }
        drop(splats);
        device.memory_cleanup();
        Ok(outs)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageReader;
    use std::io::Cursor;

    #[test]
    fn upright_preview_unrolls_90deg_portrait_camera() {
        let _gpu_guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let device = DEVICE.get_or_init(burn_init_setup).await.clone();
            let splats = Splats::from_raw(
                vec![0.0, 0.0, 0.0],
                vec![1.0, 0.0, 0.0, 0.0],
                vec![-3.0, -3.0, -3.0],
                vec![0.5, 0.5, 0.5],
                vec![2.0],
                SplatRenderMode::Default,
                &device,
            );

            // Portrait 90-deg rolled camera: +X_cam points along world +Y (down), +Y_cam points along -X
            let cam_pos = Vec3::new(0.0, 0.0, -1.5);
            let fwd = Vec3::Z;
            let rolled_right = Vec3::Y;
            let rolled_down = Vec3::NEG_X;
            let rolled_rot =
                glam::Quat::from_mat3(&glam::Mat3::from_cols(rolled_right, rolled_down, fwd));
            let portrait_cam = Camera::new(
                cam_pos,
                rolled_rot,
                0.85,
                0.64,
                glam::vec2(0.5, 0.5),
                CameraModel::Pinhole,
            );

            let (upright_cam, w, h) = build_upright_preview_camera(&portrait_cam);
            assert_eq!(h, 320);
            assert!((228..=244).contains(&w), "expected portrait width ~232..240, got {w}");
            assert!((upright_cam.fov_x - 0.64).abs() < 1e-6);
            assert!((upright_cam.fov_y - 0.85).abs() < 1e-6);
            assert!((upright_cam.rotation * Vec3::Y).y > 0.99);

            // Also verify already-upright 9:16 imported video camera renders portrait (w < h), NOT 320x240!
            let imported_portrait_cam = Camera::new(
                cam_pos,
                glam::Quat::IDENTITY,
                0.56,
                0.92,
                glam::vec2(0.5, 0.5),
                CameraModel::Pinhole,
            );
            let (_, iw, ih) = build_upright_preview_camera(&imported_portrait_cam);
            assert_eq!(ih, 320);
            assert!(iw < 210, "expected 9:16 portrait preview width < 210, got {iw}");

            let jpeg = render_live_preview_jpeg(splats, &portrait_cam)
                .await
                .expect("live preview jpeg should render");
            let img = ImageReader::new(Cursor::new(&jpeg))
                .with_guessed_format()
                .unwrap()
                .decode()
                .unwrap();
            assert_eq!(img.width(), w);
            assert_eq!(img.height(), 320);
        });
    }

    #[test]
    fn turntable_rgba_renders_upright_centered_frames() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("raw.sogcache");
        let n = 32usize;
        let mut positions = Vec::with_capacity(n * 3);
        let mut rotations = Vec::with_capacity(n * 4);
        let mut log_scales = Vec::with_capacity(n * 3);
        let mut opacities = Vec::with_capacity(n);
        let mut sh0 = Vec::with_capacity(n * 3);
        for i in 0..n {
            let a = (i as f32 / n as f32) * std::f32::consts::TAU;
            // Offset center at (0.8, -0.4, 0.5) to test median centroid auto-targeting
            positions.extend_from_slice(&[0.8 + 0.15 * a.cos(), -0.4, 0.5 + 0.15 * a.sin()]);
            rotations.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
            log_scales.extend_from_slice(&[-2.8, -2.8, -2.8]);
            opacities.push(0.95);
            sh0.extend_from_slice(&[1.4, 0.9, 0.4]);
        }
        let cloud = SogCloud {
            positions,
            rotations,
            log_scales,
            opacities,
            sh0,
            sh_bands: 0,
            sh_rest: Vec::new(),
            confidences: vec![1.0; n],
        };
        cloud.save_binary_cache(&cache).unwrap();

        let mut received = 0u32;
        let mut non_black = 0usize;
        render_turntable_rgba_frames(&cache, None, 0.02, 0.34, 4, 96, 96, |idx, total, rgba| {
            assert_eq!(total, 4);
            assert_eq!(idx, received);
            assert_eq!(rgba.len(), 96 * 96 * 4);
            non_black += rgba.chunks_exact(4).filter(|p| p[0] > 10 || p[1] > 10 || p[2] > 10).count();
            received += 1;
            true
        })
        .expect("turntable render succeeds");
        assert_eq!(received, 4);
        assert!(non_black > 50, "expected visible splats in centered turntable orbit, got {non_black}");
    }
}
