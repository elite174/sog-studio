pub mod demo;
pub mod sfm;
pub mod sog;
pub mod trainer;

#[cfg(target_os = "android")]
mod android_jni {
    use crate::demo::generate_demo_sog;
    use crate::sfm::{ingest_streaming_keyframe_luma, reset_streaming_session};
    use crate::sog::SphereCrop;
    use crate::trainer::{
        TrainRequest, render_turntable_rgba_frames, repack_to_sog, request_cancel,
        run_train_and_pack, warmup_gpu,
    };
    use jni::JNIEnv;
    use jni::objects::{JByteArray, JClass, JObject, JString, JValue};
    use jni::sys::{jboolean, jfloat, jint, jstring};
    use std::path::Path;
    use std::sync::Once;

    static LOG_INIT: Once = Once::new();

    fn init_logging() {
        LOG_INIT.call_once(|| {
            android_logger::init_once(
                android_logger::Config::default()
                    .with_max_level(log::LevelFilter::Info)
                    .with_tag("SogEngine"),
            );
        });
    }

    fn return_json(env: &mut JNIEnv, json: String) -> jstring {
        // Clear any pending Java exception before calling NewStringUTF (JNI spec forbids
        // allocating Java objects while an exception is pending).
        if env.exception_check().unwrap_or(false) {
            let _ = env.exception_clear();
        }
        env.new_string(json)
            .map(|s| s.into_raw())
            .unwrap_or(std::ptr::null_mut())
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_sogscanner_app_engine_NativeSogEngine_generateDemoSog(
        mut env: JNIEnv,
        _class: JClass,
        output_path: JString,
    ) -> jstring {
        init_logging();
        let path_str: String = match env.get_string(&output_path) {
            Ok(s) => s.into(),
            Err(e) => {
                return return_json(
                    &mut env,
                    serde_json::json!({ "ok": false, "error": format!("Invalid path: {e}") })
                        .to_string(),
                );
            }
        };

        let result = std::panic::catch_unwind(|| generate_demo_sog(Path::new(&path_str)));
        let json = match result {
            Ok(Ok(report)) => serde_json::json!({ "ok": true, "report": report }).to_string(),
            Ok(Err(e)) => {
                serde_json::json!({ "ok": false, "error": format!("{e:#}") }).to_string()
            }
            Err(_) => {
                serde_json::json!({ "ok": false, "error": "Panic in generateDemoSog" }).to_string()
            }
        };
        return_json(&mut env, json)
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_sogscanner_app_engine_NativeSogEngine_trainAndExportSog(
        mut env: JNIEnv,
        _class: JClass,
        request_json: JString,
        progress_listener: JObject,
    ) -> jstring {
        init_logging();
        let req_str: String = match env.get_string(&request_json) {
            Ok(s) => s.into(),
            Err(e) => {
                return return_json(
                    &mut env,
                    serde_json::json!({ "ok": false, "error": format!("Invalid request: {e}") })
                        .to_string(),
                );
            }
        };

        let req: TrainRequest = match serde_json::from_str(&req_str) {
            Ok(r) => r,
            Err(e) => {
                return return_json(
                    &mut env,
                    serde_json::json!({ "ok": false, "error": format!("Bad JSON: {e}") })
                        .to_string(),
                );
            }
        };

        let jvm = env.get_java_vm().ok();
        let listener_ref = if !progress_listener.is_null() {
            match env.new_global_ref(progress_listener) {
                Ok(g) => Some(g),
                Err(_) => {
                    if env.exception_check().unwrap_or(false) {
                        let _ = env.exception_clear();
                    }
                    None
                }
            }
        } else {
            None
        };

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_train_and_pack(req, |progress| {
                if let (Some(vm), Some(listener)) = (&jvm, &listener_ref)
                    && let Ok(mut cb_env) = vm.attach_current_thread()
                {
                    let _ = cb_env.with_local_frame(8, |env| -> jni::errors::Result<()> {
                        let stage_str = env.new_string(&progress.stage)?;
                        let preview_obj: JObject = match &progress.preview_jpeg {
                            Some(bytes) => match env.byte_array_from_slice(bytes) {
                                Ok(arr) => JObject::from(arr),
                                Err(_) => {
                                    if env.exception_check().unwrap_or(false) {
                                        let _ = env.exception_clear();
                                    }
                                    JObject::null()
                                }
                            },
                            None => JObject::null(),
                        };

                        let _ = env.call_method(
                            listener.as_obj(),
                            "onProgress",
                            "(Ljava/lang/String;IIIJF[B)V",
                            &[
                                JValue::Object(&stage_str),
                                JValue::Int(progress.iter as i32),
                                JValue::Int(progress.total_iters as i32),
                                JValue::Int(progress.splat_count as i32),
                                JValue::Long(progress.elapsed_ms as i64),
                                JValue::Float(progress.steps_per_sec),
                                JValue::Object(&preview_obj),
                            ],
                        );
                        if env.exception_check().unwrap_or(false) {
                            let _ = env.exception_clear();
                        }
                        Ok(())
                    });
                }
            })
        }));

        let json = match res {
            Ok(outcome) => serde_json::to_string(&outcome)
                .unwrap_or_else(|e| format!(r#"{{"ok":false,"error":"{e}"}}"#)),
            Err(_) => {
                serde_json::json!({ "ok": false, "error": "Panic in trainAndExportSog" }).to_string()
            }
        };
        return_json(&mut env, json)
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_sogscanner_app_engine_NativeSogEngine_repackPlyToSog(
        mut env: JNIEnv,
        _class: JClass,
        raw_source_path: JString,
        output_sog_path: JString,
        enable_crop: jboolean,
        cx: jfloat,
        cy: jfloat,
        cz: jfloat,
        radius: jfloat,
        min_opacity: jfloat,
        min_confidence: jfloat,
    ) -> jstring {
        init_logging();
        let src: String = match env.get_string(&raw_source_path) {
            Ok(s) => s.into(),
            Err(e) => {
                return return_json(
                    &mut env,
                    serde_json::json!({ "ok": false, "error": format!("Invalid source path: {e}") })
                        .to_string(),
                );
            }
        };
        let out: String = match env.get_string(&output_sog_path) {
            Ok(s) => s.into(),
            Err(e) => {
                return return_json(
                    &mut env,
                    serde_json::json!({ "ok": false, "error": format!("Invalid out path: {e}") })
                        .to_string(),
                );
            }
        };

        let crop = if enable_crop != 0 && radius > 0.05 {
            Some(SphereCrop {
                center: [cx, cy, cz],
                radius,
            })
        } else {
            None
        };

        let res = std::panic::catch_unwind(|| {
            repack_to_sog(
                Path::new(&src),
                Path::new(&out),
                crop,
                min_opacity,
                min_confidence,
            )
        });

        let json = match res {
            Ok(Ok(report)) => serde_json::json!({ "ok": true, "report": report }).to_string(),
            Ok(Err(e)) => {
                serde_json::json!({ "ok": false, "error": format!("{e:#}") }).to_string()
            }
            Err(_) => {
                serde_json::json!({ "ok": false, "error": "Panic in repackPlyToSog" }).to_string()
            }
        };
        return_json(&mut env, json)
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_sogscanner_app_engine_NativeSogEngine_renderTurntableRgbaFrames(
        mut env: JNIEnv,
        _class: JClass,
        raw_source_path: JString,
        enable_crop: jboolean,
        cx: jfloat,
        cy: jfloat,
        cz: jfloat,
        radius: jfloat,
        min_opacity: jfloat,
        min_confidence: jfloat,
        num_frames: jint,
        width: jint,
        height: jint,
        listener: JObject,
    ) -> jstring {
        init_logging();
        let src: String = match env.get_string(&raw_source_path) {
            Ok(s) => s.into(),
            Err(e) => {
                return return_json(
                    &mut env,
                    serde_json::json!({ "ok": false, "error": format!("Invalid source path: {e}") })
                        .to_string(),
                );
            }
        };

        let crop = if enable_crop != 0 && radius > 0.05 {
            Some(SphereCrop {
                center: [cx, cy, cz],
                radius,
            })
        } else {
            None
        };

        let listener_ref = if !listener.is_null() {
            match env.new_global_ref(listener) {
                Ok(g) => Some(g),
                Err(_) => {
                    if env.exception_check().unwrap_or(false) {
                        let _ = env.exception_clear();
                    }
                    None
                }
            }
        } else {
            None
        };

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some(lref) = &listener_ref else {
                anyhow::bail!("Missing turntable frame listener");
            };
            let mut cb_failed = false;
            render_turntable_rgba_frames(
                Path::new(&src),
                crop,
                min_opacity,
                min_confidence,
                num_frames.max(1) as u32,
                width.max(64) as u32,
                height.max(64) as u32,
                |idx, total, rgba| {
                    let cont = env.with_local_frame(8, |cb_env| -> jni::errors::Result<bool> {
                        let arr = match cb_env.byte_array_from_slice(rgba) {
                            Ok(a) => a,
                            Err(_) => {
                                if cb_env.exception_check().unwrap_or(false) {
                                    let _ = cb_env.exception_clear();
                                }
                                cb_failed = true;
                                return Ok(false);
                            }
                        };
                        let arr_obj = JObject::from(arr);
                        let res = cb_env.call_method(
                            lref.as_obj(),
                            "onFrame",
                            "(II[B)Z",
                            &[
                                JValue::Int(idx as i32),
                                JValue::Int(total as i32),
                                JValue::Object(&arr_obj),
                            ],
                        );
                        if cb_env.exception_check().unwrap_or(false) {
                            let _ = cb_env.exception_clear();
                            cb_failed = true;
                            return Ok(false);
                        }
                        match res {
                            Ok(v) => Ok(v.z().unwrap_or(false)),
                            Err(_) => {
                                cb_failed = true;
                                Ok(false)
                            }
                        }
                    });
                    cont.unwrap_or(false)
                },
            )?;
            if cb_failed {
                anyhow::bail!("Turntable frame callback threw an exception");
            }
            Ok(())
        }));

        let json = match res {
            Ok(Ok(())) => serde_json::json!({ "ok": true }).to_string(),
            Ok(Err(e)) => {
                serde_json::json!({ "ok": false, "error": format!("{e:#}") }).to_string()
            }
            Err(_) => {
                serde_json::json!({ "ok": false, "error": "Panic in renderTurntableRgbaFrames" })
                    .to_string()
            }
        };
        return_json(&mut env, json)
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_sogscanner_app_engine_NativeSogEngine_prepareTrainingStart(
        _env: JNIEnv,
        _class: JClass,
    ) {
        super::trainer::clear_cancel();
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_sogscanner_app_engine_NativeSogEngine_cancelTraining(
        _env: JNIEnv,
        _class: JClass,
    ) {
        request_cancel();
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_sogscanner_app_engine_NativeSogEngine_warmupGpu(
        _env: JNIEnv,
        _class: JClass,
    ) -> jboolean {
        init_logging();
        let ok = std::panic::catch_unwind(warmup_gpu).unwrap_or(false);
        u8::from(ok)
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_sogscanner_app_engine_NativeSogEngine_ingestStreamingKeyframeLuma(
        mut env: JNIEnv,
        _class: JClass,
        dataset_dir: JString,
        file_name: JString,
        nv21_bytes: JByteArray,
        width: jint,
        height: jint,
    ) -> jstring {
        init_logging();
        let ds_str: String = match env.get_string(&dataset_dir) {
            Ok(s) => s.into(),
            Err(e) => {
                return return_json(
                    &mut env,
                    serde_json::json!({ "ok": false, "error": format!("Invalid dataset_dir: {e}") })
                        .to_string(),
                );
            }
        };
        let fname_str: String = match env.get_string(&file_name) {
            Ok(s) => s.into(),
            Err(e) => {
                return return_json(
                    &mut env,
                    serde_json::json!({ "ok": false, "error": format!("Invalid file_name: {e}") })
                        .to_string(),
                );
            }
        };
        if width < 16 || height < 16 || width > 8192 || height > 8192 || nv21_bytes.is_null() {
            return return_json(
                &mut env,
                serde_json::json!({ "ok": false, "error": "Invalid frame dimensions or null buffer" })
                    .to_string(),
            );
        }
        let y_len = (width as usize).saturating_mul(height as usize);
        let arr_len = match env.get_array_length(&nv21_bytes) {
            Ok(len) if len >= 0 => len as usize,
            _ => {
                if env.exception_check().unwrap_or(false) {
                    let _ = env.exception_clear();
                }
                return return_json(
                    &mut env,
                    serde_json::json!({ "ok": false, "error": "Invalid NV21 byte array" })
                        .to_string(),
                );
            }
        };
        if arr_len < y_len {
            return return_json(
                &mut env,
                serde_json::json!({ "ok": false, "error": "NV21 buffer smaller than Y-plane" })
                    .to_string(),
            );
        }
        let mut y_i8 = vec![0i8; y_len];
        if let Err(e) = env.get_byte_array_region(&nv21_bytes, 0, &mut y_i8) {
            return return_json(
                &mut env,
                serde_json::json!({ "ok": false, "error": format!("Read Y-plane failed: {e}") })
                    .to_string(),
            );
        }
        // SAFETY: `i8` and `u8` share identical size (1) and alignment (1); zero-copy view avoids doubling RAM.
        let y_u8: &[u8] =
            unsafe { std::slice::from_raw_parts(y_i8.as_ptr() as *const u8, y_i8.len()) };
        let res = std::panic::catch_unwind(|| {
            ingest_streaming_keyframe_luma(
                Path::new(&ds_str),
                &fname_str,
                y_u8,
                width as u32,
                height as u32,
            )
        });
        let json = match res {
            Ok(Ok(stats)) => serde_json::json!({ "ok": true, "stats": stats }).to_string(),
            Ok(Err(e)) => {
                serde_json::json!({ "ok": false, "error": format!("{e:#}") }).to_string()
            }
            Err(_) => serde_json::json!({ "ok": false, "error": "Panic in ingestStreamingKeyframeLuma" })
                .to_string(),
        };
        return_json(&mut env, json)
    }

    #[unsafe(no_mangle)]
    pub extern "system" fn Java_com_sogscanner_app_engine_NativeSogEngine_resetStreamingSession(
        _env: JNIEnv,
        _class: JClass,
    ) {
        reset_streaming_session();
    }
}

#[cfg(test)]
mod tests {
    use super::demo::generate_demo_sog;
    use super::sog::{SogCloud, SphereCrop, write_sog_v3};
    use std::time::Instant;

    #[test]
    fn generates_valid_demo_sog_v3() {
        let dir = tempfile::tempdir().unwrap();
        let out = std::env::var("WRITE_DEMO_SOG_PATH")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| dir.path().join("demo.sog"));
        let report = generate_demo_sog(&out).expect("demo sog should encode");
        assert!(report.splat_count > 10_000);
        assert!(report.file_size_bytes > 50_000);
        assert!(report.file_size_bytes < 2_000_000);
        println!(
            "Demo SOG v3: {} splats -> {} KB in {} ms",
            report.splat_count,
            report.file_size_bytes / 1024,
            report.encode_ms
        );
    }

    #[test]
    fn benchmark_150k_splats_binary_cache_and_sog_v3() {
        let n = 150_000usize;
        let mut positions = Vec::with_capacity(n * 3);
        let mut rotations = Vec::with_capacity(n * 4);
        let mut log_scales = Vec::with_capacity(n * 3);
        let mut opacities = Vec::with_capacity(n);
        let mut sh0 = Vec::with_capacity(n * 3);

        for i in 0..n {
            let t = i as f32 * 0.0137;
            let r = 0.2 + (i % 1000) as f32 * 0.001;
            positions.extend_from_slice(&[r * t.cos(), (t * 0.3).sin() * 0.5, r * t.sin()]);
            rotations.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
            log_scales.extend_from_slice(&[-4.2, -4.0, -4.5]);
            opacities.push(0.85);
            sh0.extend_from_slice(&[(t.sin()) * 1.2, (t.cos()) * 1.2, 0.3]);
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

        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("raw.sogcache");
        let sog = dir.path().join("scene.sog");

        let t_save = Instant::now();
        cloud.save_binary_cache(&cache).unwrap();
        let save_ms = t_save.elapsed().as_millis();

        let t_load = Instant::now();
        let loaded = SogCloud::load_binary_cache(&cache).unwrap();
        let load_ms = t_load.elapsed().as_millis();
        assert_eq!(loaded.len(), n);

        let report = write_sog_v3(
            &loaded,
            &sog,
            Some(SphereCrop {
                center: [0.0, 0.0, 0.0],
                radius: 1.0,
            }),
            0.02,
        )
        .unwrap();

        println!(
            "BENCH 150K: cache_save={save_ms}ms, cache_load={load_ms}ms, sog_v3_encode={}ms -> {} splats ({} KB)",
            report.encode_ms,
            report.splat_count,
            report.file_size_bytes / 1024
        );
        assert!(report.splat_count > 100_000);
    }

    #[test]
    fn spherical_crop_and_sh1_encode() {
        let mut positions = Vec::new();
        let mut rotations = Vec::new();
        let mut log_scales = Vec::new();
        let mut opacities = Vec::new();
        let mut sh0 = Vec::new();
        let mut sh_rest = Vec::new();

        for i in 0..200 {
            let r = if i < 120 { 0.3 } else { 3.5 };
            let a = (i as f32) * 0.1;
            positions.extend_from_slice(&[r * a.cos(), 0.0, r * a.sin()]);
            rotations.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
            log_scales.extend_from_slice(&[-3.0, -3.0, -3.0]);
            opacities.push(0.8);
            sh0.extend_from_slice(&[0.2, -0.1, 0.4]);
            sh_rest.extend_from_slice(&[0.01; 9]);
        }

        let cloud = SogCloud {
            positions,
            rotations,
            log_scales,
            opacities,
            sh0,
            sh_bands: 1,
            sh_rest,
            confidences: vec![1.0; 200],
        };

        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("cropped_sh1.sog");
        let report = write_sog_v3(
            &cloud,
            &out,
            Some(SphereCrop {
                center: [0.0, 0.0, 0.0],
                radius: 1.0,
            }),
            0.05,
        )
        .expect("cropped sh1 sog should encode");
        assert_eq!(report.splat_count, 120);
        assert_eq!(report.sh_bands, 1);
    }

    #[test]
    fn end_to_end_arcore_format_training_converges() {
        use super::trainer::{TrainRequest, run_train_and_pack};
        use glam::{Mat4, Vec3};
        use image::{Rgb, RgbImage};
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let ds_dir = dir.path().join("dataset");
        let img_dir = ds_dir.join("images");
        std::fs::create_dir_all(&img_dir).unwrap();

        // Synthetic 3D object: 6 colored spheres arranged around ARCore world (0.1, -0.2, -1.0)
        let center_ar = Vec3::new(0.1, -0.2, -1.0);
        let spheres: [(Vec3, f32, [u8; 3]); 6] = [
            (center_ar + Vec3::new(0.0, 0.0, 0.0), 0.14, [230, 50, 50]),
            (center_ar + Vec3::new(0.18, 0.05, 0.0), 0.09, [40, 210, 70]),
            (center_ar + Vec3::new(-0.18, 0.04, 0.0), 0.09, [50, 100, 240]),
            (center_ar + Vec3::new(0.0, 0.18, 0.02), 0.09, [240, 210, 40]),
            (center_ar + Vec3::new(0.0, -0.15, 0.06), 0.09, [220, 60, 220]),
            (center_ar + Vec3::new(0.0, 0.0, 0.17), 0.08, [40, 220, 220]),
        ];

        let w = 160u32;
        let h = 120u32;
        let fx = 140.0f32;
        let fy = 140.0f32;
        let cx = 80.0f32;
        let cy = 60.0f32;

        // Build 20 views around the object including tilted and upside-down cameras
        let mut frames_json = Vec::new();
        let mut init_pts: Vec<([f32; 3], [u8; 3])> = Vec::new();

        for i in 0..20 {
            let az = (i as f32 / 20.0) * std::f32::consts::TAU;
            let elev = 0.25 * (i as f32 * 0.9).sin();
            let dist = 0.85f32;
            let cam_pos = center_ar
                + Vec3::new(
                    dist * az.cos() * elev.cos(),
                    dist * elev.sin(),
                    dist * az.sin() * elev.cos(),
                );
            // ARCore camera looks along -Z, +Y up, +X right
            let z_axis = (cam_pos - center_ar).normalize(); // +Z points backward
            // Every 4th frame is rolled upside-down (like user flipping phone!)
            let world_up = if i % 4 == 2 {
                Vec3::new(0.0, -1.0, 0.0)
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            let x_axis = world_up.cross(z_axis).normalize();
            let y_axis = z_axis.cross(x_axis).normalize();

            // Column-major ARCore c2w matrix (identical to Pose.toMatrix)
            let m = Mat4::from_cols(
                x_axis.extend(0.0),
                y_axis.extend(0.0),
                z_axis.extend(0.0),
                cam_pos.extend(1.0),
            );
            let cols = m.to_cols_array();

            // Raycast synthetic image in ARCore sensor coords (+u right, +v down -> +x right, -y down, -z forward)
            let mut img = RgbImage::new(w, h);
            for py in 0..h {
                for px in 0..w {
                    let dx = (px as f32 + 0.5 - cx) / fx;
                    let dy = -(py as f32 + 0.5 - cy) / fy;
                    let ray_cam = Vec3::new(dx, dy, -1.0).normalize();
                    let ray_world = (x_axis * ray_cam.x + y_axis * ray_cam.y + z_axis * ray_cam.z).normalize();

                    let mut best_t = f32::INFINITY;
                    let mut best_rgb = [18u8, 22, 28];
                    for &(sc, sr, rgb) in &spheres {
                        let oc = cam_pos - sc;
                        let b = oc.dot(ray_world);
                        let c = oc.dot(oc) - sr * sr;
                        let disc = b * b - c;
                        if disc > 0.0 {
                            let t = -b - disc.sqrt();
                            if t > 0.05 && t < best_t {
                                best_t = t;
                                let hit = cam_pos + ray_world * t;
                                let nrm = (hit - sc).normalize();
                                let shade = 0.35 + 0.65 * nrm.dot(Vec3::new(0.4, 0.8, 0.4).normalize()).max(0.0);
                                best_rgb = [
                                    (rgb[0] as f32 * shade).min(255.0) as u8,
                                    (rgb[1] as f32 * shade).min(255.0) as u8,
                                    (rgb[2] as f32 * shade).min(255.0) as u8,
                                ];
                            }
                        }
                    }
                    img.put_pixel(px, py, Rgb(best_rgb));
                }
            }
            let fname = format!("frame_{i:04}.jpg");
            img.save(img_dir.join(&fname)).unwrap();

            // Exact same arCoreColMajorToPlyRowMajor as ArCoreCaptureEngine.kt!
            let row_major = [
                [cols[0], cols[4], cols[8], cols[12]],
                [-cols[1], -cols[5], -cols[9], -cols[13]],
                [-cols[2], -cols[6], -cols[10], -cols[14]],
                [0.0, 0.0, 0.0, 1.0],
            ];
            frames_json.push(serde_json::json!({
                "file_path": format!("./images/{fname}"),
                "fl_x": fx,
                "fl_y": fy,
                "cx": cx,
                "cy": cy,
                "w": w,
                "h": h,
                "transform_matrix": row_major,
            }));
        }

        // Write sparse init.ply points on sphere surfaces in PLY space (wx, -wy, -wz)
        for &(sc, sr, rgb) in &spheres {
            for k in 0..80 {
                let theta = (k as f32) * 2.39996;
                let z = 1.0 - 2.0 * ((k as f32 + 0.5) / 80.0);
                let r = (1.0 - z * z).max(0.0).sqrt();
                let p = sc + Vec3::new(r * theta.cos(), r * theta.sin(), z) * sr;
                init_pts.push(([p.x, -p.y, -p.z], rgb));
            }
        }
        {
            let mut f = std::fs::File::create(ds_dir.join("init.ply")).unwrap();
            write!(
                f,
                "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
                init_pts.len()
            )
            .unwrap();
            for (p, rgb) in &init_pts {
                f.write_all(&p[0].to_le_bytes()).unwrap();
                f.write_all(&p[1].to_le_bytes()).unwrap();
                f.write_all(&p[2].to_le_bytes()).unwrap();
                f.write_all(rgb).unwrap();
            }
        }

        let transforms = serde_json::json!({
            "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "w": w, "h": h,
            "camera_model": "PERSPECTIVE",
            "ply_file_path": "init.ply",
            "frames": frames_json,
        });
        std::fs::write(ds_dir.join("transforms.json"), transforms.to_string()).unwrap();

        let out_sog = dir.path().join("out.sog");
        let raw_cache = dir.path().join("raw.sogcache");
        let req = TrainRequest {
            dataset_dir: ds_dir.to_string_lossy().into_owned(),
            output_sog_path: out_sog.to_string_lossy().into_owned(),
            raw_cache_path: raw_cache.to_string_lossy().into_owned(),
            total_train_steps: 450,
            max_resolution: 160,
            max_splats: 15_000,
            sh_degree: 0,
            refine_every: 100,
            crop: Some(SphereCrop {
                center: [center_ar.x, -center_ar.y, -center_ar.z],
                radius: 0.8,
            }),
            min_opacity: 0.02,
            min_confidence: 0.0,
            progressive: true,
            live_preview: true,
            run_sfm: false,
            scan_mode: super::sfm::ScanMode::Object,
        };

        let mut last_preview: Option<Vec<u8>> = None;
        let outcome = run_train_and_pack(req, |p| {
            if let Some(jpeg) = p.preview_jpeg {
                last_preview = Some(jpeg);
            }
        });
        assert!(outcome.ok, "training failed: {:?}", outcome.error);
        let rep = outcome.report.unwrap();
        println!(
            "E2E synthetic ARCore-format train: {} splats, {} KB in {} ms",
            rep.splat_count,
            rep.file_size_bytes / 1024,
            outcome.total_ms
        );
        assert!(rep.splat_count > 300, "too few splats: {}", rep.splat_count);

        // Check that learned splat centroid matches the object center in PLY space!
        let cloud = SogCloud::load_binary_cache(&raw_cache).unwrap();
        let mut mean_pos = Vec3::ZERO;
        let mut w_sum = 0.0f32;
        for i in 0..cloud.len() {
            let op = cloud.opacities[i];
            if op > 0.2 {
                mean_pos += Vec3::new(
                    cloud.positions[i * 3],
                    cloud.positions[i * 3 + 1],
                    cloud.positions[i * 3 + 2],
                ) * op;
                w_sum += op;
            }
        }
        assert!(w_sum > 10.0, "no opaque splats learned! w_sum={w_sum}");
        mean_pos /= w_sum;
        let expected_ply = Vec3::new(center_ar.x, -center_ar.y, -center_ar.z);
        let err = mean_pos.distance(expected_ply);
        println!("Learned centroid={mean_pos:?}, expected={expected_ply:?}, err={err:.4}m, opaque_mass={w_sum:.1}");
        assert!(err < 0.15, "centroid mismatch: err={err}");
        assert!(last_preview.is_some(), "live preview should have been emitted");
    }

    #[test]
    fn sfm_freeform_with_upside_down_flips_into_brush_3dgs() {
        use super::trainer::{TrainRequest, run_train_and_pack};
        use glam::Vec3;
        use image::{Rgb, RgbImage};

        let dir = tempfile::tempdir().unwrap();
        let ds_dir = dir.path().join("dataset");
        let img_dir = ds_dir.join("images");
        std::fs::create_dir_all(&img_dir).unwrap();

        // Richly textured 3D tabletop scene (multiple boxes + textured floor) so DoG-RootSIFT
        // has realistic multi-scale corner & gradient texture just like real phone captures!
        struct BoxObj {
            min: Vec3,
            max: Vec3,
            seed: u32,
            base: [f32; 3],
        }
        let boxes = [
            // Tabletop / floor slab
            BoxObj {
                min: Vec3::new(-0.9, -0.35, -0.9),
                max: Vec3::new(0.9, -0.28, 0.9),
                seed: 11,
                base: [165.0, 145.0, 125.0],
            },
            // Main hero object center block
            BoxObj {
                min: Vec3::new(-0.18, -0.28, -0.15),
                max: Vec3::new(0.18, 0.22, 0.15),
                seed: 29,
                base: [215.0, 75.0, 60.0],
            },
            // Side vertical block
            BoxObj {
                min: Vec3::new(0.20, -0.28, -0.10),
                max: Vec3::new(0.38, 0.08, 0.14),
                seed: 47,
                base: [55.0, 185.0, 110.0],
            },
            // Upper stacked cube
            BoxObj {
                min: Vec3::new(-0.12, 0.22, -0.11),
                max: Vec3::new(0.10, 0.42, 0.09),
                seed: 73,
                base: [60.0, 120.0, 225.0],
            },
            // Back feature pillar
            BoxObj {
                min: Vec3::new(-0.34, -0.28, -0.26),
                max: Vec3::new(-0.19, 0.14, -0.06),
                seed: 97,
                base: [230.0, 195.0, 55.0],
            },
        ];

        // Deterministic multi-frequency procedural texture (rich SIFT corners & dots)
        let tex_pattern = |u: f32, v: f32, seed: u32, base: [f32; 3]| -> [u8; 3] {
            let su = u * 18.0 + (seed as f32) * 0.37;
            let sv = v * 18.0 + (seed as f32) * 0.71;
            let checker = ((su.floor() as i32 + sv.floor() as i32) & 1) as f32;
            let wave = (su * 2.3).sin() * (sv * 2.1).cos();
            let fine = ((su * 5.7 + sv * 3.1).sin() * (sv * 6.3 - su * 2.9).cos()).clamp(-1.0, 1.0);
            let ix = (su * 2.5).floor() as i32;
            let iy = (sv * 2.5).floor() as i32;
            let h = ((ix.wrapping_mul(374761393) ^ iy.wrapping_mul(668265263) ^ (seed as i32).wrapping_mul(1442695041))
                as u32)
                .wrapping_mul(1274126177);
            let jitter = ((h >> 24) as f32 / 255.0) - 0.5;
            let mod_l = 0.55 + 0.28 * checker + 0.18 * wave + 0.15 * fine + 0.28 * jitter;
            let mod_c = 1.0 + 0.22 * (su * 1.4 - sv * 1.8).sin();
            [
                (base[0] * mod_l * mod_c).clamp(10.0, 250.0) as u8,
                (base[1] * mod_l).clamp(10.0, 250.0) as u8,
                (base[2] * mod_l / mod_c).clamp(10.0, 250.0) as u8,
            ]
        };

        let w = 320u32;
        let h = 240u32;
        let true_f = 280.0f32;
        let cx = w as f32 * 0.5;
        let cy = h as f32 * 0.5;

        // 14 unconstrained handheld-like views (varying radius, elevation, AND 180-deg upside-down flips!)
        let target = Vec3::new(0.0, 0.0, 0.0);
        for i in 0..14 {
            let az = -0.9 + (i as f32 / 13.0) * 2.6; // partial arc (~150 deg), NOT a full circle!
            let elev = 0.18 + 0.22 * ((i as f32) * 0.7).sin();
            let dist = 1.05 + 0.18 * ((i as f32) * 1.1).cos();
            let cam_pos = Vec3::new(
                dist * az.sin() * elev.cos(),
                dist * elev.sin() + 0.08,
                dist * az.cos() * elev.cos(),
            );
            // Frames 5, 6, 10 are flipped 180° UPSIDE DOWN (just like reaching behind an object!)
            let roll_up = if matches!(i, 5 | 6 | 10) {
                Vec3::new(0.0, -1.0, 0.0)
            } else if i == 3 || i == 9 {
                Vec3::new(0.5, 0.866, 0.0).normalize() // 30° roll
            } else {
                Vec3::new(0.0, 1.0, 0.0)
            };
            let forward = (target - cam_pos).normalize();
            let right = forward.cross(roll_up).normalize();
            let down = forward.cross(right).normalize();

            let mut img = RgbImage::new(w, h);
            for py in 0..h {
                for px in 0..w {
                    let dx = (px as f32 + 0.5 - cx) / true_f;
                    let dy = (py as f32 + 0.5 - cy) / true_f;
                    let dir = (right * dx + down * dy + forward).normalize();

                    let mut best_t = f32::INFINITY;
                    let mut best_rgb = [25u8, 28, 34];

                    for b in &boxes {
                        // Slab AABB intersection
                        let inv_d = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
                        let t0s = (b.min - cam_pos) * inv_d;
                        let t1s = (b.max - cam_pos) * inv_d;
                        let tsmaller = t0s.min(t1s);
                        let tbigger = t0s.max(t1s);
                        let tmin = tsmaller.x.max(tsmaller.y).max(tsmaller.z);
                        let tmax = tbigger.x.min(tbigger.y).min(tbigger.z);
                        if tmax > tmin.max(0.05) && tmin > 0.05 && tmin < best_t {
                            best_t = tmin;
                            let hit = cam_pos + dir * tmin;
                            let eps = 1e-3;
                            let (u, v, nrm) = if (hit.x - b.min.x).abs() < eps {
                                (hit.z, hit.y, Vec3::NEG_X)
                            } else if (hit.x - b.max.x).abs() < eps {
                                (hit.z, hit.y, Vec3::X)
                            } else if (hit.y - b.min.y).abs() < eps {
                                (hit.x, hit.z, Vec3::NEG_Y)
                            } else if (hit.y - b.max.y).abs() < eps {
                                (hit.x, hit.z, Vec3::Y)
                            } else if (hit.z - b.min.z).abs() < eps {
                                (hit.x, hit.y, Vec3::NEG_Z)
                            } else {
                                (hit.x, hit.y, Vec3::Z)
                            };
                            let shade = 0.45 + 0.55 * nrm.dot(Vec3::new(0.4, 0.85, 0.35).normalize()).max(0.0);
                            let tc = tex_pattern(u, v, b.seed, b.base);
                            best_rgb = [
                                (tc[0] as f32 * shade) as u8,
                                (tc[1] as f32 * shade) as u8,
                                (tc[2] as f32 * shade) as u8,
                            ];
                        }
                    }
                    img.put_pixel(px, py, Rgb(best_rgb));
                }
            }
            img.save(img_dir.join(format!("frame_{i:04}.jpg"))).unwrap();
        }

        // Write a 15%-WRONG initial focal length hint to prove BA refines it cleanly!
        std::fs::write(
            ds_dir.join("capture_meta.json"),
            serde_json::json!({ "focal_px": true_f * 0.85, "width": w, "height": h }).to_string(),
        )
        .unwrap();

        // NO transforms.json, NO init.ply -> trainer MUST run pure-Rust SfM automatically!
        let out_sog = dir.path().join("sfm_out.sog");
        let raw_cache = dir.path().join("sfm_raw.sogcache");
        let req = TrainRequest {
            dataset_dir: ds_dir.to_string_lossy().into_owned(),
            output_sog_path: out_sog.to_string_lossy().into_owned(),
            raw_cache_path: raw_cache.to_string_lossy().into_owned(),
            total_train_steps: 450,
            max_resolution: 320,
            max_splats: 20_000,
            sh_degree: 0,
            refine_every: 90,
            crop: None,
            min_opacity: 0.02,
            min_confidence: 0.0,
            progressive: true,
            live_preview: true,
            run_sfm: true,
            scan_mode: super::sfm::ScanMode::Object,
        };

        let outcome = run_train_and_pack(req, |_| {});
        assert!(outcome.ok, "SfM+3DGS pipeline failed: {:?}", outcome.error);
        let sfm = outcome.sfm_report.expect("SfM report must be present");
        let rep = outcome.report.expect("SOG report must be present");
        println!(
            "SfM+3DGS E2E (with 180° upside-down flips & 15%-wrong init focal): registered={}/{}, 3d_pts={}, reproj={:.2}px, f={:.1} (true={true_f}), sfm={}ms | sog={} splats ({} KB) total={}ms",
            sfm.registered_images,
            sfm.total_images,
            sfm.num_points_3d,
            sfm.mean_reproj_px,
            sfm.focal_px,
            sfm.elapsed_ms,
            rep.splat_count,
            rep.file_size_bytes / 1024,
            outcome.total_ms
        );
        assert!(
            sfm.registered_images >= 12,
            "expected >=12/14 cameras (including flipped views) registered, got {}",
            sfm.registered_images
        );
        assert!(
            sfm.mean_reproj_px < 1.2,
            "reprojection error too high: {:.2}px",
            sfm.mean_reproj_px
        );
        assert!(
            (sfm.focal_px - true_f as f64).abs() / (true_f as f64) < 0.08,
            "focal refinement off: got {:.1}, true {true_f}",
            sfm.focal_px
        );
        assert!(sfm.num_points_3d >= 80, "too few 3D points: {}", sfm.num_points_3d);
        assert!(rep.splat_count >= 400, "too few final splats: {}", rep.splat_count);
    }

    #[test]
    fn spatial_hash_outlier_filter_removes_isolated_floaters() {
        let mut positions = Vec::with_capacity(615 * 3);
        let mut rotations = Vec::with_capacity(615 * 4);
        let mut log_scales = Vec::with_capacity(615 * 3);
        let mut opacities = Vec::with_capacity(615);
        let mut sh0 = Vec::with_capacity(615 * 3);

        for ix in 0..10 {
            for iy in 0..10 {
                for iz in 0..6 {
                    let x = -0.09 + (ix as f32) * (0.18 / 9.0);
                    let y = -0.09 + (iy as f32) * (0.18 / 9.0);
                    let z = -0.06 + (iz as f32) * (0.12 / 5.0);
                    positions.extend_from_slice(&[x, y, z]);
                    rotations.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
                    log_scales.extend_from_slice(&[-4.0, -4.0, -4.0]);
                    opacities.push(0.5);
                    sh0.extend_from_slice(&[0.2, 0.3, 0.4]);
                }
            }
        }

        let floaters: [[f32; 3]; 15] = [
            [2.5, 2.5, 2.5],
            [-2.2, 1.8, -2.0],
            [1.8, -2.4, 1.5],
            [-1.9, -2.1, 2.3],
            [2.8, -1.5, -2.2],
            [-2.6, 2.3, 1.4],
            [1.5, 2.7, -1.9],
            [-1.6, -1.7, -2.6],
            [3.1, 0.4, 2.1],
            [-3.0, -0.5, 1.9],
            [0.6, 3.2, -2.4],
            [-0.7, -3.1, 2.2],
            [2.1, 1.2, -3.1],
            [-2.5, -0.9, -1.7],
            [1.9, -2.9, -0.8],
        ];
        for p in floaters {
            positions.extend_from_slice(&p);
            rotations.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
            log_scales.extend_from_slice(&[-4.0, -4.0, -4.0]);
            opacities.push(0.35);
            sh0.extend_from_slice(&[0.1, 0.1, 0.1]);
        }

        let cloud = SogCloud {
            positions,
            rotations,
            log_scales,
            opacities,
            sh0,
            sh_bands: 0,
            sh_rest: Vec::new(),
            confidences: vec![1.0; 615],
        };

        let filtered = cloud.filtered(None, 0.02);
        assert_eq!(filtered.len(), 600);
        for p in filtered.positions.chunks_exact(3) {
            let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            assert!(r2 < 0.25, "unexpected floater kept at {:?}", p);
        }
    }

    // ---- Quantitative GPU-rendered Novel-View Synthesis & SOG v3 Ablation Harness ----

    struct SynthBenchScene {
        name: &'static str,
        scan_mode: super::sfm::ScanMode,
        _dir: tempfile::TempDir,
        ds_dir: std::path::PathBuf,
        holdout_views: Vec<(brush_render::camera::Camera, u32, u32)>,
        holdout_gt: Vec<Vec<u8>>,
        max_splats: u32,
        crop: Option<SphereCrop>,
    }

    fn compute_psnr_ssim_edge(pred: &[u8], gt: &[u8], w: u32, h: u32) -> (f64, f64, f64) {
        let w = w as usize;
        let h = h as usize;
        let n_px = w * h;
        let mut mse_sum = 0.0f64;
        for i in 0..(n_px * 3) {
            let d = (pred[i] as f64 - gt[i] as f64) / 255.0;
            mse_sum += d * d;
        }
        let mse = (mse_sum / (n_px * 3) as f64).max(1e-12);
        let psnr = -10.0 * mse.log10();

        // Luminance for windowed SSIM (7x7 box) and Sobel Edge-PSNR
        let mut lp = vec![0.0f64; n_px];
        let mut lg = vec![0.0f64; n_px];
        for p in 0..n_px {
            lp[p] = (0.299 * pred[p * 3] as f64
                + 0.587 * pred[p * 3 + 1] as f64
                + 0.114 * pred[p * 3 + 2] as f64)
                / 255.0;
            lg[p] = (0.299 * gt[p * 3] as f64
                + 0.587 * gt[p * 3 + 1] as f64
                + 0.114 * gt[p * 3 + 2] as f64)
                / 255.0;
        }

        // Edge-PSNR over high-gradient GT pixels (top edges where Sobel magnitude > 0.12)
        let mut edge_mse_sum = 0.0f64;
        let mut edge_cnt = 0usize;
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let gx = -lg[(y - 1) * w + (x - 1)]
                    + lg[(y - 1) * w + (x + 1)]
                    - 2.0 * lg[y * w + (x - 1)]
                    + 2.0 * lg[y * w + (x + 1)]
                    - lg[(y + 1) * w + (x - 1)]
                    + lg[(y + 1) * w + (x + 1)];
                let gy = -lg[(y - 1) * w + (x - 1)]
                    - 2.0 * lg[(y - 1) * w + x]
                    - lg[(y - 1) * w + (x + 1)]
                    + lg[(y + 1) * w + (x - 1)]
                    + 2.0 * lg[(y + 1) * w + x]
                    + lg[(y + 1) * w + (x + 1)];
                if (gx * gx + gy * gy).sqrt() > 0.15 {
                    let p = y * w + x;
                    for c in 0..3 {
                        let d = (pred[p * 3 + c] as f64 - gt[p * 3 + c] as f64) / 255.0;
                        edge_mse_sum += d * d;
                    }
                    edge_cnt += 3;
                }
            }
        }
        let edge_psnr = if edge_cnt > 0 {
            -10.0 * (edge_mse_sum / edge_cnt as f64).max(1e-12).log10()
        } else {
            psnr
        };

        // Windowed SSIM (stride-2 7x7 blocks across RGB channels averaged via luminance)
        const C1: f64 = 0.01 * 0.01;
        const C2: f64 = 0.03 * 0.03;
        let mut ssim_sum = 0.0f64;
        let mut ssim_cnt = 0usize;
        for y in (3..(h - 3)).step_by(2) {
            for x in (3..(w - 3)).step_by(2) {
                let mut mx = 0.0;
                let mut my = 0.0;
                let mut vx = 0.0;
                let mut vy = 0.0;
                let mut cov = 0.0;
                for dy in -3..=3isize {
                    let row = ((y as isize + dy) as usize) * w;
                    for dx in -3..=3isize {
                        let idx = row + (x as isize + dx) as usize;
                        let a = lp[idx];
                        let b = lg[idx];
                        mx += a;
                        my += b;
                        vx += a * a;
                        vy += b * b;
                        cov += a * b;
                    }
                }
                let inv = 1.0 / 49.0;
                mx *= inv;
                my *= inv;
                vx = (vx * inv - mx * mx).max(0.0);
                vy = (vy * inv - my * my).max(0.0);
                cov = cov * inv - mx * my;
                let ssim = ((2.0 * mx * my + C1) * (2.0 * cov + C2))
                    / ((mx * mx + my * my + C1) * (vx + vy + C2));
                ssim_sum += ssim;
                ssim_cnt += 1;
            }
        }
        let ssim = ssim_sum / ssim_cnt.max(1) as f64;
        (psnr, ssim, edge_psnr)
    }

    fn eval_cloud_holdout(
        cloud: &SogCloud,
        scene: &SynthBenchScene,
    ) -> (f64, f64, f64) {
        let rendered = super::trainer::render_sog_cloud_views_rgb(cloud, &scene.holdout_views)
            .expect("GPU holdout render should succeed");
        let mut p_sum = 0.0;
        let mut s_sum = 0.0;
        let mut e_sum = 0.0;
        for (i, rgb) in rendered.iter().enumerate() {
            let (_, w, h) = scene.holdout_views[i];
            let (p, s, e) = compute_psnr_ssim_edge(rgb, &scene.holdout_gt[i], w, h);
            p_sum += p;
            s_sum += s;
            e_sum += e;
        }
        let m = rendered.len().max(1) as f64;
        (p_sum / m, s_sum / m, e_sum / m)
    }

    fn build_object_bench_scene() -> SynthBenchScene {
        use brush_render::camera::Camera;
        use brush_render::kernels::camera_model::CameraModel;
        use glam::{Mat3, Mat4, Quat, Vec3};
        use image::RgbImage;
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let ds_dir = dir.path().join("obj_ds");
        let img_dir = ds_dir.join("images");
        std::fs::create_dir_all(&img_dir).unwrap();

        struct SphereSpec {
            c: Vec3,
            r: f32,
            base: [f32; 3],
            spec: f32,
            shininess: f32,
            seed: u32,
        }
        struct BoxSpec {
            min: Vec3,
            max: Vec3,
            base: [f32; 3],
            spec: f32,
            shininess: f32,
            seed: u32,
        }

        // Rich multi-material object with glossy specular metals/ceramics + textured pedestal
        let spheres = [
            SphereSpec { c: Vec3::new(0.0, 0.06, 0.0), r: 0.16, base: [215.0, 55.0, 48.0], spec: 0.85, shininess: 22.0, seed: 13 },
            SphereSpec { c: Vec3::new(0.19, -0.02, 0.07), r: 0.10, base: [42.0, 178.0, 225.0], spec: 0.90, shininess: 28.0, seed: 31 },
            SphereSpec { c: Vec3::new(-0.18, 0.02, -0.08), r: 0.11, base: [235.0, 190.0, 45.0], spec: 0.75, shininess: 18.0, seed: 53 },
            SphereSpec { c: Vec3::new(0.02, 0.24, -0.02), r: 0.085, base: [195.0, 72.0, 210.0], spec: 0.95, shininess: 32.0, seed: 71 },
        ];
        let boxes = [
            // Detailed textured pedestal
            BoxSpec { min: Vec3::new(-0.34, -0.26, -0.34), max: Vec3::new(0.34, -0.14, 0.34), base: [165.0, 145.0, 120.0], spec: 0.25, shininess: 10.0, seed: 101 },
            // Vertical glossy pillar on side
            BoxSpec { min: Vec3::new(-0.24, -0.14, 0.11), max: Vec3::new(-0.08, 0.16, 0.25), base: [55.0, 195.0, 95.0], spec: 0.55, shininess: 16.0, seed: 137 },
            // Fine-detail fin on back
            BoxSpec { min: Vec3::new(0.06, -0.14, -0.24), max: Vec3::new(0.22, 0.14, -0.10), base: [70.0, 105.0, 230.0], spec: 0.65, shininess: 20.0, seed: 173 },
        ];

        let light1 = Vec3::new(0.55, 0.78, 0.30).normalize();
        let light2 = Vec3::new(-0.60, 0.50, -0.62).normalize();

        let trace_pixel = |cam_pos: Vec3, dir: Vec3| -> [u8; 3] {
            let mut best_t = f32::INFINITY;
            let mut hit_n = Vec3::Y;
            let mut base = [0.0f32, 0.0, 0.0];
            let mut spec = 0.0f32;
            let mut shininess = 8.0f32;
            let mut uv = (0.0f32, 0.0f32);
            let mut seed = 0u32;
            let mut hit_any = false;

            for s in &spheres {
                let oc = cam_pos - s.c;
                let b = oc.dot(dir);
                let c = oc.dot(oc) - s.r * s.r;
                let disc = b * b - c;
                if disc > 0.0 {
                    let t = -b - disc.sqrt();
                    if t > 0.05 && t < best_t {
                        best_t = t;
                        let hit_p = cam_pos + dir * t;
                        hit_n = (hit_p - s.c).normalize();
                        uv = (hit_n.z.atan2(hit_n.x) * 0.4, hit_n.y * 0.6);
                        base = s.base;
                        spec = s.spec;
                        shininess = s.shininess;
                        seed = s.seed;
                        hit_any = true;
                    }
                }
            }
            for b in &boxes {
                let inv_d = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
                let t0s = (b.min - cam_pos) * inv_d;
                let t1s = (b.max - cam_pos) * inv_d;
                let ts = t0s.min(t1s);
                let tb = t0s.max(t1s);
                let tmin = ts.x.max(ts.y).max(ts.z);
                let tmax = tb.x.min(tb.y).min(tb.z);
                if tmax > tmin.max(0.05) && tmin > 0.05 && tmin < best_t {
                    best_t = tmin;
                    let hit_p = cam_pos + dir * tmin;
                    let eps = 1e-3;
                    let (u, v, nrm) = if (hit_p.x - b.min.x).abs() < eps {
                        (hit_p.z, hit_p.y, Vec3::NEG_X)
                    } else if (hit_p.x - b.max.x).abs() < eps {
                        (hit_p.z, hit_p.y, Vec3::X)
                    } else if (hit_p.y - b.min.y).abs() < eps {
                        (hit_p.x, hit_p.z, Vec3::NEG_Y)
                    } else if (hit_p.y - b.max.y).abs() < eps {
                        (hit_p.x, hit_p.z, Vec3::Y)
                    } else if (hit_p.z - b.min.z).abs() < eps {
                        (hit_p.x, hit_p.y, Vec3::NEG_Z)
                    } else {
                        (hit_p.x, hit_p.y, Vec3::Z)
                    };
                    hit_n = nrm;
                    uv = (u, v);
                    base = b.base;
                    spec = b.spec;
                    shininess = b.shininess;
                    seed = b.seed;
                    hit_any = true;
                }
            }
            if !hit_any {
                return [0, 0, 0];
            }
            let su = uv.0 * 22.0 + seed as f32 * 0.3;
            let sv = uv.1 * 22.0 + seed as f32 * 0.7;
            let pat = 0.72 + 0.16 * ((su.floor() as i32 + sv.floor() as i32) & 1) as f32
                + 0.12 * (su * 2.5).sin() * (sv * 2.5).cos();
            let view_d = -dir;
            let diff1 = hit_n.dot(light1).max(0.0);
            let diff2 = hit_n.dot(light2).max(0.0) * 0.45;
            let h1 = (light1 + view_d).normalize();
            let h2 = (light2 + view_d).normalize();
            let sp1 = hit_n.dot(h1).max(0.0).powf(shininess) * spec;
            let sp2 = hit_n.dot(h2).max(0.0).powf(shininess) * spec * 0.55;
            let shade = 0.25 + 0.65 * diff1 + 0.35 * diff2;
            let sp = (sp1 + sp2) * 210.0;
            [
                (base[0] * pat * shade + sp).clamp(0.0, 255.0) as u8,
                (base[1] * pat * shade + sp).clamp(0.0, 255.0) as u8,
                (base[2] * pat * shade + sp).clamp(0.0, 255.0) as u8,
            ]
        };

        let w = 256u32;
        let h = 192u32;
        let fx = 224.0f32;
        let fy = 224.0f32;
        let cx = w as f32 * 0.5;
        let cy = h as f32 * 0.5;
        let fov_x = 2.0 * ((w as f64 * 0.5) / fx as f64).atan();
        let fov_y = 2.0 * ((h as f64 * 0.5) / fy as f64).atan();

        let make_cam_pose = |az: f32, elev: f32, dist: f32| -> (Vec3, Vec3, Vec3, Vec3, [[f32; 4]; 4], Camera) {
            let cam_pos = Vec3::new(
                dist * az.cos() * elev.cos(),
                dist * elev.sin(),
                dist * az.sin() * elev.cos(),
            );
            // ARCore/OpenGL camera convention (+X right, +Y up, -Z forward)
            let z_axis = (cam_pos - Vec3::ZERO).normalize();
            let x_axis = Vec3::Y.cross(z_axis).normalize();
            let y_axis = z_axis.cross(x_axis).normalize();
            let m = Mat4::from_cols(
                x_axis.extend(0.0),
                y_axis.extend(0.0),
                z_axis.extend(0.0),
                cam_pos.extend(1.0),
            );
            let cols = m.to_cols_array();
            // Exact PLY/Brush transform_matrix (flip Y & Z world rows)
            let row_major = [
                [cols[0], cols[4], cols[8], cols[12]],
                [-cols[1], -cols[5], -cols[9], -cols[13]],
                [-cols[2], -cols[6], -cols[10], -cols[14]],
                [0.0, 0.0, 0.0, 1.0],
            ];
            // Brush Camera (OpenCV: +X right, +Y down, +Z forward in PLY Y-down world)
            let p_pos = Vec3::new(cam_pos.x, -cam_pos.y, -cam_pos.z);
            let p_right = Vec3::new(x_axis.x, -x_axis.y, -x_axis.z).normalize();
            let p_down = Vec3::new(-y_axis.x, y_axis.y, y_axis.z).normalize();
            let p_fwd = Vec3::new(-z_axis.x, z_axis.y, z_axis.z).normalize();
            let rot = Quat::from_mat3(&Mat3::from_cols(p_right, p_down, p_fwd));
            let cam = Camera::new(p_pos, rot, fov_x, fov_y, glam::vec2(0.5, 0.5), CameraModel::Pinhole);
            (cam_pos, x_axis, y_axis, z_axis, row_major, cam)
        };

        let render_gt = |cam_pos: Vec3, x_axis: Vec3, y_axis: Vec3, z_axis: Vec3| -> Vec<u8> {
            let mut rgb = vec![0u8; (w * h * 3) as usize];
            for py in 0..h {
                for px in 0..w {
                    let dx = (px as f32 + 0.5 - cx) / fx;
                    let dy = -(py as f32 + 0.5 - cy) / fy;
                    let dir = (x_axis * dx + y_axis * dy - z_axis).normalize();
                    let col = trace_pixel(cam_pos, dir);
                    let idx = ((py * w + px) * 3) as usize;
                    rgb[idx] = col[0];
                    rgb[idx + 1] = col[1];
                    rgb[idx + 2] = col[2];
                }
            }
            rgb
        };

        // 20 training views around full 360 deg
        let mut frames_json = Vec::new();
        for i in 0..20 {
            let az = (i as f32 / 20.0) * std::f32::consts::TAU;
            let elev = 0.22 + 0.18 * (i as f32 * 0.85).sin();
            let dist = 1.05 + 0.08 * (i as f32 * 1.3).cos();
            let (cam_pos, x_axis, y_axis, z_axis, row_major, _) = make_cam_pose(az, elev, dist);
            let rgb = render_gt(cam_pos, x_axis, y_axis, z_axis);
            let img = RgbImage::from_raw(w, h, rgb).unwrap();
            let fname = format!("frame_{i:04}.png");
            img.save(img_dir.join(&fname)).unwrap();
            frames_json.push(serde_json::json!({
                "file_path": format!("./images/{fname}"),
                "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "w": w, "h": h,
                "transform_matrix": row_major,
            }));
        }

        // 6 UNSEEN holdout views at intermediate azimuths & elevations
        let mut holdout_views = Vec::new();
        let mut holdout_gt = Vec::new();
        for k in 0..6 {
            let az = ((k as f32 + 0.5) / 6.0) * std::f32::consts::TAU;
            let elev = 0.12 + 0.28 * ((k % 3) as f32 / 2.0);
            let dist = 1.02;
            let (cam_pos, x_axis, y_axis, z_axis, _, cam) = make_cam_pose(az, elev, dist);
            holdout_gt.push(render_gt(cam_pos, x_axis, y_axis, z_axis));
            holdout_views.push((cam, w, h));
        }

        // Dense surface init.ply (similar to MVS + Depth Anything init on real phone scans)
        let mut init_pts: Vec<([f32; 3], [u8; 3])> = Vec::new();
        for s in &spheres {
            for k in 0..220 {
                let theta = (k as f32) * 2.39996;
                let z = 1.0 - 2.0 * ((k as f32 + 0.5) / 220.0);
                let r = (1.0 - z * z).max(0.0).sqrt();
                let p = s.c + Vec3::new(r * theta.cos(), r * theta.sin(), z) * s.r;
                init_pts.push(([p.x, -p.y, -p.z], [s.base[0] as u8, s.base[1] as u8, s.base[2] as u8]));
            }
        }
        for b in &boxes {
            let steps = 10;
            for iu in 0..steps {
                for iv in 0..steps {
                    let fu = (iu as f32 + 0.5) / steps as f32;
                    let fv = (iv as f32 + 0.5) / steps as f32;
                    let rgb = [b.base[0] as u8, b.base[1] as u8, b.base[2] as u8];
                    let x = b.min.x + fu * (b.max.x - b.min.x);
                    let y = b.min.y + fv * (b.max.y - b.min.y);
                    let z = b.min.z + fv * (b.max.z - b.min.z);
                    init_pts.push(([x, -b.max.y, -z], rgb));
                    init_pts.push(([x, -y, -b.max.z], rgb));
                    init_pts.push(([x, -y, -b.min.z], rgb));
                }
            }
        }
        {
            let mut f = std::fs::File::create(ds_dir.join("init.ply")).unwrap();
            write!(
                f,
                "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
                init_pts.len()
            )
            .unwrap();
            for (p, rgb) in &init_pts {
                f.write_all(&p[0].to_le_bytes()).unwrap();
                f.write_all(&p[1].to_le_bytes()).unwrap();
                f.write_all(&p[2].to_le_bytes()).unwrap();
                f.write_all(rgb).unwrap();
            }
        }
        let transforms = serde_json::json!({
            "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "w": w, "h": h,
            "camera_model": "PERSPECTIVE",
            "ply_file_path": "init.ply",
            "frames": frames_json,
        });
        std::fs::write(ds_dir.join("transforms.json"), transforms.to_string()).unwrap();

        SynthBenchScene {
            name: "Object360",
            scan_mode: super::sfm::ScanMode::Object,
            _dir: dir,
            ds_dir,
            holdout_views,
            holdout_gt,
            max_splats: 22_000,
            crop: Some(SphereCrop { center: [0.0, 0.0, 0.0], radius: 0.9 }),
        }
    }

    fn build_space_bench_scene() -> SynthBenchScene {
        use brush_render::camera::Camera;
        use brush_render::kernels::camera_model::CameraModel;
        use glam::{Mat3, Mat4, Quat, Vec3};
        use image::RgbImage;
        use std::io::Write;

        let dir = tempfile::tempdir().unwrap();
        let ds_dir = dir.path().join("space_ds");
        let img_dir = ds_dir.join("images");
        std::fs::create_dir_all(&img_dir).unwrap();

        struct RoomBox {
            min: Vec3,
            max: Vec3,
            base: [f32; 3],
            spec: f32,
            seed: u32,
        }
        // Interior room: floor, back/left/right walls, ceiling, central table, glossy artwork & cabinet
        let boxes = [
            // Floor
            RoomBox { min: Vec3::new(-2.0, -1.05, -2.0), max: Vec3::new(2.0, -0.95, 2.0), base: [155.0, 132.0, 108.0], spec: 0.45, seed: 11 },
            // Ceiling
            RoomBox { min: Vec3::new(-2.0, 1.25, -2.0), max: Vec3::new(2.0, 1.35, 2.0), base: [218.0, 220.0, 225.0], spec: 0.05, seed: 17 },
            // Back wall (-Z)
            RoomBox { min: Vec3::new(-2.0, -0.95, -2.05), max: Vec3::new(2.0, 1.25, -1.95), base: [192.0, 198.0, 206.0], spec: 0.12, seed: 23 },
            // Left wall (-X)
            RoomBox { min: Vec3::new(-2.05, -0.95, -2.0), max: Vec3::new(-1.95, 1.25, 2.0), base: [188.0, 174.0, 162.0], spec: 0.12, seed: 29 },
            // Right wall (+X)
            RoomBox { min: Vec3::new(1.95, -0.95, -2.0), max: Vec3::new(2.05, 1.25, 2.0), base: [165.0, 185.0, 192.0], spec: 0.12, seed: 37 },
            // Glossy center coffee table
            RoomBox { min: Vec3::new(-0.48, -0.95, -0.65), max: Vec3::new(0.48, -0.45, 0.15), base: [135.0, 82.0, 52.0], spec: 0.78, seed: 43 },
            // Colorful sofa / cabinet near back wall
            RoomBox { min: Vec3::new(-1.15, -0.95, -1.85), max: Vec3::new(1.05, -0.10, -1.25), base: [52.0, 118.0, 168.0], spec: 0.20, seed: 59 },
            // Framed painting on back wall
            RoomBox { min: Vec3::new(-0.65, 0.05, -1.95), max: Vec3::new(0.65, 0.85, -1.88), base: [222.0, 96.0, 64.0], spec: 0.65, seed: 79 },
            // Side bookshelf on left wall
            RoomBox { min: Vec3::new(-1.95, -0.95, -0.85), max: Vec3::new(-1.40, 0.65, 0.45), base: [115.0, 155.0, 88.0], spec: 0.30, seed: 97 },
            // Accent lamp pillar on right
            RoomBox { min: Vec3::new(1.25, -0.95, -1.45), max: Vec3::new(1.75, 0.35, -0.85), base: [228.0, 190.0, 72.0], spec: 0.70, seed: 113 },
        ];

        let light_pos = Vec3::new(0.0, 1.15, -0.35);

        let trace_pixel = |cam_pos: Vec3, dir: Vec3| -> [u8; 3] {
            let mut best_t = f32::INFINITY;
            let mut hit_p = Vec3::ZERO;
            let mut hit_n = Vec3::Y;
            let mut uv = (0.0f32, 0.0f32);
            let mut base = [30.0f32, 34.0, 42.0];
            let mut spec = 0.0f32;
            let mut seed = 0u32;
            let mut hit_any = false;

            for b in &boxes {
                let inv_d = Vec3::new(1.0 / dir.x, 1.0 / dir.y, 1.0 / dir.z);
                let t0s = (b.min - cam_pos) * inv_d;
                let t1s = (b.max - cam_pos) * inv_d;
                let ts = t0s.min(t1s);
                let tb = t0s.max(t1s);
                let tmin = ts.x.max(ts.y).max(ts.z);
                let tmax = tb.x.min(tb.y).min(tb.z);
                if tmax > tmin.max(0.05) && tmin > 0.05 && tmin < best_t {
                    best_t = tmin;
                    hit_p = cam_pos + dir * tmin;
                    let eps = 2e-3;
                    let (u, v, nrm) = if (hit_p.x - b.min.x).abs() < eps {
                        (hit_p.z, hit_p.y, Vec3::NEG_X)
                    } else if (hit_p.x - b.max.x).abs() < eps {
                        (hit_p.z, hit_p.y, Vec3::X)
                    } else if (hit_p.y - b.min.y).abs() < eps {
                        (hit_p.x, hit_p.z, Vec3::NEG_Y)
                    } else if (hit_p.y - b.max.y).abs() < eps {
                        (hit_p.x, hit_p.z, Vec3::Y)
                    } else if (hit_p.z - b.min.z).abs() < eps {
                        (hit_p.x, hit_p.y, Vec3::NEG_Z)
                    } else {
                        (hit_p.x, hit_p.y, Vec3::Z)
                    };
                    hit_n = nrm;
                    uv = (u, v);
                    base = b.base;
                    spec = b.spec;
                    seed = b.seed;
                    hit_any = true;
                }
            }
            if !hit_any {
                return [30, 34, 42];
            }
            let su = uv.0 * 4.5 + seed as f32 * 0.25;
            let sv = uv.1 * 4.5 + seed as f32 * 0.61;
            let tile = 0.78 + 0.14 * ((su.floor() as i32 + sv.floor() as i32) & 1) as f32
                + 0.08 * (su * 3.1).sin() * (sv * 2.9).cos();
            let to_l = (light_pos - hit_p).normalize();
            let dist_l = (light_pos - hit_p).length().max(0.4);
            let atten = (2.8 / (1.0 + 0.28 * dist_l * dist_l)).min(1.2);
            let diff = hit_n.dot(to_l).max(0.0) * atten;
            let h_vec = (to_l - dir).normalize();
            let sp = hit_n.dot(h_vec).max(0.0).powf(18.0) * spec * atten * 190.0;
            let shade = 0.30 + 0.70 * diff;
            [
                (base[0] * tile * shade + sp).clamp(0.0, 255.0) as u8,
                (base[1] * tile * shade + sp).clamp(0.0, 255.0) as u8,
                (base[2] * tile * shade + sp).clamp(0.0, 255.0) as u8,
            ]
        };

        let w = 256u32;
        let h = 192u32;
        let fx = 185.0f32;
        let fy = 185.0f32;
        let cx = w as f32 * 0.5;
        let cy = h as f32 * 0.5;
        let fov_x = 2.0 * ((w as f64 * 0.5) / fx as f64).atan();
        let fov_y = 2.0 * ((h as f64 * 0.5) / fy as f64).atan();

        let make_room_cam = |cam_pos: Vec3, look_at: Vec3| -> (Vec3, Vec3, Vec3, Vec3, [[f32; 4]; 4], Camera) {
            let z_axis = (cam_pos - look_at).normalize();
            let x_axis = Vec3::Y.cross(z_axis).normalize();
            let y_axis = z_axis.cross(x_axis).normalize();
            let m = Mat4::from_cols(
                x_axis.extend(0.0),
                y_axis.extend(0.0),
                z_axis.extend(0.0),
                cam_pos.extend(1.0),
            );
            let cols = m.to_cols_array();
            let row_major = [
                [cols[0], cols[4], cols[8], cols[12]],
                [-cols[1], -cols[5], -cols[9], -cols[13]],
                [-cols[2], -cols[6], -cols[10], -cols[14]],
                [0.0, 0.0, 0.0, 1.0],
            ];
            let p_pos = Vec3::new(cam_pos.x, -cam_pos.y, -cam_pos.z);
            let p_right = Vec3::new(x_axis.x, -x_axis.y, -x_axis.z).normalize();
            let p_down = Vec3::new(-y_axis.x, y_axis.y, y_axis.z).normalize();
            let p_fwd = Vec3::new(-z_axis.x, z_axis.y, z_axis.z).normalize();
            let rot = Quat::from_mat3(&Mat3::from_cols(p_right, p_down, p_fwd));
            let cam = Camera::new(p_pos, rot, fov_x, fov_y, glam::vec2(0.5, 0.5), CameraModel::Pinhole);
            (cam_pos, x_axis, y_axis, z_axis, row_major, cam)
        };

        let render_gt = |cam_pos: Vec3, x_axis: Vec3, y_axis: Vec3, z_axis: Vec3| -> Vec<u8> {
            let mut rgb = vec![0u8; (w * h * 3) as usize];
            for py in 0..h {
                for px in 0..w {
                    let dx = (px as f32 + 0.5 - cx) / fx;
                    let dy = -(py as f32 + 0.5 - cy) / fy;
                    let dir = (x_axis * dx + y_axis * dy - z_axis).normalize();
                    let col = trace_pixel(cam_pos, dir);
                    let idx = ((py * w + px) * 3) as usize;
                    rgb[idx] = col[0];
                    rgb[idx + 1] = col[1];
                    rgb[idx + 2] = col[2];
                }
            }
            rgb
        };

        // 22 interior walkthrough training views sweeping across the room
        let mut frames_json = Vec::new();
        for i in 0..22 {
            let t = i as f32 / 21.0;
            let px = -1.15 + 2.30 * t;
            let py = 0.05 + 0.22 * (t * std::f32::consts::TAU).sin();
            let pz = 1.15 - 0.55 * (t * std::f32::consts::PI).sin();
            let look = Vec3::new(px * 0.32, -0.25 + 0.15 * (t * 4.0).cos(), -1.55);
            let (cam_pos, x_axis, y_axis, z_axis, row_major, _) = make_room_cam(Vec3::new(px, py, pz), look);
            let rgb = render_gt(cam_pos, x_axis, y_axis, z_axis);
            let img = RgbImage::from_raw(w, h, rgb).unwrap();
            let fname = format!("room_{i:04}.png");
            img.save(img_dir.join(&fname)).unwrap();
            frames_json.push(serde_json::json!({
                "file_path": format!("./images/{fname}"),
                "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "w": w, "h": h,
                "transform_matrix": row_major,
            }));
        }

        // 6 UNSEEN holdout viewpoints inside the room
        let mut holdout_views = Vec::new();
        let mut holdout_gt = Vec::new();
        let holdout_poses = [
            (Vec3::new(-0.95, 0.22, 0.88), Vec3::new(-0.30, -0.20, -1.55)),
            (Vec3::new(-0.42, -0.08, 0.65), Vec3::new(0.05, -0.35, -1.50)),
            (Vec3::new(0.05, 0.30, 0.92), Vec3::new(-0.15, -0.15, -1.65)),
            (Vec3::new(0.55, 0.12, 0.72), Vec3::new(0.20, -0.30, -1.55)),
            (Vec3::new(0.95, -0.05, 0.95), Vec3::new(0.35, -0.15, -1.50)),
            (Vec3::new(-0.15, 0.15, 0.45), Vec3::new(0.0, -0.25, -1.75)),
        ];
        for (pos, look) in holdout_poses {
            let (cam_pos, x_axis, y_axis, z_axis, _, cam) = make_room_cam(pos, look);
            holdout_gt.push(render_gt(cam_pos, x_axis, y_axis, z_axis));
            holdout_views.push((cam, w, h));
        }

        // Sparse-to-medium room surface init.ply
        let mut init_pts: Vec<([f32; 3], [u8; 3])> = Vec::new();
        for b in &boxes {
            let steps = 11;
            let rgb = [b.base[0] as u8, b.base[1] as u8, b.base[2] as u8];
            for iu in 0..steps {
                for iv in 0..steps {
                    let fu = (iu as f32 + 0.5) / steps as f32;
                    let fv = (iv as f32 + 0.5) / steps as f32;
                    let x = b.min.x + fu * (b.max.x - b.min.x);
                    let y = b.min.y + fv * (b.max.y - b.min.y);
                    let z = b.min.z + fv * (b.max.z - b.min.z);
                    init_pts.push(([x, -b.max.y, -z], rgb));
                    init_pts.push(([x, -y, -b.max.z], rgb));
                    init_pts.push(([b.min.x, -y, -z], rgb));
                    init_pts.push(([b.max.x, -y, -z], rgb));
                }
            }
        }
        {
            let mut f = std::fs::File::create(ds_dir.join("init.ply")).unwrap();
            write!(
                f,
                "ply\nformat binary_little_endian 1.0\nelement vertex {}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
                init_pts.len()
            )
            .unwrap();
            for (p, rgb) in &init_pts {
                f.write_all(&p[0].to_le_bytes()).unwrap();
                f.write_all(&p[1].to_le_bytes()).unwrap();
                f.write_all(&p[2].to_le_bytes()).unwrap();
                f.write_all(rgb).unwrap();
            }
        }
        let transforms = serde_json::json!({
            "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy, "w": w, "h": h,
            "camera_model": "PERSPECTIVE",
            "ply_file_path": "init.ply",
            "frames": frames_json,
        });
        std::fs::write(ds_dir.join("transforms.json"), transforms.to_string()).unwrap();

        SynthBenchScene {
            name: "SpaceRoom",
            scan_mode: super::sfm::ScanMode::Space,
            _dir: dir,
            ds_dir,
            holdout_views,
            holdout_gt,
            max_splats: 26_000,
            crop: None,
        }
    }

    #[test]
    fn sog_v3_roundtrip_preserves_sh1_and_covariance() {
        use super::sog::{decode_sog_v3, read_sog_zip_entries};
        use glam::{Mat3, Quat, Vec3};

        let n = 1024usize;
        let mut positions = Vec::with_capacity(n * 3);
        let mut rotations = Vec::with_capacity(n * 4);
        let mut log_scales = Vec::with_capacity(n * 3);
        let mut opacities = Vec::with_capacity(n);
        let mut sh0 = Vec::with_capacity(n * 3);
        let mut sh_rest = Vec::with_capacity(n * 9);

        for i in 0..n {
            let t = i as f32 * 0.137;
            positions.extend_from_slice(&[(t * 0.7).sin() * 1.2, (t * 0.4).cos() * 0.8, (t * 0.3).sin() * 1.5]);
            let q = Quat::from_euler(glam::EulerRot::XYZ, t * 0.5, t * 0.8, t * 0.3).normalize();
            rotations.extend_from_slice(&[q.w, q.x, q.y, q.z]);
            log_scales.extend_from_slice(&[-4.2 + 0.5 * t.sin(), -3.6 + 0.4 * t.cos(), -2.9 + 0.3 * (t * 0.5).sin()]);
            opacities.push((0.15 + 0.80 * (t * 0.25).sin().abs()).clamp(0.05, 0.99));
            sh0.extend_from_slice(&[t.sin() * 1.1, t.cos() * 0.9, (t * 0.5).sin() * 0.8]);
            for k in 0..9 {
                sh_rest.push(((i as f32 * 0.19 + k as f32 * 0.7).sin()) * 0.18);
            }
        }

        let cloud = SogCloud {
            positions,
            rotations,
            log_scales,
            opacities,
            sh0,
            sh_bands: 1,
            sh_rest,
            confidences: vec![1.0; n],
        };

        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("roundtrip_sh1.sog");
        let rep = write_sog_v3(&cloud, &out, None, 0.02).unwrap();
        assert_eq!(rep.splat_count, n);
        assert_eq!(rep.sh_bands, 1);

        let entries = read_sog_zip_entries(&out).unwrap();
        for required in [
            "meta.json",
            "means_l.webp",
            "means_u.webp",
            "quats.webp",
            "scales.webp",
            "sh0.webp",
            "shN_centroids.webp",
            "shN_labels.webp",
        ] {
            assert!(entries.contains_key(required), "missing entry {required}");
        }

        let decoded = decode_sog_v3(&out).unwrap();
        assert_eq!(decoded.len(), n);
        assert_eq!(decoded.sh_bands, 1);
        assert_eq!(decoded.sh_rest.len(), n * 9);

        // Verify covariance matrix trace & Frobenius norm distribution matches closely despite
        // PRAS 24-fold octahedral rotation+scale re-indexing and Hilbert reordering!
        let cov_trace_sum = |c: &SogCloud| -> f64 {
            (0..c.len())
                .map(|i| {
                    let q = Quat::from_xyzw(
                        c.rotations[i * 4 + 1],
                        c.rotations[i * 4 + 2],
                        c.rotations[i * 4 + 3],
                        c.rotations[i * 4],
                    )
                    .normalize();
                    let s = Vec3::new(
                        c.log_scales[i * 3].exp(),
                        c.log_scales[i * 3 + 1].exp(),
                        c.log_scales[i * 3 + 2].exp(),
                    );
                    let r = Mat3::from_quat(q);
                    let cov = r * Mat3::from_diagonal(s * s) * r.transpose();
                    (cov.x_axis.x + cov.y_axis.y + cov.z_axis.z) as f64
                })
                .sum()
        };
        let t_orig = cov_trace_sum(&cloud);
        let t_dec = cov_trace_sum(&decoded);
        let rel_err = (t_dec - t_orig).abs() / t_orig.max(1e-6);
        assert!(
            rel_err < 0.015,
            "covariance trace mismatch after SOG v3 roundtrip: orig={t_orig:.5}, dec={t_dec:.5}, rel={rel_err:.4}"
        );
    }

    #[test]
    #[ignore]
    fn holdout_quality_benchmark_object_and_space() {
        use super::sog::decode_sog_v3;
        use super::trainer::{TrainRequest, run_train_and_pack};

        let scenes = [build_object_bench_scene(), build_space_bench_scene()];
        let work_dir = tempfile::tempdir().unwrap();

        for scene in &scenes {
            let raw_cache = work_dir.path().join(format!("{}_raw.sogcache", scene.name));
            let out_sog = work_dir.path().join(format!("{}_out.sog", scene.name));
            let req = TrainRequest {
                dataset_dir: scene.ds_dir.to_string_lossy().into_owned(),
                output_sog_path: out_sog.to_string_lossy().into_owned(),
                raw_cache_path: raw_cache.to_string_lossy().into_owned(),
                total_train_steps: 600,
                max_resolution: 256,
                max_splats: scene.max_splats,
                sh_degree: 1,
                refine_every: 100,
                crop: scene.crop,
                min_opacity: 0.02,
                min_confidence: 0.0,
                progressive: true,
                live_preview: false,
                run_sfm: false,
                scan_mode: scene.scan_mode,
            };
            let outcome = run_train_and_pack(req, |_| {});
            assert!(outcome.ok, "train {} failed: {:?}", scene.name, outcome.error);
            let rep = outcome.report.unwrap();
            let raw_cloud = SogCloud::load_binary_cache(&raw_cache).unwrap();
            let filtered = raw_cloud.filtered_with_confidence(scene.crop, 0.02, 0.0);
            let raw_renders = super::trainer::render_sog_cloud_views_rgb(&filtered, &scene.holdout_views).unwrap();
            let (raw_psnr, _, _) = eval_cloud_holdout(&filtered, scene);

            let decoded = decode_sog_v3(&out_sog).unwrap();
            let dec_renders = super::trainer::render_sog_cloud_views_rgb(&decoded, &scene.holdout_views).unwrap();
            let (sog_psnr, ssim, edge) = eval_cloud_holdout(&decoded, scene);
            let codec_psnr: f64 = dec_renders
                .iter()
                .zip(raw_renders.iter())
                .enumerate()
                .map(|(i, (d, r))| {
                    let (_, vw, vh) = scene.holdout_views[i];
                    compute_psnr_ssim_edge(d, r, vw, vh).0
                })
                .sum::<f64>()
                / dec_renders.len().max(1) as f64;

            println!(
                "FINAL BENCH {:<10} | Raw={raw_psnr:.3} dB | Sog={sog_psnr:.3} dB | Codec={codec_psnr:.2} dB | SSIM={ssim:.4} | Edge={edge:.3} dB | raw_n={} filt_n={} | {:.1} KB | train={}ms enc={}ms",
                scene.name,
                raw_cloud.len(),
                rep.splat_count,
                rep.file_size_bytes as f64 / 1024.0,
                outcome.total_ms,
                rep.encode_ms
            );
            assert!(codec_psnr > 42.0, "codec fidelity regressed: {codec_psnr:.2} dB");
        }
        for scene in &scenes {
            let out_sog = work_dir.path().join(format!("{}_out.sog", scene.name));
            let decoded = decode_sog_v3(&out_sog).unwrap();
            let (sog_psnr, _, _) = eval_cloud_holdout(&decoded, scene);
            match scene.scan_mode {
                super::sfm::ScanMode::Object => assert!(sog_psnr > 24.8, "Object PSNR regressed: {sog_psnr:.3}"),
                super::sfm::ScanMode::Space => assert!(sog_psnr > 26.2, "Space PSNR regressed: {sog_psnr:.3}"),
            }
        }
    }

    #[test]
    #[ignore]
    fn noisy_handheld_poses_and_exposure_refinement_improves_holdout_psnr() {
        use brush_dataset::{config::LoadDatasetConfig, load_dataset};
        use brush_render::gaussian_splats::SplatRenderMode;
        use brush_train::{
            config::TrainConfig,
            to_init_splats,
            train::{BOUND_PERCENTILE, SplatTrainer, get_splat_bounds},
        };
        use brush_vfs::BrushVfs;
        use burn::module::Module;
        use burn::tensor::{Int, Tensor, TensorData};
        use glam::{Mat4, Quat, Vec3};
        use std::sync::Arc;

        let scene = build_object_bench_scene();

        // Read clean training transforms.json & inject realistic zero-mean handheld pose jitter
        // (~0.62 deg rotation + ~2.1 cm translation) and per-frame CameraX auto-exposure/WB drift!
        let tj_path = scene.ds_dir.join("transforms.json");
        let mut tj: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&tj_path).unwrap()).unwrap();
        let frames = tj["frames"].as_array_mut().unwrap();
        let m = frames.len();
        assert!(m >= 8);

        let mut rot_jitters: Vec<Vec3> = (0..m)
            .map(|i| {
                let fi = i as f32;
                Vec3::new(
                    0.0085 * (fi * 1.73 + 0.4).sin(),
                    0.0095 * (fi * 2.31 + 1.1).cos(),
                    0.0065 * (fi * 3.07 + 2.0).sin(),
                )
            })
            .collect();
        let mut pos_jitters: Vec<Vec3> = (0..m)
            .map(|i| {
                let fi = i as f32;
                Vec3::new(
                    0.018 * (fi * 2.11 + 0.7).cos(),
                    0.015 * (fi * 1.49 + 1.9).sin(),
                    0.018 * (fi * 2.77 + 0.2).sin(),
                )
            })
            .collect();
        let mean_r = rot_jitters.iter().copied().sum::<Vec3>() / (m as f32);
        let mean_p = pos_jitters.iter().copied().sum::<Vec3>() / (m as f32);
        for k in 0..m {
            rot_jitters[k] -= mean_r;
            pos_jitters[k] -= mean_p;
        }

        let mut log_gains: Vec<[f32; 3]> = (0..m)
            .map(|i| {
                let fi = i as f32;
                let lum = 0.14 * (fi * 1.91).sin();
                [
                    lum + 0.05 * (fi * 2.63).cos(),
                    lum - 0.01 * (fi * 1.37).sin(),
                    lum - 0.05 * (fi * 2.63).cos(),
                ]
            })
            .collect();
        let mut biases: Vec<[f32; 3]> = (0..m)
            .map(|i| {
                let fi = i as f32;
                let b = 0.024 * (fi * 2.17 + 0.8).cos();
                [b, b * 0.9, b * 1.1]
            })
            .collect();
        for c in 0..3 {
            let mg: f32 = log_gains.iter().map(|g| g[c]).sum::<f32>() / (m as f32);
            let mb: f32 = biases.iter().map(|b| b[c]).sum::<f32>() / (m as f32);
            for k in 0..m {
                log_gains[k][c] -= mg;
                biases[k][c] -= mb;
            }
        }

        // Apply pose jitter to OpenGL c2w matrices & photometric drift to saved PNG images
        let mut gt_brush_positions = Vec::with_capacity(m);
        let mut gt_brush_rotations = Vec::with_capacity(m);

        for (k, frame) in frames.iter_mut().enumerate() {
            let rows = frame["transform_matrix"].as_array().unwrap();
            let mut flat = [0.0f32; 16];
            for r in 0..4 {
                for c in 0..4 {
                    flat[r * 4 + c] = rows[r][c].as_f64().unwrap() as f32;
                }
            }
            let c2w_gl = Mat4::from_cols_slice(&flat).transpose();
            let mut c2w_brush = c2w_gl;
            c2w_brush.y_axis *= -1.0;
            c2w_brush.z_axis *= -1.0;
            let (_, rot_gt, pos_gt) = c2w_brush.to_scale_rotation_translation();
            gt_brush_positions.push(pos_gt);
            gt_brush_rotations.push(rot_gt.normalize());

            let noisy_pos = pos_gt + pos_jitters[k];
            let noisy_rot = (Quat::from_scaled_axis(rot_jitters[k]) * rot_gt).normalize();
            let mut noisy_gl = Mat4::from_rotation_translation(noisy_rot, noisy_pos);
            noisy_gl.y_axis *= -1.0;
            noisy_gl.z_axis *= -1.0;
            let cols = noisy_gl.to_cols_array();
            frame["transform_matrix"] = serde_json::json!([
                [cols[0], cols[4], cols[8], cols[12]],
                [cols[1], cols[5], cols[9], cols[13]],
                [cols[2], cols[6], cols[10], cols[14]],
                [0.0, 0.0, 0.0, 1.0],
            ]);

            let rel_fp = frame["file_path"].as_str().unwrap();
            let img_path = scene.ds_dir.join(rel_fp);
            let mut img = image::open(&img_path).unwrap().to_rgb8();
            let g = [
                log_gains[k][0].exp(),
                log_gains[k][1].exp(),
                log_gains[k][2].exp(),
            ];
            let b = biases[k];
            for px in img.pixels_mut() {
                for c in 0..3 {
                    let v = (px.0[c] as f32 / 255.0) * g[c] + b[c];
                    px.0[c] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
            img.save(&img_path).unwrap();
        }
        std::fs::write(&tj_path, tj.to_string()).unwrap();

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        let run_variant = |enable_refine: bool| -> (f64, f64, f64, f32, f32) {
            let (filtered, mean_rot_deg, mean_pos_err) = {
                let _gpu_guard = super::trainer::GPU_LOCK
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                rt.block_on(async {
                    let device = super::trainer::DEVICE
                        .get_or_init(super::trainer::burn_init_setup)
                        .await
                        .clone();
                    let inner_dev = device.clone().inner();
                    let load_cfg = LoadDatasetConfig {
                        max_frames: None,
                        max_resolution: 256,
                        eval_split_every: None,
                        subsample_frames: None,
                        subsample_points: None,
                        alpha_mode: None,
                        invert_masks: false,
                        units_per_meter: 1.0,
                        max_scene_batch_cache_size: 512 * 1024 * 1024,
                    };
                    let vfs = Arc::new(BrushVfs::from_path(&scene.ds_dir).await.unwrap());
                    let loaded = load_dataset(vfs, &load_cfg).await.unwrap();
                    let mut cams = Vec::new();
                    let mut gpu_imgs = Vec::new();
                    for v in loaded.dataset.train.views.iter() {
                        let rgb = v.image.load().await.unwrap().to_rgb8();
                        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
                        let packed: Vec<i32> = rgb
                            .chunks_exact(3)
                            .map(|p| {
                                (p[0] as u32
                                    | ((p[1] as u32) << 8)
                                    | ((p[2] as u32) << 16)
                                    | (255u32 << 24)) as i32
                            })
                            .collect();
                        let gt: Tensor<2, Int> =
                            Tensor::from_data(TensorData::new(packed, [h, w]), &inner_dev);
                        cams.push(v.camera);
                        gpu_imgs.push(gt);
                    }

                    let init_data = loaded.init_splat.unwrap().data;
                    let mut splats = to_init_splats(init_data, SplatRenderMode::Default, &device)
                        .with_sh_degree(1);

                    let total_iters = 520u32;
                    let mut tcfg = TrainConfig::default();
                    tcfg.total_train_iters = total_iters;
                    tcfg.max_splats = scene.max_splats;
                    tcfg.refine_every = 90;
                    tcfg.growth_stop_iter = 410;
                    tcfg.growth_select_fraction = 0.50;
                    tcfg.split_at_screen_size = 0.028;
                    tcfg.growth_grad_threshold = 0.00085;
                    tcfg.lr_mean *= 1.30;
                    tcfg.lr_mean_end *= 5.5;
                    tcfg.lr_coeffs_dc *= 1.45;
                    tcfg.lr_scale *= 1.35;
                    tcfg.lr_coeffs_sh_scale = 2.5;
                    tcfg.needle_reg_weight = 0.050;
                    tcfg.flat_reg_weight = 0.015;
                    tcfg.ssim_weight = 0.20;
                    tcfg.ssim_every = 1;
                    tcfg.mean_noise_weight = 0.0;
                    tcfg.refine_poses = enable_refine;
                    tcfg.refine_exposure = enable_refine;

                    let bounds = get_splat_bounds(splats.clone(), BOUND_PERCENTILE).await;
                    let mut trainer = SplatTrainer::new_seeded(&tcfg, &device, bounds, 42);
                    trainer.init_view_refinement(&cams);

                    for step in 0..total_iters {
                        let vi = (step as usize) % cams.len();
                        let (next_sp, _) = trainer
                            .step_gpu_view(
                                Some(vi),
                                gpu_imgs[vi].clone(),
                                false,
                                brush_render::AlphaMode::default(),
                                cams[vi],
                                splats.train(),
                            )
                            .await;
                        splats = next_sp.valid();
                        if step > 0 && step.is_multiple_of(tcfg.refine_every) && step <= 410 {
                            let (ref_sp, _) = trainer.refine(step, splats).await;
                            splats = ref_sp;
                        }
                    }

                    let final_cams = trainer.finish_view_refinement().await.unwrap_or(cams);
                    let mut mean_rot_deg = 0.0f32;
                    let mut mean_pos_err = 0.0f32;
                    for i in 0..m {
                        let dq =
                            (final_cams[i].rotation.conjugate() * gt_brush_rotations[i]).normalize();
                        let ang = 2.0 * dq.xyz().length().min(1.0).asin();
                        mean_rot_deg += ang.to_degrees();
                        mean_pos_err += final_cams[i].position.distance(gt_brush_positions[i]);
                    }
                    mean_rot_deg /= m as f32;
                    mean_pos_err /= m as f32;

                    let cloud = super::trainer::extract_cloud_from_gpu(splats).await.unwrap();
                    let filtered = cloud.filtered_with_confidence(scene.crop, 0.02, 0.0);
                    device.memory_cleanup();
                    (filtered, mean_rot_deg, mean_pos_err)
                })
            };
            let (psnr, ssim, edge) = eval_cloud_holdout(&filtered, &scene);
            (psnr, ssim, edge, mean_rot_deg, mean_pos_err)
        };

        let (psnr_no, ssim_no, edge_no, rot_no, pos_no) = run_variant(false);
        let (psnr_yes, ssim_yes, edge_yes, rot_yes, pos_yes) = run_variant(true);

        println!(
            "NOISY HANDHELD BENCH:\n  Frozen Poses/Exp : PSNR={psnr_no:.3} dB | SSIM={ssim_no:.4} | Edge={edge_no:.3} dB | rot_err={rot_no:.3}° | pos_err={pos_no:.4}\n  Joint Refinement : PSNR={psnr_yes:.3} dB | SSIM={ssim_yes:.4} | Edge={edge_yes:.3} dB | rot_err={rot_yes:.3}° | pos_err={pos_yes:.4}"
        );
        assert!(
            rot_yes < rot_no * 0.75,
            "expected camera rotation error to drop by >25%: before={rot_no:.3}° -> after={rot_yes:.3}°"
        );
        assert!(
            pos_yes < pos_no * 0.82,
            "expected camera position error to drop: before={pos_no:.4} -> after={pos_yes:.4}"
        );
        assert!(
            psnr_yes > psnr_no + 0.65,
            "expected >= +0.65 dB holdout PSNR improvement on noisy handheld capture: {psnr_no:.3} -> {psnr_yes:.3}"
        );
        assert!(
            edge_yes > edge_no + 0.45,
            "expected sharper edges (+0.45 dB Edge-PSNR) on noisy handheld capture: {edge_no:.3} -> {edge_yes:.3}"
        );
    }
}
