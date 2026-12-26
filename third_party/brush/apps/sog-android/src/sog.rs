use anyhow::{Context, Result, bail};
use glam::{Mat3, Quat, Vec3};
use image::ExtendedColorType;
use image::codecs::webp::WebPEncoder;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::OnceLock;

const CACHE_MAGIC_V1: &[u8; 8] = b"SOGC0001";
const CACHE_MAGIC_V2: &[u8; 8] = b"SOGC0002";

/// Camera pose and intrinsics for occlusion-aware multi-view 3D Fisher confidence scoring.
#[derive(Debug, Clone, Copy)]
pub struct ConfidenceView {
    pub pos: [f32; 3],
    /// Row-major world-to-camera rotation matrix R_cw (`q = R_cw * (p - pos)`).
    pub r_cw: [[f32; 3]; 3],
    pub tan_half_fov_x: f32,
    pub tan_half_fov_y: f32,
    pub center_uv: [f32; 2],
}

/// Spherical crop region in world coordinates (meters).
#[derive(Debug, Clone, Copy, Serialize, serde::Deserialize)]
pub struct SphereCrop {
    pub center: [f32; 3],
    pub radius: f32,
}

/// Raw Gaussian cloud ready to be filtered and packed into PlayCanvas SOG v3.
pub struct SogCloud {
    /// Interleaved [x, y, z, ...] in PLY world space (Y-down).
    pub positions: Vec<f32>,
    /// Interleaved [w, x, y, z, ...].
    pub rotations: Vec<f32>,
    /// Interleaved log-scales [s0, s1, s2, ...].
    pub log_scales: Vec<f32>,
    /// Linear opacity in [0, 1] (already passed through sigmoid).
    pub opacities: Vec<f32>,
    /// Interleaved SH degree 0 DC coefficients [dc0, dc1, dc2, ...].
    pub sh0: Vec<f32>,
    /// Number of higher-order SH bands (0..=3).
    pub sh_bands: u8,
    /// Interleaved per-gaussian channel-major SH rest coefficients:
    /// for each gaussian: [r_0..r_{k-1}, g_0..g_{k-1}, b_0..b_{k-1}] where k = rest_count / 3.
    pub sh_rest: Vec<f32>,
    /// Per-splat reconstruction confidence in [0, 1] (multi-view Fisher + sharpness).
    pub confidences: Vec<f32>,
}

#[inline]
fn sorted_axes3(a: f32, b: f32, c: f32) -> [f32; 3] {
    let mut axes = [a, b, c];
    if axes[0] > axes[1] {
        axes.swap(0, 1);
    }
    if axes[1] > axes[2] {
        axes.swap(1, 2);
    }
    if axes[0] > axes[1] {
        axes.swap(0, 1);
    }
    axes
}

#[inline]
fn voxel_coord(v: f32, inv_cell: f32) -> Option<i32> {
    let c = (v * inv_cell).floor();
    if c.is_finite() && (-1_000_000_000.0..=1_000_000_000.0).contains(&c) {
        Some(c as i32)
    } else {
        None
    }
}

/// Analytical eigenvalues `[lambda_max, lambda_mid, lambda_min]` (all >= 0) of a 3x3 symmetric
/// positive-semidefinite matrix via Cardano's trigonometric formula.
#[inline]
fn sym3_eigenvalues(a00: f64, a01: f64, a02: f64, a11: f64, a12: f64, a22: f64) -> [f64; 3] {
    let trace = a00 + a11 + a22;
    if !trace.is_finite() || trace <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let p1 = a01 * a01 + a02 * a02 + a12 * a12;
    let diag_scale = a00 * a00 + a11 * a11 + a22 * a22;
    if p1 <= 1e-28 * diag_scale.max(1e-30) {
        let mut e = [a00.max(0.0), a11.max(0.0), a22.max(0.0)];
        e.sort_by(|x, y| y.total_cmp(x));
        return e;
    }

    let q = trace / 3.0;
    let d00 = a00 - q;
    let d11 = a11 - q;
    let d22 = a22 - q;
    let p2 = d00 * d00 + d11 * d11 + d22 * d22 + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();
    if !p.is_finite() || p <= 1e-30 {
        let v = q.max(0.0);
        return [v, v, v];
    }

    let inv_p = 1.0 / p;
    let b00 = d00 * inv_p;
    let b11 = d11 * inv_p;
    let b22 = d22 * inv_p;
    let b01 = a01 * inv_p;
    let b02 = a02 * inv_p;
    let b12 = a12 * inv_p;

    let det_b = b00 * (b11 * b22 - b12 * b12)
        - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02);
    let r = (0.5 * det_b).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;

    let eig1 = q + 2.0 * p * phi.cos();
    let eig3 = q + 2.0 * p * (phi + 2.0 * std::f64::consts::FRAC_PI_3).cos();
    let eig2 = trace - eig1 - eig3;

    let mut e = [eig1.max(0.0), eig2.max(0.0), eig3.max(0.0)];
    e.sort_by(|x, y| y.total_cmp(x));
    e
}

/// Synthesize intrinsic per-splat confidence for legacy `SOGC0001` caches using
/// 3D spatial-hash local density, compactness (`exp(s_mid)` vs scene median scale), and opacity.
fn synthesize_intrinsic_confidence(
    positions: &[f32],
    log_scales: &[f32],
    opacities: &[f32],
) -> Vec<f32> {
    let n = opacities.len();
    if n == 0 {
        return Vec::new();
    }
    if positions.len() != n * 3 || log_scales.len() != n * 3 {
        return vec![1.0; n];
    }

    let step = (n / 4096).max(1);
    let mut xs = Vec::with_capacity(n / step + 1);
    let mut ys = Vec::with_capacity(n / step + 1);
    let mut zs = Vec::with_capacity(n / step + 1);
    let mut s_mids = Vec::with_capacity(n / step + 1);

    for i in (0..n).step_by(step) {
        let p0 = positions[i * 3];
        let p1 = positions[i * 3 + 1];
        let p2 = positions[i * 3 + 2];
        let s0 = log_scales[i * 3];
        let s1 = log_scales[i * 3 + 1];
        let s2 = log_scales[i * 3 + 2];
        if p0.is_finite()
            && p1.is_finite()
            && p2.is_finite()
            && s0.is_finite()
            && s1.is_finite()
            && s2.is_finite()
        {
            xs.push(p0);
            ys.push(p1);
            zs.push(p2);
            s_mids.push(sorted_axes3(s0, s1, s2)[1]);
        }
    }

    let med_scale = if s_mids.is_empty() {
        0.02
    } else {
        s_mids.sort_by(|a, b| a.total_cmp(b));
        s_mids[s_mids.len() / 2].exp().clamp(1e-4, 1.0)
    };

    let cell = if xs.len() >= 10 {
        xs.sort_by(|a, b| a.total_cmp(b));
        ys.sort_by(|a, b| a.total_cmp(b));
        zs.sort_by(|a, b| a.total_cmp(b));
        let lo = xs.len() / 10;
        let hi = (xs.len() * 9) / 10;
        let dx = (xs[hi] - xs[lo]).max(0.0);
        let dy = (ys[hi] - ys[lo]).max(0.0);
        let dz = (zs[hi] - zs[lo]).max(0.0);
        let core_diag = (dx * dx + dy * dy + dz * dz).sqrt();
        if core_diag.is_finite() && core_diag > 1e-4 {
            (core_diag * 0.04).clamp(0.02, 0.25)
        } else {
            (med_scale * 6.0).clamp(0.02, 0.25)
        }
    } else {
        (med_scale * 6.0).clamp(0.02, 0.25)
    };

    let inv_cell = 1.0 / cell;
    let mut counts: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(n / 2 + 1);
    for i in 0..n {
        if opacities[i] <= 0.02 || !opacities[i].is_finite() {
            continue;
        }
        if let (Some(ix), Some(iy), Some(iz)) = (
            voxel_coord(positions[i * 3], inv_cell),
            voxel_coord(positions[i * 3 + 1], inv_cell),
            voxel_coord(positions[i * 3 + 2], inv_cell),
        ) {
            *counts.entry((ix, iy, iz)).or_insert(0) += 1;
        }
    }

    let dens_denom = if n < 64 { 2.0_f32 } else { 8.0_f32 };
    (0..n)
        .into_par_iter()
        .map(|i| {
            let p0 = positions[i * 3];
            let p1 = positions[i * 3 + 1];
            let p2 = positions[i * 3 + 2];
            let s0 = log_scales[i * 3];
            let s1 = log_scales[i * 3 + 1];
            let s2 = log_scales[i * 3 + 2];
            let op = opacities[i];
            if !p0.is_finite()
                || !p1.is_finite()
                || !p2.is_finite()
                || !s0.is_finite()
                || !s1.is_finite()
                || !s2.is_finite()
                || !op.is_finite()
                || op <= 0.01
            {
                return 0.0;
            }
            let (Some(ix), Some(iy), Some(iz)) = (
                voxel_coord(p0, inv_cell),
                voxel_coord(p1, inv_cell),
                voxel_coord(p2, inv_cell),
            ) else {
                return 0.0;
            };
            let mut nbr_sum = 0u32;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(&cnt) = counts.get(&(ix + dx, iy + dy, iz + dz)) {
                            nbr_sum += cnt;
                        }
                    }
                }
            }
            let dens_factor = ((nbr_sum as f32) / dens_denom).clamp(0.06, 1.0).sqrt();
            let s_mid = sorted_axes3(s0, s1, s2)[1];
            let ratio = s_mid.exp() / med_scale.max(1e-5);
            let compact_factor = if ratio <= 2.2 {
                1.0
            } else {
                (2.2 / ratio).powf(0.85).clamp(0.06, 1.0)
            };
            let opac_factor = ((op - 0.03) / 0.42).clamp(0.10, 1.0).sqrt();
            (dens_factor * compact_factor * opac_factor).clamp(0.0, 1.0)
        })
        .collect()
}

impl SogCloud {
    pub fn len(&self) -> usize {
        self.positions.len() / 3
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Ultra-fast flat binary save (~10-20x faster than PLY) for <90ms re-filtering in the viewer.
    pub fn save_binary_cache(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("sogcache.tmp");
        {
            let file = File::create(&tmp)?;
            let mut w = BufWriter::with_capacity(256 * 1024, file);
            w.write_all(CACHE_MAGIC_V2)?;
            let n = self.len() as u32;
            w.write_all(&n.to_le_bytes())?;
            w.write_all(&[self.sh_bands, 0, 0, 0])?;
            write_f32_slice(&mut w, &self.positions)?;
            write_f32_slice(&mut w, &self.rotations)?;
            write_f32_slice(&mut w, &self.log_scales)?;
            write_f32_slice(&mut w, &self.opacities)?;
            write_f32_slice(&mut w, &self.sh0)?;
            write_f32_slice(&mut w, &self.sh_rest)?;
            if self.confidences.len() == self.len() {
                write_f32_slice(&mut w, &self.confidences)?;
            } else {
                let default_conf = vec![1.0f32; self.len()];
                write_f32_slice(&mut w, &default_conf)?;
            }
            w.flush()?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Ultra-fast flat binary load (~25x faster than serde_ply).
    pub fn load_binary_cache(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("Failed to open cache {}", path.display()))?;
        let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
        let mut r = BufReader::with_capacity(256 * 1024, file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        let is_v2 = &magic == CACHE_MAGIC_V2;
        let is_v1 = &magic == CACHE_MAGIC_V1;
        if !is_v1 && !is_v2 {
            bail!("Invalid SOG cache magic header");
        }
        let mut hdr = [0u8; 8];
        r.read_exact(&mut hdr)?;
        let n = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
        let sh_bands = hdr[4];
        if sh_bands > 3 {
            bail!("Invalid SOG cache sh_bands={sh_bands}");
        }
        let rest_count = sh_rest_count(sh_bands);
        let floats_per_splat = (14 + rest_count + usize::from(is_v2)) as u64;
        let expected_bytes = 16u64.saturating_add((n as u64).saturating_mul(floats_per_splat).saturating_mul(4));
        if file_len < expected_bytes {
            bail!("Corrupt or truncated SOG cache ({file_len} < {expected_bytes} bytes)");
        }

        let positions = read_f32_vec(&mut r, n * 3)?;
        let rotations = read_f32_vec(&mut r, n * 4)?;
        let log_scales = read_f32_vec(&mut r, n * 3)?;
        let opacities = read_f32_vec(&mut r, n)?;
        let sh0 = read_f32_vec(&mut r, n * 3)?;
        let sh_rest = read_f32_vec(&mut r, n * rest_count)?;
        let confidences = if is_v2 {
            read_f32_vec(&mut r, n)?
        } else {
            synthesize_intrinsic_confidence(&positions, &log_scales, &opacities)
        };

        Ok(Self {
            positions,
            rotations,
            log_scales,
            opacities,
            sh0,
            sh_bands,
            sh_rest,
            confidences,
        })
    }

    /// Compute occlusion-aware multi-view 3D Fisher information + pixel-footprint sharpness confidence.
    pub fn compute_multiview_fisher_confidence(&mut self, views: &[ConfidenceView]) {
        let n = self.len();
        if n == 0 {
            self.confidences.clear();
            return;
        }
        if views.is_empty() {
            self.confidences = vec![1.0; n];
            return;
        }

        // Pass 1 — Coarse Per-View Occlusion Z-Buffers (64 x 48 grid per view)
        const ZW: usize = 64;
        const ZH: usize = 48;
        let z_bufs: Vec<Vec<f32>> = views
            .par_iter()
            .map(|c| {
                let mut zbuf = vec![f32::INFINITY; ZW * ZH];
                let th_x2 = 2.0 * c.tan_half_fov_x.max(1e-4);
                let th_y2 = 2.0 * c.tan_half_fov_y.max(1e-4);
                for i in 0..n {
                    if self.opacities[i] < 0.45 {
                        continue;
                    }
                    let p0 = self.positions[i * 3];
                    let p1 = self.positions[i * 3 + 1];
                    let p2 = self.positions[i * 3 + 2];
                    let s0 = self.log_scales[i * 3];
                    let s1 = self.log_scales[i * 3 + 1];
                    let s2 = self.log_scales[i * 3 + 2];
                    if !p0.is_finite()
                        || !p1.is_finite()
                        || !p2.is_finite()
                        || !s0.is_finite()
                        || !s1.is_finite()
                        || !s2.is_finite()
                    {
                        continue;
                    }
                    let dx = p0 - c.pos[0];
                    let dy = p1 - c.pos[1];
                    let dz = p2 - c.pos[2];
                    let qz = c.r_cw[2][0] * dx + c.r_cw[2][1] * dy + c.r_cw[2][2] * dz;
                    if qz <= 0.05 {
                        continue;
                    }
                    let qx = c.r_cw[0][0] * dx + c.r_cw[0][1] * dy + c.r_cw[0][2] * dz;
                    let qy = c.r_cw[1][0] * dx + c.r_cw[1][1] * dy + c.r_cw[1][2] * dz;
                    let inv_qz = 1.0 / qz;
                    let u = (qx * inv_qz) / th_x2 + c.center_uv[0];
                    let v = (qy * inv_qz) / th_y2 + c.center_uv[1];
                    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                        continue;
                    }
                    let gx = (u * 63.99) as i32;
                    let gy = (v * 47.99) as i32;
                    let s_mid = sorted_axes3(s0, s1, s2)[1];
                    let rad_cells = ((s_mid.exp() * inv_qz) / th_x2 * 64.0)
                        .round()
                        .clamp(0.0, 2.0) as i32;
                    let x0 = (gx - rad_cells).max(0);
                    let x1 = (gx + rad_cells).min((ZW - 1) as i32);
                    let y0 = (gy - rad_cells).max(0);
                    let y1 = (gy + rad_cells).min((ZH - 1) as i32);
                    for yy in y0..=y1 {
                        let row = (yy as usize) * ZW;
                        for xx in x0..=x1 {
                            let cell = &mut zbuf[row + xx as usize];
                            if qz < *cell {
                                *cell = qz;
                            }
                        }
                    }
                }
                zbuf
            })
            .collect();

        // Pass 2 — Parallel Per-Splat 3D Fisher Information + Parallax + Pixel-Footprint Sharpness
        let num_views = views.len();
        let raw: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|i| {
                let p0 = self.positions[i * 3];
                let p1 = self.positions[i * 3 + 1];
                let p2 = self.positions[i * 3 + 2];
                let s0 = self.log_scales[i * 3];
                let s1 = self.log_scales[i * 3 + 1];
                let s2 = self.log_scales[i * 3 + 2];
                let op = self.opacities[i];
                if !p0.is_finite()
                    || !p1.is_finite()
                    || !p2.is_finite()
                    || !s0.is_finite()
                    || !s1.is_finite()
                    || !s2.is_finite()
                    || !op.is_finite()
                    || op <= 0.0
                {
                    return 0.0;
                }
                let s_mid = sorted_axes3(s0, s1, s2)[1];

                let mut vis_weight_sum = 0.0_f32;
                let mut min_px_world = f32::INFINITY;
                let mut f00 = 0.0_f64;
                let mut f01 = 0.0_f64;
                let mut f02 = 0.0_f64;
                let mut f11 = 0.0_f64;
                let mut f12 = 0.0_f64;
                let mut f22 = 0.0_f64;

                for (c_idx, c) in views.iter().enumerate() {
                    let dx = p0 - c.pos[0];
                    let dy = p1 - c.pos[1];
                    let dz = p2 - c.pos[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= 1e-8 {
                        continue;
                    }
                    let qz = c.r_cw[2][0] * dx + c.r_cw[2][1] * dy + c.r_cw[2][2] * dz;
                    if qz <= 0.05 {
                        continue;
                    }
                    let qx = c.r_cw[0][0] * dx + c.r_cw[0][1] * dy + c.r_cw[0][2] * dz;
                    let qy = c.r_cw[1][0] * dx + c.r_cw[1][1] * dy + c.r_cw[1][2] * dz;
                    let th_x = c.tan_half_fov_x.max(1e-4);
                    let th_y = c.tan_half_fov_y.max(1e-4);
                    let inv_qz = 1.0 / qz;
                    let u = (qx * inv_qz) / (2.0 * th_x) + c.center_uv[0];
                    let v = (qy * inv_qz) / (2.0 * th_y) + c.center_uv[1];
                    if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
                        continue;
                    }

                    let border = u.min(1.0 - u).min(v).min(1.0 - v);
                    let w_edge = (border / 0.05).clamp(0.15, 1.0);
                    let gx = (u * 63.99) as usize;
                    let gy = (v * 47.99) as usize;
                    let z_occ = z_bufs[c_idx][gy * ZW + gx];
                    let w_occ = if qz > z_occ * 1.25 + 0.08 {
                        0.08
                    } else {
                        1.0
                    };
                    let w = w_edge * w_occ;
                    if w < 0.12 {
                        continue;
                    }

                    vis_weight_sum += w;
                    if w_occ > 0.5 {
                        let f_px_c = 500.0 / th_x;
                        min_px_world = min_px_world.min(qz / f_px_c);
                    }

                    let f_norm = 0.5_f64 / (th_x as f64);
                    let d2_f64 = d2 as f64;
                    let scale = (w as f64) * (f_norm * f_norm) / d2_f64;
                    let inv_d2 = 1.0_f64 / d2_f64;
                    let ddx = dx as f64;
                    let ddy = dy as f64;
                    let ddz = dz as f64;
                    f00 += scale * (1.0 - ddx * ddx * inv_d2);
                    f01 += scale * (-ddx * ddy * inv_d2);
                    f02 += scale * (-ddx * ddz * inv_d2);
                    f11 += scale * (1.0 - ddy * ddy * inv_d2);
                    f12 += scale * (-ddy * ddz * inv_d2);
                    f22 += scale * (1.0 - ddz * ddz * inv_d2);
                }

                let [mut lambda_max, _lambda_mid, mut lambda_min] =
                    sym3_eigenvalues(f00, f01, f02, f11, f12, f22);
                if (num_views >= 4 && vis_weight_sum < 1.35) || lambda_min <= 1e-10 {
                    return 0.0;
                }

                // Cap redundant view-count inflation (e.g. 14 stationary frames on one end of a pan)
                // so well-observed 3-5 view regions aren't penalized relative to stationary pauses!
                if vis_weight_sum > 5.0 {
                    let cap_scale = (5.0 / vis_weight_sum) as f64;
                    lambda_max *= cap_scale;
                    lambda_min *= cap_scale;
                }

                let kappa = (lambda_min / (lambda_max + 1e-12)) as f32;
                let parallax_factor = (kappa / 0.0038).clamp(0.0, 1.0).sqrt();
                let fisher_prec = (lambda_min.sqrt() as f32) * parallax_factor;
                let sigma_px = if min_px_world.is_finite() {
                    s_mid.exp() / min_px_world.max(1e-5)
                } else {
                    20.0
                };
                let sharp_factor = if sigma_px <= 7.5 {
                    1.0
                } else {
                    (7.5 / sigma_px).powf(0.90).clamp(0.06, 1.0)
                };
                let opac_factor = ((op - 0.03) / 0.42).clamp(0.12, 1.0).sqrt();
                fisher_prec * sharp_factor * opac_factor
            })
            .collect();

        // Pass 3 — Scene-Adaptive p62 Normalization & 3D Voxel Coherence Smoothing
        let mut pos_raw: Vec<f32> = raw
            .iter()
            .copied()
            .filter(|&v| v > 0.0 && v.is_finite())
            .collect();
        let ref_p62 = if pos_raw.is_empty() {
            1.0
        } else {
            pos_raw.sort_by(|a, b| a.total_cmp(b));
            let idx = ((pos_raw.len() - 1) * 62) / 100;
            pos_raw[idx].max(1e-8)
        };

        let c0: Vec<f32> = raw
            .par_iter()
            .map(|&r| {
                if r <= 0.0 || !r.is_finite() {
                    0.0
                } else {
                    (r / ref_p62).powf(0.45).clamp(0.02, 1.0)
                }
            })
            .collect();

        const CELL: f32 = 0.04;
        let inv_cell = 1.0 / CELL;
        let mut voxel_acc: HashMap<(i32, i32, i32), (f32, u32)> =
            HashMap::with_capacity(n / 2 + 1);
        for i in 0..n {
            if c0[i] <= 0.0 {
                continue;
            }
            if let (Some(ix), Some(iy), Some(iz)) = (
                voxel_coord(self.positions[i * 3], inv_cell),
                voxel_coord(self.positions[i * 3 + 1], inv_cell),
                voxel_coord(self.positions[i * 3 + 2], inv_cell),
            ) {
                let entry = voxel_acc.entry((ix, iy, iz)).or_insert((0.0, 0));
                entry.0 += c0[i];
                entry.1 += 1;
            }
        }

        let conf: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|i| {
                if c0[i] <= 0.0 {
                    return 0.0;
                }
                let voxel_mean = if let (Some(ix), Some(iy), Some(iz)) = (
                    voxel_coord(self.positions[i * 3], inv_cell),
                    voxel_coord(self.positions[i * 3 + 1], inv_cell),
                    voxel_coord(self.positions[i * 3 + 2], inv_cell),
                ) {
                    voxel_acc
                        .get(&(ix, iy, iz))
                        .map(|&(sum, cnt)| sum / (cnt.max(1) as f32))
                        .unwrap_or(c0[i])
                } else {
                    c0[i]
                };
                (0.78 * c0[i] + 0.22 * voxel_mean).clamp(0.0, 1.0)
            })
            .collect();

        self.confidences = conf;
    }

    /// Filter out non-finite splats, near-transparent floaters, exploded scales,
    /// and optionally splats outside a spherical radius around the object anchor.
    pub fn filtered(&self, crop: Option<SphereCrop>, min_opacity: f32) -> SogCloud {
        self.filtered_with_confidence(crop, min_opacity, 0.0)
    }

    /// Filter with optional multi-view Fisher confidence threshold and soft-feathered opacity edge.
    pub fn filtered_with_confidence(
        &self,
        crop: Option<SphereCrop>,
        min_opacity: f32,
        min_confidence: f32,
    ) -> SogCloud {
        let n = self.len();
        let rest_count = sh_rest_count(self.sh_bands);
        let mut keep = Vec::with_capacity(n);
        let has_conf = min_confidence > 0.001 && self.confidences.len() == n;
        let mut eff_ops: Option<Vec<f32>> = has_conf.then(|| self.opacities.clone());
        // Always exclude pruned `opacities[i] == 0.0` splats even if caller passes `min_opacity == 0.0`
        let min_opacity = min_opacity.max(1e-6);

        // Scene-adaptive relative scale cap + unconditional 1D needle-spike suppression:
        // Adapts identically to ~1.0-normalized SfM scenes and unnormalized meter-scale benchmarks,
        // pruning 10x+ oversized fog balloons and runaway needle spikes while preserving flat wall discs.
        let mut mid_logs: Vec<f32> = Vec::with_capacity(n / 2 + 1);
        let mut coord_exts: Vec<f32> = Vec::with_capacity(n / 2 + 1);
        let (mut sum_x, mut sum_y, mut sum_z, mut cnt_p) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        for i in 0..n {
            let p0 = self.positions[i * 3];
            let p1 = self.positions[i * 3 + 1];
            let p2 = self.positions[i * 3 + 2];
            let op = self.opacities[i];
            if p0.is_finite() && p1.is_finite() && p2.is_finite() && op.is_finite() && op >= min_opacity {
                sum_x += p0 as f64;
                sum_y += p1 as f64;
                sum_z += p2 as f64;
                cnt_p += 1;
            }
        }
        let (cx, cy, cz) = if cnt_p > 0 {
            (
                (sum_x / cnt_p as f64) as f32,
                (sum_y / cnt_p as f64) as f32,
                (sum_z / cnt_p as f64) as f32,
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        for i in 0..n {
            let op = self.opacities[i];
            if !op.is_finite() || op < min_opacity {
                continue;
            }
            let p0 = self.positions[i * 3];
            let p1 = self.positions[i * 3 + 1];
            let p2 = self.positions[i * 3 + 2];
            let s0 = self.log_scales[i * 3];
            let s1 = self.log_scales[i * 3 + 1];
            let s2 = self.log_scales[i * 3 + 2];
            if s0.is_finite() && s1.is_finite() && s2.is_finite() {
                mid_logs.push(sorted_axes3(s0, s1, s2)[1]);
            }
            if p0.is_finite() && p1.is_finite() && p2.is_finite() {
                coord_exts.push((p0 - cx).abs().max((p1 - cy).abs()).max((p2 - cz).abs()));
            }
        }
        let span_log_boost = if coord_exts.len() >= 32 {
            let p80_idx = (coord_exts.len() * 4 / 5).min(coord_exts.len() - 1);
            let (_, &mut p80_ext, _) =
                coord_exts.select_nth_unstable_by(p80_idx, |a, b| a.total_cmp(b));
            (p80_ext / 1.25).clamp(1.0, 16.0).ln()
        } else {
            0.0
        };
        let (max_mid_log, max_maj_log) = if mid_logs.len() >= 32 {
            let mid_idx = mid_logs.len() / 2;
            let (_, &mut med_mid, _) =
                mid_logs.select_nth_unstable_by(mid_idx, |a, b| a.total_cmp(b));
            if med_mid < -1.15 + span_log_boost {
                (
                    (med_mid + 3.45).clamp(-1.15 + span_log_boost, -0.45 + span_log_boost),
                    (med_mid + 3.75).clamp(-0.85 + span_log_boost, -0.25 + span_log_boost),
                )
            } else {
                // Preserve full dynamic range on unnormalized meter/millimeter external PLYs
                (med_mid + 2.40, med_mid + 2.70)
            }
        } else {
            (-0.85 + span_log_boost, -0.35 + span_log_boost)
        };
        // Reject runaway 1D needle spikes (`> 2.35` unconditional, or `> 1.92` on semi-transparent
        // floaters) while preserving solid surface/edge splats clamped to `ls_mid + 1.85` in `train.rs`.
        const MAX_NEEDLE_LOG_HARD: f32 = 2.35;
        const MAX_NEEDLE_LOG_SOFT: f32 = 1.92;

        for i in 0..n {
            let p0 = self.positions[i * 3];
            let p1 = self.positions[i * 3 + 1];
            let p2 = self.positions[i * 3 + 2];
            if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
                continue;
            }
            let mut op = self.opacities[i];
            if !op.is_finite() || op < min_opacity {
                continue;
            }
            let s0 = self.log_scales[i * 3];
            let s1 = self.log_scales[i * 3 + 1];
            let s2 = self.log_scales[i * 3 + 2];
            if !s0.is_finite()
                || !s1.is_finite()
                || !s2.is_finite()
                || s0 > max_maj_log
                || s1 > max_maj_log
                || s2 > max_maj_log
            {
                continue;
            }
            let axes = sorted_axes3(s0, s1, s2);
            if axes[1] > max_mid_log
                || axes[2] - axes[1] > MAX_NEEDLE_LOG_HARD
                || (axes[2] - axes[1] > MAX_NEEDLE_LOG_SOFT && op < 0.55)
            {
                continue;
            }
            if let Some(c) = crop {
                let dx = p0 - c.center[0];
                let dy = p1 - c.center[1];
                let dz = p2 - c.center[2];
                if dx * dx + dy * dy + dz * dz > c.radius * c.radius {
                    continue;
                }
            }
            if has_conf {
                let conf = self.confidences[i];
                if !conf.is_finite() || conf < min_confidence {
                    continue;
                }
                if conf < min_confidence + 0.09 {
                    let t = ((conf - min_confidence) / 0.09).clamp(0.0, 1.0);
                    let feather = t * t * (3.0 - 2.0 * t);
                    op *= feather;
                    if op < min_opacity {
                        continue;
                    }
                }
            }
            if let Some(ref mut ops) = eff_ops {
                ops[i] = op;
            }
            keep.push(i);
        }

        // Safety fallback: prevent empty or near-empty black exports on aggressive crop/confidence thresholds.
        if (keep.is_empty() && n > 0) || (keep.len() < 256 && n > 256 && has_conf) {
            let mut candidates: Vec<(f32, f32, usize)> = (0..n)
                .filter_map(|i| {
                    let x = self.positions[i * 3];
                    let y = self.positions[i * 3 + 1];
                    let z = self.positions[i * 3 + 2];
                    let op = self.opacities[i];
                    let s0 = self.log_scales[i * 3];
                    let s1 = self.log_scales[i * 3 + 1];
                    let s2 = self.log_scales[i * 3 + 2];
                    if !x.is_finite()
                        || !y.is_finite()
                        || !z.is_finite()
                        || !op.is_finite()
                        || op < min_opacity
                        || !s0.is_finite()
                        || !s1.is_finite()
                        || !s2.is_finite()
                        || s0 > max_maj_log
                        || s1 > max_maj_log
                        || s2 > max_maj_log
                    {
                        return None;
                    }
                    let axes = sorted_axes3(s0, s1, s2);
                    if axes[1] > max_mid_log
                        || axes[2] - axes[1] > MAX_NEEDLE_LOG_HARD
                        || (axes[2] - axes[1] > MAX_NEEDLE_LOG_SOFT && op < 0.55)
                    {
                        return None;
                    }
                    let dist2 = if let Some(c) = crop {
                        let dx = x - c.center[0];
                        let dy = y - c.center[1];
                        let dz = z - c.center[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        if d2 > c.radius * c.radius {
                            return None;
                        }
                        d2
                    } else {
                        0.0
                    };
                    let conf = if has_conf && self.confidences[i].is_finite() {
                        self.confidences[i]
                    } else {
                        1.0
                    };
                    Some((conf, dist2, i))
                })
                .collect();

            if candidates.is_empty() {
                candidates = (0..n)
                    .filter_map(|i| {
                        let x = self.positions[i * 3];
                        let y = self.positions[i * 3 + 1];
                        let z = self.positions[i * 3 + 2];
                        let op = self.opacities[i];
                        let s0 = self.log_scales[i * 3];
                        let s1 = self.log_scales[i * 3 + 1];
                        let s2 = self.log_scales[i * 3 + 2];
                        if !x.is_finite()
                            || !y.is_finite()
                            || !z.is_finite()
                            || !op.is_finite()
                            || op <= 0.0
                            || !s0.is_finite()
                            || !s1.is_finite()
                            || !s2.is_finite()
                        {
                            return None;
                        }
                        let dist2 = if let Some(c) = crop {
                            let dx = x - c.center[0];
                            let dy = y - c.center[1];
                            let dz = z - c.center[2];
                            dx * dx + dy * dy + dz * dz
                        } else {
                            0.0
                        };
                        let conf = if has_conf && self.confidences[i].is_finite() {
                            self.confidences[i]
                        } else {
                            1.0
                        };
                        Some((conf, dist2, i))
                    })
                    .collect();
            }

            if has_conf {
                candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.total_cmp(&b.1)));
            } else if crop.is_some() {
                candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
            }

            if !candidates.is_empty() {
                keep = candidates.into_iter().take(1024).map(|(_, _, i)| i).collect();
                if let Some(ref mut ops) = eff_ops {
                    for &i in &keep {
                        ops[i] = self.opacities[i];
                    }
                }
            }
        }

        // O(N) 3D spatial-hash isolation filter to strip isolated mid-air dust floaters
        if keep.len() >= 512 {
            let mut xs = Vec::with_capacity(keep.len() / 8 + 1);
            let mut ys = Vec::with_capacity(keep.len() / 8 + 1);
            let mut zs = Vec::with_capacity(keep.len() / 8 + 1);
            for &i in keep.iter().step_by(8) {
                xs.push(self.positions[i * 3]);
                ys.push(self.positions[i * 3 + 1]);
                zs.push(self.positions[i * 3 + 2]);
            }
            let cell = if xs.len() >= 10 {
                xs.sort_by(|a, b| a.total_cmp(b));
                ys.sort_by(|a, b| a.total_cmp(b));
                zs.sort_by(|a, b| a.total_cmp(b));
                let lo = xs.len() / 10;
                let hi = (xs.len() * 9) / 10;
                let dx = (xs[hi] - xs[lo]).max(0.0);
                let dy = (ys[hi] - ys[lo]).max(0.0);
                let dz = (zs[hi] - zs[lo]).max(0.0);
                let core_diag = (dx * dx + dy * dy + dz * dz).sqrt();
                if core_diag.is_finite() && core_diag > 1e-4 {
                    (core_diag * 0.045).clamp(0.02, 0.25)
                } else {
                    0.06
                }
            } else {
                0.06
            };
            let inv_cell = 1.0 / cell;
            let mut counts: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(keep.len());
            for &i in &keep {
                if let (Some(ix), Some(iy), Some(iz)) = (
                    voxel_coord(self.positions[i * 3], inv_cell),
                    voxel_coord(self.positions[i * 3 + 1], inv_cell),
                    voxel_coord(self.positions[i * 3 + 2], inv_cell),
                ) {
                    *counts.entry((ix, iy, iz)).or_insert(0) += 1;
                }
            }
            let surface_log_thresh = (cell * 0.42).ln().max(-3.6);
            let mut clean_keep = Vec::with_capacity(keep.len());
            for &i in &keep {
                let s_mid = sorted_axes3(
                    self.log_scales[i * 3],
                    self.log_scales[i * 3 + 1],
                    self.log_scales[i * 3 + 2],
                )[1];
                let op_i = eff_ops.as_deref().map_or(self.opacities[i], |v| v[i]);
                if op_i >= 0.50 || s_mid > surface_log_thresh {
                    clean_keep.push(i);
                    continue;
                }
                let (Some(ix), Some(iy), Some(iz)) = (
                    voxel_coord(self.positions[i * 3], inv_cell),
                    voxel_coord(self.positions[i * 3 + 1], inv_cell),
                    voxel_coord(self.positions[i * 3 + 2], inv_cell),
                ) else {
                    continue;
                };
                let mut nbr_sum = 0u32;
                'nbr: for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if let Some(&cnt) = counts.get(&(ix + dx, iy + dy, iz + dz)) {
                                nbr_sum += cnt;
                                if nbr_sum >= 3 {
                                    break 'nbr;
                                }
                            }
                        }
                    }
                }
                if nbr_sum >= 3 {
                    clean_keep.push(i);
                }
            }
            if clean_keep.len() * 10 >= keep.len() * 7 {
                keep = clean_keep;
            }
        }

        let m = keep.len();
        let mut positions = Vec::with_capacity(m * 3);
        let mut rotations = Vec::with_capacity(m * 4);
        let mut log_scales = Vec::with_capacity(m * 3);
        let mut opacities = Vec::with_capacity(m);
        let mut sh0 = Vec::with_capacity(m * 3);
        let mut sh_rest = Vec::with_capacity(m * rest_count);
        let mut confidences = Vec::with_capacity(m);

        for i in keep {
            positions.extend_from_slice(&self.positions[i * 3..i * 3 + 3]);
            rotations.extend_from_slice(&self.rotations[i * 4..i * 4 + 4]);
            log_scales.extend_from_slice(&self.log_scales[i * 3..i * 3 + 3]);
            opacities.push(eff_ops.as_deref().map_or(self.opacities[i], |v| v[i]));
            sh0.extend_from_slice(&self.sh0[i * 3..i * 3 + 3]);
            if rest_count > 0 {
                sh_rest.extend_from_slice(&self.sh_rest[i * rest_count..(i + 1) * rest_count]);
            }
            confidences.push(if self.confidences.len() == n {
                self.confidences[i]
            } else {
                1.0
            });
        }

        SogCloud {
            positions,
            rotations,
            log_scales,
            opacities,
            sh0,
            sh_bands: self.sh_bands,
            sh_rest,
            confidences,
        }
    }

    /// Suppress sparse-view near-lens floater splats sitting closer than `min_dist` to any
    /// captured camera optical center (prevents foreground fog when orbiting in 3D viewer).
    pub fn prune_near_cameras(&mut self, cam_positions: &[[f32; 3]], min_dist: f32) {
        if cam_positions.is_empty() || min_dist <= 0.0 {
            return;
        }
        let min_d2 = min_dist * min_dist;
        let n = self.len();
        for i in 0..n {
            let x = self.positions[i * 3];
            let y = self.positions[i * 3 + 1];
            let z = self.positions[i * 3 + 2];
            for c in cam_positions {
                let dx = x - c[0];
                let dy = y - c[1];
                let dz = z - c[2];
                if dx * dx + dy * dy + dz * dz < min_d2 {
                    self.opacities[i] = 0.0;
                    break;
                }
            }
        }
    }

    /// Freeform Space Walkthrough Corridor Carving:
    /// Because the user physically walked along the consecutive camera segments `c_k -> c_{k+1}`
    /// (`||c_{k+1} - c_k|| <= max_step_len`), that 3D capsule tube is guaranteed to be empty air!
    /// Clears all splats inside `hard_radius` of the walking path, and strips semi-transparent /
    /// low-confidence curtain floaters inside `soft_radius` without clipping solid nearby furniture.
    pub fn prune_walking_corridor(
        &mut self,
        cam_positions: &[[f32; 3]],
        hard_radius: f32,
        soft_radius: f32,
        max_step_len: f32,
    ) {
        if cam_positions.is_empty() || hard_radius <= 0.0 {
            return;
        }
        // Scale radii safely if camera rig span is tiny (e.g. unnormalized sub-decimeter test rigs)
        let mut min_c = cam_positions[0];
        let mut max_c = cam_positions[0];
        for c in cam_positions {
            for k in 0..3 {
                if c[k].is_finite() {
                    min_c[k] = min_c[k].min(c[k]);
                    max_c[k] = max_c[k].max(c[k]);
                }
            }
        }
        let span = ((max_c[0] - min_c[0]).powi(2)
            + (max_c[1] - min_c[1]).powi(2)
            + (max_c[2] - min_c[2]).powi(2))
        .sqrt();
        let rig_scale = if span > 1e-4 && span < 0.5 {
            (span / 0.5).clamp(0.1, 1.0)
        } else {
            1.0
        };

        let eff_hard = hard_radius * rig_scale;
        let eff_soft = (soft_radius * rig_scale).max(eff_hard);
        self.prune_near_cameras(cam_positions, eff_hard);
        if cam_positions.len() < 3 {
            return;
        }

        // Measure median consecutive camera step: only carve continuous walking segments,
        // skipping discrete gallery photo sets (`med_step > 0.36`) or pause/resume chords!
        let mut step_lens: Vec<f32> = cam_positions
            .windows(2)
            .filter_map(|w| {
                let d2 = (w[1][0] - w[0][0]).powi(2)
                    + (w[1][1] - w[0][1]).powi(2)
                    + (w[1][2] - w[0][2]).powi(2);
                (d2.is_finite() && d2 > 1e-6).then(|| d2.sqrt())
            })
            .collect();
        if step_lens.is_empty() {
            return;
        }
        step_lens.sort_by(|a, b| a.total_cmp(b));
        let med_step = step_lens[step_lens.len() / 2];
        if med_step > 0.36 * rig_scale {
            return;
        }
        let eff_max_step = (med_step * 2.1).min(max_step_len * rig_scale);
        let soft_r2 = eff_soft * eff_soft;
        let max_seg2 = eff_max_step * eff_max_step;

        let mut segs: Vec<([f32; 3], [f32; 3], f32)> = Vec::with_capacity(cam_positions.len() - 1);
        for w in cam_positions.windows(2) {
            let a = w[0];
            let b = w[1];
            let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            if len2.is_finite() && len2 > 1e-6 && len2 <= max_seg2 {
                segs.push((a, ab, 1.0 / len2));
            }
        }
        if segs.is_empty() {
            return;
        }

        let n = self.len();
        let has_conf = self.confidences.len() == n;
        for i in 0..n {
            let op = self.opacities[i];
            if op <= 0.0 {
                continue;
            }
            let conf = if has_conf { self.confidences[i] } else { 1.0 };
            // Along interpolated segment interiors, ONLY strip low-confidence / semi-transparent
            // curtain floaters — never carve holes through high-confidence solid foreground objects!
            if op >= 0.44 && conf >= 0.38 {
                continue;
            }

            let px = self.positions[i * 3];
            let py = self.positions[i * 3 + 1];
            let pz = self.positions[i * 3 + 2];
            for &(a, ab, inv_len2) in &segs {
                let apx = px - a[0];
                let apy = py - a[1];
                let apz = pz - a[2];
                let t = ((apx * ab[0] + apy * ab[1] + apz * ab[2]) * inv_len2).clamp(0.0, 1.0);
                let dx = apx - ab[0] * t;
                let dy = apy - ab[1] * t;
                let dz = apz - ab[2] * t;
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < soft_r2 {
                    self.opacities[i] = 0.0;
                    break;
                }
            }
        }
    }

    /// Prune extreme far-field outlier splats beyond `hard_max_radius` (and soft/low-confidence
    /// outer background splats beyond `soft_radius`) relative to `center` so SOG v3 16-bit
    /// log-position quantization devotes maximum precision to the actual scanned object or room!
    pub fn prune_far_outliers(&mut self, center: [f32; 3], soft_radius: f32, hard_max_radius: f32) {
        let n = self.len();
        if n == 0 || hard_max_radius <= 0.0 {
            return;
        }
        let soft_r2 = soft_radius * soft_radius;
        let hard_r2 = hard_max_radius * hard_max_radius;
        let has_conf = self.confidences.len() == n;
        for i in 0..n {
            let dx = self.positions[i * 3] - center[0];
            let dy = self.positions[i * 3 + 1] - center[1];
            let dz = self.positions[i * 3 + 2] - center[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if !r2.is_finite() || r2 > hard_r2 {
                self.opacities[i] = 0.0;
            } else if soft_radius > 0.0 && r2 > soft_r2 {
                let conf = if has_conf { self.confidences[i] } else { 1.0 };
                if self.opacities[i] < 0.38 || conf < 0.28 {
                    self.opacities[i] = 0.0;
                }
            }
        }
    }
}

fn write_f32_slice<W: Write>(w: &mut W, slice: &[f32]) -> Result<()> {
    if slice.is_empty() {
        return Ok(());
    }
    // SAFETY: f32 slice is contiguous in little-endian on both x86_64 and aarch64.
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe {
            std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice))
        };
        w.write_all(bytes)?;
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &v in slice {
            w.write_all(&v.to_le_bytes())?;
        }
    }
    Ok(())
}

fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f32>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0.0f32; len];
    #[cfg(target_endian = "little")]
    {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * 4)
        };
        r.read_exact(bytes)?;
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut buf = [0u8; 4];
        for v in &mut out {
            r.read_exact(&mut buf)?;
            *v = f32::from_le_bytes(buf);
        }
    }
    Ok(out)
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn sh_rest_count(bands: u8) -> usize {
    match bands {
        0 => 0,
        1 => 9,
        2 => 24,
        3 => 45,
        _ => 0,
    }
}

/// Convert Brush's `SplatData` (loaded from PLY) into `SogCloud`.
pub fn splat_data_to_cloud(data: &brush_serde::SplatData) -> Result<SogCloud> {
    let n = data.num_splats();
    if n == 0 {
        bail!("SplatData has 0 gaussians");
    }

    let rotations = data
        .rotations
        .clone()
        .unwrap_or_else(|| [1.0, 0.0, 0.0, 0.0].repeat(n));
    let log_scales = data
        .log_scales
        .clone()
        .unwrap_or_else(|| vec![-4.0; n * 3]);
    let opacities: Vec<f32> = match &data.raw_opacities {
        Some(raw) => raw.par_iter().map(|&x| sigmoid(x)).collect(),
        None => vec![0.9; n],
    };

    let (sh0, sh_bands, sh_rest) = match &data.sh_coeffs {
        Some(coeffs) => {
            let stride = coeffs.len() / n;
            let coeffs_per_channel = stride / 3;
            let sh_bands: u8 = match coeffs_per_channel {
                1 => 0,
                4 => 1,
                9 => 2,
                16 => 3,
                _ => 0,
            };
            let rest_per_ch = coeffs_per_channel.saturating_sub(1);
            let rest_count = rest_per_ch * 3;
            let mut sh0 = Vec::with_capacity(n * 3);
            let mut sh_rest = Vec::with_capacity(n * rest_count);

            for i in 0..n {
                let base = i * stride;
                sh0.push(coeffs[base]);
                sh0.push(coeffs[base + 1]);
                sh0.push(coeffs[base + 2]);
                if sh_bands > 0 && rest_per_ch > 0 {
                    for ch in 0..3 {
                        for k in 0..rest_per_ch {
                            sh_rest.push(coeffs[base + 3 + k * 3 + ch]);
                        }
                    }
                }
            }
            (sh0, sh_bands, sh_rest)
        }
        None => (vec![0.0; n * 3], 0, Vec::new()),
    };

    Ok(SogCloud {
        positions: data.means.clone(),
        rotations,
        log_scales,
        opacities,
        sh0,
        sh_bands,
        sh_rest,
        confidences: vec![1.0; n],
    })
}

/// Summary stats returned after writing a `.sog` bundle.
#[derive(Debug, Clone, Serialize)]
pub struct SogEncodeReport {
    pub splat_count: usize,
    pub sh_bands: u8,
    pub file_size_bytes: u64,
    pub width: u32,
    pub height: u32,
    pub encode_ms: u64,
}

#[derive(Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
struct SogMetaV3 {
    version: u32,
    asset: SogAsset,
    count: usize,
    means: SogMeansMeta,
    scales: SogCodebookMeta,
    quats: SogFilesMeta,
    sh0: SogCodebookMeta,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(rename = "shN")]
    sh_n: Option<SogShNMeta>,
}

#[derive(Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
struct SogAsset {
    generator: String,
}

#[derive(Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
struct SogMeansMeta {
    mins: [f32; 3],
    maxs: [f32; 3],
    files: [String; 2],
}

#[derive(Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
struct SogCodebookMeta {
    codebook: Vec<f32>,
    files: [String; 1],
}

#[derive(Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
struct SogFilesMeta {
    files: [String; 1],
}

#[derive(Serialize)]
#[cfg_attr(test, derive(serde::Deserialize))]
struct SogShNMeta {
    count: usize,
    bands: u8,
    codebook: Vec<f32>,
    files: [String; 2],
}

#[inline]
fn log_transform(v: f32) -> f32 {
    v.signum() * (v.abs() + 1.0).ln()
}

/// SOG v3 opacity byte: `round(sqrt(clamp(A, 0, 1)) * 204)` clamped to `0..=204`.
#[inline]
fn encode_opacity_byte(a: f32) -> u8 {
    if !a.is_finite() || !(a > 0.0) {
        return 0;
    }
    (a.min(1.0).sqrt() * 204.0).round().clamp(0.0, 204.0) as u8
}

/// Fast exp-map projection scaled directly to `[-127, +127]` byte offset space for unit quaternions.
const EXPMAP_SCALE_127: f32 = 127.0 * std::f32::consts::FRAC_2_PI;

#[inline]
fn unit_quat_to_expmap_127(q: Quat) -> [f32; 3] {
    let (w, x, y, z) = if q.w < 0.0 {
        (-q.w, -q.x, -q.y, -q.z)
    } else {
        (q.w, q.x, q.y, q.z)
    };
    let sv = (x * x + y * y + z * z).sqrt();
    let k = if sv > 1e-12 {
        sv.atan2(w) / sv * EXPMAP_SCALE_127
    } else {
        EXPMAP_SCALE_127
    };
    [x * k, y * k, z * k]
}

#[cfg(test)]
#[inline]
fn decode_quat_exp_map(rgb: [u8; 3]) -> [f32; 4] {
    let ax = (rgb[0] as f32 - 128.0) / 127.0;
    let ay = (rgb[1] as f32 - 128.0) / 127.0;
    let az = (rgb[2] as f32 - 128.0) / 127.0;
    let norm = (ax * ax + ay * ay + az * az).sqrt();
    let theta = norm * FRAC_PI_2;
    let m = if norm > 1e-12 {
        theta.sin() / norm
    } else {
        FRAC_PI_2
    };
    let w = theta.cos();
    let x = ax * m;
    let y = ay * m;
    let z = az * m;
    let len = (w * w + x * x + y * y + z * z).sqrt().max(1e-12);
    [w / len, x / len, y / len, z / len]
}

/// The 24 proper (det = +1) chiral octahedral symmetry elements `(q_P, perm, perm_idx)`.
/// Applying `q' = q * q_P` and `s'_j = s_{perm[j]}` leaves the 3D Gaussian covariance
/// `Sigma = R S S^T R^T` and world-space SH evaluation 100% mathematically identical.
const OCT_PERMS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

fn octahedral_24() -> &'static [(Quat, [usize; 3], usize); 24] {
    static TABLE: OnceLock<[(Quat, [usize; 3], usize); 24]> = OnceLock::new();
    TABLE.get_or_init(|| {
        const BASES: [Vec3; 3] = [Vec3::X, Vec3::Y, Vec3::Z];
        let mut out = [(Quat::IDENTITY, [0usize, 1, 2], 0usize); 24];
        let mut idx = 0usize;
        for (p_idx, perm) in OCT_PERMS.iter().copied().enumerate() {
            for &sx in &[-1.0_f32, 1.0] {
                for &sy in &[-1.0_f32, 1.0] {
                    for &sz in &[-1.0_f32, 1.0] {
                        let m = Mat3::from_cols(
                            BASES[perm[0]] * sx,
                            BASES[perm[1]] * sy,
                            BASES[perm[2]] * sz,
                        );
                        if m.determinant() > 0.5 {
                            let mut q = Quat::from_mat3(&m).normalize();
                            if q.w < 0.0 {
                                q = -q;
                            }
                            out[idx] = (q, perm, p_idx);
                            idx += 1;
                        }
                    }
                }
            }
        }
        debug_assert_eq!(idx, 24);
        out
    })
}

#[inline]
fn hilbert_d2xy(order_n: u32, mut d: u32) -> (u32, u32) {
    let (mut x, mut y) = (0u32, 0u32);
    let mut s = 1u32;
    while s < order_n {
        let rx = 1 & (d / 2);
        let ry = 1 & (d ^ rx);
        if ry == 0 {
            if rx == 1 {
                x = s - 1 - x;
                y = s - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        x += s * rx;
        y += s * ry;
        d /= 4;
        s *= 2;
    }
    (x, y)
}

/// Map 1D Morton-sorted Gaussian indices onto the 2D `width x height` WebP texture using
/// boustrophedon 32x32 2D Hilbert tiles over all complete bands so both horizontal and
/// vertical WebP predictors see 3D spatial neighbors while keeping active texels strictly in `0..n`.
fn build_hilbert_tiled_order(morton_indices: &[u32], width: u32) -> Vec<u32> {
    const TILE: usize = 32;
    let n = morton_indices.len();
    let w = width as usize;
    let full_rows = n / w;
    if w == 0 || !w.is_multiple_of(4) || full_rows < TILE || w < TILE {
        return morton_indices.to_vec();
    }

    let lut_tile: Vec<(u32, u32)> = (0..(TILE * TILE))
        .map(|d| hilbert_d2xy(TILE as u32, d as u32))
        .collect();
    let mut lut_4 = [(0u32, 0u32); 16];
    for (d, slot) in lut_4.iter_mut().enumerate() {
        *slot = hilbert_d2xy(4, d as u32);
    }

    let mut texel_to_gauss = vec![0u32; n];
    let num_bands = full_rows / TILE;
    let tiles_x = w / TILE;
    let rem_x0 = tiles_x * TILE;
    let rem_w = w - rem_x0;
    let mut src = 0usize;

    let mut fill_block = |x0: usize, y0: usize, lut: &[(u32, u32)]| {
        for &(hx, hy) in lut {
            let ti = (y0 + hy as usize) * w + (x0 + hx as usize);
            texel_to_gauss[ti] = morton_indices[src];
            src += 1;
        }
    };

    for band in 0..num_bands {
        let y0 = band * TILE;
        if (band & 1) == 0 {
            for tx in 0..tiles_x {
                fill_block(tx * TILE, y0, &lut_tile);
            }
            for ty4 in 0..(TILE / 4) {
                for tx4 in 0..(rem_w / 4) {
                    fill_block(rem_x0 + tx4 * 4, y0 + ty4 * 4, &lut_4);
                }
            }
        } else {
            for ty4 in (0..(TILE / 4)).rev() {
                for tx4 in (0..(rem_w / 4)).rev() {
                    fill_block(rem_x0 + tx4 * 4, y0 + ty4 * 4, &lut_4);
                }
            }
            for tx in (0..tiles_x).rev() {
                fill_block(tx * TILE, y0, &lut_tile);
            }
        }
    }

    let tail_start = num_bands * TILE * w;
    texel_to_gauss[tail_start..n].copy_from_slice(&morton_indices[src..n]);
    texel_to_gauss
}

#[inline]
fn part1_by2(mut v: u32) -> u32 {
    v &= 0x0000_03ff;
    v = (v ^ (v << 16)) & 0xff00_00ff;
    v = (v ^ (v << 8)) & 0x0300_f00f;
    v = (v ^ (v << 4)) & 0x030c_30c3;
    v = (v ^ (v << 2)) & 0x0924_9249;
    v
}

#[inline]
fn encode_morton3(x: u32, y: u32, z: u32) -> u32 {
    (part1_by2(z) << 2) | (part1_by2(y) << 1) | part1_by2(x)
}

/// Recursive Morton (Z-order) sort identical to PlayCanvas `sortMortonInterleaved`.
fn sort_morton_interleaved(positions: &[f32], indices: &mut [u32]) {
    if indices.len() <= 1 {
        return;
    }

    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for &idx in indices.iter() {
        let b = (idx as usize) * 3;
        let x = positions[b];
        let y = positions[b + 1];
        let z = positions[b + 2];
        if x < min_p[0] { min_p[0] = x; }
        if x > max_p[0] { max_p[0] = x; }
        if y < min_p[1] { min_p[1] = y; }
        if y > max_p[1] { max_p[1] = y; }
        if z < min_p[2] { min_p[2] = z; }
        if z > max_p[2] { max_p[2] = z; }
    }

    let len = [
        max_p[0] - min_p[0],
        max_p[1] - min_p[1],
        max_p[2] - min_p[2],
    ];
    if !len[0].is_finite() || !len[1].is_finite() || !len[2].is_finite() {
        return;
    }
    if len[0] == 0.0 && len[1] == 0.0 && len[2] == 0.0 {
        return;
    }

    let mul = [
        if len[0] == 0.0 { 0.0 } else { 1024.0 / len[0] },
        if len[1] == 0.0 { 0.0 } else { 1024.0 / len[1] },
        if len[2] == 0.0 { 0.0 } else { 1024.0 / len[2] },
    ];

    let n = indices.len();
    let mut morton = vec![0u32; n];
    for (i, &idx) in indices.iter().enumerate() {
        let b = (idx as usize) * 3;
        let ix = (((positions[b] - min_p[0]) * mul[0]).clamp(0.0, 1023.0)) as u32;
        let iy = (((positions[b + 1] - min_p[1]) * mul[1]).clamp(0.0, 1023.0)) as u32;
        let iz = (((positions[b + 2] - min_p[2]) * mul[2]).clamp(0.0, 1023.0)) as u32;
        morton[i] = encode_morton3(ix, iy, iz);
    }

    // 3-pass 10-bit LSD radix sort
    let mut src_idx = indices.to_vec();
    let mut src_key = morton;
    let mut dst_idx = vec![0u32; n];
    let mut dst_key = vec![0u32; n];
    let mut counts = [0usize; 1024];

    for shift in [0u32, 10, 20] {
        counts.fill(0);
        for &k in &src_key {
            counts[((k >> shift) & 1023) as usize] += 1;
        }
        let mut sum = 0usize;
        for c in &mut counts {
            let v = *c;
            *c = sum;
            sum += v;
        }
        for i in 0..n {
            let bucket = ((src_key[i] >> shift) & 1023) as usize;
            let o = counts[bucket];
            counts[bucket] = o + 1;
            dst_idx[o] = src_idx[i];
            dst_key[o] = src_key[i];
        }
        std::mem::swap(&mut src_idx, &mut dst_idx);
        std::mem::swap(&mut src_key, &mut dst_key);
    }

    indices.copy_from_slice(&src_idx);

    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && src_key[end] == src_key[start] {
            end += 1;
        }
        if end - start > 256 {
            sort_morton_interleaved(positions, &mut indices[start..end]);
        }
        start = end;
    }
}

/// Per-Gaussian perceptual visibility weight from PlayCanvas 2026 (`shPaletteWeights`):
/// `w_i = clamp(opacity_i, 0, 1) * exp(0.25 * (log_area_i - median_log_area))`, normalized to mean 1.
fn compute_perceptual_weights(opacities: &[f32], log_scales: &[f32]) -> Vec<f32> {
    let n = opacities.len();
    if n == 0 {
        return Vec::new();
    }
    let mut log_areas = Vec::with_capacity(n);
    for i in 0..n {
        let s0 = log_scales[i * 3];
        let s1 = log_scales[i * 3 + 1];
        let s2 = log_scales[i * 3 + 2];
        let la = s0.max(s1) + s0.min(s1).max(s2);
        log_areas.push(if la.is_finite() { la } else { -10.0 });
    }
    let mid = n / 2;
    let (_, median_ref, _) = log_areas.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let median = *median_ref;

    let mut total = 0.0f64;
    for (i, slot) in log_areas.iter_mut().enumerate() {
        let s0 = log_scales[i * 3];
        let s1 = log_scales[i * 3 + 1];
        let s2 = log_scales[i * 3 + 2];
        let la = s0.max(s1) + s0.min(s1).max(s2);
        let la_clean = if la.is_finite() { la } else { -10.0 };
        let a = if opacities[i].is_finite() {
            opacities[i].clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w = a * ((0.25 * (la_clean - median)).clamp(-1.5, 1.5)).exp();
        if w.is_finite() && w > 0.0 {
            *slot = w;
            total += w as f64;
        } else {
            *slot = 0.0;
        }
    }
    if !(total > 0.0) {
        log_areas.fill(1.0);
        return log_areas;
    }
    let norm = (n as f64) / total;
    for w in &mut log_areas {
        *w = ((*w as f64) * norm) as f32;
    }
    log_areas
}

/// Exact globally optimal 1D Divide-and-Conquer DP (`O(K * M log M)`) matching PlayCanvas 2026
/// `quantize1dColumns` (blended quantile/uniform histogram, `w = count^alpha * exp(gamma * (x - vmax))`,
/// exact binary-search label assignment).
#[allow(clippy::too_many_arguments)]
fn dc_dp_row(
    j_lo: usize,
    j_hi: usize,
    s_lo: usize,
    s_hi: usize,
    dp_prev: &[f64],
    dp_curr: &mut [f64],
    split_row: &mut [u16],
    pref_w: &[f64],
    pref_wx: &[f64],
    pref_wxx: &[f64],
) {
    if j_lo > j_hi {
        return;
    }
    let j_mid = (j_lo + j_hi) / 2;
    let s_end = s_hi.min(j_mid - 1);
    let mut best_cost = f64::INFINITY;
    let mut best_s = s_lo;

    for s in s_lo..=s_end {
        let a = s + 1;
        let w = pref_w[j_mid + 1] - pref_w[a];
        let rc = if w > 0.0 {
            let wx = pref_wx[j_mid + 1] - pref_wx[a];
            let wxx = pref_wxx[j_mid + 1] - pref_wxx[a];
            (wxx - (wx * wx) / w).max(0.0)
        } else {
            0.0
        };
        let cost = dp_prev[s] + rc;
        if cost < best_cost {
            best_cost = cost;
            best_s = s;
        }
    }
    dp_curr[j_mid] = best_cost;
    split_row[j_mid] = best_s as u16;

    if j_mid > j_lo {
        dc_dp_row(
            j_lo,
            j_mid - 1,
            s_lo,
            best_s,
            dp_prev,
            dp_curr,
            split_row,
            pref_w,
            pref_wx,
            pref_wxx,
        );
    }
    if j_mid < j_hi {
        dc_dp_row(
            j_mid + 1,
            j_hi,
            best_s,
            s_hi,
            dp_prev,
            dp_curr,
            split_row,
            pref_w,
            pref_wx,
            pref_wxx,
        );
    }
}

fn solve_1d_dp_centroids(centers: &[f64], weights: &[f64], k_target: usize) -> Vec<f32> {
    let m_bins = centers.len();
    if m_bins == 0 {
        return vec![0.0; k_target];
    }
    if m_bins <= k_target {
        let mut out = Vec::with_capacity(k_target);
        for &c in centers {
            out.push(c as f32);
        }
        let pad = *out.last().unwrap_or(&0.0);
        out.resize(k_target, pad);
        return out;
    }

    let shift = centers[m_bins / 2];
    let mut pref_w = vec![0.0f64; m_bins + 1];
    let mut pref_wx = vec![0.0f64; m_bins + 1];
    let mut pref_wxx = vec![0.0f64; m_bins + 1];
    for i in 0..m_bins {
        let w = weights[i];
        let x = centers[i] - shift;
        pref_w[i + 1] = pref_w[i] + w;
        pref_wx[i + 1] = pref_wx[i] + w * x;
        pref_wxx[i + 1] = pref_wxx[i] + w * x * x;
    }

    let mut dp_prev = vec![f64::INFINITY; m_bins];
    let mut dp_curr = vec![f64::INFINITY; m_bins];
    let mut split_table = vec![u16::MAX; (k_target + 1) * m_bins];

    for j in 0..m_bins {
        let w = pref_w[j + 1];
        dp_prev[j] = if w > 0.0 {
            let wx = pref_wx[j + 1];
            (pref_wxx[j + 1] - (wx * wx) / w).max(0.0)
        } else {
            0.0
        };
    }

    for m in 2..=k_target {
        dp_curr.fill(f64::INFINITY);
        let split_row = &mut split_table[m * m_bins..(m + 1) * m_bins];
        dc_dp_row(
            m - 1,
            m_bins - 1,
            m - 2,
            m_bins - 2,
            &dp_prev,
            &mut dp_curr,
            split_row,
            &pref_w,
            &pref_wx,
            &pref_wxx,
        );
        std::mem::swap(&mut dp_prev, &mut dp_curr);
    }

    let mut centroids = vec![0.0f32; k_target];
    let mut j = m_bins - 1;
    for m in (1..=k_target).rev() {
        let s = if m > 1 {
            split_table[m * m_bins + j]
        } else {
            u16::MAX
        };
        let a = if s == u16::MAX { 0 } else { (s as usize) + 1 };
        let w = pref_w[j + 1] - pref_w[a];
        let mean = if w > 0.0 {
            shift + (pref_wx[j + 1] - pref_wx[a]) / w
        } else {
            0.5 * (centers[a] + centers[j])
        };
        centroids[m - 1] = mean as f32;
        if s != u16::MAX {
            j = s as usize;
        }
    }
    centroids.sort_by(|a, b| a.total_cmp(b));
    centroids
}

/// PlayCanvas 2026 exact 1D optimal quantizer using blended quantile/uniform histogram,
/// Divide-and-Conquer DP (`O(K * H log H)`), and exact binary-search label assignment.
fn quantize_1d_codebook_dp(
    values: &[f32],
    sample_weights: Option<&[f32]>,
    alpha: f64,
    gamma: f64,
) -> (Vec<f32>, Vec<u8>) {
    const K: usize = 256;
    let n = values.len();
    if n == 0 {
        return (vec![0.0; K], Vec::new());
    }

    let mut pairs: Vec<(f32, f32)> = Vec::with_capacity(n);
    if let Some(ws) = sample_weights {
        let per_splat_stride = n / ws.len().max(1);
        for (i, &v) in values.iter().enumerate() {
            if v.is_finite() {
                let w = ws[i / per_splat_stride.max(1)];
                let w_clean = if w.is_finite() && w > 0.0 { w } else { 1e-4 };
                pairs.push((v, w_clean));
            }
        }
    } else {
        for &v in values {
            if v.is_finite() {
                pairs.push((v, 1.0));
            }
        }
    }
    let nf = pairs.len();
    if nf == 0 {
        return (vec![0.0; K], vec![0u8; n]);
    }
    pairs.par_sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let v_min = pairs[0].0 as f64;
    let v_max = pairs[nf - 1].0 as f64;
    let v_range = v_max - v_min;
    if v_range <= 1e-12 {
        return (vec![v_min as f32; K], vec![0u8; n]);
    }

    let h = nf.min(1024);
    let q25 = pairs[nf / 4].0 as f64;
    let q75 = pairs[(nf * 3) / 4].0 as f64;
    let iqr = (q75 - q25).max(0.0);
    let beta = (1.0 - iqr / v_range).clamp(0.5, 0.999);

    let mut bin_w = vec![0.0f64; h];
    let mut bin_wx = vec![0.0f64; h];
    let inv_range = 1.0 / v_range;
    let inv_nf = 1.0 / (nf as f64);

    for (i, &(v, w)) in pairs.iter().enumerate() {
        let u_pos = (v as f64 - v_min) * inv_range;
        let q_pos = (i as f64) * inv_nf;
        let bin = (((h as f64) * (beta * q_pos + (1.0 - beta) * u_pos)).floor() as usize)
            .min(h - 1);
        bin_w[bin] += w as f64;
        bin_wx[bin] += (w as f64) * (v as f64);
    }

    let mut centers = Vec::with_capacity(h);
    let mut weights = Vec::with_capacity(h);
    for b in 0..h {
        if bin_w[b] > 0.0 {
            let c = bin_wx[b] / bin_w[b];
            let wt = bin_w[b].powf(alpha) * (gamma * (c - v_max)).clamp(-30.0, 30.0).exp();
            centers.push(c);
            weights.push(wt.max(1e-18));
        }
    }
    // Guarantee non-decreasing bin centers (handles tiny weighted-mean boundary inversions)
    for i in 1..centers.len() {
        if centers[i] < centers[i - 1] {
            centers[i] = centers[i - 1];
        }
    }

    let centroids = solve_1d_dp_centroids(&centers, &weights, K);

    // Precompute 255 midpoints (1 KB L1-resident) for exact 8-step binary search per value
    let mut mids = [0.0f32; K - 1];
    for i in 0..(K - 1) {
        mids[i] = 0.5 * (centroids[i] + centroids[i + 1]);
    }
    let labels: Vec<u8> = values
        .par_iter()
        .map(|&v| {
            if !v.is_finite() {
                return if v.is_sign_positive() { 255 } else { 0 };
            }
            let mut lo = 0usize;
            let mut hi = K - 1;
            while lo < hi {
                let mid = (lo + hi) >> 1;
                if v < mids[mid] {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            lo as u8
        })
        .collect();

    (centroids, labels)
}

/// PlayCanvas 2026 visibility-weighted k-means for higher-order SH rest vectors with
/// weighted stratified seeding and `splitEntries` empty/high-SSE cluster recovery.
fn cluster_sh_rest_weighted(
    sh_rest: &[f32],
    weights: &[f32],
    n: usize,
    dims: usize,
    max_k: usize,
    div_ratio: usize,
) -> (Vec<f32>, Vec<u32>, usize) {
    let target_k = ((n / div_ratio.max(1)).clamp(64, max_k)).min(n);
    let k = if target_k >= 64 {
        (target_k / 64) * 64
    } else {
        target_k.max(1)
    };
    if n <= k {
        let labels: Vec<u32> = (0..n as u32).collect();
        return (sh_rest[..n * dims].to_vec(), labels, n);
    }

    // Weighted stratified initialization along cumulative visibility weight
    let total_w: f64 = weights.iter().map(|&w| w.max(1e-6) as f64).sum();
    let mut centroids = vec![0.0f32; k * dims];
    let mut cum = 0.0f64;
    let mut idx = 0usize;
    for c in 0..k {
        let target = ((c as f64 + 0.5) / k as f64) * total_w;
        while idx + 1 < n && cum + (weights[idx].max(1e-6) as f64) < target {
            cum += weights[idx].max(1e-6) as f64;
            idx += 1;
        }
        centroids[c * dims..(c + 1) * dims]
            .copy_from_slice(&sh_rest[idx * dims..(idx + 1) * dims]);
    }

    // Select up to 32,768 representative training samples (div_ceil prevents 2x overrun at 33K..65K)
    let sample_step = n.div_ceil(32_768).max(1);
    let sample_indices: Vec<usize> = (0..n).step_by(sample_step).collect();
    let sample_norms: Vec<f32> = sample_indices
        .par_iter()
        .map(|&i| {
            let v = &sh_rest[i * dims..(i + 1) * dims];
            v.iter().map(|&x| x * x).sum::<f32>().sqrt()
        })
        .collect();
    let mut sample_labels = vec![0u32; sample_indices.len()];
    // Hamerly triangle-inequality bounds: exact L2 upper & second-nearest lower distances (not squared)
    let mut sample_upper = vec![f32::INFINITY; sample_indices.len()];
    let mut sample_lower = vec![0.0f32; sample_indices.len()];
    let mut sample_dists = vec![0.0f32; sample_indices.len()];

    let mut cen_norms = vec![0.0f32; k];
    let mut prev_centroids = vec![0.0f32; k * dims];
    let mut cen_shifts = vec![0.0f32; k];

    let mut sums = vec![0.0f64; k * dims];
    let mut w_sums = vec![0.0f64; k];
    let mut sse = vec![0.0f64; k];
    let mut worst_pt = vec![usize::MAX; k];
    let mut worst_score = vec![-1.0f64; k];
    let mut empty_clusters = Vec::new();

    for iter in 0..8 {
        for c in 0..k {
            let slice = &centroids[c * dims..(c + 1) * dims];
            cen_norms[c] = slice.iter().map(|&x| x * x).sum::<f32>().sqrt();
        }

        sample_labels
            .par_iter_mut()
            .zip(sample_dists.par_iter_mut())
            .zip(sample_upper.par_iter_mut())
            .zip(sample_lower.par_iter_mut())
            .enumerate()
            .for_each(|(si, (((lbl, dist_sq), ub), lb))| {
                // Hamerly fast O(1) skip when upper bound <= second-nearest lower bound!
                if iter > 0 && *ub <= *lb {
                    return;
                }
                let i = sample_indices[si];
                let v = &sh_rest[i * dims..(i + 1) * dims];
                let vn = sample_norms[si];
                // Tighten upper bound by exact distance to current assigned centroid first
                if iter > 0 {
                    let cur_c = *lbl as usize;
                    let cen = &centroids[cur_c * dims..(cur_c + 1) * dims];
                    let exact_sq: f32 = v
                        .iter()
                        .zip(cen.iter())
                        .map(|(&a, &b)| {
                            let d = a - b;
                            d * d
                        })
                        .sum();
                    let exact_d = exact_sq.sqrt();
                    *dist_sq = exact_sq;
                    *ub = exact_d;
                    if exact_d <= *lb {
                        return;
                    }
                }
                let (c, best_sq, second_sq) = nearest_two_sh_centroids_pruned(
                    v,
                    vn,
                    *lbl as usize,
                    &centroids,
                    &cen_norms,
                    k,
                    dims,
                );
                *lbl = c;
                *dist_sq = best_sq;
                *ub = best_sq.sqrt();
                *lb = second_sq.sqrt();
            });

        prev_centroids.copy_from_slice(&centroids);
        sums.fill(0.0);
        w_sums.fill(0.0);
        sse.fill(0.0);
        worst_pt.fill(usize::MAX);
        worst_score.fill(-1.0);
        empty_clusters.clear();

        for ((&lbl, &d), &i) in sample_labels
            .iter()
            .zip(sample_dists.iter())
            .zip(sample_indices.iter())
        {
            let c = lbl as usize;
            let w = weights[i].max(1e-6) as f64;
            w_sums[c] += w;
            let wd = w * (d as f64);
            sse[c] += wd;
            if wd > worst_score[c] {
                worst_score[c] = wd;
                worst_pt[c] = i;
            }
            let v = &sh_rest[i * dims..(i + 1) * dims];
            let s = &mut sums[c * dims..(c + 1) * dims];
            for j in 0..dims {
                s[j] += (v[j] as f64) * w;
            }
        }

        for c in 0..k {
            if w_sums[c] > 0.0 {
                let inv = 1.0 / w_sums[c];
                let dst = &mut centroids[c * dims..(c + 1) * dims];
                let s = &sums[c * dims..(c + 1) * dims];
                for j in 0..dims {
                    dst[j] = (s[j] * inv) as f32;
                }
            } else {
                empty_clusters.push(c);
            }
        }

        // PlayCanvas `splitEntries`-style recovery: reassign empty clusters to highest-SSE clusters'
        // worst weighted points so zero palette entries are wasted.
        if !empty_clusters.is_empty() && iter < 7 {
            let mut by_sse: Vec<usize> = (0..k).collect();
            by_sse.sort_by(|&a, &b| sse[b].total_cmp(&sse[a]));
            for (ei, &ec) in empty_clusters.iter().enumerate() {
                let donor = by_sse[ei % by_sse.len()];
                let pt = worst_pt[donor];
                if pt != usize::MAX {
                    centroids[ec * dims..(ec + 1) * dims]
                        .copy_from_slice(&sh_rest[pt * dims..(pt + 1) * dims]);
                }
            }
        }

        // Update Hamerly triangle-inequality bounds using exact centroid movement
        if iter < 7 {
            let mut max_shift1 = 0.0f32;
            let mut max_shift2 = 0.0f32;
            let mut max_c1 = 0usize;
            for c in 0..k {
                let old = &prev_centroids[c * dims..(c + 1) * dims];
                let new = &centroids[c * dims..(c + 1) * dims];
                let shift = old
                    .iter()
                    .zip(new.iter())
                    .map(|(&a, &b)| {
                        let d = a - b;
                        d * d
                    })
                    .sum::<f32>()
                    .sqrt();
                cen_shifts[c] = shift;
                if shift > max_shift1 {
                    max_shift2 = max_shift1;
                    max_shift1 = shift;
                    max_c1 = c;
                } else if shift > max_shift2 {
                    max_shift2 = shift;
                }
            }
            for si in 0..sample_indices.len() {
                let c = sample_labels[si] as usize;
                sample_upper[si] += cen_shifts[c];
                let other_shift = if c == max_c1 { max_shift2 } else { max_shift1 };
                sample_lower[si] = (sample_lower[si] - other_shift).max(0.0);
            }
        }
    }

    for c in 0..k {
        let slice = &centroids[c * dims..(c + 1) * dims];
        cen_norms[c] = slice.iter().map(|&x| x * x).sum::<f32>().sqrt();
    }

    // Final exact assignment across all `n` splats in spatially-coherent chunks (seeding `hint_c`
    // from the previous splat's centroid so Cauchy-Schwarz `(||v|| - ||c||)^2 >= best_d` prunes ~75%!)
    let mut labels = vec![0u32; n];
    labels
        .par_chunks_mut(256)
        .enumerate()
        .for_each(|(chunk_idx, out_chunk)| {
            let base = chunk_idx * 256;
            let mut hint_c = 0usize;
            for (off, slot) in out_chunk.iter_mut().enumerate() {
                let i = base + off;
                let v = &sh_rest[i * dims..(i + 1) * dims];
                let vn = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
                let c = nearest_sh_centroid_pruned(v, vn, hint_c, &centroids, &cen_norms, k, dims);
                *slot = c;
                hint_c = c as usize;
            }
        });

    (centroids, labels, k)
}

#[inline]
fn sh_dist_sq(v: &[f32], cen: &[f32], dims: usize) -> f32 {
    if dims == 9 {
        let d0 = v[0] - cen[0];
        let d1 = v[1] - cen[1];
        let d2 = v[2] - cen[2];
        let d3 = v[3] - cen[3];
        let d4 = v[4] - cen[4];
        let d5 = v[5] - cen[5];
        let d6 = v[6] - cen[6];
        let d7 = v[7] - cen[7];
        let d8 = v[8] - cen[8];
        (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3) + (d4 * d4 + d5 * d5) + (d6 * d6 + d7 * d7 + d8 * d8)
    } else {
        v.iter()
            .zip(cen.iter())
            .map(|(&a, &b)| {
                let d = a - b;
                d * d
            })
            .sum()
    }
}

#[inline]
fn nearest_two_sh_centroids_pruned(
    v: &[f32],
    v_norm: f32,
    hint_c: usize,
    centroids: &[f32],
    cen_norms: &[f32],
    k: usize,
    dims: usize,
) -> (u32, f32, f32) {
    let hc = hint_c.min(k.saturating_sub(1));
    let mut best_c = hc as u32;
    let mut best_d = sh_dist_sq(v, &centroids[hc * dims..(hc + 1) * dims], dims);
    let mut second_d = f32::INFINITY;

    for c in 0..k {
        if c == hc {
            continue;
        }
        let dn = v_norm - cen_norms[c];
        if dn * dn >= second_d {
            continue;
        }
        let d = sh_dist_sq(v, &centroids[c * dims..(c + 1) * dims], dims);
        if d < best_d {
            second_d = best_d;
            best_d = d;
            best_c = c as u32;
        } else if d < second_d {
            second_d = d;
        }
    }
    (best_c, best_d, second_d)
}

#[inline]
fn nearest_sh_centroid_pruned(
    v: &[f32],
    v_norm: f32,
    hint_c: usize,
    centroids: &[f32],
    cen_norms: &[f32],
    k: usize,
    dims: usize,
) -> u32 {
    let hc = hint_c.min(k.saturating_sub(1));
    let mut best_c = hc as u32;
    let mut best_d = sh_dist_sq(v, &centroids[hc * dims..(hc + 1) * dims], dims);

    for c in 0..k {
        if c == hc {
            continue;
        }
        let dn = v_norm - cen_norms[c];
        if dn * dn >= best_d {
            continue;
        }
        let d = sh_dist_sq(v, &centroids[c * dims..(c + 1) * dims], dims);
        if d < best_d {
            best_d = d;
            best_c = c as u32;
        }
    }
    best_c
}

fn encode_rgba_webp(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((width * height) as usize);
    let encoder = WebPEncoder::new_lossless(&mut out);
    encoder
        .encode(rgba, width, height, ExtendedColorType::Rgba8)
        .context("Failed to encode lossless WebP texture")?;
    Ok(out)
}

/// Encode a `SogCloud` into a PlayCanvas-compliant SOG v3 `.sog` bundle on disk.
pub fn write_sog_v3(
    cloud: &SogCloud,
    output_path: &Path,
    crop: Option<SphereCrop>,
    min_opacity: f32,
) -> Result<SogEncodeReport> {
    write_sog_v3_with_confidence(cloud, output_path, crop, min_opacity, 0.0)
}

/// Encode a `SogCloud` into a PlayCanvas-compliant SOG v3 `.sog` bundle with confidence filtering.
///
/// Pipeline (metric-validated on Object 360° & Space Room holdout benchmarks):
/// - PlayCanvas 2026 perceptual visibility×area^0.25 weighting + exact D&C DP 1D codebooks
/// - PlayCanvas 2026 visibility-weighted 8-round SH k-means with `splitEntries` recovery (up to 2048)
/// - Recursive 3D Morton ordering + 32×32 2D Hilbert-tiled boustrophedon texture layout
/// - Rounded 16-bit log-means + KISS-GS / SOG-XT 24-fold chiral octahedral PRAS smoothing
pub fn write_sog_v3_with_confidence(
    cloud: &SogCloud,
    output_path: &Path,
    crop: Option<SphereCrop>,
    min_opacity: f32,
    min_confidence: f32,
) -> Result<SogEncodeReport> {
    let t0 = std::time::Instant::now();
    let filtered = cloud.filtered_with_confidence(crop, min_opacity, min_confidence);
    let n = filtered.len();
    if n == 0 {
        bail!("No valid gaussians left after filtering");
    }

    let width = ((((n as f64).sqrt() / 4.0).ceil() as u32) * 4).max(4);
    let height = ((((n as f64) / (width as f64) / 4.0).ceil() as u32) * 4).max(4);
    if width > 16383 || height > 16383 {
        bail!("Splat count {n} exceeds single SOG WebP dimension limit");
    }
    let texels = (width as usize) * (height as usize);

    // Destructure `filtered` so dead per-splat arrays can be dropped immediately before peak WebP/SH encoding.
    let SogCloud {
        positions,
        rotations,
        log_scales,
        opacities,
        sh0,
        sh_bands,
        sh_rest,
        confidences: _,
    } = filtered;

    // Sanitize & clamp extreme outlier log_scales / sh0 (guards against NaN passing through f32::clamp).
    let clamped_scales: Vec<f32> = log_scales
        .par_iter()
        .map(|&v| if v.is_finite() { v.clamp(-12.0, 1.5) } else { -12.0 })
        .collect();
    drop(log_scales);
    let clamped_sh0: Vec<f32> = sh0
        .par_iter()
        .map(|&v| if v.is_finite() { v.clamp(-8.0, 8.0) } else { 0.0 })
        .collect();
    drop(sh0);
    let perceptual_weights = compute_perceptual_weights(&opacities, &clamped_scales);

    // Run Morton sort + exact D&C DP scale & sh0 quantization concurrently via rayon!
    let mut morton_indices: Vec<u32> = (0..n as u32).collect();
    let (_, ((scales_codebook, scales_labels), (sh0_codebook, sh0_labels))) = rayon::join(
        || sort_morton_interleaved(&positions, &mut morton_indices),
        || {
            rayon::join(
                || quantize_1d_codebook_dp(&clamped_scales, Some(&perceptual_weights), 0.5, 0.25),
                || quantize_1d_codebook_dp(&clamped_sh0, Some(&perceptual_weights), 0.5, 0.0),
            )
        },
    );
    drop(clamped_scales);
    drop(clamped_sh0);
    let indices = build_hilbert_tiled_order(&morton_indices, width);
    drop(morton_indices);

    // Compute log-space means bounds via monotonic property of log_transform (6 ln() calls vs 3N!)
    let mut raw_mins = [f32::INFINITY; 3];
    let mut raw_maxs = [f32::NEG_INFINITY; 3];
    for p in positions.chunks_exact(3) {
        if p[0] < raw_mins[0] { raw_mins[0] = p[0]; }
        if p[0] > raw_maxs[0] { raw_maxs[0] = p[0]; }
        if p[1] < raw_mins[1] { raw_mins[1] = p[1]; }
        if p[1] > raw_maxs[1] { raw_maxs[1] = p[1]; }
        if p[2] < raw_mins[2] { raw_mins[2] = p[2]; }
        if p[2] > raw_maxs[2] { raw_maxs[2] = p[2]; }
    }
    let mins = [
        log_transform(raw_mins[0]),
        log_transform(raw_mins[1]),
        log_transform(raw_mins[2]),
    ];
    let maxs = [
        log_transform(raw_maxs[0]),
        log_transform(raw_maxs[1]),
        log_transform(raw_maxs[2]),
    ];
    let spans = [
        (maxs[0] - mins[0]).max(0.0),
        (maxs[1] - mins[1]).max(0.0),
        (maxs[2] - mins[2]).max(0.0),
    ];

    // Pack all 5 RGBA textures cleanly in parallel
    let mut means_l = vec![0u8; texels * 4];
    let mut means_u = vec![0u8; texels * 4];
    let mut quats = vec![0u8; texels * 4];
    let mut scales_rgba = vec![0u8; texels * 4];
    let mut sh0_rgba = vec![0u8; texels * 4];

    for ti in n..texels {
        means_l[ti * 4 + 3] = 255;
        means_u[ti * 4 + 3] = 255;
        quats[ti * 4] = 128;
        quats[ti * 4 + 1] = 128;
        quats[ti * 4 + 2] = 128;
        quats[ti * 4 + 3] = 255;
        scales_rgba[ti * 4 + 3] = 255;
        sh0_rgba[ti * 4 + 3] = 0;
    }

    let inv_spans = [
        if spans[0] > 1e-12 { 65535.0 / spans[0] } else { 0.0 },
        if spans[1] > 1e-12 { 65535.0 / spans[1] } else { 0.0 },
        if spans[2] > 1e-12 { 65535.0 / spans[2] } else { 0.0 },
    ];

    {
        let positions_ref = &positions;
        let rotations_ref = &rotations;
        let opacities_ref = &opacities;
        let scales_labels_ref = &scales_labels;
        let sh0_labels_ref = &sh0_labels;
        let indices_ref = &indices;

        let fill_means = || {
            means_l[..n * 4]
                .par_chunks_exact_mut(4)
                .zip(means_u[..n * 4].par_chunks_exact_mut(4))
                .zip(indices_ref.par_iter())
                .for_each(|((ml, mu), &g_u32)| {
                    let g = g_u32 as usize;
                    let base = g * 3;
                    for a in 0..3 {
                        let lv = log_transform(positions_ref[base + a]);
                        let q16 = ((lv - mins[a]) * inv_spans[a]).round().clamp(0.0, 65535.0) as u32;
                        ml[a] = (q16 & 0xff) as u8;
                        mu[a] = ((q16 >> 8) & 0xff) as u8;
                    }
                    ml[3] = 255;
                    mu[3] = 255;
                });
        };

        let fill_attrs = || {
            let oct = octahedral_24();
            let w_us = width as usize;

            sh0_rgba[..n * 4]
                .par_chunks_exact_mut(4)
                .zip(indices_ref.par_iter())
                .for_each(|(c_px, &g_u32)| {
                    let g = g_u32 as usize;
                    c_px[0] = sh0_labels_ref[g * 3];
                    c_px[1] = sh0_labels_ref[g * 3 + 1];
                    c_px[2] = sh0_labels_ref[g * 3 + 2];
                    c_px[3] = encode_opacity_byte(opacities_ref[g]);
                });

            // KISS-GS / SOG-XT PRAS: Parallel Representative Assignment Smoothing on 2D Hilbert grid.
            // Rescale by max component before normalizing to avoid f32 overflow on extreme finite inputs.
            let base_quats: Vec<Quat> = indices_ref
                .par_iter()
                .map(|&g_u32| {
                    let g = g_u32 as usize;
                    let q = Quat::from_xyzw(
                        rotations_ref[g * 4 + 1],
                        rotations_ref[g * 4 + 2],
                        rotations_ref[g * 4 + 3],
                        rotations_ref[g * 4],
                    );
                    if q.is_finite() {
                        let m = q.x.abs().max(q.y.abs()).max(q.z.abs()).max(q.w.abs());
                        if m > 0.0 {
                            (q / m).normalize()
                        } else {
                            Quat::IDENTITY
                        }
                    } else {
                        Quat::IDENTITY
                    }
                })
                .collect();

            let mut exp_grid = vec![[0.0f32; 3]; n];
            let mut scl_grid = vec![[0u8; 3]; n];
            let mut best_k_grid = vec![0u8; n];
            exp_grid
                .par_iter_mut()
                .zip(scl_grid.par_iter_mut())
                .zip(best_k_grid.par_iter_mut())
                .enumerate()
                .for_each(|(ti, ((out_e, out_s), out_k))| {
                    let g = indices_ref[ti] as usize;
                    let q_base = base_quats[ti];
                    let mut best_k = 0usize;
                    let mut best_w = -1.0f32;
                    for (k, &(qp, _, _)) in oct.iter().enumerate() {
                        let aw = (q_base.w * qp.w
                            - q_base.x * qp.x
                            - q_base.y * qp.y
                            - q_base.z * qp.z)
                            .abs();
                        if aw > best_w {
                            best_w = aw;
                            best_k = k;
                        }
                    }
                    let (qp, perm, _) = oct[best_k];
                    *out_e = unit_quat_to_expmap_127(q_base * qp);
                    *out_s = [
                        scales_labels_ref[g * 3 + perm[0]],
                        scales_labels_ref[g * 3 + perm[1]],
                        scales_labels_ref[g * 3 + perm[2]],
                    ];
                    *out_k = best_k as u8;
                });

            let mut next_exp = vec![[0.0f32; 3]; n];
            let mut next_scl = vec![[0u8; 3]; n];
            const INV_EXPMAP_SCALE: f32 = FRAC_PI_2 / 127.0;

            // 3 red-black checkerboard sweeps with exact Cauchy-Schwarz `aw <= w_min` pruning
            // (~80-90% fewer atan2f/sqrtf calls with 100% mathematically identical assignment!).
            for _sweep in 0..3 {
                for parity in 0..2usize {
                    next_exp
                        .par_iter_mut()
                        .zip(next_scl.par_iter_mut())
                        .zip(best_k_grid.par_iter_mut())
                        .enumerate()
                        .for_each(|(ti, ((out_e, out_s), out_k))| {
                            let x = ti % w_us;
                            let y = ti / w_us;
                            if ((x + y) & 1) != parity {
                                *out_e = exp_grid[ti];
                                *out_s = scl_grid[ti];
                                return;
                            }
                            let mut avg_e = [0.0f32; 3];
                            let mut avg_s = [0.0f32; 3];
                            let mut cnt = 0.0f32;
                            if x > 0 {
                                let ni = ti - 1;
                                for a in 0..3 {
                                    avg_e[a] += exp_grid[ni][a];
                                    avg_s[a] += scl_grid[ni][a] as f32;
                                }
                                cnt += 1.0;
                            }
                            if x + 1 < w_us && ti + 1 < n {
                                let ni = ti + 1;
                                for a in 0..3 {
                                    avg_e[a] += exp_grid[ni][a];
                                    avg_s[a] += scl_grid[ni][a] as f32;
                                }
                                cnt += 1.0;
                            }
                            if ti >= w_us {
                                let ni = ti - w_us;
                                for a in 0..3 {
                                    avg_e[a] += exp_grid[ni][a];
                                    avg_s[a] += scl_grid[ni][a] as f32;
                                }
                                cnt += 1.0;
                            }
                            if ti + w_us < n {
                                let ni = ti + w_us;
                                for a in 0..3 {
                                    avg_e[a] += exp_grid[ni][a];
                                    avg_s[a] += scl_grid[ni][a] as f32;
                                }
                                cnt += 1.0;
                            }
                            if cnt <= 0.0 {
                                *out_e = exp_grid[ti];
                                *out_s = scl_grid[ti];
                                return;
                            }
                            let inv_c = 1.0 / cnt;
                            for a in 0..3 {
                                avg_e[a] *= inv_c;
                                avg_s[a] *= inv_c;
                            }

                            let g = indices_ref[ti] as usize;
                            let q_base = base_quats[ti];
                            let s_u8 = [
                                scales_labels_ref[g * 3],
                                scales_labels_ref[g * 3 + 1],
                                scales_labels_ref[g * 3 + 2],
                            ];
                            let s_f = [s_u8[0] as f32, s_u8[1] as f32, s_u8[2] as f32];

                            let mut s_costs = [0.0f32; 6];
                            let mut min_s_cost = f32::INFINITY;
                            for (p_idx, perm) in OCT_PERMS.iter().enumerate() {
                                let ds0 = s_f[perm[0]] - avg_s[0];
                                let ds1 = s_f[perm[1]] - avg_s[1];
                                let ds2 = s_f[perm[2]] - avg_s[2];
                                let sc = 0.65 * (ds0 * ds0 + ds1 * ds1 + ds2 * ds2);
                                s_costs[p_idx] = sc;
                                if sc < min_s_cost {
                                    min_s_cost = sc;
                                }
                            }

                            let a_sq = avg_e[0] * avg_e[0] + avg_e[1] * avg_e[1] + avg_e[2] * avg_e[2];
                            let a_norm = a_sq.sqrt();
                            let a_center = a_norm * (1.0 / 1.12);
                            let base_a_cost = a_sq * (0.12 / 1.12);

                            let prev_k = *out_k as usize;
                            let mut best_k = prev_k;
                            let mut best_e = exp_grid[ti];
                            let mut best_s = scl_grid[ti];
                            let de0 = best_e[0] - avg_e[0];
                            let de1 = best_e[1] - avg_e[1];
                            let de2 = best_e[2] - avg_e[2];
                            let mut best_cost = (de0 * de0 + de1 * de1 + de2 * de2)
                                + s_costs[oct[prev_k].2]
                                + 0.12
                                    * (best_e[0] * best_e[0]
                                        + best_e[1] * best_e[1]
                                        + best_e[2] * best_e[2]);

                            let compute_w_min = |bc: f32| -> f32 {
                                let rem = (bc - min_s_cost - base_a_cost).max(0.0);
                                let r_max = a_center + (rem * (1.0 / 1.12)).sqrt();
                                if r_max < 127.0 {
                                    (r_max * INV_EXPMAP_SCALE).cos() - 1e-5
                                } else {
                                    -1.0
                                }
                            };
                            let mut w_min = compute_w_min(best_cost);

                            for (k, &(qp, perm, p_idx)) in oct.iter().enumerate() {
                                if k == prev_k {
                                    continue;
                                }
                                let sc = s_costs[p_idx];
                                if sc >= best_cost {
                                    continue;
                                }
                                let aw = (q_base.w * qp.w
                                    - q_base.x * qp.x
                                    - q_base.y * qp.y
                                    - q_base.z * qp.z)
                                    .abs();
                                if aw <= w_min {
                                    continue;
                                }
                                let e = unit_quat_to_expmap_127(q_base * qp);
                                let d0 = e[0] - avg_e[0];
                                let d1 = e[1] - avg_e[1];
                                let d2 = e[2] - avg_e[2];
                                let cost = (d0 * d0 + d1 * d1 + d2 * d2)
                                    + sc
                                    + 0.12 * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
                                if cost < best_cost {
                                    best_cost = cost;
                                    best_k = k;
                                    best_e = e;
                                    best_s = [s_u8[perm[0]], s_u8[perm[1]], s_u8[perm[2]]];
                                    w_min = compute_w_min(best_cost);
                                }
                            }
                            *out_k = best_k as u8;
                            *out_e = best_e;
                            *out_s = best_s;
                        });
                    std::mem::swap(&mut exp_grid, &mut next_exp);
                    std::mem::swap(&mut scl_grid, &mut next_scl);
                }
            }

            quats[..n * 4]
                .par_chunks_exact_mut(4)
                .zip(scales_rgba[..n * 4].par_chunks_exact_mut(4))
                .enumerate()
                .for_each(|(ti, (q_px, s_px))| {
                    let e = exp_grid[ti];
                    q_px[0] = (e[0] + 128.0).round().clamp(0.0, 255.0) as u8;
                    q_px[1] = (e[1] + 128.0).round().clamp(0.0, 255.0) as u8;
                    q_px[2] = (e[2] + 128.0).round().clamp(0.0, 255.0) as u8;
                    q_px[3] = 255;

                    let s = scl_grid[ti];
                    s_px[0] = s[0];
                    s_px[1] = s[1];
                    s_px[2] = s[2];
                    s_px[3] = 255;
                });
        };

        rayon::join(fill_means, fill_attrs);
    }

    // Free dead per-splat buffers before concurrent WebP encode + SH k-means to slash peak RAM.
    drop(positions);
    drop(rotations);
    drop(opacities);
    drop(scales_labels);
    drop(sh0_labels);

    let rest_count = sh_rest_count(sh_bands);
    let has_sh_n = sh_bands > 0 && rest_count > 0 && sh_rest.len() == n * rest_count;

    let encode_core_fn = || -> Result<Vec<(&str, Vec<u8>)>> {
        let core_tasks: [(&str, &[u8]); 5] = [
            ("means_l.webp", &means_l),
            ("means_u.webp", &means_u),
            ("quats.webp", &quats),
            ("scales.webp", &scales_rgba),
            ("sh0.webp", &sh0_rgba),
        ];
        core_tasks
            .into_par_iter()
            .map(|(name, buf)| Ok((name, encode_rgba_webp(buf, width, height)?)))
            .collect()
    };

    let encode_sh_n_fn = || -> Result<Option<(SogShNMeta, (Vec<u8>, Vec<u8>))>> {
        if !has_sh_n {
            return Ok(None);
        }
        let sh_coeffs = rest_count / 3;
        let clamped_sh_rest: Vec<f32> = sh_rest
            .par_iter()
            .map(|&v| if v.is_finite() { v.clamp(-8.0, 8.0) } else { 0.0 })
            .collect();
        let (centroids, labels, num_centroids) = cluster_sh_rest_weighted(
            &clamped_sh_rest,
            &perceptual_weights,
            n,
            rest_count,
            2048,
            48,
        );
        drop(clamped_sh_rest);
        let (cb_codebook, cb_labels) = quantize_1d_codebook_dp(&centroids, None, 0.5, 0.0);

        let cen_w = (64 * sh_coeffs) as u32;
        let cen_h = num_centroids.div_ceil(64).max(1) as u32;
        let mut cen_rgba = vec![0u8; (cen_w as usize) * (cen_h as usize) * 4];
        for i in 0..((cen_w as usize) * (cen_h as usize)) {
            cen_rgba[i * 4 + 3] = 255;
        }
        for i in 0..num_centroids {
            let row_base = i * rest_count;
            for j in 0..sh_coeffs {
                let px = (i * sh_coeffs + j) * 4;
                cen_rgba[px] = cb_labels[row_base + j];
                cen_rgba[px + 1] = cb_labels[row_base + sh_coeffs + j];
                cen_rgba[px + 2] = cb_labels[row_base + sh_coeffs * 2 + j];
                cen_rgba[px + 3] = 255;
            }
        }

        let mut lbl_rgba = vec![0u8; texels * 4];
        for ti in n..texels {
            lbl_rgba[ti * 4 + 3] = 255;
        }
        lbl_rgba[..n * 4]
            .par_chunks_exact_mut(4)
            .zip(indices.par_iter())
            .for_each(|(px, &g_u32)| {
                let label = labels[g_u32 as usize];
                px[0] = (label & 0xff) as u8;
                px[1] = ((label >> 8) & 0xff) as u8;
                px[2] = ((label >> 16) & 0xff) as u8;
                px[3] = 255;
            });

        let (cen_res, lbl_res) = rayon::join(
            || encode_rgba_webp(&cen_rgba, cen_w, cen_h),
            || encode_rgba_webp(&lbl_rgba, width, height),
        );
        let meta = SogShNMeta {
            count: num_centroids,
            bands: sh_bands,
            codebook: cb_codebook,
            files: [
                "shN_centroids.webp".to_owned(),
                "shN_labels.webp".to_owned(),
            ],
        };
        Ok(Some((meta, (cen_res?, lbl_res?))))
    };

    let (core_res, sh_n_res) = rayon::join(encode_core_fn, encode_sh_n_fn);
    let encoded_core = core_res?;
    let (sh_n_meta, sh_n_files) = match sh_n_res? {
        Some((m, f)) => (Some(m), Some(f)),
        None => (None, None),
    };

    let meta = SogMetaV3 {
        version: 3,
        asset: SogAsset {
            generator: "SogScanner 0.2 Turbo".to_owned(),
        },
        count: n,
        means: SogMeansMeta {
            mins,
            maxs,
            files: ["means_l.webp".to_owned(), "means_u.webp".to_owned()],
        },
        scales: SogCodebookMeta {
            codebook: scales_codebook,
            files: ["scales.webp".to_owned()],
        },
        quats: SogFilesMeta {
            files: ["quats.webp".to_owned()],
        },
        sh0: SogCodebookMeta {
            codebook: sh0_codebook,
            files: ["sh0.webp".to_owned()],
        },
        sh_n: sh_n_meta,
    };
    let meta_bytes = serde_json::to_vec(&meta)?;

    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_path = output_path.with_extension("sog.tmp");
    {
        let file = File::create(&tmp_path)
            .with_context(|| format!("Failed to create {}", tmp_path.display()))?;
        let mut zip = StoreZipWriter::new(BufWriter::with_capacity(256 * 1024, file));
        for (name, bytes) in &encoded_core {
            zip.write_entry(name, bytes)?;
        }
        if let Some((cen_webp, lbl_webp)) = &sh_n_files {
            zip.write_entry("shN_centroids.webp", cen_webp)?;
            zip.write_entry("shN_labels.webp", lbl_webp)?;
        }
        zip.write_entry("meta.json", &meta_bytes)?;
        zip.finish()?;
    }
    std::fs::rename(&tmp_path, output_path)?;
    let file_size_bytes = std::fs::metadata(output_path)?.len();

    Ok(SogEncodeReport {
        splat_count: n,
        sh_bands: if sh_n_files.is_some() { sh_bands } else { 0 },
        file_size_bytes,
        width,
        height,
        encode_ms: t0.elapsed().as_millis() as u64,
    })
}

// ---- Minimal PKZIP STORE writer with 256-entry LUT CRC32 ----

struct ZipEntryRecord {
    name: Vec<u8>,
    crc32: u32,
    size: u32,
    local_header_offset: u32,
}

struct StoreZipWriter<W: Write> {
    writer: W,
    offset: u32,
    entries: Vec<ZipEntryRecord>,
}

impl<W: Write> StoreZipWriter<W> {
    fn new(writer: W) -> Self {
        Self {
            writer,
            offset: 0,
            entries: Vec::new(),
        }
    }

    fn write_entry(&mut self, name: &str, data: &[u8]) -> Result<()> {
        let name_bytes = name.as_bytes();
        let size = u32::try_from(data.len()).context("SOG entry exceeds 4 GiB")?;
        let crc = crc32_ieee(data);
        let local_header_offset = self.offset;

        let mut hdr = [0u8; 30];
        hdr[0..4].copy_from_slice(&0x0403_4b50u32.to_le_bytes());
        hdr[4..6].copy_from_slice(&20u16.to_le_bytes());
        hdr[6..8].copy_from_slice(&0x0800u16.to_le_bytes());
        hdr[8..10].copy_from_slice(&0u16.to_le_bytes());
        hdr[14..18].copy_from_slice(&crc.to_le_bytes());
        hdr[18..22].copy_from_slice(&size.to_le_bytes());
        hdr[22..26].copy_from_slice(&size.to_le_bytes());
        hdr[26..28].copy_from_slice(&(name_bytes.len() as u16).to_le_bytes());

        self.writer.write_all(&hdr)?;
        self.writer.write_all(name_bytes)?;
        self.writer.write_all(data)?;

        self.offset = self
            .offset
            .checked_add(30 + name_bytes.len() as u32 + size)
            .context("ZIP archive offset overflow")?;

        self.entries.push(ZipEntryRecord {
            name: name_bytes.to_vec(),
            crc32: crc,
            size,
            local_header_offset,
        });
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        let cd_offset = self.offset;
        let mut cd_size = 0u32;

        for e in &self.entries {
            let mut cdr = [0u8; 46];
            cdr[0..4].copy_from_slice(&0x0201_4b50u32.to_le_bytes());
            cdr[4..6].copy_from_slice(&20u16.to_le_bytes());
            cdr[6..8].copy_from_slice(&20u16.to_le_bytes());
            cdr[8..10].copy_from_slice(&0x0800u16.to_le_bytes());
            cdr[10..12].copy_from_slice(&0u16.to_le_bytes());
            cdr[16..20].copy_from_slice(&e.crc32.to_le_bytes());
            cdr[20..24].copy_from_slice(&e.size.to_le_bytes());
            cdr[24..28].copy_from_slice(&e.size.to_le_bytes());
            cdr[28..30].copy_from_slice(&(e.name.len() as u16).to_le_bytes());
            cdr[42..46].copy_from_slice(&e.local_header_offset.to_le_bytes());

            self.writer.write_all(&cdr)?;
            self.writer.write_all(&e.name)?;
            cd_size += 46 + e.name.len() as u32;
        }

        let count = self.entries.len() as u16;
        let mut eocd = [0u8; 22];
        eocd[0..4].copy_from_slice(&0x0605_4b50u32.to_le_bytes());
        eocd[8..10].copy_from_slice(&count.to_le_bytes());
        eocd[10..12].copy_from_slice(&count.to_le_bytes());
        eocd[12..16].copy_from_slice(&cd_size.to_le_bytes());
        eocd[16..20].copy_from_slice(&cd_offset.to_le_bytes());

        self.writer.write_all(&eocd)?;
        self.writer.flush()?;
        Ok(())
    }
}

fn crc32_table() -> &'static [u32; 256] {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for i in 0..256u32 {
            let mut c = i;
            for _ in 0..8 {
                c = if (c & 1) != 0 {
                    0xedb8_8320u32 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            t[i as usize] = c;
        }
        t
    })
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let table = crc32_table();
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

/// Parse all STORE entries from a PKZIP `.sog` bundle.
#[cfg(test)]
pub fn read_sog_zip_entries(path: &Path) -> Result<HashMap<String, Vec<u8>>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("Failed to read SOG archive {}", path.display()))?;
    let mut entries = HashMap::new();
    let mut pos = 0usize;
    while pos + 30 <= bytes.len() {
        let sig = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        if sig != 0x0403_4b50 {
            break;
        }
        let method = u16::from_le_bytes([bytes[pos + 8], bytes[pos + 9]]);
        let comp_size = u32::from_le_bytes([
            bytes[pos + 18],
            bytes[pos + 19],
            bytes[pos + 20],
            bytes[pos + 21],
        ]) as usize;
        let uncomp_size = u32::from_le_bytes([
            bytes[pos + 22],
            bytes[pos + 23],
            bytes[pos + 24],
            bytes[pos + 25],
        ]) as usize;
        let name_len = u16::from_le_bytes([bytes[pos + 26], bytes[pos + 27]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]) as usize;
        if method != 0 || comp_size != uncomp_size {
            bail!("Unsupported ZIP compression method {method} in SOG archive");
        }
        let name_start = pos + 30;
        let data_start = name_start + name_len + extra_len;
        let data_end = data_start + comp_size;
        if data_end > bytes.len() {
            bail!("Truncated SOG ZIP entry");
        }
        let name = std::str::from_utf8(&bytes[name_start..name_start + name_len])
            .context("Invalid UTF-8 ZIP entry name")?
            .to_owned();
        entries.insert(name, bytes[data_start..data_end].to_vec());
        pos = data_end;
    }
    Ok(entries)
}

/// Bit-accurate PlayCanvas SOG v3 decoder matching `android/app/src/main/assets/viewer/index.js`.
#[cfg(test)]
pub fn decode_sog_v3(path: &Path) -> Result<SogCloud> {
    let entries = read_sog_zip_entries(path)?;
    let meta_bytes = entries
        .get("meta.json")
        .context("Missing meta.json in SOG archive")?;
    let meta: SogMetaV3 = serde_json::from_slice(meta_bytes).context("Failed to parse meta.json")?;
    if meta.version != 3 {
        bail!("Expected SOG version 3, got {}", meta.version);
    }
    let n = meta.count;
    let decode_rgba = |fname: &str| -> Result<Vec<u8>> {
        let data = entries
            .get(fname)
            .with_context(|| format!("Missing texture {fname} in SOG archive"))?;
        let img = image::load_from_memory_with_format(data, image::ImageFormat::WebP)
            .with_context(|| format!("Failed to decode WebP {fname}"))?;
        Ok(img.to_rgba8().into_raw())
    };

    let means_l = decode_rgba(&meta.means.files[0])?;
    let means_u = decode_rgba(&meta.means.files[1])?;
    let quats_px = decode_rgba(&meta.quats.files[0])?;
    let scales_px = decode_rgba(&meta.scales.files[0])?;
    let sh0_px = decode_rgba(&meta.sh0.files[0])?;

    let mut positions = Vec::with_capacity(n * 3);
    let mut rotations = Vec::with_capacity(n * 4);
    let mut log_scales = Vec::with_capacity(n * 3);
    let mut opacities = Vec::with_capacity(n);
    let mut sh0 = Vec::with_capacity(n * 3);

    for i in 0..n {
        let px = i * 4;
        for a in 0..3 {
            let q16 = (means_l[px + a] as u32) | ((means_u[px + a] as u32) << 8);
            let t = (q16 as f32) / 65535.0;
            let lv = meta.means.mins[a] + (meta.means.maxs[a] - meta.means.mins[a]) * t;
            let pos = lv.signum() * (lv.abs().exp() - 1.0);
            positions.push(pos);
        }
        let q = decode_quat_exp_map([quats_px[px], quats_px[px + 1], quats_px[px + 2]]);
        rotations.extend_from_slice(&q);

        for a in 0..3 {
            log_scales.push(meta.scales.codebook[scales_px[px + a] as usize]);
            sh0.push(meta.sh0.codebook[sh0_px[px + a] as usize]);
        }
        let op = (sh0_px[px + 3] as f32 / 204.0).powi(2).clamp(0.0, 1.0);
        opacities.push(op);
    }

    let (sh_bands, sh_rest) = if let Some(sh_n) = &meta.sh_n {
        let rest_count = sh_rest_count(sh_n.bands);
        let sh_coeffs = rest_count / 3;
        let cen_px = decode_rgba(&sh_n.files[0])?;
        let lbl_px = decode_rgba(&sh_n.files[1])?;

        // Reconstruct palette centroids in channel-major [r_0..r_{k-1}, g_0..g_{k-1}, b_0..b_{k-1}]
        let mut palette = vec![0.0f32; sh_n.count * rest_count];
        for c in 0..sh_n.count {
            let dst = c * rest_count;
            for j in 0..sh_coeffs {
                let px = (c * sh_coeffs + j) * 4;
                palette[dst + j] = sh_n.codebook[cen_px[px] as usize];
                palette[dst + sh_coeffs + j] = sh_n.codebook[cen_px[px + 1] as usize];
                palette[dst + sh_coeffs * 2 + j] = sh_n.codebook[cen_px[px + 2] as usize];
            }
        }

        let mut rest = Vec::with_capacity(n * rest_count);
        for i in 0..n {
            let px = i * 4;
            let lbl = (lbl_px[px] as usize)
                | ((lbl_px[px + 1] as usize) << 8)
                | ((lbl_px[px + 2] as usize) << 16);
            let clamped_lbl = lbl.min(sh_n.count.saturating_sub(1));
            let src = clamped_lbl * rest_count;
            rest.extend_from_slice(&palette[src..src + rest_count]);
        }
        (sh_n.bands, rest)
    } else {
        (0, Vec::new())
    };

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

#[cfg(test)]
mod tests {
    use super::*;

    fn make_view(pos: Vec3, target: Vec3) -> ConfidenceView {
        let forward = (target - pos).normalize();
        let down_hint = Vec3::new(0.0, 1.0, 0.0);
        let right = down_hint.cross(forward).normalize();
        let down = forward.cross(right).normalize();
        ConfidenceView {
            pos: [pos.x, pos.y, pos.z],
            r_cw: [
                [right.x, right.y, right.z],
                [down.x, down.y, down.z],
                [forward.x, forward.y, forward.z],
            ],
            tan_half_fov_x: 0.5,
            tan_half_fov_y: 0.375,
            center_uv: [0.5, 0.5],
        }
    }

    #[test]
    fn fisher_multiview_confidence_prunes_underobserved_and_occluded_regions() {
        let mut views = Vec::new();
        for k in 0..10 {
            let theta = -0.8 + (k as f32 / 9.0) * 1.6;
            let pos = Vec3::new(2.0 * theta.sin(), 0.0, -2.0 * theta.cos());
            views.push(make_view(pos, Vec3::ZERO));
        }
        // Extra camera facing strictly away (-Z) so only single-view splats at [0, 0, -5.0] are visible to it
        views.push(make_view(Vec3::new(0.0, 0.0, -3.5), Vec3::new(0.0, 0.0, -5.0)));

        let mut positions = Vec::new();
        let mut rotations = Vec::new();
        let mut log_scales = Vec::new();
        let mut opacities = Vec::new();
        let mut sh0 = Vec::new();

        let push_splat = |positions: &mut Vec<f32>,
                          rotations: &mut Vec<f32>,
                          log_scales: &mut Vec<f32>,
                          opacities: &mut Vec<f32>,
                          sh0: &mut Vec<f32>,
                          p: [f32; 3],
                          s: f32,
                          op: f32| {
            positions.extend_from_slice(&p);
            rotations.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
            log_scales.extend_from_slice(&[s, s, s]);
            opacities.push(op);
            sh0.extend_from_slice(&[0.2, 0.4, 0.6]);
        };

        // 1. Multi-view well-observed foreground wall at z = -0.45 (19 x 9 dense watertight grid)
        let mut fg_count = 0usize;
        for iy in -4..=4 {
            for ix in -9..=9 {
                push_splat(
                    &mut positions,
                    &mut rotations,
                    &mut log_scales,
                    &mut opacities,
                    &mut sh0,
                    [ix as f32 * 0.08, iy as f32 * 0.08, -0.45],
                    -3.3,
                    0.9,
                );
                fg_count += 1;
            }
        }
        assert_eq!(fg_count, 171);

        // 2. Single-view splats (only visible to the 11th backward-facing camera)
        let single_start = opacities.len();
        let single_count = 16usize;
        for k in 0..single_count {
            let off = ((k as f32) - 7.5) * 0.015;
            push_splat(
                &mut positions,
                &mut rotations,
                &mut log_scales,
                &mut opacities,
                &mut sh0,
                [off, (k as f32 % 4.0) * 0.015, -5.0],
                -4.3,
                0.85,
            );
        }

        // 3. Narrow-parallax distant background splats (above foreground wall so unoccluded, far along +Z)
        let bg_start = opacities.len();
        let bg_count = 16usize;
        for k in 0..bg_count {
            let off = ((k as f32) - 7.5) * 0.08;
            push_splat(
                &mut positions,
                &mut rotations,
                &mut log_scales,
                &mut opacities,
                &mut sh0,
                [off, -3.5, 24.0],
                -2.2,
                0.7,
            );
        }

        // 4. Foreground-occluded splats sitting directly behind the opaque foreground wall
        let occ_start = opacities.len();
        let occ_count = 16usize;
        for k in 0..occ_count {
            let off = ((k as f32) - 7.5) * 0.012;
            push_splat(
                &mut positions,
                &mut rotations,
                &mut log_scales,
                &mut opacities,
                &mut sh0,
                [off, 0.0, 0.25],
                -3.3,
                0.85,
            );
        }

        let total = opacities.len();
        let mut cloud = SogCloud {
            positions,
            rotations,
            log_scales,
            opacities,
            sh0,
            sh_bands: 0,
            sh_rest: Vec::new(),
            confidences: vec![1.0; total],
        };

        cloud.compute_multiview_fisher_confidence(&views);
        assert_eq!(cloud.confidences.len(), total);

        for i in 0..fg_count {
            assert!(
                cloud.confidences[i] > 0.60,
                "foreground splat {i} confidence too low: {}",
                cloud.confidences[i]
            );
        }
        for i in single_start..single_start + single_count {
            assert!(
                cloud.confidences[i] < 0.25,
                "single-view splat {i} confidence too high: {}",
                cloud.confidences[i]
            );
        }
        for i in bg_start..bg_start + bg_count {
            assert!(
                cloud.confidences[i] < 0.25,
                "narrow-parallax bg splat {i} confidence too high: {}",
                cloud.confidences[i]
            );
        }
        for i in occ_start..occ_start + occ_count {
            assert!(
                cloud.confidences[i] < 0.25,
                "occluded splat {i} confidence too high: {}",
                cloud.confidences[i]
            );
        }

        let filtered = cloud.filtered_with_confidence(None, 0.02, 0.34);
        assert_eq!(filtered.len(), fg_count);
    }

    #[test]
    fn binary_cache_v2_roundtrips_confidences_and_v1_fallback_works() {
        let mut positions = Vec::new();
        let mut rotations = Vec::new();
        let mut log_scales = Vec::new();
        let mut opacities = Vec::new();
        let mut sh0 = Vec::new();
        let mut confidences = Vec::new();

        // 160 dense, compact, opaque foreground splats around origin
        for ix in 0..5 {
            for iy in 0..8 {
                for iz in 0..4 {
                    positions.extend_from_slice(&[
                        ix as f32 * 0.015,
                        iy as f32 * 0.015,
                        iz as f32 * 0.015,
                    ]);
                    rotations.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
                    log_scales.extend_from_slice(&[-4.5, -4.5, -4.5]);
                    opacities.push(0.90);
                    sh0.extend_from_slice(&[0.3, 0.2, 0.1]);
                    confidences.push(0.75 + ((ix + iy + iz) as f32) * 0.01);
                }
            }
        }
        let dense_count = opacities.len();

        // 8 isolated, bloated, faint background splats far away
        for k in 0..8 {
            let p = (k as f32 + 1.0) * 1.5;
            positions.extend_from_slice(&[p, -p, p * 0.8]);
            rotations.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
            log_scales.extend_from_slice(&[-1.2, -1.2, -1.2]);
            opacities.push(0.08);
            sh0.extend_from_slice(&[0.0, 0.0, 0.0]);
            confidences.push(0.11 + (k as f32) * 0.01);
        }
        let total = opacities.len();

        let cloud = SogCloud {
            positions: positions.clone(),
            rotations: rotations.clone(),
            log_scales: log_scales.clone(),
            opacities: opacities.clone(),
            sh0: sh0.clone(),
            sh_bands: 0,
            sh_rest: Vec::new(),
            confidences: confidences.clone(),
        };

        let dir = tempfile::tempdir().unwrap();
        let v2_path = dir.path().join("v2.sogcache");
        cloud.save_binary_cache(&v2_path).unwrap();

        let mut magic = [0u8; 8];
        {
            let mut f = File::open(&v2_path).unwrap();
            f.read_exact(&mut magic).unwrap();
        }
        assert_eq!(&magic, CACHE_MAGIC_V2);

        let loaded_v2 = SogCloud::load_binary_cache(&v2_path).unwrap();
        assert_eq!(loaded_v2.len(), total);
        assert_eq!(loaded_v2.confidences, confidences);

        // Write a legacy SOGC0001 file without confidences
        let v1_path = dir.path().join("v1.sogcache");
        {
            let f = File::create(&v1_path).unwrap();
            let mut w = BufWriter::new(f);
            w.write_all(CACHE_MAGIC_V1).unwrap();
            w.write_all(&(total as u32).to_le_bytes()).unwrap();
            w.write_all(&[0u8, 0, 0, 0]).unwrap();
            write_f32_slice(&mut w, &positions).unwrap();
            write_f32_slice(&mut w, &rotations).unwrap();
            write_f32_slice(&mut w, &log_scales).unwrap();
            write_f32_slice(&mut w, &opacities).unwrap();
            write_f32_slice(&mut w, &sh0).unwrap();
            w.flush().unwrap();
        }

        let loaded_v1 = SogCloud::load_binary_cache(&v1_path).unwrap();
        assert_eq!(loaded_v1.len(), total);
        assert_eq!(loaded_v1.confidences.len(), total);
        for &c in &loaded_v1.confidences {
            assert!(c.is_finite() && (0.0..=1.0).contains(&c));
        }
        for i in 0..dense_count {
            assert!(
                loaded_v1.confidences[i] > 0.60,
                "v1 dense splat {i} confidence too low: {}",
                loaded_v1.confidences[i]
            );
        }
        for i in dense_count..total {
            assert!(
                loaded_v1.confidences[i] < 0.25,
                "v1 bloated isolated splat {i} confidence too high: {}",
                loaded_v1.confidences[i]
            );
        }

        let filtered_v1 = loaded_v1.filtered_with_confidence(None, 0.02, 0.34);
        assert_eq!(filtered_v1.len(), dense_count);
    }

    #[test]
    fn octahedral_24_preserves_3d_covariance_exactly() {
        let oct = octahedral_24();
        let test_cases: [(Quat, Vec3); 4] = [
            (Quat::from_xyzw(0.2, -0.5, 0.4, 0.7).normalize(), Vec3::new(0.08, 0.35, 1.2)),
            (Quat::from_xyzw(-0.6, 0.3, -0.5, 0.5).normalize(), Vec3::new(0.02, 0.02, 0.9)),
            (Quat::from_xyzw(0.95, 0.1, -0.2, 0.2).normalize(), Vec3::new(0.5, 0.12, 0.04)),
            (Quat::IDENTITY, Vec3::new(0.1, 0.2, 0.3)),
        ];
        for (q, s) in test_cases {
            let r0 = Mat3::from_quat(q);
            let s0 = Mat3::from_diagonal(s * s);
            let cov0 = r0 * s0 * r0.transpose();
            let mut max_w = 0.0f32;
            for &(qp, perm, _) in oct {
                let q1 = (q * qp).normalize();
                max_w = max_w.max(q1.w.abs());
                let r1 = Mat3::from_quat(q1);
                let sp = Vec3::new(s[perm[0]], s[perm[1]], s[perm[2]]);
                let s1 = Mat3::from_diagonal(sp * sp);
                let cov1 = r1 * s1 * r1.transpose();
                let diff = cov1 - cov0;
                let frob = (diff.x_axis.length_squared()
                    + diff.y_axis.length_squared()
                    + diff.z_axis.length_squared())
                .sqrt();
                assert!(
                    frob < 1e-5,
                    "octahedral symmetry violated covariance invariance: frob={frob}"
                );
            }
            // Covering radius of chiral octahedral group guarantees max |w| >= 0.853
            assert!(max_w >= 0.85, "expected max |w| >= 0.85, got {max_w}");
        }
    }

    #[test]
    fn dc_dp_matches_exact_quadratic_1d_dp() {
        let m_bins = 64usize;
        let k = 12usize;
        let mut centers = Vec::with_capacity(m_bins);
        let mut weights = Vec::with_capacity(m_bins);
        for i in 0..m_bins {
            let t = i as f64 / (m_bins - 1) as f64;
            centers.push(-5.0 + 6.5 * t * t + 0.3 * (t * 7.0).sin().abs());
            weights.push(1.0 + 25.0 * (-(t - 0.35).powi(2) * 18.0).exp());
        }
        centers.sort_by(|a, b| a.total_cmp(b));

        let dc_centroids = solve_1d_dp_centroids(&centers, &weights, k);

        // Brute-force O(K * M^2) reference DP
        let mut pref_w = vec![0.0f64; m_bins + 1];
        let mut pref_wx = vec![0.0f64; m_bins + 1];
        let mut pref_wxx = vec![0.0f64; m_bins + 1];
        for i in 0..m_bins {
            pref_w[i + 1] = pref_w[i] + weights[i];
            pref_wx[i + 1] = pref_wx[i] + weights[i] * centers[i];
            pref_wxx[i + 1] = pref_wxx[i] + weights[i] * centers[i] * centers[i];
        }
        let rcost = |a: usize, b: usize| -> f64 {
            let w = pref_w[b + 1] - pref_w[a];
            let wx = pref_wx[b + 1] - pref_wx[a];
            let wxx = pref_wxx[b + 1] - pref_wxx[a];
            (wxx - wx * wx / w).max(0.0)
        };
        let mut dp = vec![vec![f64::INFINITY; m_bins]; k + 1];
        for j in 0..m_bins {
            dp[1][j] = rcost(0, j);
        }
        for m in 2..=k {
            for j in (m - 1)..m_bins {
                for s in (m - 2)..j {
                    let c = dp[m - 1][s] + rcost(s + 1, j);
                    if c < dp[m][j] {
                        dp[m][j] = c;
                    }
                }
            }
        }
        // Compute SSE achieved by dc_centroids
        let mut dc_sse = 0.0f64;
        for i in 0..m_bins {
            let best_d = dc_centroids
                .iter()
                .map(|&c| {
                    let d = centers[i] - c as f64;
                    d * d
                })
                .fold(f64::INFINITY, f64::min);
            dc_sse += weights[i] * best_d;
        }
        let ref_sse = dp[k][m_bins - 1];
        assert!(
            (dc_sse - ref_sse).abs() <= 1e-6 * ref_sse.max(1.0),
            "D&C DP SSE {dc_sse} differs from exact quadratic DP {ref_sse}"
        );
    }

    #[test]
    fn edge_cases_small_clouds_and_non_finite_sanitization() {
        let dir = tempfile::tempdir().unwrap();

        // 1. Small clouds across Hilbert/tile/alignment boundaries (`n = 1, 3, 63, 65`) with SH0 & SH1
        for &n in &[1usize, 3, 63, 65] {
            for &sh_bands in &[0u8, 1u8] {
                let rest_cnt = sh_rest_count(sh_bands);
                let mut positions = Vec::with_capacity(n * 3);
                let mut rotations = Vec::with_capacity(n * 4);
                let mut log_scales = Vec::with_capacity(n * 3);
                let mut opacities = Vec::with_capacity(n);
                let mut sh0 = Vec::with_capacity(n * 3);
                let mut sh_rest = Vec::with_capacity(n * rest_cnt);
                for i in 0..n {
                    let f = i as f32 * 0.07;
                    positions.extend_from_slice(&[f.sin(), f.cos(), f * 0.25]);
                    let q = Quat::from_xyzw(0.2 + f * 0.1, -0.3, 0.4, 0.8).normalize();
                    rotations.extend_from_slice(&[q.w, q.x, q.y, q.z]);
                    log_scales.extend_from_slice(&[-4.0 + (i % 5) as f32 * 0.2, -3.5, -5.0]);
                    opacities.push(0.2 + 0.7 * ((i as f32) / n as f32));
                    sh0.extend_from_slice(&[-0.5 + f * 0.02, 0.1, 0.4]);
                    for k in 0..rest_cnt {
                        sh_rest.push(((i * 7 + k * 3) as f32).sin() * 0.25);
                    }
                }
                let cloud = SogCloud {
                    positions,
                    rotations,
                    log_scales,
                    opacities,
                    sh0,
                    sh_bands,
                    sh_rest,
                    confidences: vec![1.0; n],
                };
                let p = dir.path().join(format!("small_{n}_sh{sh_bands}.sog"));
                let rep = write_sog_v3(&cloud, &p, None, 0.0).unwrap();
                assert_eq!(rep.splat_count, n);
                let dec = decode_sog_v3(&p).unwrap();
                assert_eq!(dec.len(), n);
                assert!(dec.positions.iter().all(|v| v.is_finite()));
                assert!(dec.rotations.iter().all(|v| v.is_finite()));
                assert!(dec.log_scales.iter().all(|v| v.is_finite()));
                assert!(dec.sh0.iter().all(|v| v.is_finite()));
                assert!(dec.sh_rest.iter().all(|v| v.is_finite()));
            }
        }

        // 2. Non-finite & extreme values in attributes + NaN position / NaN scale-opac / 0.0 pruned splat must sanitize cleanly
        let cloud_dirty = SogCloud {
            positions: vec![
                0.1, 0.2, 0.3,
                f32::NAN, 0.0, 0.0,
                -0.2, 0.4, -0.1,
                0.15, -0.1, 0.2,
                0.25, 0.1, -0.2,
            ],
            rotations: vec![
                1e20, -1e20, 0.0, 0.0, // extreme finite quat -> overflow-safe normalize
                1.0, 0.0, 0.0, 0.0,
                f32::NAN, f32::INFINITY, 0.0, 0.0, // NaN quat -> identity
                1.0, 0.0, 0.0, 0.0,
                1.0, 0.0, 0.0, 0.0,
            ],
            log_scales: vec![
                5.0, 5.0, 5.0,
                -3.0, -3.0, -3.0,
                -4.0, 100.0, -100.0,
                f32::NAN, f32::INFINITY, f32::NEG_INFINITY,
                -3.0, -3.0, -3.0,
            ],
            opacities: vec![0.5, 0.9, 2.5, f32::NAN, 0.0],
            sh0: vec![
                f32::NAN, f32::INFINITY, -999.0,
                0.0, 0.0, 0.0,
                0.5, -0.5, 0.2,
                0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
            ],
            sh_bands: 1,
            sh_rest: vec![
                f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e9, -1e9, 0.1, 0.2, -0.3, 0.4,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            confidences: vec![1.0, 1.0, 1.0, 1.0, 1.0],
        };
        let dirty_p = dir.path().join("dirty.sog");
        // Keeps splat 0 and splat 2 via emergency fallback (sanitizing extreme quat/scale & NaN SH/quat),
        // while dropping splat 1 (NaN position), splat 3 (NaN scale/opac), and splat 4 (0.0 pruned outlier)
        let rep = write_sog_v3(&cloud_dirty, &dirty_p, None, 0.0).unwrap();
        assert_eq!(rep.splat_count, 2);
        let dec = decode_sog_v3(&dirty_p).unwrap();
        assert_eq!(dec.len(), 2);
        assert!(dec.positions.iter().all(|v| v.is_finite()));
        assert!(dec.rotations.iter().all(|v| v.is_finite()));
        assert!(dec.log_scales.iter().all(|v| v.is_finite()));
        assert!(dec.sh0.iter().all(|v| v.is_finite()));
        assert!(dec.sh_rest.iter().all(|v| v.is_finite()));
        for i in 0..dec.len() {
            let q = &dec.rotations[i * 4..i * 4 + 4];
            let nrm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
            assert!((nrm - 1.0).abs() < 1e-3, "non-unit decoded quat norm {nrm}");
        }

        // 3. All-NaN positions cloud must error cleanly rather than re-admitting NaN splats
        let all_nan = SogCloud {
            positions: vec![f32::NAN, 0.0, 0.0, f32::INFINITY, 1.0, 2.0],
            rotations: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            log_scales: vec![-3.0; 6],
            opacities: vec![0.9, 0.9],
            sh0: vec![0.0; 6],
            sh_bands: 0,
            sh_rest: Vec::new(),
            confidences: vec![1.0, 1.0],
        };
        let nan_p = dir.path().join("all_nan.sog");
        assert!(write_sog_v3(&all_nan, &nan_p, None, 0.0).is_err());
    }

    #[test]
    fn pras_cauchy_schwarz_pruning_matches_exhaustive_24_search() {
        let oct = octahedral_24();
        const INV_EXPMAP_SCALE: f32 = FRAC_PI_2 / 127.0;

        for seed in 0u32..120 {
            let f = |k: u32| -> f32 {
                let x = ((seed.wrapping_mul(1_664_525).wrapping_add(k * 1_013_904_223)) >> 8) as f32;
                (x / 16_777_216.0) * 2.0 - 1.0
            };
            let q_base = Quat::from_xyzw(f(1), f(2), f(3), f(4)).normalize();
            let avg_e = [f(5) * 90.0, f(6) * 90.0, f(7) * 90.0];
            let avg_s = [(f(8) + 1.0) * 127.0, (f(9) + 1.0) * 127.0, (f(10) + 1.0) * 127.0];
            let s_f = [(f(11) + 1.0) * 127.0, (f(12) + 1.0) * 127.0, (f(13) + 1.0) * 127.0];

            let mut s_costs = [0.0f32; 6];
            let mut min_s_cost = f32::INFINITY;
            for (p_idx, perm) in OCT_PERMS.iter().enumerate() {
                let ds0 = s_f[perm[0]] - avg_s[0];
                let ds1 = s_f[perm[1]] - avg_s[1];
                let ds2 = s_f[perm[2]] - avg_s[2];
                let sc = 0.65 * (ds0 * ds0 + ds1 * ds1 + ds2 * ds2);
                s_costs[p_idx] = sc;
                min_s_cost = min_s_cost.min(sc);
            }

            // Exhaustive brute-force minimum over all 24 octahedral symmetries
            let mut brute_best_cost = f32::INFINITY;
            for &(qp, _, p_idx) in oct {
                let e = unit_quat_to_expmap_127(q_base * qp);
                let de0 = e[0] - avg_e[0];
                let de1 = e[1] - avg_e[1];
                let de2 = e[2] - avg_e[2];
                let cost = (de0 * de0 + de1 * de1 + de2 * de2)
                    + s_costs[p_idx]
                    + 0.12 * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
                if cost < brute_best_cost {
                    brute_best_cost = cost;
                }
            }

            // Exact Cauchy-Schwarz pruned search (mirrors fill_attrs)
            let a_sq = avg_e[0] * avg_e[0] + avg_e[1] * avg_e[1] + avg_e[2] * avg_e[2];
            let a_center = a_sq.sqrt() * (1.0 / 1.12);
            let base_a_cost = a_sq * (0.12 / 1.12);
            let mut best_cost = f32::INFINITY;
            let mut w_min = -1.0f32;
            for &(qp, _, p_idx) in oct {
                if s_costs[p_idx] >= best_cost {
                    continue;
                }
                let w = q_base.w * qp.w - q_base.x * qp.x - q_base.y * qp.y - q_base.z * qp.z;
                if w.abs() <= w_min {
                    continue;
                }
                let e = unit_quat_to_expmap_127(q_base * qp);
                let de0 = e[0] - avg_e[0];
                let de1 = e[1] - avg_e[1];
                let de2 = e[2] - avg_e[2];
                let cost = (de0 * de0 + de1 * de1 + de2 * de2)
                    + s_costs[p_idx]
                    + 0.12 * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
                if cost < best_cost {
                    best_cost = cost;
                    let rem = (best_cost - min_s_cost - base_a_cost).max(0.0);
                    let r_max = a_center + (rem * (1.0 / 1.12)).sqrt();
                    w_min = if r_max < 127.0 {
                        (r_max * INV_EXPMAP_SCALE).cos() - 1e-5
                    } else {
                        -1.0
                    };
                }
            }

            assert!(
                (best_cost - brute_best_cost).abs() <= 1e-3 * brute_best_cost.max(1.0),
                "seed {seed}: pruned cost {best_cost} != exhaustive {brute_best_cost}"
            );
        }
    }
}
