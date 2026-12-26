use crate::sog::{SogCloud, SogEncodeReport, write_sog_v3};
use anyhow::Result;
use glam::{Quat, Vec3};
use std::f32::consts::TAU;
use std::path::Path;

const SH_C0: f32 = 0.282_094_79;

fn rgb_to_dc(r: f32, g: f32, b: f32) -> [f32; 3] {
    [
        (r - 0.5) / SH_C0,
        (g - 0.5) / SH_C0,
        (b - 0.5) / SH_C0,
    ]
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    let h6 = (h.rem_euclid(1.0)) * 6.0;
    let c = v * s;
    let x = c * (1.0 - ((h6 % 2.0) - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h6 as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    (r + m, g + m, b + m)
}

/// Generates a rich procedural 3D sculpture (iridescent trefoil knot + pedestal + orbital dust)
/// as a PlayCanvas SOG v3 file, so the app ships with an immediate offline 3D demo.
pub fn generate_demo_sog(output_path: &Path) -> Result<SogEncodeReport> {
    let mut positions = Vec::new();
    let mut rotations = Vec::new();
    let mut log_scales = Vec::new();
    let mut opacities = Vec::new();
    let mut sh0 = Vec::new();

    // 1. Trefoil torus knot sculpture (12,000 anisotropic splats aligned to surface tangents)
    let u_steps = 300;
    let v_steps = 40;
    let tube_r = 0.14f32;

    let knot_pos = |u: f32| -> Vec3 {
        let p = 2.0 * u;
        let q = 3.0 * u;
        let r = 0.48 + 0.22 * q.cos();
        // PLY space is Y-down, so negate Y to stand upright in PlayCanvas
        Vec3::new(r * p.cos(), -(0.24 * q.sin() + 0.08), r * p.sin())
    };

    for iu in 0..u_steps {
        let u = (iu as f32 / u_steps as f32) * TAU;
        let c = knot_pos(u);
        let c_next = knot_pos(u + 0.005);
        let tangent = (c_next - c).normalize();
        let up = if tangent.y.abs() < 0.9 {
            Vec3::Y
        } else {
            Vec3::X
        };
        let normal = tangent.cross(up).normalize();
        let binormal = tangent.cross(normal).normalize();

        for iv in 0..v_steps {
            let v = (iv as f32 / v_steps as f32) * TAU;
            let radial = normal * v.cos() + binormal * v.sin();
            let pos = c + radial * tube_r;

            let bitangent = (-normal * v.sin() + binormal * v.cos()).normalize();
            let rot = Quat::from_mat3(&glam::Mat3::from_cols(tangent, radial, bitangent));

            // Iridescent cyan -> violet -> amber palette modulated by surface angle
            let hue = (u / TAU + 0.12 * v.cos() + 0.52).rem_euclid(1.0);
            let light = 0.55 + 0.40 * (0.5 - 0.5 * radial.y);
            let (r, g, b) = hsv_to_rgb(hue, 0.72, light.clamp(0.18, 0.98));
            let dc = rgb_to_dc(r, g, b);

            positions.extend_from_slice(&[pos.x, pos.y, pos.z]);
            rotations.extend_from_slice(&[rot.w, rot.x, rot.y, rot.z]);
            log_scales.extend_from_slice(&[(-3.65f32), (-3.75f32), (-4.75f32)]);
            opacities.push(0.92);
            sh0.extend_from_slice(&dc);
        }
    }

    // 2. Subtle dark matte studio base disc beneath the sculpture (~2,500 splats)
    let rings = 25;
    let base_y = 0.42f32; // Y-down => +0.42 is below the knot
    for ir in 1..=rings {
        let frac = ir as f32 / rings as f32;
        let radius = frac * 0.88;
        let count = (ir * 8).max(12);
        for ia in 0..count {
            let ang = (ia as f32 / count as f32) * TAU;
            let pos = Vec3::new(radius * ang.cos(), base_y, radius * ang.sin());
            let shade = (0.16 + 0.12 * (1.0 - frac)).clamp(0.08, 0.30);
            let dc = rgb_to_dc(shade * 0.95, shade, shade * 1.12);

            positions.extend_from_slice(&[pos.x, pos.y, pos.z]);
            rotations.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
            log_scales.extend_from_slice(&[-3.2, -5.2, -3.2]);
            opacities.push((0.85 * (1.0 - 0.65 * frac * frac)).clamp(0.15, 0.85));
            sh0.extend_from_slice(&dc);
        }
    }

    let n = opacities.len();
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

    if let Some(parent) = output_path.parent() {
        let cache_path = parent.join("raw.sogcache");
        if let Err(e) = cloud.save_binary_cache(&cache_path) {
            log::warn!("Failed to write demo raw.sogcache: {e:#}");
        }
    }

    write_sog_v3(&cloud, output_path, None, 0.02)
}
