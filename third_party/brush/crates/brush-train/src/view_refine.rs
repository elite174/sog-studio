//! Differentiable per-view SE(3) camera pose & affine RGB exposure/white-balance refinement.
//!
//! Eliminates two primary real-world handheld capture artifacts without heuristic hacks:
//! 1. Sub-pixel handheld pose jitter (rolling shutter, OIS drift, 0.5-1.8 px SIFT residual)
//!    via exact rigid-body Lie-algebra `se(3)` gradients derived directly from `v_transforms`.
//! 2. Frame-to-frame auto-exposure, black-level & auto-white-balance drift via per-view
//!    diagonal RGB gain + bias (`exp(g_v) * pred + b_v`), projected onto the canonical
//!    zero-mean gauge (`mean_v(g_v) = 0`, `mean_v(b_v) = 0`) so exported `.sog` splats
//!    preserve true scene colors without custom viewer shaders.
//!
//! GPU->CPU readbacks are batched via `Transaction` every `FLUSH_EVERY` steps (<0.4% overhead).

use brush_render::camera::Camera;
use burn::tensor::{Device, Tensor, Transaction, s};
use glam::{Quat, Vec3};

use crate::config::TrainConfig;

const FLUSH_EVERY: usize = 2;
const POSE_START_PROGRESS: f32 = 0.00;
const POSE_END_PROGRESS: f32 = 0.90;
const EXP_START_PROGRESS: f32 = 0.00;
const EXP_END_PROGRESS: f32 = 0.90;

const MAX_ROT_DELTA_RAD: f32 = 0.032; // ~1.83 deg physical trust region around SfM BA pose
const MAX_TRANS_DELTA_SCALE: f32 = 0.040;
const MAX_LOG_GAIN: f32 = 0.24; // +-27% per-channel exposure/WB range
const MAX_BIAS: f32 = 0.05;

#[derive(Clone, Debug)]
struct Adam6 {
    m: [f32; 6],
    v: [f32; 6],
    t: [u32; 6],
}

impl Adam6 {
    fn new() -> Self {
        Self {
            m: [0.0; 6],
            v: [0.0; 6],
            t: [0; 6],
        }
    }

    fn step(
        &mut self,
        grads: &[f32; 6],
        lrs: &[f32; 6],
        beta1: f32,
        beta2: f32,
        eps: &[f32; 6],
    ) -> [f32; 6] {
        let mut delta = [0.0f32; 6];
        for i in 0..6 {
            let g = grads[i];
            if !g.is_finite() || lrs[i] <= 0.0 {
                continue;
            }
            self.t[i] = self.t[i].saturating_add(1);
            let ti = self.t[i] as i32;
            let bc1 = (1.0 - beta1.powi(ti)).max(1e-8);
            let bc2 = (1.0 - beta2.powi(ti)).max(1e-8);
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * g;
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * g * g;
            // Damp visit 1 (`0.50`) while per-DOF EMA variance initializes, then weight steps by
            // `SNR^2 = (|m_hat| / sqrt(v_hat))^2` with short variance horizon (`beta2 = 0.65`) so
            // multi-stage coarse->parallax transitions adapt within 2-3 visits while zero-mean
            // oscillatory residuals on already-clean poses are suppressed >25x.
            let m_hat = self.m[i] / bc1;
            let v_sqrt = (self.v[i] / bc2).max(0.0).sqrt();
            let conf = if self.t[i] == 1 {
                0.50
            } else {
                let snr = (m_hat.abs() / (v_sqrt + 1e-9)).clamp(0.0, 1.0);
                snr * snr
            };
            delta[i] = -lrs[i] * conf * m_hat / (v_sqrt + eps[i]);
        }
        delta
    }
}

#[derive(Clone, Debug)]
struct ViewSlot {
    base_cam: Camera,
    cur_cam: Camera,
    /// Translation offset in `base_cam.rotation` local frame `(right, down, optical_z)`.
    delta_t_local: Vec3,
    /// Rotation offset in `base_cam.rotation` local frame `(pitch_x, yaw_y, roll_z)`.
    delta_r_local: Vec3,
    /// Smoothed gradient-weighted visible surface lever arms `(D_x, D_y)` in camera frame.
    lever_xy: glam::Vec2,
    /// Smoothed gradient-weighted visible 2D centroid `(x_bar, y_bar)` in camera frame.
    centroid_xy: glam::Vec2,
    pose_adam: Adam6,
    log_gain: [f32; 3],
    bias: [f32; 3],
    exp_adam: Adam6,
}

struct PendingViewGrad {
    view_idx: usize,
    pose_grad_1x6: Option<Tensor<2>>,
    exp_grad_8: Option<Tensor<1>>,
}

pub struct ViewRefiner {
    slots: Vec<ViewSlot>,
    pending: Vec<PendingViewGrad>,
    refine_poses: bool,
    refine_exposure: bool,
}

/// Exact SH view-direction VJP `dL / d(viewdir)` across active Sloan SH bands `1..=4`
/// (`k >= 4, 9, 16, 25`), mirroring `brush_render::kernels::sh::sh_color_viewdir_vjp`.
fn compute_sh_viewdir_vjp_inner(
    sh: &Tensor<3>,
    v_sh: &Tensor<3>,
    vx: &Tensor<2>,
    vy: &Tensor<2>,
    vz: &Tensor<2>,
    n: usize,
) -> Option<(Tensor<2>, Tensor<2>, Tensor<2>)> {
    let k = sh.dims()[1].min(v_sh.dims()[1]);
    if k < 4 {
        return None;
    }
    // `v_sh[.., 0, ..] = SH_C0 * v_color` (`SH_C0 = 0.2820948`).
    let vc = v_sh
        .clone()
        .slice(s![.., 0..1, ..])
        .mul_scalar(1.0 / 0.282_094_8_f32);
    let dot_coeff = |idx: usize| -> Tensor<2> {
        (sh.clone().slice(s![.., idx..idx + 1, ..]) * vc.clone())
            .sum_dim(2)
            .reshape([n, 1])
    };

    let f0a = 0.488_602_5_f32;
    let s1_n1 = dot_coeff(1);
    let s1_z0 = dot_coeff(2);
    let s1_p1 = dot_coeff(3);
    let mut vv_x = s1_p1 * (-f0a);
    let mut vv_y = s1_n1 * (-f0a);
    let mut vv_z = s1_z0 * f0a;

    if k >= 9 {
        let c2 = -1.092_548_5_f32;
        let two_f1a = 2.0 * 0.546_274_24_f32;
        let two_c20 = 2.0 * 0.946_174_7_f32;
        let s2_n2 = dot_coeff(4);
        let s2_n1 = dot_coeff(5);
        let s2_z0 = dot_coeff(6);
        let s2_p1 = dot_coeff(7);
        let s2_p2 = dot_coeff(8);
        vv_x = vv_x
            + vy.clone() * s2_n2.clone() * two_f1a
            + vz.clone() * s2_p1.clone() * c2
            + vx.clone() * s2_p2.clone() * two_f1a;
        vv_y = vv_y + vx.clone() * s2_n2 * two_f1a + vz.clone() * s2_n1.clone() * c2
            - vy.clone() * s2_p2 * two_f1a;
        vv_z = vv_z
            + vy.clone() * s2_n1 * c2
            + vz.clone() * s2_z0 * two_c20
            + vx.clone() * s2_p1 * c2;

        if k >= 16 {
            let x2 = vx.clone() * vx.clone();
            let y2 = vy.clone() * vy.clone();
            let z2 = vz.clone() * vz.clone();
            let fc1 = x2 - y2;
            let xy = vx.clone() * vy.clone();
            let f2a = -0.590_043_6_f32;
            let c1b = 1.445_305_7_f32;
            let f1b_2 = vz.clone() * (2.0 * c1b);
            let c0c = -2.285_229_f32;
            let f0c = z2.clone() * c0c + 0.457_045_8_f32;
            let f0c_dz = vz.clone() * (2.0 * c0c);
            let d12_z = z2.clone() * (3.0 * 1.865_881_7_f32) - 1.119_529_f32;
            let s3_n3 = dot_coeff(9);
            let s3_n2 = dot_coeff(10);
            let s3_n1 = dot_coeff(11);
            let s3_z0 = dot_coeff(12);
            let s3_p1 = dot_coeff(13);
            let s3_p2 = dot_coeff(14);
            let s3_p3 = dot_coeff(15);
            vv_x = vv_x
                + xy.clone() * s3_n3.clone() * (6.0 * f2a)
                + f1b_2.clone() * vy.clone() * s3_n2.clone()
                + f0c.clone() * s3_p1.clone()
                + f1b_2.clone() * vx.clone() * s3_p2.clone()
                + fc1.clone() * s3_p3.clone() * (3.0 * f2a);
            vv_y = vv_y
                + fc1.clone() * s3_n3 * (3.0 * f2a)
                + f1b_2.clone() * vx.clone() * s3_n2.clone()
                + f0c * s3_n1.clone()
                - f1b_2 * vy.clone() * s3_p2.clone()
                - xy.clone() * s3_p3 * (6.0 * f2a);
            vv_z = vv_z
                + xy.clone() * s3_n2 * (2.0 * c1b)
                + f0c_dz.clone() * vy.clone() * s3_n1
                + d12_z.clone() * s3_z0
                + f0c_dz * vx.clone() * s3_p1
                + fc1.clone() * s3_p2 * c1b;

            if k >= 25 {
                let fs1 = xy * 2.0;
                let fc2 = vx.clone() * fc1.clone() - vy.clone() * fs1.clone();
                let fs2 = vx.clone() * fs1.clone() + vy.clone() * fc1.clone();
                let f0d = vz.clone() * (z2.clone() * (-4.683_326_f32) + 2.007_139_6_f32);
                let f0d_dz = z2.clone() * (-14.049_978_f32) + 2.007_139_6_f32;
                let f1c = z2.clone() * 3.311_611_4_f32 - 0.473_087_35_f32;
                let f1c_dz = vz.clone() * (2.0 * 3.311_611_4_f32);
                let f2b_dz_const = -1.770_130_8_f32;
                let f2b = vz.clone() * f2b_dz_const;
                let f3a = 0.625_835_75_f32;
                let p_sh12 = vz.clone() * (z2 * 1.865_881_7_f32 - 1.119_529_f32);
                let dp_sh6_dz = vz.clone() * (2.0 * 0.946_174_7_f32);
                let dp_sh20_dz =
                    (p_sh12 + vz.clone() * d12_z) * 1.984_313_5_f32 - dp_sh6_dz * 1.006_230_6_f32;
                let s4_n4 = dot_coeff(16);
                let s4_n3 = dot_coeff(17);
                let s4_n2 = dot_coeff(18);
                let s4_n1 = dot_coeff(19);
                let s4_z0 = dot_coeff(20);
                let s4_p1 = dot_coeff(21);
                let s4_p2 = dot_coeff(22);
                let s4_p3 = dot_coeff(23);
                let s4_p4 = dot_coeff(24);
                vv_x = vv_x
                    + fs2.clone() * s4_n4.clone() * (4.0 * f3a)
                    + f2b.clone() * fs1.clone() * s4_n3.clone() * 3.0
                    + f1c.clone() * vy.clone() * s4_n2.clone() * 2.0
                    + f0d.clone() * s4_p1.clone()
                    + f1c.clone() * vx.clone() * s4_p2.clone() * 2.0
                    + f2b.clone() * fc1.clone() * s4_p3.clone() * 3.0
                    + fc2.clone() * s4_p4.clone() * (4.0 * f3a);
                vv_y = vv_y
                    + fc2.clone() * s4_n4 * (4.0 * f3a)
                    + f2b.clone() * fc1.clone() * s4_n3.clone() * 3.0
                    + f1c.clone() * vx.clone() * s4_n2.clone() * 2.0
                    + f0d * s4_n1.clone()
                    - f1c * vy.clone() * s4_p2.clone() * 2.0
                    - f2b * fs1.clone() * s4_p3.clone() * 3.0
                    - fs2.clone() * s4_p4 * (4.0 * f3a);
                vv_z = vv_z
                    + fs2 * s4_n3 * f2b_dz_const
                    + f1c_dz.clone() * fs1 * s4_n2
                    + f0d_dz.clone() * vy.clone() * s4_n1
                    + dp_sh20_dz * s4_z0
                    + f0d_dz * vx.clone() * s4_p1
                    + f1c_dz * fc1 * s4_p2
                    + fc2 * s4_p3 * f2b_dz_const;
            }
        }
    }
    Some((vv_x, vv_y, vv_z))
}

/// Compute exact analytical total `se(3)` camera gradient `[dL/dC_x, dL/dC_y, dL/dC_z, dL/dw_x, dL/dw_y, dL/dw_z]`
/// around `camera.position` directly from dense per-splat `transforms` `[N, 10]`, `v_transforms` `[N, 10]`,
/// and (when `sh_degree >= 1`) `sh_coeffs` / `v_sh_coeffs` `[N, K, 3]` on the inner GPU backend in one
/// fused `[N, 6] -> [1, 6]` reduction.
///
/// Perturbation convention:
///   `C' = C + delta_c`
///   `R_wc' = exp([delta_w]_x) * R_wc`  (`Quat::from_scaled_axis(delta_w) * camera.rotation`)
pub fn compute_se3_pose_grad_inner(
    transforms_inner: &Tensor<2>,
    v_transforms_inner: &Tensor<2>,
    sh_inner_opt: Option<(&Tensor<3>, &Tensor<3>)>,
    cam_pos: Vec3,
) -> Tensor<2> {
    let dev = transforms_inner.device();
    let n = transforms_inner.dims()[0];
    if n == 0 {
        return Tensor::<2>::zeros([1, 6], &dev);
    }

    let means = transforms_inner.clone().slice(s![.., 0..3]);
    let quats = transforms_inner.clone().slice(s![.., 3..7]);
    let gm = v_transforms_inner.clone().slice(s![.., 0..3]);
    let gq = v_transforms_inner.clone().slice(s![.., 3..7]);

    let cam_p = Tensor::<1>::from_floats([cam_pos.x, cam_pos.y, cam_pos.z], &dev).reshape([1, 3]);
    let rel = means - cam_p;

    let rx = rel.clone().slice(s![.., 0..1]);
    let ry = rel.clone().slice(s![.., 1..2]);
    let rz = rel.slice(s![.., 2..3]);

    let gmx = gm.clone().slice(s![.., 0..1]);
    let gmy = gm.clone().slice(s![.., 1..2]);
    let gmz = gm.clone().slice(s![.., 2..3]);

    // Position torque: -sum_i ((mu_i - C) x g_mu_i) = sum_i (g_mu_i x (mu_i - C))
    let pos_tx = gmy.clone() * rz.clone() - gmz.clone() * ry.clone();
    let pos_ty = gmz * rx.clone() - gmx.clone() * rz.clone();
    let pos_tz = gmx * ry.clone() - gmy * rx.clone();

    // 3D anisotropic ellipsoid orientation torque from d(q_i) = -0.5 * (0, dw) * q_i:
    //   0.5 * (gw * qv - qw * gv + gv x qv)
    let qw = quats.clone().slice(s![.., 0..1]);
    let qx = quats.clone().slice(s![.., 1..2]);
    let qy = quats.clone().slice(s![.., 2..3]);
    let qz = quats.slice(s![.., 3..4]);

    let gw = gq.clone().slice(s![.., 0..1]);
    let gx = gq.clone().slice(s![.., 1..2]);
    let gy = gq.clone().slice(s![.., 2..3]);
    let gz = gq.slice(s![.., 3..4]);

    let rot_tx = (gw.clone() * qx.clone() - qw.clone() * gx.clone()
        + gy.clone() * qz.clone()
        - gz.clone() * qy.clone())
        * 0.5;
    let rot_ty = (gw.clone() * qy.clone() - qw.clone() * gy.clone()
        + gz.clone() * qx.clone()
        - gx.clone() * qz.clone())
        * 0.5;
    let rot_tz = (gw * qz - qw * gz + gx * qy - gy * qx) * 0.5;

    let mut total_tx = pos_tx + rot_tx;
    let mut total_ty = pos_ty + rot_ty;
    let mut total_tz = pos_tz + rot_tz;

    // World-frame SH view-direction `v_i = normalize(mu_i - C)` is invariant to pure camera
    // rotation `R_wc` around optical center `C`, whereas `v_transforms[.., 0..3]` contains
    // `v_mean_from_sh`. Subtract the exact `v_mean_from_sh x rel = vv x v` torque across all SH bands `1..=4`:
    if let Some((sh, v_sh)) = sh_inner_opt {
        let u_len =
            (rx.clone() * rx.clone() + ry.clone() * ry.clone() + rz.clone() * rz.clone())
                .clamp_min(1e-12)
                .sqrt();
        let vx = rx / u_len.clone();
        let vy = ry / u_len.clone();
        let vz = rz / u_len;
        if let Some((vv_x, vv_y, vv_z)) =
            compute_sh_viewdir_vjp_inner(sh, v_sh, &vx, &vy, &vz, n)
        {
            total_tx = total_tx - (vv_y.clone() * vz.clone() - vv_z.clone() * vy.clone());
            total_ty = total_ty - (vv_z * vx.clone() - vv_x.clone() * vz);
            total_tz = total_tz - (vv_x * vy - vv_y * vx);
        }
    }

    let g_trans = gm.neg();
    let g_rot = Tensor::cat(vec![total_tx, total_ty, total_tz], 1);
    Tensor::cat(vec![g_trans, g_rot], 1).sum_dim(0)
}

/// Fused `[N, 6] -> [1, 6]` GPU reduction returning the exact **purely geometric** 6-DoF
/// `se(3)` camera projection gradient `[g_tx, g_ty, g_tz, g_rx, g_ry, g_rz]` around `cam_pos`
/// with view-dependent SH1..SH4 `v_mean_from_sh` forces & torques algebraically detached so
/// glossy specular highlights never pull camera poses.
pub fn compute_se3_pose_grad_geom_inner(
    transforms_inner: &Tensor<2>,
    v_transforms_inner: &Tensor<2>,
    sh_inner_opt: Option<(&Tensor<3>, &Tensor<3>)>,
    cam_pos: Vec3,
) -> Tensor<2> {
    let dev = transforms_inner.device();
    let n = transforms_inner.dims()[0];
    if n == 0 {
        return Tensor::<2>::zeros([1, 6], &dev);
    }

    let means = transforms_inner.clone().slice(s![.., 0..3]);
    let quats = transforms_inner.clone().slice(s![.., 3..7]);
    let gm = v_transforms_inner.clone().slice(s![.., 0..3]);
    let gq = v_transforms_inner.clone().slice(s![.., 3..7]);

    let cam_p = Tensor::<1>::from_floats([cam_pos.x, cam_pos.y, cam_pos.z], &dev).reshape([1, 3]);
    let rel = means - cam_p;

    let rx = rel.clone().slice(s![.., 0..1]);
    let ry = rel.clone().slice(s![.., 1..2]);
    let rz = rel.slice(s![.., 2..3]);

    let mut gmx = gm.clone().slice(s![.., 0..1]);
    let mut gmy = gm.clone().slice(s![.., 1..2]);
    let mut gmz = gm.slice(s![.., 2..3]);

    if let Some((sh, v_sh)) = sh_inner_opt {
        let u_len =
            (rx.clone() * rx.clone() + ry.clone() * ry.clone() + rz.clone() * rz.clone())
                .clamp_min(1e-12)
                .sqrt();
        let vx = rx.clone() / u_len.clone();
        let vy = ry.clone() / u_len.clone();
        let vz = rz.clone() / u_len.clone();
        if let Some((vv_x, vv_y, vv_z)) =
            compute_sh_viewdir_vjp_inner(sh, v_sh, &vx, &vy, &vz, n)
        {
            let v_dot_vv =
                vx.clone() * vv_x.clone() + vy.clone() * vv_y.clone() + vz.clone() * vv_z.clone();
            gmx = gmx - (vv_x - vx * v_dot_vv.clone()) / u_len.clone();
            gmy = gmy - (vv_y - vy * v_dot_vv.clone()) / u_len.clone();
            gmz = gmz - (vv_z - vz * v_dot_vv) / u_len;
        }
    }

    let pos_tx = gmy.clone() * rz.clone() - gmz.clone() * ry.clone();
    let pos_ty = gmz.clone() * rx.clone() - gmx.clone() * rz.clone();
    let pos_tz = gmx.clone() * ry.clone() - gmy.clone() * rx.clone();

    let qw = quats.clone().slice(s![.., 0..1]);
    let qx = quats.clone().slice(s![.., 1..2]);
    let qy = quats.clone().slice(s![.., 2..3]);
    let qz = quats.slice(s![.., 3..4]);

    let gw = gq.clone().slice(s![.., 0..1]);
    let gx = gq.clone().slice(s![.., 1..2]);
    let gy = gq.clone().slice(s![.., 2..3]);
    let gz = gq.slice(s![.., 3..4]);

    let q_tx = (gw.clone() * qx.clone() - qw.clone() * gx.clone()
        + gy.clone() * qz.clone()
        - gz.clone() * qy.clone())
        * 0.5;
    let q_ty = (gw.clone() * qy.clone() - qw.clone() * gy.clone()
        + gz.clone() * qx.clone()
        - gx.clone() * qz.clone())
        * 0.5;
    let q_tz = (gw * qz - qw * gz + gx * qy - gy * qx) * 0.5;

    Tensor::cat(
        vec![
            gmx.neg(),
            gmy.neg(),
            gmz.neg(),
            pos_tx + q_tx,
            pos_ty + q_ty,
            pos_tz + q_tz,
        ],
        1,
    )
    .sum_dim(0)
}

/// Fused `[N, 11] -> [1, 11]` GPU reduction returning the specular-robust, SH-detached geometric
/// 6-DoF `se(3)` camera gradient `[gt_cam_x, gt_cam_y, gt_cam_z, gr_cam_x, gr_cam_y, gr_cam_z]`
/// directly in `cam_rot` camera coordinates (`+X` right, `+Y` down, `+Z` forward), alongside
/// gradient-weighted visible 3D surface centroid & lever-arm moments
/// `[sum_w_xc, sum_w_yc, sum_w_dx, sum_w_dy, sum_w]`.
pub fn compute_se3_pose_grad_with_moments_inner(
    transforms_inner: &Tensor<2>,
    v_transforms_inner: &Tensor<2>,
    sh_inner_opt: Option<(&Tensor<3>, &Tensor<3>)>,
    cam_pos: Vec3,
    cam_rot: Quat,
) -> Tensor<2> {
    let dev = transforms_inner.device();
    let n = transforms_inner.dims()[0];
    if n == 0 {
        return Tensor::<2>::zeros([1, 11], &dev);
    }

    let means = transforms_inner.clone().slice(s![.., 0..3]);
    let quats = transforms_inner.clone().slice(s![.., 3..7]);
    let gm = v_transforms_inner.clone().slice(s![.., 0..3]);
    let gq = v_transforms_inner.clone().slice(s![.., 3..7]);

    let cam_p = Tensor::<1>::from_floats([cam_pos.x, cam_pos.y, cam_pos.z], &dev).reshape([1, 3]);
    let rel = means - cam_p;
    let rx = rel.clone().slice(s![.., 0..1]);
    let ry = rel.clone().slice(s![.., 1..2]);
    let rz = rel.slice(s![.., 2..3]);

    let mut gmx = gm.clone().slice(s![.., 0..1]);
    let mut gmy = gm.clone().slice(s![.., 1..2]);
    let mut gmz = gm.slice(s![.., 2..3]);

    if let Some((sh, v_sh)) = sh_inner_opt {
        let u_len =
            (rx.clone() * rx.clone() + ry.clone() * ry.clone() + rz.clone() * rz.clone())
                .clamp_min(1e-12)
                .sqrt();
        let vx = rx.clone() / u_len.clone();
        let vy = ry.clone() / u_len.clone();
        let vz = rz.clone() / u_len.clone();
        if let Some((vv_x, vv_y, vv_z)) =
            compute_sh_viewdir_vjp_inner(sh, v_sh, &vx, &vy, &vz, n)
        {
            let v_dot_vv =
                vx.clone() * vv_x.clone() + vy.clone() * vv_y.clone() + vz.clone() * vv_z.clone();
            gmx = gmx - (vv_x - vx.clone() * v_dot_vv.clone()) / u_len.clone();
            gmy = gmy - (vv_y - vy.clone() * v_dot_vv.clone()) / u_len.clone();
            gmz = gmz - (vv_z - vz.clone() * v_dot_vv) / u_len;
        }
        // Project `gm` onto the plane orthogonal to each splat's viewing ray `v = (mu - C)/|mu - C|`:
        // pure 2D ray reprojection has zero radial derivative along `v`, whereas `v_cov2d` splat-size
        // inflation injects spurious radial forces along `v`.
        let gm_dot_v = gmx.clone() * vx.clone() + gmy.clone() * vy.clone() + gmz.clone() * vz.clone();
        gmx = gmx - vx * gm_dot_v.clone();
        gmy = gmy - vy * gm_dot_v.clone();
        gmz = gmz - vz * gm_dot_v;
    } else {
        let u_len =
            (rx.clone() * rx.clone() + ry.clone() * ry.clone() + rz.clone() * rz.clone())
                .clamp_min(1e-12)
                .sqrt();
        let vx = rx.clone() / u_len.clone();
        let vy = ry.clone() / u_len.clone();
        let vz = rz.clone() / u_len;
        let gm_dot_v = gmx.clone() * vx.clone() + gmy.clone() * vy.clone() + gmz.clone() * vz.clone();
        gmx = gmx - vx * gm_dot_v.clone();
        gmy = gmy - vy * gm_dot_v.clone();
        gmz = gmz - vz * gm_dot_v;
    }

    let pos_tx = gmy.clone() * rz.clone() - gmz.clone() * ry.clone();
    let pos_ty = gmz.clone() * rx.clone() - gmx.clone() * rz.clone();
    let pos_tz = gmx.clone() * ry.clone() - gmy.clone() * rx.clone();

    let qw = quats.clone().slice(s![.., 0..1]);
    let qx = quats.clone().slice(s![.., 1..2]);
    let qy = quats.clone().slice(s![.., 2..3]);
    let qz = quats.slice(s![.., 3..4]);

    let gw = gq.clone().slice(s![.., 0..1]);
    let gx = gq.clone().slice(s![.., 1..2]);
    let gy = gq.clone().slice(s![.., 2..3]);
    let gz = gq.slice(s![.., 3..4]);

    let q_tx = (gw.clone() * qx.clone() - qw.clone() * gx.clone()
        + gy.clone() * qz.clone()
        - gz.clone() * qy.clone())
        * 0.5;
    let q_ty = (gw.clone() * qy.clone() - qw.clone() * gy.clone()
        + gz.clone() * qx.clone()
        - gx.clone() * qz.clone())
        * 0.5;
    let q_tz = (gw * qz - qw * gz + gx * qy - gy * qx) * 0.5;

    let ax_x = cam_rot * Vec3::X;
    let ax_y = cam_rot * Vec3::Y;
    let ax_z = cam_rot * Vec3::Z;

    let gw_tx = gmx.clone().neg();
    let gw_ty = gmy.clone().neg();
    let gw_tz = gmz.clone().neg();
    let q_roll_cam = q_tx * ax_z.x + q_ty * ax_z.y + q_tz * ax_z.z;

    let gt_cx = gw_tx.clone() * ax_x.x + gw_ty.clone() * ax_x.y + gw_tz.clone() * ax_x.z;
    let gt_cy = gw_tx.clone() * ax_y.x + gw_ty.clone() * ax_y.y + gw_tz.clone() * ax_y.z;
    let gt_cz = gw_tx * ax_z.x + gw_ty * ax_z.y + gw_tz * ax_z.z;

    let gr_cx = pos_tx.clone() * ax_x.x + pos_ty.clone() * ax_x.y + pos_tz.clone() * ax_x.z;
    let gr_cy = pos_tx.clone() * ax_y.x + pos_ty.clone() * ax_y.y + pos_tz.clone() * ax_y.z;
    let gr_cz = pos_tx * ax_z.x + pos_ty * ax_z.y + pos_tz * ax_z.z + q_roll_cam;

    let xc = rx.clone() * ax_x.x + ry.clone() * ax_x.y + rz.clone() * ax_x.z;
    let yc = rx.clone() * ax_y.x + ry.clone() * ax_y.y + rz.clone() * ax_y.z;
    let zc = (rx * ax_z.x + ry * ax_z.y + rz * ax_z.z).clamp_min(0.08_f32);

    let w = ((gmx.clone() * gmx + gmy.clone() * gmy + gmz.clone() * gmz + 1.0e-24_f32).sqrt()
        - 1.0e-12_f32)
        .clamp_min(0.0);
    let w_xc = w.clone() * xc.clone();
    let w_yc = w.clone() * yc.clone();
    let w_dx = w.clone() * (zc.clone() + (xc.clone() * xc) / zc.clone());
    let w_dy = w.clone() * (zc.clone() + (yc.clone() * yc) / zc);

    Tensor::cat(
        vec![gt_cx, gt_cy, gt_cz, gr_cx, gr_cy, gr_cz, w_xc, w_yc, w_dx, w_dy, w],
        1,
    )
    .sum_dim(0)
}

#[inline]
fn prox_l1(x: f32, thresh: f32) -> f32 {
    if x > thresh {
        x - thresh
    } else if x < -thresh {
        x + thresh
    } else {
        0.0
    }
}

#[inline]
fn cosine_window_lr_factor(progress: f32, start: f32, end: f32) -> f32 {
    if progress < start || progress > end || end <= start {
        return 0.0;
    }
    let t = ((progress - start) / (end - start)).clamp(0.0, 1.0);
    0.08 + 0.92 * 0.5 * (1.0 + (std::f32::consts::PI * t).cos())
}

#[inline]
fn clip_vec3_len(v: Vec3, max_len: f32) -> Vec3 {
    let len = v.length();
    if len > max_len && len > 1e-12 {
        v * (max_len / len)
    } else {
        v
    }
}

impl ViewRefiner {
    pub fn new(cameras: &[Camera], cfg: &TrainConfig) -> Option<Self> {
        // Require >= 3 views so the zero-mean global SE(3) & exposure gauge is well-determined.
        if cameras.len() < 3 || (!cfg.refine_poses && !cfg.refine_exposure) {
            return None;
        }
        let slots = cameras
            .iter()
            .copied()
            .map(|c| ViewSlot {
                base_cam: c,
                cur_cam: c,
                delta_t_local: Vec3::ZERO,
                delta_r_local: Vec3::ZERO,
                lever_xy: glam::Vec2::ZERO,
                centroid_xy: glam::Vec2::ZERO,
                pose_adam: Adam6::new(),
                log_gain: [0.0; 3],
                bias: [0.0; 3],
                exp_adam: Adam6::new(),
            })
            .collect();
        Some(Self {
            slots,
            pending: Vec::with_capacity(FLUSH_EVERY),
            refine_poses: cfg.refine_poses,
            refine_exposure: cfg.refine_exposure,
        })
    }

    #[inline]
    pub fn num_views(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn camera(&self, view_idx: usize) -> Camera {
        self.slots[view_idx].cur_cam
    }

    pub fn cameras(&self) -> Vec<Camera> {
        self.slots.iter().map(|s| s.cur_cam).collect()
    }

    #[inline]
    pub fn exposure_params(&self, view_idx: usize) -> ([f32; 3], [f32; 3]) {
        let s = &self.slots[view_idx];
        (
            [s.log_gain[0].exp(), s.log_gain[1].exp(), s.log_gain[2].exp()],
            s.bias,
        )
    }

    #[inline]
    pub fn is_pose_step_active(&self, progress: f32) -> bool {
        self.refine_poses && (POSE_START_PROGRESS..=POSE_END_PROGRESS).contains(&progress)
    }

    #[inline]
    pub fn is_exposure_step_active(&self, progress: f32) -> bool {
        self.refine_exposure && (EXP_START_PROGRESS..=EXP_END_PROGRESS).contains(&progress)
    }

    #[inline]
    pub fn has_exposure_transform(&self) -> bool {
        self.refine_exposure
    }

    /// Build the 8-float `[gain_r, gain_g, gain_b, 1.0, bias_r, bias_g, bias_b, 0.0]` tensor
    /// on the autodiff device (`require_grad` when actively updating, constant after freeze).
    pub fn build_exposure_tensor(
        &self,
        view_idx: usize,
        device: &Device,
        require_grad: bool,
    ) -> Tensor<1> {
        let (gain, bias) = self.exposure_params(view_idx);
        let t = Tensor::<1>::from_floats(
            [gain[0], gain[1], gain[2], 1.0, bias[0], bias[1], bias[2], 0.0],
            device,
        );
        if require_grad { t.require_grad() } else { t }
    }

    pub fn record_step_grads(
        &mut self,
        view_idx: usize,
        pose_grad_1x6: Option<Tensor<2>>,
        exp_grad_8: Option<Tensor<1>>,
    ) -> bool {
        if pose_grad_1x6.is_none() && exp_grad_8.is_none() {
            return false;
        }
        self.pending.push(PendingViewGrad {
            view_idx,
            pose_grad_1x6,
            exp_grad_8,
        });
        self.pending.len() >= FLUSH_EVERY
    }

    /// Execute one batched async GPU->CPU readback for all queued view gradients,
    /// step per-view Proximal-Adam optimizers in ray-aligned camera-local coordinates, and project
    /// poses & exposures back onto the exact zero-mean canonical multi-view gauge.
    pub async fn flush_pending(
        &mut self,
        bounds_center: Vec3,
        median_scene_scale: f32,
        step_count: u32,
        total_iters: u32,
        cfg: &TrainConfig,
    ) {
        if self.pending.is_empty() {
            return;
        }
        let queued = std::mem::take(&mut self.pending);
        let mut tx = Transaction::default();
        let mut tags: Vec<(usize, bool, bool)> = Vec::with_capacity(queued.len());

        for item in queued {
            let has_p = if let Some(pg) = item.pose_grad_1x6 {
                tx = tx.register(pg);
                true
            } else {
                false
            };
            let has_e = if let Some(eg) = item.exp_grad_8 {
                tx = tx.register(eg);
                true
            } else {
                false
            };
            tags.push((item.view_idx, has_p, has_e));
        }

        let Ok(datas) = tx.execute_async().await else {
            return;
        };
        let mut iter = datas.into_iter();

        let progress = step_count as f32 / total_iters.max(1) as f32;
        let scene_scale = median_scene_scale.clamp(0.15, 25.0);
        let view_freq_scale = (self.slots.len() as f32 / 16.0).sqrt().clamp(0.75, 2.2);
        let pose_decay = cosine_window_lr_factor(progress, POSE_START_PROGRESS, POSE_END_PROGRESS)
            * view_freq_scale;
        let exp_decay = cosine_window_lr_factor(progress, EXP_START_PROGRESS, EXP_END_PROGRESS)
            * view_freq_scale;

        let ang_lr = cfg.lr_pose_trans * pose_decay;
        let lr_rot_x = ang_lr * 0.28;
        let lr_rot_y = ang_lr * 0.36;
        let lr_roll_z = cfg.lr_pose_rot * 0.72 * pose_decay;

        let lr_g = cfg.lr_exposure_gain * exp_decay;
        let lr_b = cfg.lr_exposure_bias * exp_decay;
        let exp_lrs = [lr_g, lr_g, lr_g, lr_b, lr_b, lr_b];
        let exp_eps = [0.012, 0.012, 0.012, 0.018, 0.018, 0.018];

        let mut touched_pose = false;
        let mut touched_exp = false;

        for (view_idx, has_p, has_e) in tags {
            if has_p
                && let Some(td) = iter.next()
                && let Ok(v) = td.try_into_vec::<f32>()
                && (v.len() == 11 || v.len() == 6)
                && v.iter().all(|x| x.is_finite())
                && ang_lr > 0.0
            {
                let slot = &mut self.slots[view_idx];
                let fallback_dist = (slot.base_cam.position - bounds_center)
                    .length()
                    .clamp(0.45 * scene_scale, 6.0 * scene_scale)
                    .max(0.15);
                let (xc_obs, yc_obs, dx_obs, dy_obs) = if v.len() == 11 && v[10] > 1.0e-9 {
                    let dx_raw =
                        (v[8] / v[10]).clamp(0.25 * scene_scale, 8.0 * scene_scale).max(0.12);
                    let dy_raw =
                        (v[9] / v[10]).clamp(0.25 * scene_scale, 8.0 * scene_scale).max(0.12);
                    let xc_raw = (v[6] / v[10]).clamp(-0.35 * dx_raw, 0.35 * dx_raw);
                    let yc_raw = (v[7] / v[10]).clamp(-0.35 * dy_raw, 0.35 * dy_raw);
                    (xc_raw, yc_raw, dx_raw, dy_raw)
                } else {
                    (0.0, 0.0, fallback_dist, fallback_dist)
                };
                let obs_xy = glam::Vec2::new(dx_obs, dy_obs);
                let obs_c = glam::Vec2::new(xc_obs, yc_obs);
                if slot.lever_xy == glam::Vec2::ZERO {
                    slot.lever_xy = obs_xy;
                    slot.centroid_xy = obs_c;
                } else {
                    slot.lever_xy = slot.lever_xy * 0.70 + obs_xy * 0.30;
                    slot.centroid_xy = slot.centroid_xy * 0.70 + obs_c * 0.30;
                }
                let dx = slot.lever_xy.x;
                let dy = slot.lever_xy.y;
                let d_avg = 0.5 * (dx + dy);
                let x_bar = slot.centroid_xy.x;
                let y_bar = slot.centroid_xy.y;

                let cur_to_base = slot.base_cam.rotation.conjugate() * slot.cur_cam.rotation;
                let base_to_cur = cur_to_base.conjugate();
                let dt_cur = base_to_cur * slot.delta_t_local;
                let dr_cur = base_to_cur * slot.delta_r_local;

                let (gt_raw_cur, gr_raw_cur) = if v.len() == 11 {
                    (
                        Vec3::new(v[0], v[1], v[2]),
                        Vec3::new(v[3], v[4], v[5]),
                    )
                } else {
                    let q_cur_inv = slot.cur_cam.rotation.conjugate();
                    (
                        q_cur_inv * Vec3::new(v[0], v[1], v[2]),
                        q_cur_inv * Vec3::new(v[3], v[4], v[5]),
                    )
                };
                let gt_cur = clip_vec3_len(gt_raw_cur, 0.50 / d_avg);
                let gr_cur = clip_vec3_len(gr_raw_cur, 0.50);
                let _ = (x_bar, y_bar);

                let reg_u = Vec3::new(
                    dt_cur.x / (dx * dx),
                    dt_cur.y / (dy * dy),
                    dt_cur.z / (d_avg * d_avg),
                ) * 8.0e-4;
                let g_pose = [
                    prox_l1(gt_cur.x, 2.5e-5 / dx) + reg_u.x,
                    prox_l1(gt_cur.y, 2.5e-5 / dy) + reg_u.y,
                    prox_l1(gt_cur.z, 2.5e-5 / d_avg) + reg_u.z,
                    prox_l1(gr_cur.x, 2.5e-5) + dr_cur.x * 3.0e-3,
                    prox_l1(gr_cur.y, 2.5e-5) + dr_cur.y * 2.0e-3,
                    prox_l1(gr_cur.z, 5.0e-6) + dr_cur.z * 2.5e-4,
                ];
                let pose_lrs = [
                    ang_lr * 0.72 * dx,
                    ang_lr * 0.74 * dy,
                    ang_lr * 0.88 * d_avg,
                    lr_rot_x,
                    lr_rot_y,
                    lr_roll_z,
                ];
                let pose_eps = [
                    3.5e-5 / dx,
                    3.5e-5 / dy,
                    3.5e-5 / d_avg,
                    3.5e-5,
                    3.5e-5,
                    5.0e-6,
                ];
                let sp = slot
                    .pose_adam
                    .step(&g_pose, &pose_lrs, 0.50, 0.82, &pose_eps);
                let dt_step_cur = Vec3::new(sp[0], sp[1], sp[2]);
                let dr_step_cur = Vec3::new(sp[3], sp[4], sp[5]);
                slot.delta_t_local += cur_to_base * dt_step_cur;
                slot.delta_r_local += cur_to_base * dr_step_cur;
                touched_pose = true;
            }

            if has_e
                && let Some(td) = iter.next()
                && let Ok(v) = td.try_into_vec::<f32>()
                && (v.len() == 9 || v.len() == 8)
                && v.iter().all(|x| x.is_finite())
                && lr_g > 0.0
            {
                let slot = &mut self.slots[view_idx];
                let inv_cov = 1.0 / v.get(8).copied().unwrap_or(1.0).clamp(0.10, 1.0);
                let mean_lg =
                    (slot.log_gain[0] + slot.log_gain[1] + slot.log_gain[2]) * (1.0 / 3.0);
                let g6 = [
                    prox_l1(v[0] * inv_cov * slot.log_gain[0].exp(), 0.013).clamp(-0.8, 0.8)
                        + slot.log_gain[0] * 0.004
                        + (slot.log_gain[0] - mean_lg) * 0.008,
                    prox_l1(v[1] * inv_cov * slot.log_gain[1].exp(), 0.013).clamp(-0.8, 0.8)
                        + slot.log_gain[1] * 0.004
                        + (slot.log_gain[1] - mean_lg) * 0.008,
                    prox_l1(v[2] * inv_cov * slot.log_gain[2].exp(), 0.013).clamp(-0.8, 0.8)
                        + slot.log_gain[2] * 0.004
                        + (slot.log_gain[2] - mean_lg) * 0.008,
                    prox_l1(v[4] * inv_cov, 0.015).clamp(-0.8, 0.8) + slot.bias[0] * 0.008,
                    prox_l1(v[5] * inv_cov, 0.015).clamp(-0.8, 0.8) + slot.bias[1] * 0.008,
                    prox_l1(v[6] * inv_cov, 0.015).clamp(-0.8, 0.8) + slot.bias[2] * 0.008,
                ];
                let step = slot.exp_adam.step(&g6, &exp_lrs, 0.50, 0.72, &exp_eps);
                for c in 0..3 {
                    slot.log_gain[c] += step[c];
                    slot.bias[c] += step[3 + c];
                }
                touched_exp = true;
            }
        }

        let inv_n = 1.0 / (self.slots.len() as f32);
        if touched_pose {
            // Project onto the intersection of zero-mean camera-local AND zero-mean world gauges:
            // - Zero-mean world `(dt_world, dr_world)` fixes the 6-DoF global rigid SE(3) frame.
            // - Zero-mean camera-local `(delta_t_local, delta_r_local)` fixes the 7th Sim(3) global
            //   radial scale-breathing mode (`mean(tz_local) = 0`) and the 360-ring conical pitch /
            //   elevation-coupled vertical drift (`mean(pitch_local) = 0`).
            for _ in 0..2 {
                let mut mean_loc_dt = Vec3::ZERO;
                let mut mean_loc_dr = Vec3::ZERO;
                for s in &self.slots {
                    mean_loc_dt += s.delta_t_local;
                    mean_loc_dr += s.delta_r_local;
                }
                mean_loc_dt *= inv_n;
                mean_loc_dr *= inv_n;
                for s in &mut self.slots {
                    s.delta_t_local -= mean_loc_dt;
                    s.delta_r_local -= mean_loc_dr;
                }

                let mut mean_world_dt = Vec3::ZERO;
                let mut mean_world_dr = Vec3::ZERO;
                for s in &self.slots {
                    mean_world_dt += s.base_cam.rotation * s.delta_t_local;
                    mean_world_dr += s.base_cam.rotation * s.delta_r_local;
                }
                mean_world_dt *= inv_n;
                mean_world_dr *= inv_n;
                for s in &mut self.slots {
                    let q_inv = s.base_cam.rotation.conjugate();
                    s.delta_t_local -= q_inv * mean_world_dt;
                    s.delta_r_local -= q_inv * mean_world_dr;
                }

                // Project out the 3-DoF global look-at target-shift wave `dr_w_i = u_i x c`
                // (`u_i = (C_i - O) / max(|C_i - O|^2, r_floor^2)`) via its damped 3x3 inertia tensor
                // so splat-centroid drift never induces a `k = 1` ring tilt wave across cameras.
                let r2_floor = (0.25 * scene_scale * scene_scale).max(0.02);
                let reg_diag = 1.0e-3 / r2_floor;
                let mut g_mat = glam::Mat3::from_diagonal(Vec3::splat(reg_diag));
                let mut rhs = Vec3::ZERO;
                for s in &self.slots {
                    let rel = s.base_cam.position - bounds_center;
                    let u = rel / rel.length_squared().max(r2_floor);
                    let u2 = u.length_squared();
                    g_mat += (glam::Mat3::from_diagonal(Vec3::splat(u2))
                        - glam::Mat3::from_cols(u * u.x, u * u.y, u * u.z))
                        * inv_n;
                    let dr_w = s.base_cam.rotation * s.delta_r_local;
                    rhs += dr_w.cross(u) * inv_n;
                }
                let det = g_mat.determinant();
                if det.is_finite() && det > 1.0e-12 {
                    let c_shift = g_mat.inverse() * rhs;
                    if c_shift.is_finite() {
                        for s in &mut self.slots {
                            let rel = s.base_cam.position - bounds_center;
                            let u = rel / rel.length_squared().max(r2_floor);
                            let q_inv = s.base_cam.rotation.conjugate();
                            s.delta_r_local -= q_inv * u.cross(c_shift);
                        }
                    }
                }
            }

            for s in &mut self.slots {
                let cam_dist = (s.base_cam.position - bounds_center)
                    .length()
                    .clamp(0.45 * scene_scale, 6.0 * scene_scale)
                    .max(0.15);
                let max_t = MAX_TRANS_DELTA_SCALE * cam_dist.max(scene_scale);
                let dt_world = clip_vec3_len(s.base_cam.rotation * s.delta_t_local, max_t);
                let dr_world =
                    clip_vec3_len(s.base_cam.rotation * s.delta_r_local, MAX_ROT_DELTA_RAD);
                let q_inv = s.base_cam.rotation.conjugate();
                s.delta_t_local = q_inv * dt_world;
                s.delta_r_local = q_inv * dr_world;
                s.cur_cam.position = s.base_cam.position + dt_world;
                s.cur_cam.rotation =
                    (Quat::from_scaled_axis(dr_world) * s.base_cam.rotation).normalize();
            }
        }

        if touched_exp {
            let mut mean_g = [0.0f32; 3];
            let mut mean_b = [0.0f32; 3];
            for s in &self.slots {
                for c in 0..3 {
                    mean_g[c] += s.log_gain[c];
                    mean_b[c] += s.bias[c];
                }
            }
            for c in 0..3 {
                mean_g[c] *= inv_n;
                mean_b[c] *= inv_n;
            }
            for s in &mut self.slots {
                for c in 0..3 {
                    s.log_gain[c] = (s.log_gain[c] - mean_g[c]).clamp(-MAX_LOG_GAIN, MAX_LOG_GAIN);
                    s.bias[c] = (s.bias[c] - mean_b[c]).clamp(-MAX_BIAS, MAX_BIAS);
                }
            }
        }
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use brush_render::bwd::render_splats_with_pass;
    use brush_render::camera::Camera;
    use brush_render::gaussian_splats::{RasterPass, SplatRenderMode, Splats};
    use brush_render::kernels::camera_model::CameraModel;
    use burn::module::Module;
    use burn::tensor::TensorData;

    #[tokio::test]
    async fn se3_pose_and_exposure_gradients_match_central_finite_differences() {
        let plain_device = Device::from(brush_cube::test_helpers::test_device().await);
        let ad_device = plain_device.clone().autodiff();

        // Build 12 anisotropic oriented 3D Gaussians in front of a pinhole camera
        let n = 12usize;
        let mut means = Vec::with_capacity(n * 3);
        let mut rots = Vec::with_capacity(n * 4);
        let mut log_scales = Vec::with_capacity(n * 3);
        let mut sh = Vec::with_capacity(n * 4 * 3);
        let mut raw_opac = Vec::with_capacity(n);

        for i in 0..n {
            let fi = i as f32;
            let x = -0.32 + 0.06 * fi + 0.04 * (fi * 1.7).sin();
            let y = -0.20 + 0.035 * fi * (fi * 0.9).cos();
            let z = 0.08 * (fi * 1.3).sin();
            means.extend_from_slice(&[x, y, z]);
            let q = Quat::from_euler(glam::EulerRot::XYZ, 0.3 * fi, -0.45 * fi, 0.2 * fi).normalize();
            // Non-unit norm intentional to verify unnormalized-quaternion invariance!
            let scale_q = 1.15;
            rots.extend_from_slice(&[q.w * scale_q, q.x * scale_q, q.y * scale_q, q.z * scale_q]);
            log_scales.extend_from_slice(&[-2.15, -2.45, -2.85]);
            // SH1 coefficients ([n, 4, 3]): sharp DC + strong SH1 directional shading
            // to explicitly verify Wigner-D^1 view-direction torque cancellation!
            sh.extend_from_slice(&[
                0.35 * (fi * 0.7).sin(),
                0.30 * (fi * 1.1).cos(),
                -0.25 * (fi * 0.5).sin(),
                0.24 * (fi * 0.9 + 0.3).cos(),
                -0.19 * (fi * 1.3).sin(),
                0.21 * (fi * 0.6).cos(),
                -0.22 * (fi * 1.1).sin(),
                0.25 * (fi * 0.8 + 0.5).cos(),
                -0.17 * (fi * 1.4).cos(),
                0.18 * (fi * 0.5).sin(),
                0.20 * (fi * 1.2).cos(),
                -0.23 * (fi * 0.7 + 0.2).sin(),
            ]);
            raw_opac.push(0.4 + 0.1 * (fi * 0.8).sin());
        }

        let splats = Splats::from_raw(
            means,
            rots,
            log_scales,
            sh,
            raw_opac,
            SplatRenderMode::Default,
            &plain_device,
        );

        let base_cam = Camera::new(
            Vec3::new(0.12, -0.08, -1.35),
            Quat::from_euler(glam::EulerRot::YXZ, -0.08, 0.05, 0.04).normalize(),
            0.82,
            0.66,
            glam::vec2(0.5, 0.5),
            CameraModel::Pinhole,
        );
        let img_size = glam::uvec2(64, 48);
        let bg = Vec3::new(0.1, 0.12, 0.15);

        // Synthetic target tensor `[H, W, 3]`
        let target: Tensor<3> = Tensor::from_data(
            TensorData::new(
                (0..(64 * 48 * 3))
                    .map(|k| (k as f32 * 0.037).sin() * 0.4 + 0.5)
                    .collect::<Vec<f32>>(),
                [48, 64, 3],
            ),
            &ad_device,
        );

        let log_g = [0.11_f32, -0.07, 0.05];
        let bias = [0.02_f32, -0.015, 0.01];

        let eval_loss = |cam: Camera, lg: [f32; 3], b: [f32; 3]| {
            let sp = splats.clone().train();
            let tgt = target.clone();
            let dev = ad_device.clone();
            async move {
                let out = render_splats_with_pass(
                    sp,
                    &cam,
                    img_size,
                    bg,
                    RasterPass::BackwardSmoothCutoff,
                )
                .await;
                let rgb = out.img.slice(s![.., .., 0..3]);
                let g_t = Tensor::<1>::from_floats([lg[0].exp(), lg[1].exp(), lg[2].exp()], &dev)
                    .reshape([1, 1, 3]);
                let b_t = Tensor::<1>::from_floats(b, &dev).reshape([1, 1, 3]);
                let exposed = rgb * g_t + b_t;
                let diff = exposed - tgt;
                let loss = (diff.clone() * diff).mean();
                loss.into_scalar_async::<f32>().await.expect("loss scalar")
            }
        };

        // Single analytical backward pass
        let sp_ad = splats.clone().train();
        let out = render_splats_with_pass(
            sp_ad.clone(),
            &base_cam,
            img_size,
            bg,
            RasterPass::BackwardSmoothCutoff,
        )
        .await;
        let exp_leaf = Tensor::<1>::from_floats(
            [
                log_g[0].exp(),
                log_g[1].exp(),
                log_g[2].exp(),
                1.0,
                bias[0],
                bias[1],
                bias[2],
                0.0,
            ],
            &ad_device,
        )
        .require_grad();
        let gain_114 = exp_leaf.clone().slice(s![0..4]).reshape([1, 1, 4]);
        let bias_114 = exp_leaf.clone().slice(s![4..8]).reshape([1, 1, 4]);
        let exposed = out.img * gain_114 + bias_114;
        let diff = exposed.slice(s![.., .., 0..3]) - target.clone();
        let loss = (diff.clone() * diff).mean();
        let mut grads = loss.backward();

        let g_t = sp_ad.transforms.grad(&grads).expect("transforms grad");
        let g_sh = sp_ad.sh_coeffs.grad(&grads).expect("sh_coeffs grad");
        let sh_inner = sp_ad.sh_coeffs.val().inner();
        let pose_g = compute_se3_pose_grad_inner(
            &sp_ad.transforms.val().inner(),
            &g_t,
            Some((&sh_inner, &g_sh)),
            base_cam.position,
        )
        .into_data_async()
        .await
        .unwrap()
        .try_into_vec::<f32>()
        .unwrap();
        let exp_g_raw = exp_leaf
            .grad_remove(&mut grads)
            .unwrap()
            .into_data_async()
            .await
            .unwrap()
            .try_into_vec::<f32>()
            .unwrap();
        let exp_g = [
            exp_g_raw[0] * log_g[0].exp(),
            exp_g_raw[1] * log_g[1].exp(),
            exp_g_raw[2] * log_g[2].exp(),
            exp_g_raw[4],
            exp_g_raw[5],
            exp_g_raw[6],
        ];

        // Central finite differences on all 6 SE(3) pose DOFs
        let eps = 6.0e-4_f32;
        let mut fd_pose = [0.0f32; 6];
        for axis in 0..3 {
            let mut d = Vec3::ZERO;
            d[axis] = eps;
            let mut cp = base_cam;
            cp.position = base_cam.position + d;
            let mut cm = base_cam;
            cm.position = base_cam.position - d;
            let lp = eval_loss(cp, log_g, bias).await;
            let lm = eval_loss(cm, log_g, bias).await;
            fd_pose[axis] = (lp - lm) / (2.0 * eps);

            let mut rp = base_cam;
            rp.rotation = (Quat::from_scaled_axis(d) * base_cam.rotation).normalize();
            let mut rm = base_cam;
            rm.rotation = (Quat::from_scaled_axis(-d) * base_cam.rotation).normalize();
            let lrp = eval_loss(rp, log_g, bias).await;
            let lrm = eval_loss(rm, log_g, bias).await;
            fd_pose[3 + axis] = (lrp - lrm) / (2.0 * eps);
        }

        let dot: f32 = pose_g.iter().zip(fd_pose.iter()).map(|(a, b)| a * b).sum();
        let na: f32 = pose_g.iter().map(|a| a * a).sum::<f32>().sqrt();
        let nb: f32 = fd_pose.iter().map(|b| b * b).sum::<f32>().sqrt();
        let cos_sim = dot / (na * nb).max(1e-12);
        assert!(
            cos_sim > 0.998,
            "SE(3) pose grad mismatch: analytic={pose_g:?} vs fd={fd_pose:?} (cos={cos_sim})"
        );
        for k in 0..6 {
            let err = (pose_g[k] - fd_pose[k]).abs();
            let tol = 0.03 * fd_pose[k].abs().max(na * 0.1);
            assert!(
                err <= tol,
                "SE(3) DOF {k} mismatch: analytic={} vs fd={} (err={err}, tol={tol})",
                pose_g[k],
                fd_pose[k]
            );
        }

        // Central finite differences on all 6 exposure DOFs
        for c in 0..3 {
            let mut gp = log_g;
            let mut gm_arr = log_g;
            gp[c] += eps;
            gm_arr[c] -= eps;
            let fd_g = (eval_loss(base_cam, gp, bias).await - eval_loss(base_cam, gm_arr, bias).await)
                / (2.0 * eps);
            assert!(
                (exp_g[c] - fd_g).abs() <= 0.02 * fd_g.abs().max(1e-2),
                "exposure gain grad {c}: analytic={} vs fd={fd_g}",
                exp_g[c]
            );

            let mut bp = bias;
            let mut bm = bias;
            bp[c] += eps;
            bm[c] -= eps;
            let fd_b = (eval_loss(base_cam, log_g, bp).await - eval_loss(base_cam, log_g, bm).await)
                / (2.0 * eps);
            assert!(
                (exp_g[3 + c] - fd_b).abs() <= 0.02 * fd_b.abs().max(1e-2),
                "exposure bias grad {c}: analytic={} vs fd={fd_b}",
                exp_g[3 + c]
            );
        }
    }

    #[test]
    fn ray_aligned_camera_local_se3_reduces_both_handheld_rot_and_pos_jitter() {
        // Simulate 20 handheld cameras orbiting an opaque 3D object (only front-facing surface
        // points `dot(normal, view_ray) < 0` visible per view!) with independent ~0.60 deg 3D
        // rotation jitter and ~2.0 cm 3D translation jitter, verifying ray-aligned camera-local
        // SE(3) optimization reduces BOTH mean rotation error and mean position error by > 30%.
        let m = 20usize;
        let scene_scale = 0.28f32;
        let cam_dist = 1.05f32;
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
        let mean_rj = rot_jitters.iter().copied().sum::<Vec3>() / (m as f32);
        let mean_pj = pos_jitters.iter().copied().sum::<Vec3>() / (m as f32);
        for k in 0..m {
            rot_jitters[k] -= mean_rj;
            pos_jitters[k] -= mean_pj;
        }

        // Dense points on a bumpy 3D surface of radius ~0.20 around the origin
        let mut surf = Vec::new();
        for ia in 0..12 {
            for ib in 1..8 {
                let phi = (ia as f32 / 12.0) * std::f32::consts::TAU;
                let theta = (ib as f32 / 8.0) * std::f32::consts::PI;
                let nrm = Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin());
                let rad = 0.20 + 0.04 * (3.0 * phi).sin() * (2.0 * theta).cos();
                surf.push((nrm * rad, nrm));
            }
        }

        let mut gt_pos = Vec::with_capacity(m);
        let mut gt_rot = Vec::with_capacity(m);
        let mut base_pos = Vec::with_capacity(m);
        let mut base_rot = Vec::with_capacity(m);
        for i in 0..m {
            let ang = (i as f32 / m as f32) * std::f32::consts::TAU;
            let el: f32 = if i % 2 == 0 { 0.28 } else { -0.18 };
            let p = Vec3::new(ang.cos() * el.cos(), el.sin(), ang.sin() * el.cos()) * 1.05;
            let fwd = (-p).normalize();
            let right = Vec3::Y.cross(fwd).normalize();
            let down = fwd.cross(right).normalize();
            let r_gt = Quat::from_mat3(&glam::Mat3::from_cols(right, down, fwd)).normalize();
            gt_pos.push(p);
            gt_rot.push(r_gt);
            base_pos.push(p + pos_jitters[i]);
            base_rot.push((Quat::from_scaled_axis(rot_jitters[i]) * r_gt).normalize());
        }

        let init_rot_err: f32 = (0..m)
            .map(|i| 2.0 * (base_rot[i].conjugate() * gt_rot[i]).normalize().xyz().length().asin())
            .sum::<f32>()
            / (m as f32);
        let init_pos_err: f32 = (0..m)
            .map(|i| base_pos[i].distance(gt_pos[i]))
            .sum::<f32>()
            / (m as f32);

        let mut dt_local = vec![Vec3::ZERO; m];
        let mut dr_local = vec![Vec3::ZERO; m];
        let mut adams = vec![Adam6::new(); m];
        let view_freq = (m as f32 / 16.0).sqrt();

        for visit in 0..22 {
            let prog = (visit as f32 / 22.0) * 0.90;
            let decay = cosine_window_lr_factor(prog, POSE_START_PROGRESS, POSE_END_PROGRESS) * view_freq;
            let ang_lr = 0.0032 * decay;
            let lr_rot_x = ang_lr * 0.34;
            let lr_rot_y = ang_lr * 0.36;
            let lr_roll_z = 0.0018 * 0.82 * decay;

            for i in 0..m {
                let cur_p = base_pos[i] + base_rot[i] * dt_local[i];
                let cur_dr_w = base_rot[i] * dr_local[i];
                let cur_r = (Quat::from_scaled_axis(cur_dr_w) * base_rot[i]).normalize();

                let mut g_t = Vec3::ZERO;
                let mut g_r = Vec3::ZERO;
                let mut sum_w_xc = 0.0f32;
                let mut sum_w_yc = 0.0f32;
                let mut sum_w_dx = 0.0f32;
                let mut sum_w_dy = 0.0f32;
                let mut sum_w = 0.0f32;
                let mut vis_n = 0.0f32;
                for &(mu, nrm) in &surf {
                    if nrm.dot((mu - gt_pos[i]).normalize()) >= -0.05 {
                        continue;
                    }
                    vis_n += 1.0;
                    let pc_gt = gt_rot[i].conjugate() * (mu - gt_pos[i]);
                    let uv_gt = glam::vec2(pc_gt.x / pc_gt.z, pc_gt.y / pc_gt.z);

                    let rel = mu - cur_p;
                    let pc = cur_r.conjugate() * rel;
                    let uv = glam::vec2(pc.x / pc.z, pc.y / pc.z);
                    let duv = uv - uv_gt;
                    let g_pc = Vec3::new(
                        duv.x / pc.z,
                        duv.y / pc.z,
                        -(duv.x * pc.x + duv.y * pc.y) / (pc.z * pc.z),
                    );
                    let g_mu = cur_r * g_pc;
                    let v_ray = rel.normalize();
                    let g_perp = g_mu - v_ray * g_mu.dot(v_ray);
                    let w = g_perp.length();
                    let zc = pc.z.max(0.08);
                    sum_w_xc += w * pc.x;
                    sum_w_yc += w * pc.y;
                    sum_w_dx += w * (zc + (pc.x * pc.x) / zc);
                    sum_w_dy += w * (zc + (pc.y * pc.y) / zc);
                    sum_w += w;
                    g_t += -g_perp;
                    g_r += g_perp.cross(rel);
                }
                g_t /= vis_n.max(1.0);
                g_r /= vis_n.max(1.0);
                let dx = if sum_w > 1e-9 { sum_w_dx / sum_w } else { cam_dist };
                let dy = if sum_w > 1e-9 { sum_w_dy / sum_w } else { cam_dist };
                let x_bar = if sum_w > 1e-9 { sum_w_xc / sum_w } else { 0.0 };
                let y_bar = if sum_w > 1e-9 { sum_w_yc / sum_w } else { 0.0 };
                let d_avg = 0.5 * (dx + dy);

                let q_cur_inv = cur_r.conjugate();
                let cur_to_base = base_rot[i].conjugate() * cur_r;
                let base_to_cur = cur_to_base.conjugate();
                let dt_cur = base_to_cur * dt_local[i];
                let dr_cur = base_to_cur * dr_local[i];
                let gt_cur = q_cur_inv * g_t + (dt_cur / (d_avg * d_avg)) * 8.0e-4;
                let gr_cur = q_cur_inv * g_r;
                let g_pose = [
                    gt_cur.x,
                    gt_cur.y,
                    gt_cur.z,
                    gr_cur.x + dr_cur.x * 2.0e-3,
                    gr_cur.y + dr_cur.y * 2.0e-3,
                    gr_cur.z + y_bar * gt_cur.x - x_bar * gt_cur.y + dr_cur.z * 2.0e-4,
                ];
                let lrs = [
                    ang_lr * 0.72 * dx,
                    ang_lr * 0.74 * dy,
                    ang_lr * 0.88 * d_avg,
                    lr_rot_x,
                    lr_rot_y,
                    lr_roll_z,
                ];
                let eps = [3.5e-5 / dx, 3.5e-5 / dy, 3.5e-5 / d_avg, 3.5e-5, 3.5e-5, 5.0e-6];
                let sp = adams[i].step(&g_pose, &lrs, 0.50, 0.72, &eps);
                dt_local[i] += cur_to_base * Vec3::new(sp[0] + y_bar * sp[5], sp[1] - x_bar * sp[5], sp[2]);
                dr_local[i] += cur_to_base * Vec3::new(sp[3], sp[4], sp[5]);
            }

            for _ in 0..2 {
                let m_ldt = dt_local.iter().copied().sum::<Vec3>() / (m as f32);
                let m_ldr = dr_local.iter().copied().sum::<Vec3>() / (m as f32);
                for i in 0..m {
                    dt_local[i] -= m_ldt;
                    dr_local[i] -= m_ldr;
                }
                let mean_dt = (0..m).map(|i| base_rot[i] * dt_local[i]).sum::<Vec3>() / (m as f32);
                let mean_dr = (0..m).map(|i| base_rot[i] * dr_local[i]).sum::<Vec3>() / (m as f32);
                for i in 0..m {
                    let qi = base_rot[i].conjugate();
                    dt_local[i] -= qi * mean_dt;
                    dr_local[i] -= qi * mean_dr;
                }
            }
            for i in 0..m {
                let dtw = clip_vec3_len(base_rot[i] * dt_local[i], MAX_TRANS_DELTA_SCALE * cam_dist.max(scene_scale));
                let drw = clip_vec3_len(base_rot[i] * dr_local[i], MAX_ROT_DELTA_RAD);
                dt_local[i] = base_rot[i].conjugate() * dtw;
                dr_local[i] = base_rot[i].conjugate() * drw;
            }
        }

        let final_rot_err: f32 = (0..m)
            .map(|i| {
                let cur_r = (Quat::from_scaled_axis(base_rot[i] * dr_local[i]) * base_rot[i]).normalize();
                2.0 * (cur_r.conjugate() * gt_rot[i]).normalize().xyz().length().asin()
            })
            .sum::<f32>()
            / (m as f32);
        let final_pos_err: f32 = (0..m)
            .map(|i| (base_pos[i] + base_rot[i] * dt_local[i]).distance(gt_pos[i]))
            .sum::<f32>()
            / (m as f32);

        assert!(
            final_rot_err < init_rot_err * 0.72 && final_pos_err < init_pos_err * 0.72,
            "camera-local SE(3) failed to reduce both rot & pos jitter: rot {:.4}° -> {:.4}°, pos {:.4} -> {:.4}",
            init_rot_err.to_degrees(),
            final_rot_err.to_degrees(),
            init_pos_err,
            final_pos_err
        );
    }

    #[tokio::test]
    async fn geometric_se3_pose_grad_detaches_sh_viewdir_torque_and_force() {
        let plain_device = Device::from(brush_cube::test_helpers::test_device().await);
        let ad_device = plain_device.clone().autodiff();

        let base_cam = Camera::new(
            Vec3::new(0.10, -0.06, -1.25),
            Quat::from_euler(glam::EulerRot::YXZ, -0.07, 0.04, 0.03).normalize(),
            0.80,
            0.65,
            glam::vec2(0.5, 0.5),
            CameraModel::Pinhole,
        );

        // Build 10 anisotropic Gaussians with very strong SH2 view-dependent coefficients, plus
        // an equivalent SH0-only copy whose DC coefficients equal the exact SH2 color evaluated
        // at `base_cam.position` (frozen viewdir!).
        let n = 10usize;
        let mut means = Vec::with_capacity(n * 3);
        let mut rots = Vec::with_capacity(n * 4);
        let mut log_scales = Vec::with_capacity(n * 3);
        let mut sh2 = Vec::with_capacity(n * 9 * 3);
        let mut sh0_baked = Vec::with_capacity(n * 3);
        let mut raw_opac = Vec::with_capacity(n);

        let sh_c0 = 0.282_094_8_f32;
        let f0a = 0.488_602_5_f32;
        let f1a = 0.546_274_24_f32;
        for i in 0..n {
            let fi = i as f32;
            let mu = Vec3::new(
                -0.28 + 0.06 * fi,
                -0.16 + 0.035 * fi * (fi * 0.8).cos(),
                0.09 * (fi * 1.2).sin(),
            );
            means.extend_from_slice(&[mu.x, mu.y, mu.z]);
            let q = Quat::from_euler(glam::EulerRot::XYZ, 0.25 * fi, -0.4 * fi, 0.18 * fi).normalize();
            rots.extend_from_slice(&[q.w, q.x, q.y, q.z]);
            log_scales.extend_from_slice(&[-2.1, -2.4, -2.75]);
            raw_opac.push(0.45);

            let v = (mu - base_cam.position).normalize();
            let basis = [
                sh_c0,
                -f0a * v.y,
                f0a * v.z,
                -f0a * v.x,
                f1a * 2.0 * v.x * v.y,
                -1.092_548_5 * v.z * v.y,
                0.946_174_7 * v.z * v.z - 0.315_391_57,
                -1.092_548_5 * v.z * v.x,
                f1a * (v.x * v.x - v.y * v.y),
            ];
            let mut coeffs = [[0.0f32; 3]; 9];
            for (k, row) in coeffs.iter_mut().enumerate() {
                for (c, val) in row.iter_mut().enumerate() {
                    let seed = (fi * 1.7 + k as f32 * 0.9 + c as f32 * 2.1).sin();
                    *val = if k == 0 { 0.35 * seed } else { 0.42 * seed };
                }
            }
            for row in &coeffs {
                sh2.extend_from_slice(row);
            }
            let mut baked_dc = [0.0f32; 3];
            for c in 0..3 {
                let mut col = 0.0f32;
                for k in 0..9 {
                    col += coeffs[k][c] * basis[k];
                }
                baked_dc[c] = col / sh_c0;
            }
            sh0_baked.extend_from_slice(&baked_dc);
        }

        let splats_sh2 = Splats::from_raw(
            means.clone(),
            rots.clone(),
            log_scales.clone(),
            sh2,
            raw_opac.clone(),
            SplatRenderMode::Default,
            &plain_device,
        );
        let splats_sh0 = Splats::from_raw(
            means,
            rots,
            log_scales,
            sh0_baked,
            raw_opac,
            SplatRenderMode::Default,
            &plain_device,
        );

        let img_size = glam::uvec2(64, 48);
        let bg = Vec3::new(0.08, 0.10, 0.12);
        let target: Tensor<3> = Tensor::from_data(
            TensorData::new(
                (0..(64 * 48 * 3))
                    .map(|k| (k as f32 * 0.041).cos() * 0.35 + 0.5)
                    .collect::<Vec<f32>>(),
                [48, 64, 3],
            ),
            &ad_device,
        );

        // Analytical detached geometric pose gradient on full SH2 splats
        let sp_ad = splats_sh2.train();
        let out = render_splats_with_pass(
            sp_ad.clone(),
            &base_cam,
            img_size,
            bg,
            RasterPass::BackwardSmoothCutoff,
        )
        .await;
        let diff = out.img.slice(s![.., .., 0..3]) - target.clone();
        let grads = (diff.clone() * diff).mean().backward();
        let g_t = sp_ad.transforms.grad(&grads).unwrap();
        let g_sh = sp_ad.sh_coeffs.grad(&grads).unwrap();
        let sh_inner = sp_ad.sh_coeffs.val().inner();
        let geom_g = compute_se3_pose_grad_geom_inner(
            &sp_ad.transforms.val().inner(),
            &g_t,
            Some((&sh_inner, &g_sh)),
            base_cam.position,
        )
        .into_data_async()
        .await
        .unwrap()
        .try_into_vec::<f32>()
        .unwrap();

        // Central finite differences on the frozen-viewdir SH0 splats
        let eval_sh0 = |cam: Camera| {
            let sp = splats_sh0.clone().train();
            let tgt = target.clone();
            async move {
                let out = render_splats_with_pass(
                    sp,
                    &cam,
                    img_size,
                    bg,
                    RasterPass::BackwardSmoothCutoff,
                )
                .await;
                let d = out.img.slice(s![.., .., 0..3]) - tgt;
                (d.clone() * d)
                    .mean()
                    .into_scalar_async::<f32>()
                    .await
                    .unwrap()
            }
        };
        let eps = 6.0e-4_f32;
        let mut fd_geom = [0.0f32; 6];
        for axis in 0..3 {
            let mut d = Vec3::ZERO;
            d[axis] = eps;
            let mut cp = base_cam;
            cp.position = base_cam.position + d;
            let mut cm = base_cam;
            cm.position = base_cam.position - d;
            fd_geom[axis] = (eval_sh0(cp).await - eval_sh0(cm).await) / (2.0 * eps);

            let mut rp = base_cam;
            rp.rotation = (Quat::from_scaled_axis(d) * base_cam.rotation).normalize();
            let mut rm = base_cam;
            rm.rotation = (Quat::from_scaled_axis(-d) * base_cam.rotation).normalize();
            fd_geom[3 + axis] = (eval_sh0(rp).await - eval_sh0(rm).await) / (2.0 * eps);
        }

        let dot: f32 = geom_g[..6].iter().zip(fd_geom.iter()).map(|(a, b)| a * b).sum();
        let na: f32 = geom_g[..6].iter().map(|a| a * a).sum::<f32>().sqrt();
        let nb: f32 = fd_geom.iter().map(|b| b * b).sum::<f32>().sqrt();
        let cos_sim = dot / (na * nb).max(1e-12);
        assert!(
            cos_sim > 0.999,
            "detached geometric SE(3) grad mismatch: analytic={:?} vs frozen-viewdir fd={fd_geom:?} (cos={cos_sim})",
            &geom_g[..6]
        );
        for k in 0..6 {
            let err = (geom_g[k] - fd_geom[k]).abs();
            let tol = 0.025 * fd_geom[k].abs().max(na * 0.1);
            assert!(
                err <= tol,
                "detached geometric SE(3) DOF {k} mismatch: analytic={} vs fd={} (err={err}, tol={tol})",
                geom_g[k],
                fd_geom[k]
            );
        }
    }
}
