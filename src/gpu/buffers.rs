use std::f64::consts::PI;

use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;

use crate::core::Complex64;
use crate::core::cpu_ref::PinholeWeight;
use crate::core::lens::{Ring, clip_rings_to_radius};
use crate::core::math::{GL8_NODES, GL8_WEIGHTS, SplitMix64, delta_r};
use crate::core::source::{PreparedSourceMask, Source};

pub const FLAG_CLEAR: u32 = 1;
pub const FLAG_FINALIZE: u32 = 2;

pub const MODE_XY: u32 = 0;
pub const MODE_XZ: u32 = 1;

pub const MAX_QUAD_NODES: usize = 1_000_000;

/// Split an `f64` into an emulated double-float `[hi, lo]` pair for WGSL `vec2<f32>`.
#[inline]
pub fn f64_to_df64(x: f64) -> [f32; 2] {
    let hi = x as f32;
    let lo = (x - (hi as f64)) as f32;
    [hi, lo]
}

/// Complex field sample stored in GPU output buffers (8 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuComplex {
    pub re: f32,
    pub im: f32,
}

impl From<GpuComplex> for Complex64 {
    #[inline]
    fn from(c: GpuComplex) -> Self {
        Self::new(c.re as f64, c.im as f64)
    }
}

/// 2D pinhole element with `df64` coordinates, precomputed L2 weight, and local wavefront slope (40 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuPinhole {
    pub x_hi: f32,
    pub x_lo: f32,
    pub y_hi: f32,
    pub y_lo: f32,
    pub radius: f32,
    pub _pad: f32,
    pub weight_re: f32,
    pub weight_im: f32,
    pub alpha: f32,
    pub beta: f32,
}

/// Uniform parameters for `pinholes.wgsl` (96 bytes = 6 x 16-byte rows, no implicit padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct PinholeUniforms {
    pub x_min: [f32; 2],
    pub dx: [f32; 2],
    pub y_min: [f32; 2],
    pub dy: [f32; 2],
    pub z_fixed: [f32; 2],
    pub inv_lambda: [f32; 2],
    pub lambda: f32,
    pub k: f32,
    pub nx: u32,
    pub ny: u32,
    pub chunk_start: u32,
    pub chunk_count: u32,
    pub mode: u32,
    pub flags: u32,
    pub zero_f32: f32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

/// Pre-expanded 1D Gauss-Legendre quadrature node for concentric rings / `IdealLens` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuQuadNode {
    pub r_hi: f32,
    pub r_lo: f32,
    pub weight_re: f32,
    pub weight_im: f32,
}

/// Uniform parameters for `rings_1d.wgsl` (48 bytes = 3 x 16-byte rows, no implicit padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct Rings1dUniforms {
    pub z: [f32; 2],
    pub inv_lambda: [f32; 2],
    pub lambda: f32,
    pub k: f32,
    pub num_rhos: u32,
    pub chunk_start: u32,
    pub chunk_count: u32,
    pub flags: u32,
    pub zero_f32: f32,
    pub _pad1: u32,
}

/// Uniform parameters for `rings_xz.wgsl` (80 bytes = 5 x 16-byte rows, no implicit padding).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct RingsXzUniforms {
    pub x_min: [f32; 2],
    pub dx: [f32; 2],
    pub z_min: [f32; 2],
    pub dz: [f32; 2],
    pub inv_lambda: [f32; 2],
    pub lambda: f32,
    pub k: f32,
    pub nx: u32,
    pub nz: u32,
    pub chunk_start: u32,
    pub chunk_count: u32,
    pub flags: u32,
    pub zero_f32: f32,
    pub _pad1: u32,
    pub _pad2: u32,
}

const _: () = {
    assert!(std::mem::size_of::<GpuComplex>() == 8);
    assert!(std::mem::size_of::<GpuPinhole>() == 40);
    assert!(std::mem::size_of::<PinholeUniforms>() == 96);
    assert!(std::mem::size_of::<PinholeUniforms>().is_multiple_of(16));
    assert!(std::mem::size_of::<GpuQuadNode>() == 16);
    assert!(std::mem::size_of::<Rings1dUniforms>() == 48);
    assert!(std::mem::size_of::<Rings1dUniforms>().is_multiple_of(16));
    assert!(std::mem::size_of::<RingsXzUniforms>() == 80);
    assert!(std::mem::size_of::<RingsXzUniforms>().is_multiple_of(16));
};

/// Pack CPU L2 pinhole weights into GPU-ready `GpuPinhole` records.
pub fn pack_pinhole_weights(weights: &[PinholeWeight]) -> Vec<GpuPinhole> {
    weights
        .iter()
        .map(|w| {
            let [x_hi, x_lo] = f64_to_df64(w.x);
            let [y_hi, y_lo] = f64_to_df64(w.y);
            GpuPinhole {
                x_hi,
                x_lo,
                y_hi,
                y_lo,
                radius: w.radius as f32,
                _pad: 0.0,
                weight_re: w.weight.re as f32,
                weight_im: w.weight.im as f32,
                alpha: w.alpha as f32,
                beta: w.beta as f32,
            }
        })
        .collect()
}

#[inline]
fn adaptive_radial_subintervals(
    r_in: f64,
    r_out: f64,
    max_rho: f64,
    z: f64,
    k: f64,
    extra_phase_change: f64,
) -> usize {
    let z_eff = z.abs().max(1e-6);
    let rho_eff = max_rho.abs();
    let r0_in = (r_in * r_in + rho_eff * rho_eff + z_eff * z_eff).sqrt().max(1e-12);
    let r0_out = (r_out * r_out + rho_eff * rho_eff + z_eff * z_eff).sqrt().max(1e-12);
    let dphi_prop = k * (r0_out - r0_in).abs();
    let u_in = k * r_in * rho_eff / r0_in;
    let u_out = k * r_out * rho_eff / r0_out;
    let du_bessel = (u_out - u_in).abs();
    let total_osc = dphi_prop + du_bessel + extra_phase_change.max(0.0);
    if !total_osc.is_finite() {
        return 16;
    }
    ((total_osc / (1.5 * PI)).ceil() as usize).clamp(1, 4096)
}

#[inline]
fn source_radial_phase_change(source: &Source, r_in: f64, r_out: f64, k: f64) -> f64 {
    let dr_width = (r_out - r_in).abs();
    match *source {
        Source::Plane {
            theta_x, theta_y, ..
        } => {
            let s_tilt = theta_x.sin().hypot(theta_y.sin());
            k * s_tilt * dr_width
        }
        Source::Spherical {
            x_s, y_s, z_s, ..
        } => {
            let s_in = (r_in * r_in + z_s * z_s).sqrt();
            let s_out = (r_out * r_out + z_s * z_s).sqrt();
            let s_off = x_s.hypot(y_s) / z_s.abs().max(1e-12);
            k * ((s_out - s_in).abs() + s_off * dr_width)
        }
        Source::Gaussian {
            waist,
            z_0,
            x_s,
            y_s,
            ..
        } => {
            let lambda = 2.0 * PI / k;
            let w_eff = waist.max(1e-12);
            let z_r = (PI * w_eff * w_eff / lambda).max(1e-18);
            let inv_rc = z_0 / (z_0 * z_0 + z_r * z_r).max(1e-30);
            let s_off = x_s.hypot(y_s) * inv_rc.abs();
            (0.5 * k * inv_rc.abs() * (r_out * r_out - r_in * r_in)).abs() + k * s_off * dr_width
        }
    }
}

/// Pre-expand concentric `Ring`s into a flat array of 8-point Gauss-Legendre quadrature nodes
/// `(r_hi, r_lo, weight_re, weight_im)` for `rings_1d.wgsl`.
pub fn expand_rings_to_quad_nodes(
    rings: &[Ring],
    lambda: f64,
    lambda_0: f64,
    source: &Source,
    max_rho: f64,
    z: f64,
) -> Vec<GpuQuadNode> {
    expand_rings_to_quad_nodes_masked(rings, lambda, lambda_0, source, max_rho, z, None)
}

/// Pre-expand concentric `Ring`s with an optional axisymmetric source mask.
pub fn expand_rings_to_quad_nodes_masked(
    rings: &[Ring],
    lambda: f64,
    lambda_0: f64,
    source: &Source,
    max_rho: f64,
    z: f64,
    mask: Option<&PreparedSourceMask>,
) -> Vec<GpuQuadNode> {
    let clipped;
    let active_rings = if let Some(max_r) = mask.and_then(PreparedSourceMask::hard_clip_circle_radius) {
        clipped = clip_rings_to_radius(rings, max_r);
        clipped.as_slice()
    } else {
        rings
    };

    let k = 2.0 * PI / lambda;
    let expand_one = |ring: &Ring| -> Vec<GpuQuadNode> {
        if ring.amp == 0.0 || ring.r_out <= ring.r_in {
            return Vec::new();
        }
        let t = ring.transmittance(lambda, lambda_0);
        let extra = source_radial_phase_change(source, ring.r_in, ring.r_out, k);
        let n_sub = adaptive_radial_subintervals(ring.r_in, ring.r_out, max_rho, z, k, extra);
        let dr = (ring.r_out - ring.r_in) / (n_sub as f64);

        let mut local = Vec::with_capacity(n_sub * 8);
        for s in 0..n_sub {
            let a = ring.r_in + (s as f64) * dr;
            let b = a + dr;
            let mid = 0.5 * (a + b);
            let half = 0.5 * (b - a);
            for i in 0..8 {
                let r = mid + half * GL8_NODES[i];
                let w_quad = half * GL8_WEIGHTS[i];
                let mask_t = mask.map_or(Complex64::ONE, |m| m.transmittance(r, 0.0));
                let u_inc = source.evaluate(r, 0.0, lambda).field * mask_t;
                let w = u_inc * t * (w_quad * r);
                let [r_hi, r_lo] = f64_to_df64(r);
                local.push(GpuQuadNode {
                    r_hi,
                    r_lo,
                    weight_re: w.re as f32,
                    weight_im: w.im as f32,
                });
            }
        }
        local
    };

    if active_rings.len() > 256 {
        let chunks: Vec<Vec<GpuQuadNode>> = active_rings.par_iter().map(expand_one).collect();
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut nodes = Vec::with_capacity(total);
        for c in chunks {
            nodes.extend(c);
        }
        nodes
    } else {
        let mut nodes = Vec::new();
        for ring in active_rings {
            nodes.extend(expand_one(ring));
        }
        nodes
    }
}

/// Pre-expand an aberration-free `IdealLens` into a flat array of 8-point Gauss-Legendre
/// quadrature nodes for `rings_1d.wgsl`.
pub fn expand_ideal_lens_to_quad_nodes(
    radius: f64,
    focal_length: f64,
    lambda: f64,
    source: &Source,
    max_rho: f64,
    z: f64,
) -> Vec<GpuQuadNode> {
    expand_ideal_lens_to_quad_nodes_masked(radius, focal_length, lambda, source, max_rho, z, None)
}

/// Pre-expand an `IdealLens` with an optional axisymmetric source mask.
pub fn expand_ideal_lens_to_quad_nodes_masked(
    radius: f64,
    focal_length: f64,
    lambda: f64,
    source: &Source,
    max_rho: f64,
    z: f64,
    mask: Option<&PreparedSourceMask>,
) -> Vec<GpuQuadNode> {
    expand_ideal_lens_to_quad_nodes_annular(
        radius,
        0.0,
        focal_length,
        lambda,
        source,
        max_rho,
        z,
        mask,
    )
}

/// Pre-expand an `IdealLens` over `[r_inner, effective_radius]` with an optional central stop `r_inner`
/// and optional axisymmetric source mask.
#[allow(clippy::too_many_arguments)]
pub fn expand_ideal_lens_to_quad_nodes_annular(
    radius: f64,
    r_inner: f64,
    focal_length: f64,
    lambda: f64,
    source: &Source,
    max_rho: f64,
    z: f64,
    mask: Option<&PreparedSourceMask>,
) -> Vec<GpuQuadNode> {
    let effective_radius = match mask.and_then(PreparedSourceMask::hard_clip_circle_radius) {
        Some(mr) => radius.min(mr),
        None => radius,
    };
    let r_start = r_inner.max(0.0);
    if effective_radius <= r_start {
        return Vec::new();
    }

    let k = 2.0 * PI / lambda;
    let lens_phase = k
        * (delta_r(effective_radius * effective_radius, focal_length).1
            - delta_r(r_start * r_start, focal_length).1)
            .abs();
    let src_phase = source_radial_phase_change(source, r_start, effective_radius, k);
    let n_sub = adaptive_radial_subintervals(
        r_start,
        effective_radius,
        max_rho,
        z,
        k,
        lens_phase + src_phase,
    )
    .max(4);
    let dr = (effective_radius - r_start) / (n_sub as f64);

    let mut nodes = Vec::with_capacity(n_sub * 8);
    for s in 0..n_sub {
        let a = r_start + (s as f64) * dr;
        let b = a + dr;
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        for i in 0..8 {
            let r = mid + half * GL8_NODES[i];
            let w_quad = half * GL8_WEIGHTS[i];
            let (_, dr_lens) = delta_r(r * r, focal_length);
            let t_lens = Complex64::cis(-k * dr_lens);
            let mask_t = mask.map_or(Complex64::ONE, |m| m.transmittance(r, 0.0));
            let u_inc = source.evaluate(r, 0.0, lambda).field * mask_t;
            let w = u_inc * t_lens * (w_quad * r);
            let [r_hi, r_lo] = f64_to_df64(r);
            nodes.push(GpuQuadNode {
                r_hi,
                r_lo,
                weight_re: w.re as f32,
                weight_im: w.im as f32,
            });
        }
    }
    nodes
}

/// Compute the number of 8-point Gauss-Legendre radial subintervals on `[0, r_osa]`
/// satisfying the Nyquist criterion for two-stage OSA propagation, clamped to `[256, 4096]`
/// (`2048..=32768` quadrature nodes).
pub fn osa_radial_subintervals(
    r_osa: f64,
    f_eff: Option<f64>,
    z_osa: f64,
    dz_eff: f64,
    max_rho: f64,
    lambda: f64,
) -> usize {
    if r_osa <= 0.0 || lambda <= 0.0 {
        return 256;
    }
    let k = 2.0 * PI / lambda;
    let dz = dz_eff.max(1e-4);
    let dphi_defocus = match f_eff {
        Some(f) if (f - z_osa).abs() > 1e-4 => {
            0.5 * k * r_osa * r_osa * (1.0 / dz - 1.0 / (f - z_osa)).abs()
        }
        _ => 0.5 * k * r_osa * r_osa / dz,
    };
    let du_bessel = k * r_osa * max_rho.min(4.0 * r_osa) / dz;
    let n_nyquist = ((dphi_defocus + du_bessel) / (1.5 * PI)).ceil() as usize;
    n_nyquist.clamp(256, 4096)
}

/// Build an 8-point Gauss-Legendre radial sampling grid `(rhos, r_times_dr_weights)` over `[0, r_max]`.
pub fn make_gl8_radial_grid(r_max: f64, n_sub: usize) -> (Vec<f64>, Vec<f64>) {
    if r_max <= 0.0 || n_sub == 0 {
        return (Vec::new(), Vec::new());
    }
    let dr = r_max / (n_sub as f64);
    let mut rhos = Vec::with_capacity(n_sub * 8);
    let mut weights = Vec::with_capacity(n_sub * 8);
    for s in 0..n_sub {
        let a = (s as f64) * dr;
        let b = a + dr;
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        for i in 0..8 {
            let r = mid + half * GL8_NODES[i];
            let w_quad = half * GL8_WEIGHTS[i];
            rhos.push(r);
            weights.push(w_quad * r);
        }
    }
    (rhos, weights)
}

/// Pack complex field values sampled at an axisymmetric OSA plane into `GpuQuadNode`s
/// for second-stage Rayleigh-Sommerfeld propagation (`OSA -> Observation`).
pub fn build_osa_quad_nodes(
    rhos: &[f64],
    r_weights: &[f64],
    field_at_osa: &[Complex64],
) -> Vec<GpuQuadNode> {
    rhos.iter()
        .zip(r_weights.iter())
        .zip(field_at_osa.iter())
        .map(|((&r, &wr), &u)| {
            let w = u.scale(wr);
            let [r_hi, r_lo] = f64_to_df64(r);
            GpuQuadNode {
                r_hi,
                r_lo,
                weight_re: w.re as f32,
                weight_im: w.im as f32,
            }
        })
        .collect()
}

/// Compute `(cx, cy, xi, eta)` for a cell `(ix, iy)` on an even-sided `n_side × n_side`
/// grid with D4 (4-fold) symmetric stratified jittering inside each micro-cell.
#[inline]
fn stratified_cell_coords(ix: usize, iy: usize, n_side: usize, cell_size: f64) -> (f64, f64, f64, f64) {
    let half = n_side / 2;
    let (qx, sx) = if ix < half {
        (half - 1 - ix, -1.0)
    } else {
        (ix - half, 1.0)
    };
    let (qy, sy) = if iy < half {
        (half - 1 - iy, -1.0)
    } else {
        (iy - half, 1.0)
    };
    let cx = sx * ((qx as f64) + 0.5) * cell_size;
    let cy = sy * ((qy as f64) + 0.5) * cell_size;

    let (a, b) = if qx <= qy {
        (qx as u64, qy as u64)
    } else {
        (qy as u64, qx as u64)
    };
    let mut rng = SplitMix64::new(
        0x9E37_79B9_7F4A_7C15
            ^ a.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ b.wrapping_mul(0x94D0_49BB_1331_11EB),
    );
    let u = 0.98 * (rng.next_f64() - 0.5);
    let v = if a == b {
        u
    } else {
        0.98 * (rng.next_f64() - 0.5)
    };
    let (jx, jy) = if qx <= qy { (u, v) } else { (v, u) };
    let xi = cx + sx * jx * cell_size;
    let eta = cy + sy * jy * cell_size;
    (cx, cy, xi, eta)
}

/// Expand concentric `Ring`s into a 4-fold symmetric stratified-jittered Cartesian micro-cell
/// `Vec<PinholeWeight>` for alias-free GPU evaluation via `pinholes.wgsl` (eliminating
/// grating-lobe aliasing) when a non-axisymmetric mask (`Square`) or off-axis source is active.
pub fn expand_rings_to_2d_pinhole_weights(
    rings: &[Ring],
    lambda: f64,
    lambda_0: f64,
    source: &Source,
    mask: Option<&PreparedSourceMask>,
    max_points: usize,
) -> Vec<PinholeWeight> {
    let mut ring_table: Vec<(f64, f64, Complex64)> = rings
        .iter()
        .filter(|r| r.amp != 0.0 && r.r_out > r.r_in)
        .map(|r| (r.r_in, r.r_out, r.transmittance(lambda, lambda_0)))
        .collect();
    if ring_table.is_empty() || max_points == 0 {
        return Vec::new();
    }
    ring_table.sort_by(|a, b| a.1.total_cmp(&b.1));
    let max_r = ring_table.last().map_or(0.0, |r| r.1);

    let bound = match mask {
        Some(m) if m.hard_clip_square_half_width().is_some() => {
            max_r.min(m.hard_clip_square_half_width().unwrap_or(max_r))
        }
        Some(m) if m.hard_clip_circle_radius().is_some() => {
            max_r.min(m.hard_clip_circle_radius().unwrap_or(max_r))
        }
        _ => max_r,
    };
    if bound <= 0.0 {
        return Vec::new();
    }

    // Even grid side guarantees exact 4-fold symmetry around (0, 0).
    let n_side = ((max_points as f64).sqrt().floor() as usize).clamp(32, 600) & !1;
    let cell_size = (2.0 * bound) / (n_side as f64);
    let cell_area = cell_size * cell_size;
    let cell_radius = cell_size / PI.sqrt();
    let q_off = 0.25 * cell_size;

    let sample_ring_t = |r: f64| -> Complex64 {
        let idx = ring_table.partition_point(|entry| entry.1 < r);
        if let Some(&(r_in, r_out, t)) = ring_table.get(idx)
            && r >= r_in
            && r <= r_out
        {
            return t;
        }
        Complex64::ZERO
    };

    let row_chunks: Vec<Vec<PinholeWeight>> = (0..n_side)
        .into_par_iter()
        .map(|iy| {
            let mut row = Vec::with_capacity(n_side);
            for ix in 0..n_side {
                let (cx, cy, xi, eta) = stratified_cell_coords(ix, iy, n_side, cell_size);
                if cx.hypot(cy) > max_r + cell_size {
                    continue;
                }
                let mask_t = match mask {
                    Some(m) => {
                        let mt = m.transmittance(xi, eta);
                        if mt == Complex64::ZERO {
                            continue;
                        }
                        mt
                    }
                    None => Complex64::ONE,
                };

                // 2x2 sub-cell averaging around cell center (cx, cy) smoothly resolves curved Fresnel zone edges
                let t_avg = (sample_ring_t((cx - q_off).hypot(cy - q_off))
                    + sample_ring_t((cx + q_off).hypot(cy - q_off))
                    + sample_ring_t((cx - q_off).hypot(cy + q_off))
                    + sample_ring_t((cx + q_off).hypot(cy + q_off)))
                .scale(0.25);

                if t_avg == Complex64::ZERO {
                    continue;
                }
                let inc = source.evaluate(xi, eta, lambda);
                row.push(PinholeWeight {
                    x: xi,
                    y: eta,
                    radius: cell_radius,
                    weight: inc.field * mask_t * t_avg * cell_area,
                    alpha: inc.alpha,
                    beta: inc.beta,
                });
            }
            row
        })
        .collect();

    let total: usize = row_chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for row in row_chunks {
        out.extend(row);
    }
    out
}

/// Expand an `IdealLens` into a 4-fold symmetric stratified-jittered Cartesian micro-cell
/// `Vec<PinholeWeight>` for alias-free GPU evaluation via `pinholes.wgsl` (eliminating
/// grating-lobe aliasing) when a non-axisymmetric mask (`Square`) or off-axis source is active.
pub fn expand_ideal_lens_to_2d_pinhole_weights(
    radius: f64,
    focal_length: f64,
    lambda: f64,
    source: &Source,
    mask: Option<&PreparedSourceMask>,
    max_points: usize,
) -> Vec<PinholeWeight> {
    expand_ideal_lens_to_2d_pinhole_weights_annular(
        radius,
        0.0,
        focal_length,
        lambda,
        source,
        mask,
        max_points,
    )
}

/// Same as `expand_ideal_lens_to_2d_pinhole_weights`, with an optional opaque central stop `r_inner`.
pub fn expand_ideal_lens_to_2d_pinhole_weights_annular(
    radius: f64,
    r_inner: f64,
    focal_length: f64,
    lambda: f64,
    source: &Source,
    mask: Option<&PreparedSourceMask>,
    max_points: usize,
) -> Vec<PinholeWeight> {
    if radius <= 0.0 || max_points == 0 {
        return Vec::new();
    }
    let bound = match mask {
        Some(m) if m.hard_clip_square_half_width().is_some() => {
            radius.min(m.hard_clip_square_half_width().unwrap_or(radius))
        }
        Some(m) if m.hard_clip_circle_radius().is_some() => {
            radius.min(m.hard_clip_circle_radius().unwrap_or(radius))
        }
        _ => radius,
    };
    if bound <= 0.0 {
        return Vec::new();
    }

    let n_side = ((max_points as f64).sqrt().floor() as usize).clamp(32, 600) & !1;
    let cell_size = (2.0 * bound) / (n_side as f64);
    let cell_area = cell_size * cell_size;
    let cell_radius = cell_size / PI.sqrt();
    let k = 2.0 * PI / lambda;
    let r_inner_sq = if r_inner > 0.0 { r_inner * r_inner } else { 0.0 };

    let row_chunks: Vec<Vec<PinholeWeight>> = (0..n_side)
        .into_par_iter()
        .map(|iy| {
            let mut row = Vec::with_capacity(n_side);
            for ix in 0..n_side {
                let (_cx, _cy, xi, eta) = stratified_cell_coords(ix, iy, n_side, cell_size);
                let r_sq = xi * xi + eta * eta;
                if r_sq < r_inner_sq || r_sq > radius * radius {
                    continue;
                }
                let mask_t = match mask {
                    Some(m) => {
                        let mt = m.transmittance(xi, eta);
                        if mt == Complex64::ZERO {
                            continue;
                        }
                        mt
                    }
                    None => Complex64::ONE,
                };
                let (_, dr_lens) = delta_r(r_sq, focal_length);
                let t_lens = Complex64::cis(-k * dr_lens);
                let inc = source.evaluate(xi, eta, lambda);
                row.push(PinholeWeight {
                    x: xi,
                    y: eta,
                    radius: cell_radius,
                    weight: inc.field * mask_t * t_lens * cell_area,
                    alpha: inc.alpha,
                    beta: inc.beta,
                });
            }
            row
        })
        .collect();

    let total: usize = row_chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for row in row_chunks {
        out.extend(row);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_structs_alignment_and_df64_roundtrip() {
        assert_eq!(std::mem::size_of::<PinholeUniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<Rings1dUniforms>() % 16, 0);

        for x in [0.0, 1.0, 500e-9, 1.0 / 500e-9, -0.025_123_456_789_012_3] {
            let [hi, lo] = f64_to_df64(x);
            let recon = (hi as f64) + (lo as f64);
            let tol = 1e-13 * x.abs().max(1.0);
            assert!((recon - x).abs() <= tol, "df64 roundtrip failed for {x}");
        }
    }

    #[test]
    fn rings_2d_pinhole_weights_apply_square_mask() {
        use crate::core::lens::{Lens, LensGeometry};
        use crate::core::source::{SourceMask, SourceMaskShape};

        let lambda = 550e-9;
        let circle = Lens::circle(4e-3, lambda);
        let rings = match &circle.geometry {
            LensGeometry::Rings(r) => r,
            _ => unreachable!(),
        };
        let mask = SourceMask {
            shape: SourceMaskShape::Square { width: 2e-3 },
            z_src: 0.0,
        }
        .prepare(lambda, circle.radius);
        let src = Source::plane_on_axis(1.0);
        let weights =
            expand_rings_to_2d_pinhole_weights(rings, lambda, lambda, &src, Some(&mask), 50_000);
        assert!(!weights.is_empty());
        assert!(weights.iter().all(|w| w.x.abs() <= 1e-3 && w.y.abs() <= 1e-3));
    }
}
