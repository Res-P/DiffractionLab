use std::f64::consts::PI;

use rayon::prelude::*;

use super::lens::{Lens, LensGeometry, Pinhole, Ring};
use super::math::{
    Complex64, bessel_j0, delta_r, fresnel_cs, gl8_integrate_complex, jinc,
};
use super::source::{PreparedSourceMask, Source};

/// Precomputed L2 pinhole weight `W_j = U_inc(x_j, y_j) * t_j(lambda) * pi * a_j^2`
/// and local wavefront direction cosines `(alpha_j, beta_j)`.
#[derive(Debug, Clone, Copy)]
pub struct PinholeWeight {
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub weight: Complex64,
    pub alpha: f64,
    pub beta: f64,
}

/// Compute L2 weights for a slice of pinholes in parallel.
pub fn prepare_pinhole_weights(
    pinholes: &[Pinhole],
    lambda: f64,
    lambda_0: f64,
    source: &Source,
) -> Vec<PinholeWeight> {
    prepare_pinhole_weights_masked(pinholes, lambda, lambda_0, source, None)
}

/// Compute L2 weights for a slice of pinholes in parallel, with an optional source aperture mask.
pub fn prepare_pinhole_weights_masked(
    pinholes: &[Pinhole],
    lambda: f64,
    lambda_0: f64,
    source: &Source,
    mask: Option<&PreparedSourceMask>,
) -> Vec<PinholeWeight> {
    pinholes
        .par_iter()
        .filter_map(|p| {
            let mask_t = match mask {
                Some(m) => {
                    let mt = m.transmittance(p.x, p.y);
                    if mt == Complex64::ZERO {
                        return None;
                    }
                    mt
                }
                None => Complex64::ONE,
            };
            let inc = source.evaluate(p.x, p.y, lambda);
            let t = p.transmittance(lambda, lambda_0);
            let area = PI * p.radius * p.radius;
            Some(PinholeWeight {
                x: p.x,
                y: p.y,
                radius: p.radius,
                weight: inc.field * mask_t * t * area,
                alpha: inc.alpha,
                beta: inc.beta,
            })
        })
        .collect()
}

/// Evaluate exact far-field pinhole sum (Section 3.2, `N_{F,j} <= 0.1`) at `(x, y, z)`.
pub fn propagate_pinholes_point_jinc(
    weights: &[PinholeWeight],
    lambda: f64,
    x: f64,
    y: f64,
    z: f64,
) -> Complex64 {
    let z_eff = z.abs().max(1e-6);
    let k = 2.0 * PI / lambda;
    let mut sum = Complex64::ZERO;

    for w in weights {
        let dx = x - w.x;
        let dy = y - w.y;
        let (r_j, dr_j) = delta_r(dx * dx + dy * dy, z_eff);
        let inv_r = 1.0 / r_j.max(1e-9);
        let qx = k * (dx * inv_r - w.alpha);
        let qy = k * (dy * inv_r - w.beta);
        let u_j = w.radius * (qx * qx + qy * qy).sqrt();
        let factor = jinc(u_j) * inv_r * inv_r;
        sum += w.weight * Complex64::cis(k * dr_j).scale(factor);
    }

    // Prefactor z / (i * lambda) = -i * z / lambda
    sum * Complex64::new(0.0, -z / lambda)
}

/// Direct 2D polar RS-I quadrature over a single circular pinhole when `N_{F,j} > 0.1`.
fn integrate_large_pinhole(
    pinhole: &Pinhole,
    lambda: f64,
    lambda_0: f64,
    source: &Source,
    x: f64,
    y: f64,
    z: f64,
) -> Complex64 {
    let z_eff = z.abs().max(1e-6);
    let k = 2.0 * PI / lambda;
    let a = pinhole.radius;
    let t = pinhole.transmittance(lambda, lambda_0);

    // Estimate radial and angular phase variation across the hole
    let nf = (a * a) / (lambda * z_eff);
    let d_center = (x - pinhole.x).hypot(y - pinhole.y);
    let r_center = (d_center * d_center + z_eff * z_eff).sqrt();
    let u_max = k * a * d_center / r_center;

    let n_r = ((4.0 * nf).ceil() as usize).clamp(2, 256);
    let n_phi = ((4.0 * (u_max / PI).max(1.0)).ceil() as usize).clamp(16, 2048);

    let dr = a / (n_r as f64);
    let dphi = 2.0 * PI / (n_phi as f64);
    let cos_sin_phi: Vec<(f64, f64)> = (0..n_phi)
        .map(|ip| {
            let phi = ((ip as f64) + 0.5) * dphi;
            let (s, c) = phi.sin_cos();
            (c, s)
        })
        .collect();

    let mut integral = Complex64::ZERO;
    for ir in 0..n_r {
        let r0 = (ir as f64) * dr;
        let r1 = r0 + dr;
        integral += gl8_integrate_complex(r0, r1, |r| {
            let mut ring_sum = Complex64::ZERO;
            for &(cos_p, sin_p) in &cos_sin_phi {
                let xi = pinhole.x + r * cos_p;
                let eta = pinhole.y + r * sin_p;
                let dx = x - xi;
                let dy = y - eta;
                let (r_pt, dr_pt) = delta_r(dx * dx + dy * dy, z_eff);
                let inv_r = 1.0 / r_pt.max(1e-9);
                let u_inc = source.evaluate(xi, eta, lambda).field;
                ring_sum += u_inc * Complex64::cis(k * dr_pt).scale(inv_r * inv_r);
            }
            ring_sum.scale(r * dphi)
        });
    }

    integral * t
}

/// Evaluate pinhole array at `(x, y, z)`, automatically switching to direct 2D integration
/// for any hole with local Fresnel number `a_j^2 / (lambda * z) > 0.1`.
#[allow(clippy::too_many_arguments)]
pub fn propagate_pinholes_point(
    pinholes: &[Pinhole],
    weights: &[PinholeWeight],
    lambda: f64,
    lambda_0: f64,
    source: &Source,
    x: f64,
    y: f64,
    z: f64,
) -> Complex64 {
    assert_eq!(
        pinholes.len(),
        weights.len(),
        "pinholes and weights slices must have equal length"
    );
    let z_eff = z.abs().max(1e-6);
    let k = 2.0 * PI / lambda;
    let mut sum = Complex64::ZERO;

    for (p, w) in pinholes.iter().zip(weights.iter()) {
        let nf = (p.radius * p.radius) / (lambda * z_eff);
        if nf <= 0.1 {
            let dx = x - w.x;
            let dy = y - w.y;
            let (r_j, dr_j) = delta_r(dx * dx + dy * dy, z_eff);
            let inv_r = 1.0 / r_j.max(1e-9);
            let qx = k * (dx * inv_r - w.alpha);
            let qy = k * (dy * inv_r - w.beta);
            let u_j = w.radius * (qx * qx + qy * qy).sqrt();
            let factor = jinc(u_j) * inv_r * inv_r;
            sum += w.weight * Complex64::cis(k * dr_j).scale(factor);
        } else {
            sum += integrate_large_pinhole(p, lambda, lambda_0, source, x, y, z_eff);
        }
    }

    sum * Complex64::new(0.0, -z / lambda)
}

/// Evaluate pinhole array at multiple `(x, y, z)` points in parallel using `rayon`.
pub fn propagate_pinholes_points(
    pinholes: &[Pinhole],
    weights: &[PinholeWeight],
    lambda: f64,
    lambda_0: f64,
    source: &Source,
    points: &[(f64, f64, f64)],
) -> Vec<Complex64> {
    points
        .par_iter()
        .map(|&(x, y, z)| {
            propagate_pinholes_point(pinholes, weights, lambda, lambda_0, source, x, y, z)
        })
        .collect()
}

/// Estimate adaptive number of 8-point Gauss-Legendre sub-intervals for `[r_in, r_out]`.
#[inline]
fn adaptive_radial_subintervals(
    r_in: f64,
    r_out: f64,
    rho: f64,
    z: f64,
    k: f64,
    extra_phase_change: f64,
) -> usize {
    let r0_in = (r_in * r_in + rho * rho + z * z).sqrt();
    let r0_out = (r_out * r_out + rho * rho + z * z).sqrt();
    let dphi_prop = k * (r0_out - r0_in).abs();
    let u_in = k * r_in * rho / r0_in;
    let u_out = k * r_out * rho / r0_out;
    let du_bessel = (u_out - u_in).abs();
    let total_osc = dphi_prop + du_bessel + extra_phase_change;
    ((total_osc / (1.5 * PI)).ceil() as usize).max(1)
}

/// Estimate phase variation of a source across `[r_in, r_out]` (including tilt/off-axis slope).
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
            let inv_rc = z_0 / (z_0 * z_0 + z_r * z_r);
            let s_off = x_s.hypot(y_s) * inv_rc.abs();
            (0.5 * k * inv_rc.abs() * (r_out * r_out - r_in * r_in)).abs() + k * s_off * dr_width
        }
    }
}

#[inline]
fn source_transverse_slope(source: &Source, k: f64) -> f64 {
    match *source {
        Source::Plane {
            theta_x, theta_y, ..
        } => theta_x.sin().hypot(theta_y.sin()),
        Source::Spherical {
            x_s, y_s, z_s, ..
        } => x_s.hypot(y_s) / z_s.abs().max(1e-12),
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
            let inv_rc = z_0 / (z_0 * z_0 + z_r * z_r);
            x_s.hypot(y_s) * inv_rc.abs()
        }
    }
}

/// Exact 1D axisymmetric propagation for concentric `Ring`s (Section 3.3 A).
pub fn propagate_rings_1d_point(
    rings: &[Ring],
    lambda: f64,
    lambda_0: f64,
    source: &Source,
    rho: f64,
    z: f64,
) -> Complex64 {
    let z_eff = z.max(1e-6);
    let k = 2.0 * PI / lambda;
    let mut total = Complex64::ZERO;

    for ring in rings {
        if ring.amp == 0.0 || ring.r_out <= ring.r_in {
            continue;
        }
        let extra = source_radial_phase_change(source, ring.r_in, ring.r_out, k);
        let n_sub = adaptive_radial_subintervals(ring.r_in, ring.r_out, rho, z_eff, k, extra);
        let dr = (ring.r_out - ring.r_in) / (n_sub as f64);

        let mut ring_integral = Complex64::ZERO;
        for s in 0..n_sub {
            let a = ring.r_in + (s as f64) * dr;
            let b = a + dr;
            ring_integral += gl8_integrate_complex(a, b, |r| {
                let (dr_avg, r_avg, j0) = if rho == 0.0 {
                    let (r_val, dr_val) = delta_r(r * r, z_eff);
                    (dr_val, r_val.max(1e-9), 1.0)
                } else {
                    let (r_minus, dr_minus) = delta_r((r - rho) * (r - rho), z_eff);
                    let (r_plus, dr_plus) = delta_r((r + rho) * (r + rho), z_eff);
                    let dr_avg = 0.5 * (dr_plus + dr_minus);
                    let r_avg = (0.5 * (r_plus + r_minus)).max(1e-9);
                    (dr_avg, r_avg, bessel_j0(k * (r * rho / r_avg)))
                };
                let u_inc = source.evaluate(r, 0.0, lambda).field;
                u_inc * Complex64::cis(k * dr_avg).scale(j0 * r / (r_avg * r_avg))
            });
        }

        total += ring_integral * ring.transmittance(lambda, lambda_0);
    }

    // Prefactor (2 * pi * z) / (i * lambda) = -i * 2 * pi * z / lambda
    total * Complex64::new(0.0, -2.0 * PI * z_eff / lambda)
}

/// Parallel 1D axisymmetric propagation for concentric `Ring`s over a slice of `rho` values.
pub fn propagate_rings_1d(
    rings: &[Ring],
    lambda: f64,
    lambda_0: f64,
    source: &Source,
    rhos: &[f64],
    z: f64,
) -> Vec<Complex64> {
    rhos.par_iter()
        .map(|&rho| propagate_rings_1d_point(rings, lambda, lambda_0, source, rho, z))
        .collect()
}

/// Exact 1D axisymmetric propagation for an aberration-free `IdealLens` (Section 2.2 D & 3.3 A).
pub fn propagate_ideal_lens_1d_point(
    radius: f64,
    focal_length: f64,
    lambda: f64,
    source: &Source,
    rho: f64,
    z: f64,
) -> Complex64 {
    let z_eff = z.max(1e-6);
    let k = 2.0 * PI / lambda;
    let lens_phase = k * delta_r(radius * radius, focal_length).1;
    let src_phase = source_radial_phase_change(source, 0.0, radius, k);
    let n_sub = adaptive_radial_subintervals(0.0, radius, rho, z_eff, k, lens_phase + src_phase).max(4);
    let dr = radius / (n_sub as f64);

    let mut integral = Complex64::ZERO;
    for s in 0..n_sub {
        let a = (s as f64) * dr;
        let b = a + dr;
        integral += gl8_integrate_complex(a, b, |r| {
            let (dr_avg, r_avg, j0) = if rho == 0.0 {
                let (r_val, dr_val) = delta_r(r * r, z_eff);
                (dr_val, r_val.max(1e-9), 1.0)
            } else {
                let (r_minus, dr_minus) = delta_r((r - rho) * (r - rho), z_eff);
                let (r_plus, dr_plus) = delta_r((r + rho) * (r + rho), z_eff);
                let dr_avg = 0.5 * (dr_plus + dr_minus);
                let r_avg = (0.5 * (r_plus + r_minus)).max(1e-9);
                (dr_avg, r_avg, bessel_j0(k * (r * rho / r_avg)))
            };
            let (_, dr_lens) = delta_r(r * r, focal_length);
            let u_inc = source.evaluate(r, 0.0, lambda).field;
            u_inc * Complex64::cis(k * (dr_avg - dr_lens)).scale(j0 * r / (r_avg * r_avg))
        });
    }

    integral * Complex64::new(0.0, -2.0 * PI * z_eff / lambda)
}

/// Non-axisymmetric 2D polar RS-I quadrature for concentric `Ring`s (Section 3.3 B).
pub fn propagate_rings_2d_point(
    rings: &[Ring],
    lambda: f64,
    lambda_0: f64,
    source: &Source,
    x: f64,
    y: f64,
    z: f64,
) -> Complex64 {
    let z_eff = z.abs().max(1e-6);
    let k = 2.0 * PI / lambda;
    let rho = x.hypot(y);
    let s_tilt = source_transverse_slope(source, k);
    let slope_bound = (rho / z_eff).min(1.0) + s_tilt.min(1.0);
    let mut total = Complex64::ZERO;

    for ring in rings {
        if ring.amp == 0.0 || ring.r_out <= ring.r_in {
            continue;
        }
        let extra = source_radial_phase_change(source, ring.r_in, ring.r_out, k);
        let n_sub = adaptive_radial_subintervals(ring.r_in, ring.r_out, rho, z_eff, k, extra);
        let n_phi = ((4.0 * k * ring.r_out * slope_bound / PI).ceil() as usize).clamp(32, 4096);
        let dr = (ring.r_out - ring.r_in) / (n_sub as f64);
        let dphi = 2.0 * PI / (n_phi as f64);
        let cos_sin_phi: Vec<(f64, f64)> = (0..n_phi)
            .map(|ip| {
                let phi = ((ip as f64) + 0.5) * dphi;
                let (s, c) = phi.sin_cos();
                (c, s)
            })
            .collect();

        let mut ring_integral = Complex64::ZERO;
        for s in 0..n_sub {
            let a = ring.r_in + (s as f64) * dr;
            let b = a + dr;
            ring_integral += gl8_integrate_complex(a, b, |r| {
                let mut phi_sum = Complex64::ZERO;
                for &(cos_p, sin_p) in &cos_sin_phi {
                    let xi = r * cos_p;
                    let eta = r * sin_p;
                    let dx = x - xi;
                    let dy = y - eta;
                    let (r_pt, dr_pt) = delta_r(dx * dx + dy * dy, z_eff);
                    let inv_r = 1.0 / r_pt.max(1e-9);
                    let u_inc = source.evaluate(xi, eta, lambda).field;
                    phi_sum += u_inc * Complex64::cis(k * dr_pt).scale(inv_r * inv_r);
                }
                phi_sum.scale(r * dphi)
            });
        }
        total += ring_integral * ring.transmittance(lambda, lambda_0);
    }

    total * Complex64::new(0.0, -z / lambda)
}

/// Non-axisymmetric 2D polar RS-I quadrature for an `IdealLens`.
pub fn propagate_ideal_lens_2d_point(
    radius: f64,
    focal_length: f64,
    lambda: f64,
    source: &Source,
    x: f64,
    y: f64,
    z: f64,
) -> Complex64 {
    let z_eff = z.abs().max(1e-6);
    let k = 2.0 * PI / lambda;
    let rho = x.hypot(y);
    let s_tilt = source_transverse_slope(source, k);
    let slope_bound = (rho / z_eff).min(1.0) + s_tilt.min(1.0);
    let lens_phase = k * delta_r(radius * radius, focal_length).1;
    let src_phase = source_radial_phase_change(source, 0.0, radius, k);
    let n_sub =
        adaptive_radial_subintervals(0.0, radius, rho, z_eff, k, lens_phase + src_phase).max(4);
    let n_phi = ((4.0 * k * radius * slope_bound / PI).ceil() as usize).clamp(32, 4096);
    let dr = radius / (n_sub as f64);
    let dphi = 2.0 * PI / (n_phi as f64);
    let cos_sin_phi: Vec<(f64, f64)> = (0..n_phi)
        .map(|ip| {
            let phi = ((ip as f64) + 0.5) * dphi;
            let (s, c) = phi.sin_cos();
            (c, s)
        })
        .collect();

    let mut integral = Complex64::ZERO;
    for s in 0..n_sub {
        let a = (s as f64) * dr;
        let b = a + dr;
        integral += gl8_integrate_complex(a, b, |r| {
            let (_, dr_lens) = delta_r(r * r, focal_length);
            let mut phi_sum = Complex64::ZERO;
            for &(cos_p, sin_p) in &cos_sin_phi {
                let xi = r * cos_p;
                let eta = r * sin_p;
                let dx = x - xi;
                let dy = y - eta;
                let (r_pt, dr_pt) = delta_r(dx * dx + dy * dy, z_eff);
                let inv_r = 1.0 / r_pt.max(1e-9);
                let u_inc = source.evaluate(xi, eta, lambda).field;
                phi_sum += u_inc * Complex64::cis(k * (dr_pt - dr_lens)).scale(inv_r * inv_r);
            }
            phi_sum.scale(r * dphi)
        });
    }

    integral * Complex64::new(0.0, -z / lambda)
}

/// Exact analytical Fresnel solution for a rectangular aperture (Section 3.4).
pub fn propagate_rect_fresnel_point(
    width_x: f64,
    width_y: f64,
    lambda: f64,
    amplitude: f64,
    x: f64,
    y: f64,
    z: f64,
) -> Complex64 {
    if z <= 1e-12 {
        return if x.abs() <= 0.5 * width_x && y.abs() <= 0.5 * width_y {
            Complex64::new(amplitude, 0.0)
        } else {
            Complex64::ZERO
        };
    }
    let scale = (2.0 / (lambda * z)).sqrt();
    let u1 = scale * (-0.5 * width_x - x);
    let u2 = scale * (0.5 * width_x - x);
    let v1 = scale * (-0.5 * width_y - y);
    let v2 = scale * (0.5 * width_y - y);

    let (cu1, su1) = fresnel_cs(u1);
    let (cu2, su2) = fresnel_cs(u2);
    let (cv1, sv1) = fresnel_cs(v1);
    let (cv2, sv2) = fresnel_cs(v2);

    let fx = Complex64::new(cu2 - cu1, su2 - su1);
    let fy = Complex64::new(cv2 - cv1, sv2 - sv1);
    (fx * fy) * Complex64::new(0.0, -0.5 * amplitude)
}

/// Observation 2D grid specification in meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid2D {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub nx: usize,
    pub ny: usize,
}

impl Grid2D {
    #[inline]
    pub fn dx(&self) -> f64 {
        if self.nx <= 1 {
            0.0
        } else {
            (self.x_max - self.x_min) / ((self.nx - 1) as f64)
        }
    }

    #[inline]
    pub fn dy(&self) -> f64 {
        if self.ny <= 1 {
            0.0
        } else {
            (self.y_max - self.y_min) / ((self.ny - 1) as f64)
        }
    }

    #[inline]
    pub fn x_at(&self, ix: usize) -> f64 {
        self.x_min + (ix as f64) * self.dx()
    }

    #[inline]
    pub fn y_at(&self, iy: usize) -> f64 {
        self.y_min + (iy as f64) * self.dy()
    }
}

/// Evaluate any `Lens` along a 1D radial slice `(rho, 0, z)` in parallel.
pub fn propagate_lens_1d(
    lens: &Lens,
    lambda: f64,
    source: &Source,
    rhos: &[f64],
    z: f64,
) -> Vec<Complex64> {
    match &lens.geometry {
        LensGeometry::Rings(rings) => {
            if source.is_axisymmetric() {
                propagate_rings_1d(rings, lambda, lens.lambda_0, source, rhos, z)
            } else {
                rhos.par_iter()
                    .map(|&rho| {
                        propagate_rings_2d_point(rings, lambda, lens.lambda_0, source, rho, 0.0, z)
                    })
                    .collect()
            }
        }
        LensGeometry::Pinholes(pinholes) => {
            let weights = prepare_pinhole_weights(pinholes, lambda, lens.lambda_0, source);
            rhos.par_iter()
                .map(|&rho| {
                    propagate_pinholes_point(
                        pinholes,
                        &weights,
                        lambda,
                        lens.lambda_0,
                        source,
                        rho,
                        0.0,
                        z,
                    )
                })
                .collect()
        }
        LensGeometry::IdealLens {
            radius,
            focal_length,
        } => rhos
            .par_iter()
            .map(|&rho| {
                if source.is_axisymmetric() {
                    propagate_ideal_lens_1d_point(*radius, *focal_length, lambda, source, rho, z)
                } else {
                    propagate_ideal_lens_2d_point(
                        *radius,
                        *focal_length,
                        lambda,
                        source,
                        rho,
                        0.0,
                        z,
                    )
                }
            })
            .collect(),
        LensGeometry::Rect { width_x, width_y } => {
            let amp = match *source {
                Source::Plane { amplitude, .. }
                | Source::Spherical { amplitude, .. }
                | Source::Gaussian { amplitude, .. } => amplitude,
            };
            rhos.par_iter()
                .map(|&rho| propagate_rect_fresnel_point(*width_x, *width_y, lambda, amp, rho, 0.0, z))
                .collect()
        }
    }
}

/// Evaluate any `Lens` along the optical axis `(0, 0, z)` for a slice of `z` values.
pub fn propagate_lens_axis_z(
    lens: &Lens,
    lambda: f64,
    source: &Source,
    zs: &[f64],
) -> Vec<Complex64> {
    match &lens.geometry {
        LensGeometry::Rings(rings) => zs
            .par_iter()
            .map(|&z| {
                if source.is_axisymmetric() {
                    propagate_rings_1d_point(rings, lambda, lens.lambda_0, source, 0.0, z)
                } else {
                    propagate_rings_2d_point(rings, lambda, lens.lambda_0, source, 0.0, 0.0, z)
                }
            })
            .collect(),
        LensGeometry::Pinholes(pinholes) => {
            let weights = prepare_pinhole_weights(pinholes, lambda, lens.lambda_0, source);
            zs.par_iter()
                .map(|&z| {
                    propagate_pinholes_point(
                        pinholes,
                        &weights,
                        lambda,
                        lens.lambda_0,
                        source,
                        0.0,
                        0.0,
                        z,
                    )
                })
                .collect()
        }
        LensGeometry::IdealLens {
            radius,
            focal_length,
        } => zs
            .par_iter()
            .map(|&z| {
                if source.is_axisymmetric() {
                    propagate_ideal_lens_1d_point(*radius, *focal_length, lambda, source, 0.0, z)
                } else {
                    propagate_ideal_lens_2d_point(
                        *radius,
                        *focal_length,
                        lambda,
                        source,
                        0.0,
                        0.0,
                        z,
                    )
                }
            })
            .collect(),
        LensGeometry::Rect { width_x, width_y } => {
            let amp = match *source {
                Source::Plane { amplitude, .. }
                | Source::Spherical { amplitude, .. }
                | Source::Gaussian { amplitude, .. } => amplitude,
            };
            zs.par_iter()
                .map(|&z| propagate_rect_fresnel_point(*width_x, *width_y, lambda, amp, 0.0, 0.0, z))
                .collect()
        }
    }
}

/// Evaluate any `Lens` on a 2D transverse `XY` grid at plane `z` in parallel (row-major `iy * nx + ix`).
pub fn propagate_xy_grid(
    lens: &Lens,
    lambda: f64,
    source: &Source,
    grid: &Grid2D,
    z: f64,
) -> Vec<Complex64> {
    let total = grid.nx * grid.ny;
    match &lens.geometry {
        LensGeometry::Pinholes(pinholes) => {
            let weights = prepare_pinhole_weights(pinholes, lambda, lens.lambda_0, source);
            (0..total)
                .into_par_iter()
                .map(|idx| {
                    let ix = idx % grid.nx;
                    let iy = idx / grid.nx;
                    let x = grid.x_at(ix);
                    let y = grid.y_at(iy);
                    propagate_pinholes_point(
                        pinholes,
                        &weights,
                        lambda,
                        lens.lambda_0,
                        source,
                        x,
                        y,
                        z,
                    )
                })
                .collect()
        }
        LensGeometry::Rings(rings) => (0..total)
            .into_par_iter()
            .map(|idx| {
                let ix = idx % grid.nx;
                let iy = idx / grid.nx;
                let x = grid.x_at(ix);
                let y = grid.y_at(iy);
                if source.is_axisymmetric() {
                    propagate_rings_1d_point(rings, lambda, lens.lambda_0, source, x.hypot(y), z)
                } else {
                    propagate_rings_2d_point(rings, lambda, lens.lambda_0, source, x, y, z)
                }
            })
            .collect(),
        LensGeometry::IdealLens {
            radius,
            focal_length,
        } => (0..total)
            .into_par_iter()
            .map(|idx| {
                let ix = idx % grid.nx;
                let iy = idx / grid.nx;
                let x = grid.x_at(ix);
                let y = grid.y_at(iy);
                if source.is_axisymmetric() {
                    propagate_ideal_lens_1d_point(
                        *radius,
                        *focal_length,
                        lambda,
                        source,
                        x.hypot(y),
                        z,
                    )
                } else {
                    propagate_ideal_lens_2d_point(
                        *radius,
                        *focal_length,
                        lambda,
                        source,
                        x,
                        y,
                        z,
                    )
                }
            })
            .collect(),
        LensGeometry::Rect { width_x, width_y } => {
            let amp = match *source {
                Source::Plane { amplitude, .. }
                | Source::Spherical { amplitude, .. }
                | Source::Gaussian { amplitude, .. } => amplitude,
            };
            (0..total)
                .into_par_iter()
                .map(|idx| {
                    let ix = idx % grid.nx;
                    let iy = idx / grid.nx;
                    let x = grid.x_at(ix);
                    let y = grid.y_at(iy);
                    propagate_rect_fresnel_point(*width_x, *width_y, lambda, amp, x, y, z)
                })
                .collect()
        }
    }
}

/// Evaluate any `Lens` on a longitudinal `XZ` slice (`y = 0`) in parallel (row-major `iz * nx + ix`).
#[allow(clippy::too_many_arguments)]
pub fn propagate_xz_slice(
    lens: &Lens,
    lambda: f64,
    source: &Source,
    x_min: f64,
    x_max: f64,
    nx: usize,
    z_min: f64,
    z_max: f64,
    nz: usize,
) -> Vec<Complex64> {
    let dx = if nx <= 1 {
        0.0
    } else {
        (x_max - x_min) / ((nx - 1) as f64)
    };
    let dz = if nz <= 1 {
        0.0
    } else {
        (z_max - z_min) / ((nz - 1) as f64)
    };
    let total = nx * nz;

    match &lens.geometry {
        LensGeometry::Pinholes(pinholes) => {
            let pinhole_weights = prepare_pinhole_weights(pinholes, lambda, lens.lambda_0, source);
            (0..total)
                .into_par_iter()
                .map(|idx| {
                    let ix = idx % nx;
                    let iz = idx / nx;
                    let x = x_min + (ix as f64) * dx;
                    let z = z_min + (iz as f64) * dz;
                    propagate_pinholes_point(
                        pinholes,
                        &pinhole_weights,
                        lambda,
                        lens.lambda_0,
                        source,
                        x,
                        0.0,
                        z,
                    )
                })
                .collect()
        }
        LensGeometry::Rings(rings) => (0..total)
            .into_par_iter()
            .map(|idx| {
                let ix = idx % nx;
                let iz = idx / nx;
                let x = x_min + (ix as f64) * dx;
                let z = z_min + (iz as f64) * dz;
                if source.is_axisymmetric() {
                    propagate_rings_1d_point(rings, lambda, lens.lambda_0, source, x.abs(), z)
                } else {
                    propagate_rings_2d_point(rings, lambda, lens.lambda_0, source, x, 0.0, z)
                }
            })
            .collect(),
        LensGeometry::IdealLens {
            radius,
            focal_length,
        } => (0..total)
            .into_par_iter()
            .map(|idx| {
                let ix = idx % nx;
                let iz = idx / nx;
                let x = x_min + (ix as f64) * dx;
                let z = z_min + (iz as f64) * dz;
                if source.is_axisymmetric() {
                    propagate_ideal_lens_1d_point(*radius, *focal_length, lambda, source, x.abs(), z)
                } else {
                    propagate_ideal_lens_2d_point(*radius, *focal_length, lambda, source, x, 0.0, z)
                }
            })
            .collect(),
        LensGeometry::Rect { width_x, width_y } => {
            let amp = match *source {
                Source::Plane { amplitude, .. }
                | Source::Spherical { amplitude, .. }
                | Source::Gaussian { amplitude, .. } => amplitude,
            };
            (0..total)
                .into_par_iter()
                .map(|idx| {
                    let ix = idx % nx;
                    let iz = idx / nx;
                    let x = x_min + (ix as f64) * dx;
                    let z = z_min + (iz as f64) * dz;
                    propagate_rect_fresnel_point(*width_x, *width_y, lambda, amp, x, 0.0, z)
                })
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::lens::{
        AmplitudeFzpConfig, Conjugate, FzpPolarity, PhaseFzpConfig, RAYLEIGH_FACTOR,
        zone_radius_at_order,
    };

    /// Helper: composite 8-pt Gauss-Legendre radial power integral
    /// `2*pi * \int_{r_a}^{r_b} |U(rho, z)|^2 * rho d_rho`.
    fn radial_power(
        lens: &Lens,
        lambda: f64,
        source: &Source,
        z: f64,
        r_a: f64,
        r_b: f64,
        n_sub: usize,
    ) -> f64 {
        let dr = (r_b - r_a) / (n_sub as f64);
        let mut nodes = Vec::with_capacity(n_sub * 8);
        let mut weights = Vec::with_capacity(n_sub * 8);
        for s in 0..n_sub {
            let a = r_a + (s as f64) * dr;
            let b = a + dr;
            let mid = 0.5 * (a + b);
            let half = 0.5 * (b - a);
            for i in 0..8 {
                let rho = mid + half * crate::core::math::GL8_NODES[i];
                nodes.push(rho);
                weights.push(half * crate::core::math::GL8_WEIGHTS[i] * rho);
            }
        }
        let field = propagate_lens_1d(lens, lambda, source, &nodes, z);
        let sum: f64 = field
            .iter()
            .zip(weights.iter())
            .map(|(u, w)| u.norm_sqr() * w)
            .sum();
        2.0 * PI * sum
    }

    fn find_peak_z(lens: &Lens, lambda: f64, source: &Source, z_min: f64, z_max: f64) -> (f64, f64) {
        let n = 81usize;
        let zs: Vec<f64> = (0..n)
            .map(|i| z_min + (z_max - z_min) * (i as f64) / ((n - 1) as f64))
            .collect();
        let vals = propagate_lens_axis_z(lens, lambda, source, &zs);
        let (idx, _) = vals
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.norm_sqr().total_cmp(&b.norm_sqr()))
            .unwrap();

        // Golden-section refinement around the coarse peak
        let mut a = zs[idx.saturating_sub(1)];
        let mut b = zs[(idx + 1).min(n - 1)];
        let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
        let mut c = b - phi * (b - a);
        let mut d = a + phi * (b - a);
        let mut fc = propagate_lens_axis_z(lens, lambda, source, &[c])[0].norm_sqr();
        let mut fd = propagate_lens_axis_z(lens, lambda, source, &[d])[0].norm_sqr();
        for _ in 0..32 {
            if fc < fd {
                a = c;
                c = d;
                fc = fd;
                d = a + phi * (b - a);
                fd = propagate_lens_axis_z(lens, lambda, source, &[d])[0].norm_sqr();
            } else {
                b = d;
                d = c;
                fd = fc;
                c = b - phi * (b - a);
                fc = propagate_lens_axis_z(lens, lambda, source, &[c])[0].norm_sqr();
            }
        }
        let z_best = 0.5 * (a + b);
        let i_best = propagate_lens_axis_z(lens, lambda, source, &[z_best])[0].norm_sqr();
        (z_best, i_best)
    }

    // Section 8, Test 1: Circular aperture (Airy disk)
    #[test]
    fn test_airy_disk_circular_aperture() {
        let d = 1e-3;
        let r = 0.5 * d;
        let lambda = 500e-9;
        let z = 1000.0; // z >> D^2 / lambda = 2.0 m
        let k = 2.0 * PI / lambda;
        let rho_1 = RAYLEIGH_FACTOR * lambda * z / d;

        let lens = Lens::circle(d, lambda);
        let source = Source::plane_on_axis(1.0);

        let n = 121usize;
        let rhos: Vec<f64> = (0..n)
            .map(|i| 3.0 * rho_1 * (i as f64) / ((n - 1) as f64))
            .collect();
        let field = propagate_lens_1d(&lens, lambda, &source, &rhos, z);
        let i0 = field[0].norm_sqr();
        assert!(i0 > 0.0);

        for (&rho, &u) in rhos.iter().zip(field.iter()) {
            let norm_i = u.norm_sqr() / i0;
            let expected = jinc(k * r * rho / z).powi(2);
            assert!(
                (norm_i - expected).abs() < 1e-4,
                "Airy mismatch at rho={rho}: {norm_i} vs {expected}"
            );
        }

        // Verify first minimum strictly at rho_1 = 1.21967 * lambda * z / D
        let fine_rhos: Vec<f64> = (0..201)
            .map(|i| rho_1 * (0.98 + 0.04 * (i as f64) / 200.0))
            .collect();
        let fine_field = propagate_lens_1d(&lens, lambda, &source, &fine_rhos, z);
        let (min_idx, min_val) = fine_field
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.norm_sqr().total_cmp(&b.norm_sqr()))
            .unwrap();
        let rho_min = fine_rhos[min_idx];
        assert!(
            ((rho_min - rho_1) / rho_1).abs() < 5e-4,
            "First Airy minimum at {rho_min}, expected {rho_1}"
        );
        assert!(min_val.norm_sqr() / i0 < 1e-5);
    }

    // Section 8, Test 2: Amplitude FZP (N_open^2 scaling, 1/pi^2 efficiency, f0/3 & f0/5 maxima)
    #[test]
    fn test_amplitude_fzp_focus_efficiency_and_higher_orders() {
        let f0 = 0.1;
        let lambda_0 = 550e-9;
        let source = Source::plane_on_axis(1.0);

        let mut intensities = Vec::new();
        for n_open in [5usize, 10, 20] {
            let r_outer = zone_radius_at_order(
                (2 * n_open - 1) as f64,
                f0,
                lambda_0,
                Conjugate::Infinite,
            );
            let lens = Lens::amplitude_fzp(AmplitudeFzpConfig {
                diameter: 2.0 * (r_outer + 1e-12),
                focal_length: f0,
                lambda_0,
                polarity: FzpPolarity::Positive,
                conjugate: Conjugate::Infinite,
            });
            let i_focus = propagate_lens_axis_z(&lens, lambda_0, &source, &[f0])[0].norm_sqr();
            let ratio_to_4n2 = i_focus / (4.0 * ((n_open * n_open) as f64));
            assert!(
                (ratio_to_4n2 - 1.0).abs() < 0.01,
                "I(0, f0) / (4*N_open^2) = {ratio_to_4n2} for N_open={n_open}"
            );
            intensities.push(i_focus);
        }
        let scale_ratio = intensities[2] / intensities[1];
        assert!(
            (scale_ratio - 4.0).abs() < 0.02,
            "I(20)/I(10) = {scale_ratio}, expected 4.0"
        );

        // First-order diffraction efficiency eta_1 ≈ 1 / pi^2 ≈ 10.132%
        let r_100 = zone_radius_at_order(100.0, f0, lambda_0, Conjugate::Infinite);
        let fzp = Lens::amplitude_fzp(AmplitudeFzpConfig {
            diameter: 2.0 * (r_100 + 1e-12),
            focal_length: f0,
            lambda_0,
            polarity: FzpPolarity::Positive,
            conjugate: Conjugate::Infinite,
        });
        assert_eq!(fzp.metrics.num_zones, 100);
        let delta_r = fzp.metrics.rayleigh_linear.unwrap();
        let p_in = source.incident_power_disk(fzp.radius, lambda_0);
        let p_focus = radial_power(&fzp, lambda_0, &source, f0, 0.0, 12.0 * delta_r, 8);
        let eta_1 = p_focus / p_in;
        let expected_eta = 1.0 / (PI * PI);
        assert!(
            ((eta_1 - expected_eta) / expected_eta).abs() < 0.02,
            "Amplitude FZP eta_1 = {eta_1}, expected {expected_eta}"
        );

        // Secondary axial maxima at f0/3 and f0/5, and suppression at f0/2 and f0/4
        let i_f1 = propagate_lens_axis_z(&fzp, lambda_0, &source, &[f0])[0].norm_sqr();
        let (z3, i_f3) = find_peak_z(&fzp, lambda_0, &source, f0 / 3.05, f0 / 2.95);
        let (z5, i_f5) = find_peak_z(&fzp, lambda_0, &source, f0 / 5.10, f0 / 4.90);
        let even_vals = propagate_lens_axis_z(&fzp, lambda_0, &source, &[f0 / 2.0, f0 / 4.0]);

        assert!(((z3 - f0 / 3.0) / (f0 / 3.0)).abs() < 0.01);
        assert!(((z5 - f0 / 5.0) / (f0 / 5.0)).abs() < 0.01);
        assert!(i_f3 > 0.8 * i_f1, "f0/3 peak too weak: {i_f3} vs {i_f1}");
        assert!(i_f5 > 0.8 * i_f1, "f0/5 peak too weak: {i_f5} vs {i_f1}");
        assert!(even_vals[0].norm_sqr() < 0.01 * i_f1);
        assert!(even_vals[1].norm_sqr() < 0.01 * i_f1);
    }

    // Section 8, Test 3: Binary phase FZP (4x intensity, 4/pi^2 efficiency, zero-order suppression)
    #[test]
    fn test_binary_phase_fzp_4x_gain_and_zero_order_suppression() {
        let f0 = 0.1;
        let lambda_0 = 550e-9;
        let r_100 = zone_radius_at_order(100.0, f0, lambda_0, Conjugate::Infinite);
        let diameter = 2.0 * (r_100 + 1e-12);
        let source = Source::plane_on_axis(1.0);

        let amp_fzp = Lens::amplitude_fzp(AmplitudeFzpConfig {
            diameter,
            focal_length: f0,
            lambda_0,
            polarity: FzpPolarity::Positive,
            conjugate: Conjugate::Infinite,
        });
        let phase_fzp = Lens::phase_fzp(PhaseFzpConfig {
            diameter,
            focal_length: f0,
            lambda_0,
            levels: 2,
            conjugate: Conjugate::Infinite,
        });

        let i_amp = propagate_lens_axis_z(&amp_fzp, lambda_0, &source, &[f0])[0].norm_sqr();
        let i_phase = propagate_lens_axis_z(&phase_fzp, lambda_0, &source, &[f0])[0].norm_sqr();
        let gain = i_phase / i_amp;
        assert!(
            (gain - 4.0).abs() < 0.02,
            "Binary phase FZP gain = {gain}, expected 4.0"
        );

        let delta_r = phase_fzp.metrics.rayleigh_linear.unwrap();
        let p_in = source.incident_power_disk(phase_fzp.radius, lambda_0);
        let p_focus = radial_power(&phase_fzp, lambda_0, &source, f0, 0.0, 12.0 * delta_r, 8);
        let eta_1 = p_focus / p_in;
        let expected_eta = 4.0 / (PI * PI);
        assert!(
            ((eta_1 - expected_eta) / expected_eta).abs() < 0.02,
            "Binary phase FZP eta_1 = {eta_1}, expected {expected_eta}"
        );

        // Zero-order (m=0) suppression in the far field z_far >> D^2 / lambda_0
        let z_far = 500.0;
        let i_far_amp = propagate_lens_axis_z(&amp_fzp, lambda_0, &source, &[z_far])[0].norm_sqr();
        let i_far_phase = propagate_lens_axis_z(&phase_fzp, lambda_0, &source, &[z_far])[0].norm_sqr();
        assert!(
            i_far_phase / i_far_amp < 1e-4,
            "Zero-order not suppressed: ratio = {}",
            i_far_phase / i_far_amp
        );

        // Also check 4-level kinoform efficiency ≈ sinc^2(1/4) = 8/pi^2 ≈ 81.06%
        let kinoform = Lens::phase_fzp(PhaseFzpConfig {
            diameter,
            focal_length: f0,
            lambda_0,
            levels: 4,
            conjugate: Conjugate::Infinite,
        });
        let p_kino = radial_power(&kinoform, lambda_0, &source, f0, 0.0, 12.0 * delta_r, 8);
        let eta_kino = p_kino / p_in;
        let expected_kino = 8.0 / (PI * PI);
        assert!(
            ((eta_kino - expected_kino) / expected_kino).abs() < 0.02,
            "4-level kinoform eta_1 = {eta_kino}, expected {expected_kino}"
        );
    }

    // Section 8, Test 4: Chromatic focal shift f(lambda) = f0 * lambda_0 / lambda
    #[test]
    fn test_chromatic_shift() {
        let f0 = 0.100; // 100 mm
        let lambda_0 = 550e-9;
        let source = Source::plane_on_axis(1.0);
        let fzp = Lens::amplitude_fzp(AmplitudeFzpConfig {
            diameter: 0.006,
            focal_length: f0,
            lambda_0,
            polarity: FzpPolarity::Positive,
            conjugate: Conjugate::Infinite,
        });

        let (z_blue, _) = find_peak_z(&fzp, 440e-9, &source, 0.120, 0.130);
        let expected_blue = f0 * (550.0 / 440.0); // 0.125 m
        assert!(
            (z_blue - expected_blue).abs() < 1e-4,
            "Blue focus at {z_blue} m, expected {expected_blue} m"
        );

        let (z_red, _) = find_peak_z(&fzp, 660e-9, &source, 0.080, 0.087);
        let expected_red = f0 * (550.0 / 660.0); // 0.083333... m
        assert!(
            (z_red - expected_red).abs() < 1e-4,
            "Red focus at {z_red} m, expected {expected_red} m"
        );
    }

    // Section 8, Test 5: Consistency between 1D rings and 2D pinhole jinc at N_F << 1
    #[test]
    fn test_consistency_1d_rings_and_2d_sieve() {
        let a = 5e-6;
        let lambda = 500e-9;
        let z = 5.0; // N_F = a^2 / (lambda * z) = 1e-5 << 1
        let source = Source::plane_on_axis(1.0);

        let circle = Lens::circle(2.0 * a, lambda);
        let pinhole = Pinhole {
            x: 0.0,
            y: 0.0,
            radius: a,
            amp: 1.0,
            phase_design: 0.0,
        };
        let weights = prepare_pinhole_weights(&[pinhole], lambda, lambda, &source);

        let rho_airy = RAYLEIGH_FACTOR * lambda * z / (2.0 * a);
        let rhos = [
            0.0,
            0.25 * rho_airy,
            0.5 * rho_airy,
            0.8 * rho_airy,
            1.4 * rho_airy,
            2.1 * rho_airy,
        ];
        let u_1d = propagate_lens_1d(&circle, lambda, &source, &rhos, z);
        let u0_norm = u_1d[0].norm();

        for (&rho, &val_1d) in rhos.iter().zip(u_1d.iter()) {
            let val_2d = propagate_pinholes_point_jinc(&weights, lambda, rho, 0.0, z);
            let rel_complex_diff = (val_1d - val_2d).norm() / u0_norm;
            let rel_amp_diff = (val_1d.norm() - val_2d.norm()).abs() / val_1d.norm();
            let phase_diff = (val_1d * val_2d.conj()).arg().abs();

            assert!(
                rel_complex_diff < 1e-4,
                "1D vs 2D complex diff at rho={rho}: {rel_complex_diff}"
            );
            assert!(
                rel_amp_diff < 1e-4,
                "1D vs 2D amp diff at rho={rho}: {rel_amp_diff}"
            );
            assert!(
                phase_diff < 1e-4,
                "1D vs 2D phase diff at rho={rho}: {phase_diff}"
            );
        }
    }

    // Section 8, Test 6: Energy conservation (Parseval's theorem)
    #[test]
    fn test_energy_conservation_parseval() {
        let lambda = 500e-9;
        let z = 0.05;
        let source = Source::plane_on_axis(1.0);

        // 1) Circular aperture (1D)
        let circle = Lens::circle(0.4e-3, lambda);
        let p_in_circle = source.incident_power_disk(circle.radius, lambda);
        let p_out_circle = radial_power(&circle, lambda, &source, z, 0.0, 3.0e-3, 12);
        let rel_err_circle = (p_out_circle / (p_in_circle * circle.metrics.fill_factor) - 1.0).abs();
        assert!(
            rel_err_circle < 0.01,
            "Circle energy conservation error: {rel_err_circle}"
        );

        // 2) Amplitude FZP (1D piecewise integration covering focal spot + outer orders)
        let r_10 = zone_radius_at_order(10.0, z, lambda, Conjugate::Infinite);
        let fzp = Lens::amplitude_fzp(AmplitudeFzpConfig {
            diameter: 2.0 * (r_10 + 1e-12),
            focal_length: z,
            lambda_0: lambda,
            polarity: FzpPolarity::Positive,
            conjugate: Conjugate::Infinite,
        });
        let p_in_fzp = source.incident_power_disk(fzp.radius, lambda);
        let p_out_fzp = radial_power(&fzp, lambda, &source, z, 0.0, 0.25e-3, 8)
            + radial_power(&fzp, lambda, &source, z, 0.25e-3, 2.0e-3, 24)
            + radial_power(&fzp, lambda, &source, z, 2.0e-3, 10.0e-3, 24);
        let expected_fzp = p_in_fzp * fzp.metrics.fill_factor;
        let rel_err_fzp = (p_out_fzp / expected_fzp - 1.0).abs();
        assert!(
            rel_err_fzp < 0.01,
            "FZP energy conservation error: {rel_err_fzp}"
        );

        // 3) Single 2D pinhole (2D Cartesian grid)
        let a = 30e-6;
        let pinhole = Pinhole {
            x: 0.0,
            y: 0.0,
            radius: a,
            amp: 1.0,
            phase_design: 0.0,
        };
        let weights = prepare_pinhole_weights(&[pinhole], lambda, lambda, &source);
        let n = 200usize;
        let half_w = 12.0e-3;
        let dx = (2.0 * half_w) / (n as f64);
        let pts: Vec<(f64, f64, f64)> = (0..n * n)
            .map(|idx| {
                let ix = idx % n;
                let iy = idx / n;
                let x = -half_w + ((ix as f64) + 0.5) * dx;
                let y = -half_w + ((iy as f64) + 0.5) * dx;
                (x, y, z)
            })
            .collect();
        let field_2d = propagate_pinholes_points(&[pinhole], &weights, lambda, lambda, &source, &pts);
        let p_out_2d: f64 = field_2d.iter().map(|u| u.norm_sqr() * dx * dx).sum();
        let p_expected_2d = PI * a * a;
        let rel_err_2d = (p_out_2d / p_expected_2d - 1.0).abs();
        assert!(
            rel_err_2d < 0.01,
            "2D pinhole energy conservation error: {rel_err_2d}"
        );
    }

    // Additional sanity tests: IdealLens achromaticity, finite conjugate, and f32 delta_R phase check
    #[test]
    fn ideal_lens_is_achromatic_and_finite_conjugate_focuses() {
        let f0 = 0.05;
        let lambda_0 = 550e-9;
        let ideal = Lens::ideal_lens(0.004, f0, lambda_0);
        let source = Source::plane_on_axis(1.0);

        let (z_550, _) = find_peak_z(&ideal, 550e-9, &source, 0.045, 0.055);
        let (z_440, _) = find_peak_z(&ideal, 440e-9, &source, 0.045, 0.055);
        assert!((z_550 - f0).abs() < 1e-4);
        assert!((z_440 - f0).abs() < 1e-4);

        // Finite conjugate FZP: s_o = 0.2 m, s_i = 0.2 m -> f0 = 0.1 m
        let s_o = 0.2;
        let s_i = 0.2;
        let fzp_finite = Lens::amplitude_fzp(AmplitudeFzpConfig {
            diameter: 0.004,
            focal_length: 0.1,
            lambda_0,
            polarity: FzpPolarity::Positive,
            conjugate: Conjugate::Finite { s_o, s_i },
        });
        let sph_src = Source::spherical_on_axis(1.0, s_o);
        let (z_img, _) = find_peak_z(&fzp_finite, lambda_0, &sph_src, 0.190, 0.210);
        assert!(
            (z_img - s_i).abs() < 2e-4,
            "Finite conjugate focus at {z_img}, expected {s_i}"
        );
    }

    #[test]
    fn delta_r_preserves_phase_precision_in_f32() {
        // Section 8.7 (CPU-side verification of Section 6.1): z = 1 m, lambda = 500 nm, D = 50 mm
        let z = 1.0_f64;
        let lambda = 500e-9_f64;
        let r = 0.025_f64; // R_lens = 25 mm
        let (_, dr_64) = delta_r(r * r, z);
        let phase_64 = (2.0 * PI * dr_64 / lambda).rem_euclid(2.0 * PI);

        let r32 = r as f32;
        let z32 = z as f32;
        let l32 = lambda as f32;
        let r_sq32 = r32 * r32;
        let dist32 = (r_sq32 + z32 * z32).sqrt();
        let dr_32 = r_sq32 / (dist32 + z32);
        let waves_32 = dr_32 / l32;
        let frac_32 = waves_32 - waves_32.floor();
        let phase_32 = (2.0 * std::f32::consts::PI * frac_32) as f64;

        let err = (Complex64::cis(phase_64) - Complex64::cis(phase_32)).norm();
        assert!(err < 1e-3, "f32 delta_R phase error too large: {err}");
    }
}
