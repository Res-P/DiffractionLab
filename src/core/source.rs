use std::f64::consts::PI;

use rayon::prelude::*;

use super::math::{Complex64, bessel_j0, delta_r, fresnel_cs, gl8_integrate_complex, gl8_integrate_f64};

/// Incident field value and local wavefront direction cosines `(alpha, beta)` at `(xi, eta, 0)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IncidentSample {
    pub field: Complex64,
    pub alpha: f64,
    pub beta: f64,
}

/// Shape of an optional aperture mask placed at distance `z_src` in front of the lens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SourceMaskShape {
    Circle { radius: f64 },
    Square { width: f64 },
}

/// Optional source aperture mask (Section 3.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SourceMask {
    pub shape: SourceMaskShape,
    /// Distance `z_src >= 0` from the mask to the lens plane `z = 0`.
    pub z_src: f64,
}

impl SourceMask {
    #[inline]
    pub const fn is_axisymmetric(&self) -> bool {
        matches!(self.shape, SourceMaskShape::Circle { .. })
    }

    /// Precompute the mask modulation field at the lens plane `z = 0` for `r <= max_lens_radius`.
    pub fn prepare(&self, lambda: f64, max_lens_radius: f64) -> PreparedSourceMask {
        if self.z_src <= 0.0 {
            match self.shape {
                SourceMaskShape::Circle { radius } => PreparedSourceMask::HardCircle { radius },
                SourceMaskShape::Square { width } => PreparedSourceMask::HardSquare {
                    half_width: 0.5 * width,
                },
            }
        } else {
            match self.shape {
                SourceMaskShape::Square { width } => PreparedSourceMask::FresnelSquare {
                    half_width: 0.5 * width,
                    scale: (2.0 / (lambda * self.z_src)).sqrt(),
                },
                SourceMaskShape::Circle { radius } => {
                    let nf_mask = (radius * radius) / (lambda * self.z_src).max(1e-30);
                    if nf_mask > 1e4 {
                        return PreparedSourceMask::HardCircle { radius };
                    }
                    let r_max = max_lens_radius.max(1e-6) * 1.05;
                    let n_samples = 2048usize;
                    let k = 2.0 * PI / lambda;
                    let z = self.z_src;
                    let dr_table = r_max / ((n_samples - 1) as f64);
                    let prefactor = Complex64::new(0.0, -2.0 * PI * z / lambda);

                    let profile: Vec<Complex64> = (0..n_samples)
                        .into_par_iter()
                        .map(|idx| {
                            let rho = (idx as f64) * dr_table;
                            let r0_in = (rho * rho + z * z).sqrt();
                            let r0_out = (radius * radius + rho * rho + z * z).sqrt();
                            let dphi_prop = k * (r0_out - r0_in).abs();
                            let du_bessel = (k * radius * rho / r0_out).abs();
                            let n_sub = (((dphi_prop + du_bessel) / (1.5 * PI)).ceil() as usize)
                                .max(4);
                            let dr = radius / (n_sub as f64);
                            let mut integral = Complex64::ZERO;
                            for s in 0..n_sub {
                                let a = (s as f64) * dr;
                                let b = a + dr;
                                integral += gl8_integrate_complex(a, b, |r| {
                                    let (r_minus, dr_minus) = delta_r((r - rho) * (r - rho), z);
                                    let (r_plus, dr_plus) = delta_r((r + rho) * (r + rho), z);
                                    let dr_avg = 0.5 * (dr_plus + dr_minus);
                                    let r_avg = (0.5 * (r_plus + r_minus)).max(1e-9);
                                    let j0 = if rho == 0.0 {
                                        1.0
                                    } else {
                                        bessel_j0(k * (r * rho / r_avg))
                                    };
                                    Complex64::cis(k * dr_avg).scale(j0 * r / (r_avg * r_avg))
                                });
                            }
                            integral * prefactor
                        })
                        .collect();

                    PreparedSourceMask::FresnelCircle { r_max, profile }
                }
            }
        }
    }
}

/// Precomputed source aperture mask ready for fast evaluation at any lens coordinate `(xi, eta)`.
#[derive(Debug, Clone, PartialEq)]
pub enum PreparedSourceMask {
    HardCircle { radius: f64 },
    HardSquare { half_width: f64 },
    FresnelSquare { half_width: f64, scale: f64 },
    FresnelCircle { r_max: f64, profile: Vec<Complex64> },
}

impl PreparedSourceMask {
    /// Evaluate the mask complex transmission factor at `(xi, eta)` on the lens plane.
    #[inline]
    pub fn transmittance(&self, xi: f64, eta: f64) -> Complex64 {
        match self {
            Self::HardCircle { radius } => {
                if xi * xi + eta * eta <= radius * radius {
                    Complex64::ONE
                } else {
                    Complex64::ZERO
                }
            }
            Self::HardSquare { half_width } => {
                if xi.abs() <= *half_width && eta.abs() <= *half_width {
                    Complex64::ONE
                } else {
                    Complex64::ZERO
                }
            }
            Self::FresnelSquare { half_width, scale } => {
                let (cu1, su1) = fresnel_cs(*scale * (-half_width - xi));
                let (cu2, su2) = fresnel_cs(*scale * (*half_width - xi));
                let (cv1, sv1) = fresnel_cs(*scale * (-half_width - eta));
                let (cv2, sv2) = fresnel_cs(*scale * (*half_width - eta));
                let fx = Complex64::new(cu2 - cu1, su2 - su1);
                let fy = Complex64::new(cv2 - cv1, sv2 - sv1);
                (fx * fy) * Complex64::new(0.0, -0.5)
            }
            Self::FresnelCircle { r_max, profile } => {
                let r = xi.hypot(eta);
                let n = profile.len();
                if n == 0 || r >= *r_max {
                    return Complex64::ZERO;
                }
                if n == 1 {
                    return profile[0];
                }
                let pos = (r / *r_max) * ((n - 1) as f64);
                let i1 = (pos.floor() as usize).min(n - 2);
                let t = pos - (i1 as f64);
                let i0 = if i1 == 0 { 1 } else { i1 - 1 };
                let i2 = i1 + 1;
                let i3 = (i1 + 2).min(n - 1);
                let p0 = profile[i0];
                let p1 = profile[i1];
                let p2 = profile[i2];
                let p3 = profile[i3];
                let t2 = t * t;
                let t3 = t2 * t;
                let re = 0.5
                    * ((2.0 * p1.re)
                        + (-p0.re + p2.re) * t
                        + (2.0 * p0.re - 5.0 * p1.re + 4.0 * p2.re - p3.re) * t2
                        + (-p0.re + 3.0 * p1.re - 3.0 * p2.re + p3.re) * t3);
                let im = 0.5
                    * ((2.0 * p1.im)
                        + (-p0.im + p2.im) * t
                        + (2.0 * p0.im - 5.0 * p1.im + 4.0 * p2.im - p3.im) * t2
                        + (-p0.im + 3.0 * p1.im - 3.0 * p2.im + p3.im) * t3);
                Complex64::new(re, im)
            }
        }
    }

    #[inline]
    pub fn is_axisymmetric(&self) -> bool {
        matches!(self, Self::HardCircle { .. } | Self::FresnelCircle { .. })
    }

    #[inline]
    pub fn hard_clip_circle_radius(&self) -> Option<f64> {
        match *self {
            Self::HardCircle { radius } => Some(radius),
            _ => None,
        }
    }

    #[inline]
    pub fn hard_clip_square_half_width(&self) -> Option<f64> {
        match *self {
            Self::HardSquare { half_width } => Some(half_width),
            _ => None,
        }
    }
}

/// Optical source illuminating the lens plane `z = 0` (Section 3.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Source {
    /// Plane wave with tilt angles `(theta_x, theta_y)` in radians.
    Plane {
        amplitude: f64,
        theta_x: f64,
        theta_y: f64,
    },
    /// Diverging spherical point source located at `(x_s, y_s, -z_s)` with `z_s > 0`.
    Spherical {
        amplitude: f64,
        x_s: f64,
        y_s: f64,
        z_s: f64,
    },
    /// Fundamental Gaussian beam with waist `w_0` located at `(x_s, y_s, -z_0)`.
    Gaussian {
        amplitude: f64,
        waist: f64,
        z_0: f64,
        x_s: f64,
        y_s: f64,
    },
}

impl Default for Source {
    fn default() -> Self {
        Self::plane_on_axis(1.0)
    }
}

impl Source {
    #[inline]
    pub const fn plane_on_axis(amplitude: f64) -> Self {
        Self::Plane {
            amplitude,
            theta_x: 0.0,
            theta_y: 0.0,
        }
    }

    #[inline]
    pub const fn plane_tilted(amplitude: f64, theta_x: f64, theta_y: f64) -> Self {
        Self::Plane {
            amplitude,
            theta_x,
            theta_y,
        }
    }

    #[inline]
    pub const fn spherical_on_axis(amplitude: f64, z_s: f64) -> Self {
        Self::Spherical {
            amplitude,
            x_s: 0.0,
            y_s: 0.0,
            z_s,
        }
    }

    #[inline]
    pub const fn gaussian_on_axis(amplitude: f64, waist: f64, z_0: f64) -> Self {
        Self::Gaussian {
            amplitude,
            waist,
            z_0,
            x_s: 0.0,
            y_s: 0.0,
        }
    }

    /// Evaluate `U_inc(xi, eta)` and local phase slopes `(alpha, beta)` at `z = 0`.
    #[inline]
    pub fn evaluate(&self, xi: f64, eta: f64, lambda: f64) -> IncidentSample {
        let k = 2.0 * PI / lambda;
        match *self {
            Self::Plane {
                amplitude,
                theta_x,
                theta_y,
            } => {
                if theta_x == 0.0 && theta_y == 0.0 {
                    return IncidentSample {
                        field: Complex64::new(amplitude, 0.0),
                        alpha: 0.0,
                        beta: 0.0,
                    };
                }
                let alpha = theta_x.sin();
                let beta = theta_y.sin();
                let phase = k * (alpha * xi + beta * eta);
                IncidentSample {
                    field: Complex64::from_polar(amplitude, phase),
                    alpha,
                    beta,
                }
            }
            Self::Spherical {
                amplitude,
                x_s,
                y_s,
                z_s,
            } => {
                let dx = xi - x_s;
                let dy = eta - y_s;
                let (r_s, dr_s) = delta_r(dx * dx + dy * dy, z_s);
                let inv_r = 1.0 / r_s.max(1e-12);
                let mag = amplitude * (z_s * inv_r);
                let phase = k * dr_s;
                IncidentSample {
                    field: Complex64::from_polar(mag, phase),
                    alpha: dx * inv_r,
                    beta: dy * inv_r,
                }
            }
            Self::Gaussian {
                amplitude,
                waist,
                z_0,
                x_s,
                y_s,
            } => {
                let waist_eff = waist.max(1e-12);
                let z_r = (PI * waist_eff * waist_eff / lambda).max(1e-18);
                let ratio = z_0 / z_r;
                let w_z = (waist_eff * (1.0 + ratio * ratio).sqrt()).max(1e-12);
                let inv_rc = z_0 / (z_0 * z_0 + z_r * z_r);
                let gouy = ratio.atan();

                let dx = xi - x_s;
                let dy = eta - y_s;
                let rho_sq = dx * dx + dy * dy;
                let mag = amplitude * (waist_eff / w_z) * (-rho_sq / (w_z * w_z)).exp();
                let phase = 0.5 * k * rho_sq * inv_rc - gouy;
                IncidentSample {
                    field: Complex64::from_polar(mag, phase),
                    alpha: dx * inv_rc,
                    beta: dy * inv_rc,
                }
            }
        }
    }

    /// True if the source is centered on the optical axis `x = y = 0`.
    #[inline]
    pub fn is_axisymmetric(&self) -> bool {
        match *self {
            Self::Plane {
                theta_x, theta_y, ..
            } => theta_x == 0.0 && theta_y == 0.0,
            Self::Spherical { x_s, y_s, .. } | Self::Gaussian { x_s, y_s, .. } => {
                x_s == 0.0 && y_s == 0.0
            }
        }
    }

    /// Returns `(z_R, w(z_0), 1/R_c(z_0), gouy_phase)` if this is a Gaussian beam.
    #[inline]
    pub fn gaussian_params(&self, lambda: f64) -> Option<(f64, f64, f64, f64)> {
        match *self {
            Self::Gaussian { waist, z_0, .. } => {
                let z_r = PI * waist * waist / lambda;
                let ratio = z_0 / z_r;
                let w_z = waist * (1.0 + ratio * ratio).sqrt();
                let inv_rc = z_0 / (z_0 * z_0 + z_r * z_r);
                let gouy = ratio.atan();
                Some((z_r, w_z, inv_rc, gouy))
            }
            _ => None,
        }
    }

    /// Total incident power `P_in = \iint_{r <= radius} |U_inc(xi, eta)|^2 dxi deta`.
    pub fn incident_power_disk(&self, radius: f64, lambda: f64) -> f64 {
        match *self {
            Self::Plane { amplitude, .. } => amplitude * amplitude * PI * radius * radius,
            Self::Spherical {
                amplitude,
                x_s,
                y_s,
                z_s,
            } if x_s == 0.0 && y_s == 0.0 => {
                let z_eff = z_s.abs().max(1e-12);
                PI * amplitude * amplitude * z_eff * z_eff * ((radius * radius) / (z_eff * z_eff)).ln_1p()
            }
            Self::Gaussian {
                amplitude,
                waist,
                z_0: _,
                x_s,
                y_s,
            } if x_s == 0.0 && y_s == 0.0 => {
                let (_, w_z, _, _) = self.gaussian_params(lambda).unwrap();
                let p_total = 0.5 * PI * amplitude * amplitude * waist * waist;
                p_total * (-((-2.0 * radius * radius / (w_z * w_z)).exp_m1()))
            }
            _ => {
                // Off-axis spherical or Gaussian: 2D polar quadrature
                let n_r = 16usize;
                let n_phi = 32usize;
                let dr = radius / (n_r as f64);
                let dphi = 2.0 * PI / (n_phi as f64);
                let mut total = 0.0;
                for ir in 0..n_r {
                    let r0 = (ir as f64) * dr;
                    let r1 = r0 + dr;
                    total += gl8_integrate_f64(r0, r1, |r| {
                        let mut ring_sum = 0.0;
                        for ip in 0..n_phi {
                            let phi = ((ip as f64) + 0.5) * dphi;
                            let sample = self.evaluate(r * phi.cos(), r * phi.sin(), lambda);
                            ring_sum += sample.field.norm_sqr();
                        }
                        r * dphi * ring_sum
                    });
                }
                total
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_slopes_match_phase_gradient() {
        let lambda = 532e-9;
        let k = 2.0 * PI / lambda;
        let eps = 1e-8;
        let xi = 1.2e-3;
        let eta = -0.7e-3;

        let sources = [
            Source::plane_tilted(1.5, 0.03, -0.02),
            Source::Spherical {
                amplitude: 2.0,
                x_s: 0.3e-3,
                y_s: -0.4e-3,
                z_s: 0.25,
            },
            Source::Gaussian {
                amplitude: 1.0,
                waist: 2e-3,
                z_0: 0.5,
                x_s: -0.2e-3,
                y_s: 0.5e-3,
            },
        ];

        for src in sources {
            let c = src.evaluate(xi, eta, lambda);
            let px = src.evaluate(xi + eps, eta, lambda);
            let mx = src.evaluate(xi - eps, eta, lambda);
            let py = src.evaluate(xi, eta + eps, lambda);
            let my = src.evaluate(xi, eta - eps, lambda);

            let dphi_dx = (px.field * mx.field.conj()).arg() / (2.0 * eps * k);
            let dphi_dy = (py.field * my.field.conj()).arg() / (2.0 * eps * k);

            assert!((c.alpha - dphi_dx).abs() < 1e-9, "alpha mismatch: {} vs {}", c.alpha, dphi_dx);
            assert!((c.beta - dphi_dy).abs() < 1e-9, "beta mismatch: {} vs {}", c.beta, dphi_dy);
        }
    }

    #[test]
    fn gaussian_beam_power_is_conserved_across_z0() {
        let lambda = 633e-9;
        let s0 = Source::gaussian_on_axis(1.0, 1e-3, 0.0);
        let s1 = Source::gaussian_on_axis(1.0, 1e-3, 2.0);
        let p0 = s0.incident_power_disk(0.1, lambda);
        let p1 = s1.incident_power_disk(0.1, lambda);
        assert!((p0 - p1).abs() / p0 < 1e-12);
    }

    #[test]
    fn source_mask_hard_clip_circle_and_square() {
        let lambda = 550e-9;
        let circ = SourceMask {
            shape: SourceMaskShape::Circle { radius: 2e-3 },
            z_src: 0.0,
        }
        .prepare(lambda, 5e-3);
        assert_eq!(circ.transmittance(1e-3, 1e-3), Complex64::ONE);
        assert_eq!(circ.transmittance(2.5e-3, 0.0), Complex64::ZERO);
        assert_eq!(circ.hard_clip_circle_radius(), Some(2e-3));

        let sq = SourceMask {
            shape: SourceMaskShape::Square { width: 4e-3 },
            z_src: 0.0,
        }
        .prepare(lambda, 5e-3);
        assert_eq!(sq.transmittance(1.9e-3, -1.9e-3), Complex64::ONE);
        assert_eq!(sq.transmittance(2.1e-3, 0.0), Complex64::ZERO);
    }

    #[test]
    fn source_mask_diffracted_square_and_circle_match_propagators() {
        use crate::core::cpu_ref::{propagate_rect_fresnel_point, propagate_rings_1d_point};
        use crate::core::lens::Lens;

        let lambda = 500e-9;
        let z_src = 0.05;

        let sq_mask = SourceMask {
            shape: SourceMaskShape::Square { width: 1.0e-3 },
            z_src,
        }
        .prepare(lambda, 3e-3);
        let u_mask = sq_mask.transmittance(0.3e-3, -0.2e-3);
        let u_rect = propagate_rect_fresnel_point(1.0e-3, 1.0e-3, lambda, 1.0, 0.3e-3, -0.2e-3, z_src);
        assert!((u_mask - u_rect).norm() < 1e-12);

        let circ_mask = SourceMask {
            shape: SourceMaskShape::Circle { radius: 0.5e-3 },
            z_src,
        }
        .prepare(lambda, 3e-3);
        let circle = Lens::circle(1.0e-3, lambda);
        let rings = match &circle.geometry {
            crate::core::lens::LensGeometry::Rings(r) => r,
            _ => unreachable!(),
        };
        let src = Source::plane_on_axis(1.0);
        for rho in [0.0, 0.25e-3, 0.8e-3, 1.5e-3] {
            let u_m = circ_mask.transmittance(rho, 0.0);
            let u_c = propagate_rings_1d_point(rings, lambda, lambda, &src, rho, z_src);
            assert!(
                (u_m - u_c).norm() < 1e-4,
                "Circle mask mismatch at rho={rho}: {} vs {}",
                u_m.norm(),
                u_c.norm()
            );
        }
    }
}
