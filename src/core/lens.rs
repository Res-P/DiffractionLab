use std::f64::consts::PI;
use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use super::math::{Complex64, SplitMix64};

pub const DLENS_MAGIC: [u8; 8] = *b"DLENS001";
pub const DLENS_VERSION: u32 = 1;

#[derive(Debug)]
pub enum LensIoError {
    Io(io::Error),
    InvalidFormat(&'static str),
}

impl fmt::Display for LensIoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::InvalidFormat(msg) => write!(f, "Invalid .dlens format: {msg}"),
        }
    }
}

impl std::error::Error for LensIoError {}

impl From<io::Error> for LensIoError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// Rayleigh criterion prefactor (first zero of jinc / pi: 3.83170597 / pi).
pub const RAYLEIGH_FACTOR: f64 = 1.21967;

/// Safety cap for interactive lens generation to prevent multi-second hangs or OOM.
pub const MAX_SAFE_ZONES: usize = 500_000;
/// Safety cap for interactive photon sieve generation (split across GPU storage banks if needed).
pub const MAX_SAFE_PINHOLES: usize = 10_000_000;

/// Concentric ring primitive for Fresnel zone plates, circular apertures, etc.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ring {
    pub r_in: f64,
    pub r_out: f64,
    pub amp: f32,
    pub phase_design: f32,
}

impl Ring {
    /// Complex transmittance `t(lambda)` at wavelength `lambda`, accounting for
    /// relief depth dispersion-free scaling `Delta phi(lambda) = Delta phi_0 * (lambda_0 / lambda)`.
    #[inline]
    pub fn transmittance(&self, lambda: f64, lambda_0: f64) -> Complex64 {
        if self.phase_design == 0.0 {
            return Complex64::new(self.amp as f64, 0.0);
        }
        let phase = (self.phase_design as f64) * (lambda_0 / lambda);
        Complex64::from_polar(self.amp as f64, phase)
    }

    /// Geometric area `pi * (r_out^2 - r_in^2)`.
    #[inline]
    pub fn area(&self) -> f64 {
        PI * (self.r_out * self.r_out - self.r_in * self.r_in)
    }
}

/// Circular pinhole primitive for photon sieves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pinhole {
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub amp: f32,
    pub phase_design: f32,
}

impl Pinhole {
    #[inline]
    pub fn transmittance(&self, lambda: f64, lambda_0: f64) -> Complex64 {
        if self.phase_design == 0.0 {
            return Complex64::new(self.amp as f64, 0.0);
        }
        let phase = (self.phase_design as f64) * (lambda_0 / lambda);
        Complex64::from_polar(self.amp as f64, phase)
    }

    #[inline]
    pub fn area(&self) -> f64 {
        PI * self.radius * self.radius
    }
}

/// Conjugate geometry for Fresnel zone radius calculation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Conjugate {
    /// Plane wave from infinity focusing at `f_0`.
    #[default]
    Infinite,
    /// Point source at distance `s_o` in front of the lens focusing at `s_i` behind the lens.
    Finite { s_o: f64, s_i: f64 },
}

impl Conjugate {
    /// Effective focal length `f_eff` (`1/f_eff = 1/s_o + 1/s_i` for finite conjugate).
    #[inline]
    pub fn effective_focal_length(&self, nominal_f0: f64) -> f64 {
        match *self {
            Self::Infinite => nominal_f0,
            Self::Finite { s_o, s_i } => (s_o * s_i) / (s_o + s_i),
        }
    }
}

/// Exact Fresnel zone radius `r_q` for fractional or integer zone order `q >= 0`.
///
/// For `Infinite`: `sqrt(q * lambda_0 * f_0 + (q * lambda_0 / 2)^2)`.
/// For `Finite { s_o, s_i }`: solves `(sqrt(r^2+s_o^2)-s_o) + (sqrt(r^2+s_i^2)-s_i) = q * lambda_0 / 2`
/// via Newton's method.
pub fn zone_radius_at_order(
    order: f64,
    focal_length: f64,
    lambda_0: f64,
    conjugate: Conjugate,
) -> f64 {
    if order <= 0.0 {
        return 0.0;
    }
    match conjugate {
        Conjugate::Infinite => {
            let half = 0.5 * order * lambda_0;
            (order * lambda_0 * focal_length + half * half).sqrt()
        }
        Conjugate::Finite { s_o, s_i } => {
            assert!(s_o > 0.0 && s_i > 0.0, "Finite conjugate distances must be positive");
            let opd = 0.5 * order * lambda_0;
            let f_eff = (s_o * s_i) / (s_o + s_i);
            let mut r = (order * lambda_0 * f_eff).sqrt().max(1e-12);
            for _ in 0..16 {
                let ro = (r * r + s_o * s_o).sqrt();
                let ri = (r * r + s_i * s_i).sqrt();
                let g = (r * r) / (ro + s_o) + (r * r) / (ri + s_i) - opd;
                let dg = r / ro + r / ri;
                let step = g / dg;
                r = (r - step).max(1e-15);
                if step.abs() <= 1e-15 * r {
                    break;
                }
            }
            r
        }
    }
}

/// Fast O(1) estimate of the number of Fresnel zones `N_max` without allocating geometry.
pub fn estimate_fresnel_zones(
    diameter: f64,
    focal_length: f64,
    lambda_0: f64,
    conjugate: Conjugate,
) -> usize {
    if !diameter.is_finite()
        || !focal_length.is_finite()
        || !lambda_0.is_finite()
        || diameter <= 0.0
        || focal_length <= 0.0
        || lambda_0 <= 0.0
    {
        return 0;
    }
    let r = 0.5 * diameter;
    let r_sq = r * r;
    let opd = match conjugate {
        Conjugate::Infinite => super::math::delta_r(r_sq, focal_length).1,
        Conjugate::Finite { s_o, s_i } => {
            if !s_o.is_finite() || !s_i.is_finite() || s_o <= 0.0 || s_i <= 0.0 {
                return 0;
            }
            super::math::delta_r(r_sq, s_o).1 + super::math::delta_r(r_sq, s_i).1
        }
    };
    let n = (2.0 * opd / lambda_0).floor();
    if !n.is_finite() || n <= 0.0 {
        0
    } else if n >= (usize::MAX as f64) {
        usize::MAX
    } else {
        n as usize
    }
}

#[inline]
fn subring_hole_count(r_sub: f64, d_eff: f64, r_lens: f64, cfg: &PhotonSieveConfig) -> usize {
    if d_eff <= 0.0 || r_sub <= 0.0 {
        return 0;
    }
    let min_center_dist = cfg.k_sep * d_eff;
    let mut n_max_ring = ((2.0 * PI * r_sub) / min_center_dist).floor() as usize;
    while n_max_ring >= 2 && 2.0 * r_sub * (PI / (n_max_ring as f64)).sin() < min_center_dist {
        n_max_ring -= 1;
    }
    let p = cfg.apodization.eval(r_sub, r_lens);
    (cfg.count_factor * p * (n_max_ring as f64)).floor() as usize
}

/// Fast estimate of the total number of holes a `PhotonSieveConfig` would generate,
/// short-circuiting above `MAX_SAFE_PINHOLES` or `MAX_SAFE_ZONES`.
pub fn estimate_photon_sieve_holes(cfg: &PhotonSieveConfig) -> usize {
    if !cfg.k_sep.is_finite() || cfg.k_sep <= 0.0 {
        return 0;
    }
    let num_zones = estimate_fresnel_zones(cfg.diameter, cfg.focal_length, cfg.lambda_0, cfg.conjugate);
    if num_zones > MAX_SAFE_ZONES {
        return MAX_SAFE_PINHOLES.saturating_add(1);
    }
    let r_lens = 0.5 * cfg.diameter;
    let mut total: usize = 0;
    let mut r_prev = 0.0;

    for n in 1..=num_zones {
        let r_n = zone_radius_at_order(n as f64, cfg.focal_length, cfg.lambda_0, cfg.conjugate);
        let is_selected = match cfg.polarity {
            FzpPolarity::Positive => n % 2 == 1,
            FzpPolarity::Negative => n % 2 == 0,
        };
        if is_selected {
            let w_n = r_n - r_prev;
            let d_nat = cfg.d_over_w * w_n;
            let capped = cfg.max_hole_diameter.filter(|&d| d > 0.0 && d < d_nat);
            if n == 1 {
                if cfg.include_center {
                    total = total.saturating_add(1);
                    if let Some(d_eff) = capped {
                        let dr_sub = cfg.k_sep * d_eff;
                        let a_eff = 0.5 * d_eff;
                        let mut k = 1usize;
                        loop {
                            let r_sub = (k as f64) * dr_sub;
                            if r_sub + a_eff > r_n {
                                break;
                            }
                            total = total.saturating_add(subring_hole_count(r_sub, d_eff, r_lens, cfg));
                            if total > MAX_SAFE_PINHOLES {
                                return total;
                            }
                            k += 1;
                        }
                    }
                }
            } else if let Some(d_eff) = capped {
                let r_bar = 0.5 * (r_n + r_prev);
                let dr_sub = cfg.k_sep * d_eff;
                let n_sub = if w_n <= d_eff {
                    1
                } else {
                    (((w_n - d_eff) / dr_sub).floor() as usize + 1).max(1)
                };
                let span = ((n_sub - 1) as f64) * dr_sub;
                for s in 0..n_sub {
                    let r_sub = r_bar - 0.5 * span + (s as f64) * dr_sub;
                    total = total.saturating_add(subring_hole_count(r_sub, d_eff, r_lens, cfg));
                    if total > MAX_SAFE_PINHOLES {
                        return total;
                    }
                }
            } else {
                let r_bar = 0.5 * (r_n + r_prev);
                total = total.saturating_add(subring_hole_count(r_bar, d_nat, r_lens, cfg));
                if total > MAX_SAFE_PINHOLES {
                    return total;
                }
            }
        }
        r_prev = r_n;
    }
    total
}

/// All Fresnel zone boundary radii `[r_0 = 0.0, r_1, ..., r_{N_max}]` with `r_{N_max} <= radius`.
pub fn fresnel_zone_radii(
    radius: f64,
    focal_length: f64,
    lambda_0: f64,
    conjugate: Conjugate,
) -> Vec<f64> {
    if !radius.is_finite()
        || !focal_length.is_finite()
        || !lambda_0.is_finite()
        || radius <= 0.0
        || focal_length <= 0.0
        || lambda_0 <= 0.0
    {
        return vec![0.0];
    }
    let mut radii = vec![0.0];
    let mut n = 1usize;
    loop {
        let r_n = zone_radius_at_order(n as f64, focal_length, lambda_0, conjugate);
        if !r_n.is_finite() || r_n > radius {
            break;
        }
        radii.push(r_n);
        n += 1;
    }
    radii
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FzpPolarity {
    /// Odd zones (`n = 1, 3, 5, ...`) are open.
    Positive,
    /// Even zones (`n = 2, 4, 6, ...`) are open.
    Negative,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Apodization {
    /// Uniform hole density `p(r) = 1`.
    Flat,
    /// Power-law edge taper `p(r) = max(0, 1 - (r / R_lens)^alpha)`.
    EdgeTaper { alpha: f64 },
    /// Gaussian apodization `p(r) = exp(-r^2 / (2 * sigma^2))`.
    Gaussian { sigma: f64 },
    /// Raised-cosine / Hann window `p(r) = 0.5 * (1 + cos(pi * r / R_lens))`.
    Cosine,
}

impl Apodization {
    #[inline]
    pub fn eval(&self, r: f64, r_lens: f64) -> f64 {
        let val = match *self {
            Self::Flat => 1.0,
            Self::EdgeTaper { alpha } => {
                if r_lens <= 0.0 {
                    0.0
                } else {
                    (1.0 - (r / r_lens).powf(alpha)).max(0.0)
                }
            }
            Self::Gaussian { sigma } => {
                if sigma <= 0.0 {
                    0.0
                } else {
                    (-(r * r) / (2.0 * sigma * sigma)).exp()
                }
            }
            Self::Cosine => {
                if r_lens <= 0.0 || r >= r_lens {
                    0.0
                } else {
                    0.5 * (1.0 + (PI * r / r_lens).cos())
                }
            }
        };
        val.clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AngularDistribution {
    /// Uniform spacing with a per-ring random angular offset `phi_{0,n}`.
    UniformRandomOffset,
    /// Uniform spacing + bounded random angular jitter guaranteeing no hole overlaps.
    Jittered,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmplitudeFzpConfig {
    pub diameter: f64,
    pub focal_length: f64,
    pub lambda_0: f64,
    pub polarity: FzpPolarity,
    pub conjugate: Conjugate,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhaseFzpConfig {
    pub diameter: f64,
    pub focal_length: f64,
    pub lambda_0: f64,
    pub levels: usize,
    pub conjugate: Conjugate,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhotonSieveConfig {
    pub diameter: f64,
    pub focal_length: f64,
    pub lambda_0: f64,
    pub d_over_w: f64,
    pub polarity: FzpPolarity,
    pub include_center: bool,
    pub apodization: Apodization,
    pub k_sep: f64,
    pub count_factor: f64,
    pub angular_distribution: AngularDistribution,
    pub seed: u64,
    pub conjugate: Conjugate,
    /// Optional upper bound on individual pinhole diameter (m). When smaller than `d_over_w * w_n`,
    /// inner zones are subdivided into concentric non-overlapping sub-rings of uniform `d_max` holes.
    pub max_hole_diameter: Option<f64>,
}

impl Default for PhotonSieveConfig {
    fn default() -> Self {
        Self {
            diameter: 0.01,
            focal_length: 0.1,
            lambda_0: 550e-9,
            d_over_w: 1.53,
            polarity: FzpPolarity::Positive,
            include_center: true,
            apodization: Apodization::Flat,
            k_sep: 1.05,
            count_factor: 1.0,
            angular_distribution: AngularDistribution::UniformRandomOffset,
            seed: 42,
            conjugate: Conjugate::Infinite,
            max_hole_diameter: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LensKind {
    AmplitudeFzp,
    PhaseFzp { levels: usize },
    PhotonSieve,
    Circle,
    Rect,
    IdealLens,
}

impl LensKind {
    /// Human-readable Russian display label for this optical element kind.
    pub fn label(self) -> &'static str {
        match self {
            Self::AmplitudeFzp => "Амплитудная ЗПФ",
            Self::PhaseFzp { .. } => "Фазовая ЗПФ / Киноформ",
            Self::PhotonSieve => "Фотонное сито",
            Self::Circle => "Круглая апертура",
            Self::Rect => "Прямоугольная апертура",
            Self::IdealLens => "Идеальная тонкая линза",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum LensGeometry {
    Rings(Vec<Ring>),
    Pinholes(Vec<Pinhole>),
    IdealLens { radius: f64, focal_length: f64 },
    Rect { width_x: f64, width_y: f64 },
}

/// Passport optical metrics computed automatically when generating a lens (Section 2.3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LensMetrics {
    pub num_zones: usize,
    pub num_rings: usize,
    pub num_holes: usize,
    pub min_zone_width: Option<f64>,
    pub min_hole_diameter: Option<f64>,
    pub numerical_aperture: Option<f64>,
    pub f_number: Option<f64>,
    pub rayleigh_linear: Option<f64>,
    pub rayleigh_angular: f64,
    pub dof_half_width: Option<f64>,
    pub open_area: f64,
    pub fill_factor: f64,
}

fn place_sieve_subring(
    r_sub: f64,
    d_eff: f64,
    r_lens: f64,
    cfg: &PhotonSieveConfig,
    rng: &mut SplitMix64,
    pinholes: &mut Vec<Pinhole>,
    min_hole_diameter: &mut Option<f64>,
) {
    let n_holes_ring = subring_hole_count(r_sub, d_eff, r_lens, cfg);
    if n_holes_ring == 0 {
        return;
    }
    *min_hole_diameter = Some(min_hole_diameter.map_or(d_eff, |m| m.min(d_eff)));
    let a_eff = 0.5 * d_eff;
    let min_center_dist = cfg.k_sep * d_eff;
    let phi_0 = rng.next_f64() * 2.0 * PI;
    let dphi = 2.0 * PI / (n_holes_ring as f64);

    let delta_max = match cfg.angular_distribution {
        AngularDistribution::UniformRandomOffset => 0.0,
        AngularDistribution::Jittered => {
            let min_angle_sep = if min_center_dist < 2.0 * r_sub {
                2.0 * (min_center_dist / (2.0 * r_sub)).asin()
            } else {
                dphi
            };
            0.5 * (dphi - min_angle_sep).max(0.0)
        }
    };

    for k in 0..n_holes_ring {
        let delta = if delta_max > 0.0 {
            (2.0 * rng.next_f64() - 1.0) * delta_max
        } else {
            0.0
        };
        let phi = phi_0 + (k as f64) * dphi + delta;
        let (sin_p, cos_p) = phi.sin_cos();
        pinholes.push(Pinhole {
            x: r_sub * cos_p,
            y: r_sub * sin_p,
            radius: a_eff,
            amp: 1.0,
            phase_design: 0.0,
        });
    }
}

/// Complete geometric lens description (L1 cache object).
#[derive(Debug, Clone, PartialEq)]
pub struct Lens {
    pub kind: LensKind,
    pub radius: f64,
    pub focal_length: Option<f64>,
    pub lambda_0: f64,
    pub geometry: LensGeometry,
    pub metrics: LensMetrics,
}

impl Lens {
    /// Generate an amplitude Fresnel zone plate (`Amplitude FZP`).
    pub fn amplitude_fzp(cfg: AmplitudeFzpConfig) -> Self {
        assert!(cfg.diameter.is_finite() && cfg.diameter > 0.0, "diameter must be finite and positive");
        assert!(cfg.focal_length.is_finite() && cfg.focal_length > 0.0, "focal_length must be finite and positive");
        assert!(cfg.lambda_0.is_finite() && cfg.lambda_0 > 0.0, "lambda_0 must be finite and positive");

        let r_lens = 0.5 * cfg.diameter;
        let radii = fresnel_zone_radii(r_lens, cfg.focal_length, cfg.lambda_0, cfg.conjugate);
        let num_zones = radii.len() - 1;

        let mut rings = Vec::with_capacity(num_zones.div_ceil(2));
        for n in 1..=num_zones {
            let is_open = match cfg.polarity {
                FzpPolarity::Positive => n % 2 == 1,
                FzpPolarity::Negative => n % 2 == 0,
            };
            if is_open {
                rings.push(Ring {
                    r_in: radii[n - 1],
                    r_out: radii[n],
                    amp: 1.0,
                    phase_design: 0.0,
                });
            }
        }

        let f_eff = cfg.conjugate.effective_focal_length(cfg.focal_length);
        let min_zone_width = if num_zones > 0 {
            Some(radii[num_zones] - radii[num_zones - 1])
        } else {
            None
        };
        let open_area: f64 = rings.iter().map(Ring::area).sum();
        let metrics = compute_circular_metrics(
            r_lens,
            Some(f_eff),
            cfg.lambda_0,
            num_zones,
            rings.len(),
            0,
            min_zone_width,
            None,
            open_area,
        );

        Self {
            kind: LensKind::AmplitudeFzp,
            radius: r_lens,
            focal_length: Some(f_eff),
            lambda_0: cfg.lambda_0,
            geometry: LensGeometry::Rings(rings),
            metrics,
        }
    }

    /// Generate a binary (`levels = 2`) or multilevel (`levels = 4, 8, ...`) phase zone plate (`Phase FZP`).
    pub fn phase_fzp(cfg: PhaseFzpConfig) -> Self {
        assert!(cfg.diameter.is_finite() && cfg.diameter > 0.0, "diameter must be finite and positive");
        assert!(cfg.focal_length.is_finite() && cfg.focal_length > 0.0, "focal_length must be finite and positive");
        assert!(cfg.lambda_0.is_finite() && cfg.lambda_0 > 0.0, "lambda_0 must be finite and positive");
        assert!(cfg.levels >= 2, "Phase FZP requires at least 2 phase levels");

        let r_lens = 0.5 * cfg.diameter;
        let radii = fresnel_zone_radii(r_lens, cfg.focal_length, cfg.lambda_0, cfg.conjugate);
        let num_zones = radii.len() - 1;

        let mut rings = Vec::new();
        let mut j = 0usize;
        loop {
            let q_in = 2.0 * (j as f64) / (cfg.levels as f64);
            let q_out = 2.0 * ((j + 1) as f64) / (cfg.levels as f64);
            let r_in = zone_radius_at_order(q_in, cfg.focal_length, cfg.lambda_0, cfg.conjugate);
            let r_out = zone_radius_at_order(q_out, cfg.focal_length, cfg.lambda_0, cfg.conjugate);
            if r_out > r_lens {
                break;
            }
            let m = j % cfg.levels;
            let phase_design = (-2.0 * PI * (m as f64) / (cfg.levels as f64)) as f32;
            rings.push(Ring {
                r_in,
                r_out,
                amp: 1.0,
                phase_design,
            });
            j += 1;
        }

        let f_eff = cfg.conjugate.effective_focal_length(cfg.focal_length);
        let min_zone_width = if num_zones > 0 {
            Some(radii[num_zones] - radii[num_zones - 1])
        } else {
            None
        };
        let open_area: f64 = rings.iter().map(Ring::area).sum();
        let metrics = compute_circular_metrics(
            r_lens,
            Some(f_eff),
            cfg.lambda_0,
            num_zones,
            rings.len(),
            0,
            min_zone_width,
            None,
            open_area,
        );

        Self {
            kind: LensKind::PhaseFzp { levels: cfg.levels },
            radius: r_lens,
            focal_length: Some(f_eff),
            lambda_0: cfg.lambda_0,
            geometry: LensGeometry::Rings(rings),
            metrics,
        }
    }

    /// Generate a photon sieve (`Photon Sieve`) with deterministic `seed` and apodization.
    pub fn photon_sieve(cfg: PhotonSieveConfig) -> Self {
        assert!(cfg.diameter > 0.0, "diameter must be positive");
        assert!(cfg.focal_length > 0.0, "focal_length must be positive");
        assert!(cfg.lambda_0 > 0.0, "lambda_0 must be positive");
        assert!(cfg.d_over_w > 0.0, "d_over_w must be positive");
        assert!(cfg.k_sep >= 1.05, "k_sep must be >= 1.05 to avoid hole overlap");
        assert!(
            cfg.count_factor > 0.0 && cfg.count_factor <= 1.0,
            "count_factor must be in (0, 1]"
        );

        let r_lens = 0.5 * cfg.diameter;
        let radii = fresnel_zone_radii(r_lens, cfg.focal_length, cfg.lambda_0, cfg.conjugate);
        let num_zones = radii.len() - 1;

        let mut rng = SplitMix64::new(cfg.seed);
        let mut pinholes = Vec::new();
        let mut min_hole_diameter: Option<f64> = None;

        for n in 1..=num_zones {
            let is_selected = match cfg.polarity {
                FzpPolarity::Positive => n % 2 == 1,
                FzpPolarity::Negative => n % 2 == 0,
            };
            if !is_selected {
                continue;
            }

            let w_n = radii[n] - radii[n - 1];
            let r_bar = 0.5 * (radii[n] + radii[n - 1]);
            let d_nat = cfg.d_over_w * w_n;
            let capped = cfg.max_hole_diameter.filter(|&d| d > 0.0 && d < d_nat);

            if n == 1 {
                if cfg.include_center {
                    let d_eff = capped.unwrap_or(d_nat);
                    let radius = (0.5 * d_eff).min(radii[1]);
                    let d_center = 2.0 * radius;
                    min_hole_diameter =
                        Some(min_hole_diameter.map_or(d_center, |m| m.min(d_center)));
                    pinholes.push(Pinhole {
                        x: 0.0,
                        y: 0.0,
                        radius,
                        amp: 1.0,
                        phase_design: 0.0,
                    });
                    if let Some(d_cap) = capped {
                        let dr_sub = cfg.k_sep * d_cap;
                        let a_cap = 0.5 * d_cap;
                        let mut k = 1usize;
                        loop {
                            let r_sub = (k as f64) * dr_sub;
                            if r_sub + a_cap > radii[1] {
                                break;
                            }
                            place_sieve_subring(
                                r_sub,
                                d_cap,
                                r_lens,
                                &cfg,
                                &mut rng,
                                &mut pinholes,
                                &mut min_hole_diameter,
                            );
                            k += 1;
                        }
                    }
                }
                continue;
            }

            if let Some(d_cap) = capped {
                let dr_sub = cfg.k_sep * d_cap;
                let n_sub = if w_n <= d_cap {
                    1
                } else {
                    (((w_n - d_cap) / dr_sub).floor() as usize + 1).max(1)
                };
                let span = ((n_sub - 1) as f64) * dr_sub;
                for s in 0..n_sub {
                    let r_sub = r_bar - 0.5 * span + (s as f64) * dr_sub;
                    place_sieve_subring(
                        r_sub,
                        d_cap,
                        r_lens,
                        &cfg,
                        &mut rng,
                        &mut pinholes,
                        &mut min_hole_diameter,
                    );
                }
            } else {
                place_sieve_subring(
                    r_bar,
                    d_nat,
                    r_lens,
                    &cfg,
                    &mut rng,
                    &mut pinholes,
                    &mut min_hole_diameter,
                );
            }
        }

        let f_eff = cfg.conjugate.effective_focal_length(cfg.focal_length);
        let min_zone_width = if num_zones > 0 {
            Some(radii[num_zones] - radii[num_zones - 1])
        } else {
            None
        };
        let open_area: f64 = pinholes.iter().map(Pinhole::area).sum();
        let metrics = compute_circular_metrics(
            r_lens,
            Some(f_eff),
            cfg.lambda_0,
            num_zones,
            0,
            pinholes.len(),
            min_zone_width,
            min_hole_diameter,
            open_area,
        );

        Self {
            kind: LensKind::PhotonSieve,
            radius: r_lens,
            focal_length: Some(f_eff),
            lambda_0: cfg.lambda_0,
            geometry: LensGeometry::Pinholes(pinholes),
            metrics,
        }
    }

    /// Generate a clear circular aperture (`Circle`).
    pub fn circle(diameter: f64, lambda_0: f64) -> Self {
        assert!(diameter.is_finite() && diameter > 0.0, "diameter must be finite and positive");
        assert!(lambda_0.is_finite() && lambda_0 > 0.0, "lambda_0 must be finite and positive");

        let r_lens = 0.5 * diameter;
        let ring = Ring {
            r_in: 0.0,
            r_out: r_lens,
            amp: 1.0,
            phase_design: 0.0,
        };
        let open_area = ring.area();
        let metrics = compute_circular_metrics(
            r_lens,
            None,
            lambda_0,
            0,
            1,
            0,
            None,
            None,
            open_area,
        );

        Self {
            kind: LensKind::Circle,
            radius: r_lens,
            focal_length: None,
            lambda_0,
            geometry: LensGeometry::Rings(vec![ring]),
            metrics,
        }
    }

    /// Generate a clear rectangular aperture (`Rect`).
    pub fn rect(width_x: f64, width_y: f64, lambda_0: f64) -> Self {
        assert!(
            width_x.is_finite() && width_x > 0.0 && width_y.is_finite() && width_y > 0.0,
            "rectangle dimensions must be finite and positive"
        );
        assert!(lambda_0.is_finite() && lambda_0 > 0.0, "lambda_0 must be finite and positive");

        let d_eff = width_x.min(width_y);
        let r_bound = 0.5 * width_x.hypot(width_y);
        let open_area = width_x * width_y;
        let metrics = LensMetrics {
            num_zones: 0,
            num_rings: 0,
            num_holes: 0,
            min_zone_width: None,
            min_hole_diameter: None,
            numerical_aperture: None,
            f_number: None,
            rayleigh_linear: None,
            rayleigh_angular: RAYLEIGH_FACTOR * lambda_0 / d_eff,
            dof_half_width: None,
            open_area,
            fill_factor: 1.0,
        };

        Self {
            kind: LensKind::Rect,
            radius: r_bound,
            focal_length: None,
            lambda_0,
            geometry: LensGeometry::Rect { width_x, width_y },
            metrics,
        }
    }

    /// Generate an ideal aberration-free thin lens (`IdealLens`) as a reference baseline.
    pub fn ideal_lens(diameter: f64, focal_length: f64, lambda_0: f64) -> Self {
        assert!(diameter.is_finite() && diameter > 0.0, "diameter must be finite and positive");
        assert!(focal_length.is_finite() && focal_length > 0.0, "focal_length must be finite and positive");
        assert!(lambda_0.is_finite() && lambda_0 > 0.0, "lambda_0 must be finite and positive");

        let r_lens = 0.5 * diameter;
        let open_area = PI * r_lens * r_lens;
        let metrics = compute_circular_metrics(
            r_lens,
            Some(focal_length),
            lambda_0,
            0,
            0,
            0,
            None,
            None,
            open_area,
        );

        Self {
            kind: LensKind::IdealLens,
            radius: r_lens,
            focal_length: Some(focal_length),
            lambda_0,
            geometry: LensGeometry::IdealLens {
                radius: r_lens,
                focal_length,
            },
            metrics,
        }
    }

    /// Serialize this `Lens` (L1 cache) to a binary `.dlens` stream.
    pub fn write_dlens<W: Write>(&self, w: &mut W) -> Result<(), LensIoError> {
        w.write_all(&DLENS_MAGIC)?;
        write_u32(w, DLENS_VERSION)?;

        let (kind_tag, levels): (u8, u32) = match self.kind {
            LensKind::AmplitudeFzp => (0, 0),
            LensKind::PhaseFzp { levels } => (
                1,
                u32::try_from(levels)
                    .map_err(|_| LensIoError::InvalidFormat("phase levels exceed u32"))?,
            ),
            LensKind::PhotonSieve => (2, 0),
            LensKind::Circle => (3, 0),
            LensKind::Rect => (4, 0),
            LensKind::IdealLens => (5, 0),
        };
        write_u8(w, kind_tag)?;
        write_u32(w, levels)?;
        write_f64(w, self.radius)?;
        write_opt_f64(w, self.focal_length)?;
        write_f64(w, self.lambda_0)?;

        write_u64(w, self.metrics.num_zones as u64)?;
        write_u64(w, self.metrics.num_rings as u64)?;
        write_u64(w, self.metrics.num_holes as u64)?;
        write_opt_f64(w, self.metrics.min_zone_width)?;
        write_opt_f64(w, self.metrics.min_hole_diameter)?;
        write_opt_f64(w, self.metrics.numerical_aperture)?;
        write_opt_f64(w, self.metrics.f_number)?;
        write_opt_f64(w, self.metrics.rayleigh_linear)?;
        write_f64(w, self.metrics.rayleigh_angular)?;
        write_opt_f64(w, self.metrics.dof_half_width)?;
        write_f64(w, self.metrics.open_area)?;
        write_f64(w, self.metrics.fill_factor)?;

        match &self.geometry {
            LensGeometry::Rings(rings) => {
                write_u8(w, 0)?;
                write_u64(w, rings.len() as u64)?;
                for r in rings {
                    write_f64(w, r.r_in)?;
                    write_f64(w, r.r_out)?;
                    write_f32(w, r.amp)?;
                    write_f32(w, r.phase_design)?;
                }
            }
            LensGeometry::Pinholes(holes) => {
                write_u8(w, 1)?;
                write_u64(w, holes.len() as u64)?;
                for h in holes {
                    write_f64(w, h.x)?;
                    write_f64(w, h.y)?;
                    write_f64(w, h.radius)?;
                    write_f32(w, h.amp)?;
                    write_f32(w, h.phase_design)?;
                }
            }
            LensGeometry::IdealLens {
                radius,
                focal_length,
            } => {
                write_u8(w, 2)?;
                write_f64(w, *radius)?;
                write_f64(w, *focal_length)?;
            }
            LensGeometry::Rect { width_x, width_y } => {
                write_u8(w, 3)?;
                write_f64(w, *width_x)?;
                write_f64(w, *width_y)?;
            }
        }
        w.flush()?;
        Ok(())
    }

    /// Deserialize a `Lens` (L1 cache) from a binary `.dlens` stream.
    pub fn read_dlens<R: Read>(r: &mut R) -> Result<Self, LensIoError> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if magic != DLENS_MAGIC {
            return Err(LensIoError::InvalidFormat("bad .dlens magic header"));
        }
        let version = read_u32(r)?;
        if version != DLENS_VERSION {
            return Err(LensIoError::InvalidFormat("unsupported .dlens version"));
        }

        let kind_tag = read_u8(r)?;
        let levels = read_u32(r)? as usize;
        let kind = match kind_tag {
            0 => LensKind::AmplitudeFzp,
            1 => {
                if levels < 2 {
                    return Err(LensIoError::InvalidFormat("phase FZP levels must be >= 2"));
                }
                LensKind::PhaseFzp { levels }
            }
            2 => LensKind::PhotonSieve,
            3 => LensKind::Circle,
            4 => LensKind::Rect,
            5 => LensKind::IdealLens,
            _ => return Err(LensIoError::InvalidFormat("unknown LensKind tag")),
        };

        let radius = read_f64(r)?;
        let focal_length = read_opt_f64(r)?;
        let lambda_0 = read_f64(r)?;
        if !radius.is_finite()
            || radius <= 0.0
            || !lambda_0.is_finite()
            || lambda_0 <= 0.0
            || focal_length.is_some_and(|f| !f.is_finite() || f <= 0.0)
        {
            return Err(LensIoError::InvalidFormat("invalid scalar lens parameters"));
        }

        let to_usize = |v: u64| -> Result<usize, LensIoError> {
            usize::try_from(v).map_err(|_| LensIoError::InvalidFormat("count exceeds usize"))
        };

        let metrics = LensMetrics {
            num_zones: to_usize(read_u64(r)?)?,
            num_rings: to_usize(read_u64(r)?)?,
            num_holes: to_usize(read_u64(r)?)?,
            min_zone_width: read_opt_f64(r)?,
            min_hole_diameter: read_opt_f64(r)?,
            numerical_aperture: read_opt_f64(r)?,
            f_number: read_opt_f64(r)?,
            rayleigh_linear: read_opt_f64(r)?,
            rayleigh_angular: read_f64(r)?,
            dof_half_width: read_opt_f64(r)?,
            open_area: read_f64(r)?,
            fill_factor: read_f64(r)?,
        };

        let geom_tag = read_u8(r)?;
        let geometry = match geom_tag {
            0 => {
                let count = to_usize(read_u64(r)?)?;
                if count > MAX_SAFE_ZONES * 8 {
                    return Err(LensIoError::InvalidFormat("ring count exceeds safety limit"));
                }
                let mut rings = Vec::with_capacity(count.min(1_000_000));
                for _ in 0..count {
                    let r_in = read_f64(r)?;
                    let r_out = read_f64(r)?;
                    let amp = read_f32(r)?;
                    let phase_design = read_f32(r)?;
                    if !r_in.is_finite() || !r_out.is_finite() || !amp.is_finite() || !phase_design.is_finite() {
                        return Err(LensIoError::InvalidFormat("non-finite ring data"));
                    }
                    rings.push(Ring {
                        r_in,
                        r_out,
                        amp,
                        phase_design,
                    });
                }
                LensGeometry::Rings(rings)
            }
            1 => {
                let count = to_usize(read_u64(r)?)?;
                if count > MAX_SAFE_PINHOLES {
                    return Err(LensIoError::InvalidFormat("pinhole count exceeds safety limit"));
                }
                let mut holes = Vec::with_capacity(count.min(1_000_000));
                for _ in 0..count {
                    let x = read_f64(r)?;
                    let y = read_f64(r)?;
                    let radius = read_f64(r)?;
                    let amp = read_f32(r)?;
                    let phase_design = read_f32(r)?;
                    if !x.is_finite()
                        || !y.is_finite()
                        || !radius.is_finite()
                        || radius <= 0.0
                        || !amp.is_finite()
                        || !phase_design.is_finite()
                    {
                        return Err(LensIoError::InvalidFormat("non-finite pinhole data"));
                    }
                    holes.push(Pinhole {
                        x,
                        y,
                        radius,
                        amp,
                        phase_design,
                    });
                }
                LensGeometry::Pinholes(holes)
            }
            2 => {
                let rad = read_f64(r)?;
                let foc = read_f64(r)?;
                if !rad.is_finite() || rad <= 0.0 || !foc.is_finite() || foc <= 0.0 {
                    return Err(LensIoError::InvalidFormat("invalid ideal lens geometry"));
                }
                LensGeometry::IdealLens {
                    radius: rad,
                    focal_length: foc,
                }
            }
            3 => {
                let width_x = read_f64(r)?;
                let width_y = read_f64(r)?;
                if !width_x.is_finite() || width_x <= 0.0 || !width_y.is_finite() || width_y <= 0.0 {
                    return Err(LensIoError::InvalidFormat("invalid rect geometry"));
                }
                LensGeometry::Rect { width_x, width_y }
            }
            _ => return Err(LensIoError::InvalidFormat("unknown LensGeometry tag")),
        };

        let geom_matches = matches!(
            (&kind, &geometry),
            (LensKind::AmplitudeFzp | LensKind::PhaseFzp { .. } | LensKind::Circle, LensGeometry::Rings(_))
                | (LensKind::PhotonSieve, LensGeometry::Pinholes(_))
                | (LensKind::IdealLens, LensGeometry::IdealLens { .. })
                | (LensKind::Rect, LensGeometry::Rect { .. })
        );
        if !geom_matches {
            return Err(LensIoError::InvalidFormat("LensKind/LensGeometry mismatch"));
        }

        Ok(Self {
            kind,
            radius,
            focal_length,
            lambda_0,
            geometry,
            metrics,
        })
    }

    /// Save this `Lens` to a `.dlens` file on disk.
    pub fn save_dlens(&self, path: impl AsRef<Path>) -> Result<(), LensIoError> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        self.write_dlens(&mut writer)
    }

    /// Load a `Lens` from a `.dlens` file on disk.
    pub fn load_dlens(path: impl AsRef<Path>) -> Result<Self, LensIoError> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        Self::read_dlens(&mut reader)
    }
}

/// Clip a slice of concentric rings to `r <= max_radius` (used by circular source masks at `z_src = 0`).
pub fn clip_rings_to_radius(rings: &[Ring], max_radius: f64) -> Vec<Ring> {
    if max_radius <= 0.0 {
        return Vec::new();
    }
    rings
        .iter()
        .filter_map(|r| {
            if r.r_in >= max_radius {
                None
            } else {
                Some(Ring {
                    r_in: r.r_in,
                    r_out: r.r_out.min(max_radius),
                    amp: r.amp,
                    phase_design: r.phase_design,
                })
            }
        })
        .collect()
}

/// Remove or trim concentric rings blocked by an opaque central stop of radius `r_cs`.
pub fn apply_central_stop_to_rings(rings: &[Ring], r_cs: f64) -> Vec<Ring> {
    if r_cs <= 0.0 {
        return rings.to_vec();
    }
    rings
        .iter()
        .filter_map(|r| {
            if r.r_out <= r_cs {
                None
            } else {
                Some(Ring {
                    r_in: r.r_in.max(r_cs),
                    r_out: r.r_out,
                    amp: r.amp,
                    phase_design: r.phase_design,
                })
            }
        })
        .collect()
}

#[inline]
fn write_u8(w: &mut impl Write, v: u8) -> io::Result<()> {
    w.write_all(&[v])
}

#[inline]
fn write_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[inline]
fn write_u64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[inline]
fn write_f32(w: &mut impl Write, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[inline]
fn write_f64(w: &mut impl Write, v: f64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[inline]
fn write_opt_f64(w: &mut impl Write, v: Option<f64>) -> io::Result<()> {
    match v {
        Some(x) => {
            write_u8(w, 1)?;
            write_f64(w, x)
        }
        None => {
            write_u8(w, 0)?;
            write_f64(w, 0.0)
        }
    }
}

#[inline]
fn read_u8(r: &mut impl Read) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

#[inline]
fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

#[inline]
fn read_f32(r: &mut impl Read) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

#[inline]
fn read_f64(r: &mut impl Read) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

#[inline]
fn read_opt_f64(r: &mut impl Read) -> io::Result<Option<f64>> {
    let present = read_u8(r)?;
    let val = read_f64(r)?;
    Ok(if present != 0 { Some(val) } else { None })
}

#[allow(clippy::too_many_arguments)]
fn compute_circular_metrics(
    r_lens: f64,
    focal_length: Option<f64>,
    lambda_0: f64,
    num_zones: usize,
    num_rings: usize,
    num_holes: usize,
    min_zone_width: Option<f64>,
    min_hole_diameter: Option<f64>,
    open_area: f64,
) -> LensMetrics {
    let diameter = 2.0 * r_lens;
    let total_area = PI * r_lens * r_lens;
    let (numerical_aperture, f_number, rayleigh_linear, dof_half_width) =
        if let Some(f0) = focal_length {
            let na = r_lens / (r_lens * r_lens + f0 * f0).sqrt();
            let f_num = f0 / diameter;
            let rayleigh_lin = RAYLEIGH_FACTOR * lambda_0 * f0 / diameter;
            let dof = 2.0 * lambda_0 * f_num * f_num;
            (Some(na), Some(f_num), Some(rayleigh_lin), Some(dof))
        } else {
            (None, None, None, None)
        };

    LensMetrics {
        num_zones,
        num_rings,
        num_holes,
        min_zone_width,
        min_hole_diameter,
        numerical_aperture,
        f_number,
        rayleigh_linear,
        rayleigh_angular: RAYLEIGH_FACTOR * lambda_0 / diameter,
        dof_half_width,
        open_area,
        fill_factor: open_area / total_area,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_conjugate_newton_solver_is_exact() {
        let s_o = 0.3;
        let s_i = 0.6;
        let f0 = (s_o * s_i) / (s_o + s_i);
        let lambda_0 = 550e-9;

        for n in [1, 5, 25, 100] {
            let r = zone_radius_at_order(n as f64, f0, lambda_0, Conjugate::Finite { s_o, s_i });
            let opd = ((r * r + s_o * s_o).sqrt() - s_o) + ((r * r + s_i * s_i).sqrt() - s_i);
            let target = 0.5 * (n as f64) * lambda_0;
            assert!(
                (opd - target).abs() < 1e-15,
                "OPD mismatch at zone {n}: {opd} vs {target}"
            );
        }
    }

    #[test]
    fn photon_sieve_is_deterministic_and_non_overlapping() {
        let cfg = PhotonSieveConfig {
            diameter: 0.003,
            focal_length: 0.08,
            lambda_0: 550e-9,
            d_over_w: 1.53,
            polarity: FzpPolarity::Positive,
            include_center: true,
            apodization: Apodization::EdgeTaper { alpha: 2.0 },
            k_sep: 1.05,
            count_factor: 0.9,
            angular_distribution: AngularDistribution::Jittered,
            seed: 12345,
            conjugate: Conjugate::Infinite,
            max_hole_diameter: None,
        };

        let sieve_a = Lens::photon_sieve(cfg);
        let sieve_b = Lens::photon_sieve(cfg);
        assert_eq!(sieve_a.geometry, sieve_b.geometry);

        let holes = match &sieve_a.geometry {
            LensGeometry::Pinholes(h) => h,
            _ => panic!("Expected Pinholes"),
        };
        assert!(holes.len() > 100);

        // Verify no two holes overlap (center-to-center >= sum of radii)
        for i in 0..holes.len() {
            for j in (i + 1)..holes.len() {
                let dist = (holes[i].x - holes[j].x).hypot(holes[i].y - holes[j].y);
                let min_dist = holes[i].radius + holes[j].radius;
                assert!(
                    dist >= min_dist * 0.999_999,
                    "Overlap between holes {i} and {j}: dist={dist} < min_dist={min_dist}"
                );
            }
        }
    }

    #[test]
    fn apodization_reduces_fill_factor() {
        let base = PhotonSieveConfig {
            diameter: 0.006,
            focal_length: 0.08,
            lambda_0: 550e-9,
            ..Default::default()
        };
        let flat = Lens::photon_sieve(base);
        let tapered = Lens::photon_sieve(PhotonSieveConfig {
            apodization: Apodization::EdgeTaper { alpha: 2.0 },
            ..base
        });
        let cosine = Lens::photon_sieve(PhotonSieveConfig {
            apodization: Apodization::Cosine,
            ..base
        });
        assert!(tapered.metrics.num_holes < flat.metrics.num_holes);
        assert!(cosine.metrics.num_holes < flat.metrics.num_holes);
        assert!(tapered.metrics.fill_factor < flat.metrics.fill_factor);
    }

    #[test]
    fn photon_sieve_max_hole_diameter_caps_size_and_stays_non_overlapping() {
        let d_max = 60e-6;
        let cfg = PhotonSieveConfig {
            diameter: 0.003,
            focal_length: 0.08,
            lambda_0: 550e-9,
            d_over_w: 1.53,
            include_center: true,
            k_sep: 1.1,
            angular_distribution: AngularDistribution::Jittered,
            seed: 77,
            max_hole_diameter: Some(d_max),
            ..Default::default()
        };
        let est = estimate_photon_sieve_holes(&cfg);
        let sieve = Lens::photon_sieve(cfg);
        let pinholes = match &sieve.geometry {
            LensGeometry::Pinholes(p) => p,
            _ => unreachable!(),
        };
        assert!(!pinholes.is_empty());
        assert_eq!(est, pinholes.len());
        assert!(
            pinholes.iter().all(|h| 2.0 * h.radius <= d_max + 1e-12),
            "found hole larger than max_hole_diameter"
        );
        for i in 0..pinholes.len() {
            for j in (i + 1)..pinholes.len() {
                let dx = pinholes[i].x - pinholes[j].x;
                let dy = pinholes[i].y - pinholes[j].y;
                let dist = dx.hypot(dy);
                let min_dist = 1.1 * (pinholes[i].radius + pinholes[j].radius) - 1e-12;
                assert!(
                    dist >= min_dist,
                    "capped holes {i} and {j} overlap: dist={dist} < {min_dist}"
                );
            }
        }
    }

    #[test]
    fn lens_metrics_match_analytical_formulas() {
        let d = 0.02;
        let f0 = 0.1;
        let lambda_0 = 500e-9;
        let lens = Lens::ideal_lens(d, f0, lambda_0);
        let r = 0.5 * d;
        assert!((lens.metrics.numerical_aperture.unwrap() - r / (r * r + f0 * f0).sqrt()).abs() < 1e-15);
        assert!((lens.metrics.f_number.unwrap() - 5.0).abs() < 1e-15);
        assert!((lens.metrics.rayleigh_linear.unwrap() - 1.21967 * lambda_0 * f0 / d).abs() < 1e-18);
        assert!((lens.metrics.dof_half_width.unwrap() - 2.0 * lambda_0 * 25.0).abs() < 1e-18);
        assert!((lens.metrics.fill_factor - 1.0).abs() < 1e-15);
    }

    #[test]
    fn dlens_roundtrip_all_lens_kinds_and_file_io() {
        let lenses = [
            Lens::amplitude_fzp(AmplitudeFzpConfig {
                diameter: 0.005,
                focal_length: 0.08,
                lambda_0: 550e-9,
                polarity: FzpPolarity::Positive,
                conjugate: Conjugate::Infinite,
            }),
            Lens::phase_fzp(PhaseFzpConfig {
                diameter: 0.005,
                focal_length: 0.08,
                lambda_0: 550e-9,
                levels: 4,
                conjugate: Conjugate::Infinite,
            }),
            Lens::photon_sieve(PhotonSieveConfig {
                diameter: 0.003,
                focal_length: 0.08,
                lambda_0: 550e-9,
                seed: 777,
                ..Default::default()
            }),
            Lens::circle(0.004, 500e-9),
            Lens::rect(0.003, 0.002, 500e-9),
            Lens::ideal_lens(0.006, 0.1, 550e-9),
        ];

        for lens in &lenses {
            let mut buf = Vec::new();
            lens.write_dlens(&mut buf).expect("write_dlens");
            let decoded = Lens::read_dlens(&mut buf.as_slice()).expect("read_dlens");
            assert_eq!(lens, &decoded);
        }

        // File save/load roundtrip
        let tmp_path = std::env::temp_dir().join(format!(
            "diffraction_lab_test_roundtrip_{}.dlens",
            std::process::id()
        ));
        lenses[2].save_dlens(&tmp_path).expect("save_dlens");
        let loaded = Lens::load_dlens(&tmp_path).expect("load_dlens");
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(lenses[2], loaded);

        // Reject bad magic
        let bad = b"NOTDLENS\x01\x00\x00\x00";
        assert!(Lens::read_dlens(&mut bad.as_slice()).is_err());

        // Reject NaN radius in corrupted stream
        let mut raw = Vec::new();
        lenses[3].write_dlens(&mut raw).expect("write");
        // Overwrite radius (offset 8 + 4 + 1 + 4 = 17) with NaN bytes
        raw[17..25].copy_from_slice(&f64::NAN.to_le_bytes());
        assert!(Lens::read_dlens(&mut raw.as_slice()).is_err());
    }

    #[test]
    fn estimators_match_generated_counts_and_guard_extreme_params() {
        let cfg = PhotonSieveConfig {
            diameter: 0.004,
            focal_length: 0.08,
            lambda_0: 550e-9,
            ..Default::default()
        };
        let est_zones = estimate_fresnel_zones(cfg.diameter, cfg.focal_length, cfg.lambda_0, cfg.conjugate);
        let est_holes = estimate_photon_sieve_holes(&cfg);
        let sieve = Lens::photon_sieve(cfg);
        assert_eq!(est_zones, sieve.metrics.num_zones);
        assert!(est_holes >= sieve.metrics.num_holes);
        assert!(est_holes <= sieve.metrics.num_holes + est_zones);

        // Extreme parameters: D = 400 mm, f0 = 1 mm -> exceeds MAX_SAFE_ZONES & MAX_SAFE_PINHOLES immediately
        let extreme = PhotonSieveConfig {
            diameter: 0.4,
            focal_length: 0.001,
            lambda_0: 550e-9,
            ..Default::default()
        };
        assert!(estimate_fresnel_zones(extreme.diameter, extreme.focal_length, extreme.lambda_0, extreme.conjugate) > MAX_SAFE_ZONES);
        assert!(estimate_photon_sieve_holes(&extreme) > MAX_SAFE_PINHOLES);
    }
}
