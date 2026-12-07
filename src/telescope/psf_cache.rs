use std::collections::hash_map::DefaultHasher;
use std::f64::consts::PI;
use std::hash::{Hash, Hasher};
use std::time::Instant;

use rayon::prelude::*;

use crate::core::Complex64;
use crate::core::cpu_ref::{Grid2D, propagate_xy_grid};
use crate::core::fft::{
    fft_2d_inplace, fresnel_osa_propagate_xy, resample_fresnel_osa_to_grid,
    select_fresnel_osa_grid,
};
use crate::core::lens::{Lens, LensGeometry, LensKind, apply_central_stop_to_rings, clip_rings_to_radius};
use crate::core::source::Source;
use crate::gpu::{GpuDiffractionEngine, GpuPinholeCache, PinholeRenderJob};
use crate::gpu::buffers::{
    build_osa_quad_nodes, expand_ideal_lens_to_quad_nodes_annular,
    expand_rings_to_quad_nodes_masked, make_gl8_radial_grid, osa_radial_subintervals,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TelescopeFilter {
    Broadband,
    HAlpha,
    OIII,
    SolarContinuum,
    Custom { center_nm: f64, fwhm_nm: f64 },
}

impl TelescopeFilter {
    pub fn label(self) -> &'static str {
        match self {
            Self::Broadband => "Широкополосный (400–700 нм)",
            Self::HAlpha => "H-α (656.3 нм, 7 нм)",
            Self::OIII => "O-III (500.7 нм, 7 нм)",
            Self::SolarContinuum => "Solar Continuum (540 нм, 10 нм)",
            Self::Custom { .. } => "Произвольный",
        }
    }

    pub fn passband_nm(self) -> Option<(f64, f64)> {
        match self {
            Self::Broadband => None,
            Self::HAlpha => Some((656.3, 7.0)),
            Self::OIII => Some((500.7, 7.0)),
            Self::SolarContinuum => Some((540.0, 10.0)),
            Self::Custom { center_nm, fwhm_nm } => Some((center_nm, fwhm_nm.max(0.0))),
        }
    }

    #[inline]
    pub fn transmittance(self, lambda_nm: f64) -> f64 {
        match self.passband_nm() {
            None => {
                if (390.0..=710.0).contains(&lambda_nm) {
                    1.0
                } else {
                    0.0
                }
            }
            Some((c, fwhm)) => {
                if fwhm <= 1e-6 {
                    if (lambda_nm - c).abs() <= 1e-4 {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    let sigma = (fwhm / 2.354_820_045).max(0.05);
                    let d = (lambda_nm - c) / sigma;
                    (-0.5 * d * d).exp()
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WavelengthGridMode {
    Preview,
    Quality,
    Narrowband,
}

impl WavelengthGridMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Preview => "Превью (9 λ)",
            Self::Quality => "Качество (25 λ)",
            Self::Narrowband => "Узкополосный (1–5 λ)",
        }
    }
}

/// Build adaptive wavelength grid `[(lambda_m, delta_lambda_nm)]` with trapezoidal weights.
pub fn build_wavelength_grid(
    mode: WavelengthGridMode,
    lambda_0_nm: f64,
    filter: TelescopeFilter,
) -> Vec<(f64, f64)> {
    let lambdas_nm: Vec<f64> = if let Some((center, fwhm)) = filter.passband_nm() {
        if fwhm <= 1e-6 {
            return vec![(center.clamp(10.0, 2000.0) * 1e-9, 1.0)];
        }
        let count = match mode {
            WavelengthGridMode::Narrowband => {
                if fwhm <= 1.5 {
                    1
                } else {
                    5
                }
            }
            WavelengthGridMode::Preview => 5,
            WavelengthGridMode::Quality => 9,
        };
        if count == 1 {
            return vec![(center.clamp(10.0, 2000.0) * 1e-9, fwhm.max(1.0))];
        }
        let span = 2.0 * fwhm;
        let lo = (center - 0.5 * span).max(10.0);
        let hi = (center + 0.5 * span).min(2000.0);
        (0..count)
            .map(|i| lo + (hi - lo) * (i as f64) / ((count - 1) as f64))
            .collect()
    } else {
        match mode {
            WavelengthGridMode::Narrowband => {
                let c = lambda_0_nm.clamp(10.0, 2000.0);
                return vec![(c * 1e-9, 10.0)];
            }
            WavelengthGridMode::Preview => {
                // 9 wavelengths spanning 420..=680 nm
                (0..9).map(|i| 420.0 + 260.0 * (i as f64) / 8.0).collect()
            }
            WavelengthGridMode::Quality => {
                // 25 wavelengths over 400..=700 nm, clustered near lambda_0
                let k_count = 25usize;
                let l0 = lambda_0_nm.clamp(420.0, 680.0);
                let mut pts = Vec::with_capacity(k_count);
                for i in 0..k_count {
                    let t = (i as f64) / ((k_count - 1) as f64); // 0..1
                    let uniform = 400.0 + 300.0 * t;
                    // Cubic clustering toward t_0
                    let t0 = (l0 - 400.0) / 300.0;
                    let s = t - t0;
                    let clustered = l0 + 300.0 * (0.45 * s + 0.55 * s.signum() * s.abs().powf(1.5));
                    pts.push((0.3 * uniform + 0.7 * clustered).clamp(400.0, 700.0));
                }
                pts.sort_by(f64::total_cmp);
                pts.dedup_by(|a, b| (*a - *b).abs() < 0.5);
                pts
            }
        }
    };

    let n = lambdas_nm.len();
    if n == 1 {
        return vec![(lambdas_nm[0] * 1e-9, 10.0)];
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let dl = if i == 0 {
            0.5 * (lambdas_nm[1] - lambdas_nm[0])
        } else if i + 1 == n {
            0.5 * (lambdas_nm[n - 1] - lambdas_nm[n - 2])
        } else {
            0.5 * (lambdas_nm[i + 1] - lambdas_nm[i - 1])
        };
        out.push((lambdas_nm[i] * 1e-9, dl.max(0.1)));
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TelescopeOsaConfig {
    pub enabled: bool,
    pub z_osa: f64,
    pub r_osa: f64,
    pub r_cs: f64,
}

impl Default for TelescopeOsaConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            z_osa: 0.0,
            r_osa: 0.0,
            r_cs: 0.0,
        }
    }
}

/// Single monochromatic entry in the L3 cache.
#[derive(Debug, Clone)]
pub struct L3PsfEntry {
    pub lambda_m: f64,
    pub delta_lambda_nm: f64,
    /// Axial plane `z` at which this PSF was evaluated (equals `z_focus`, or `z_focus * lambda_0 / lambda` in focal scan).
    pub z_plane: f64,
    /// Normalized 1D radial PSF `|U(rho)|^2 / P_in` over `[0, rho_max]` for axisymmetric lenses.
    pub psf_1d: Option<(Vec<f64>, f64)>,
    /// Normalized 2D PSF `|U(x, y)|^2 / P_in` on `n_psf × n_psf` grid with step `dx_psf` (for 2D lenses).
    pub psf_2d: Option<(Vec<f64>, usize, f64)>,
    /// Precomputed `OTF = FFT2D(K_wrapped)` on `n_fft × n_fft` grid (`K = psf_norm * dx_k^2`).
    pub otf: Vec<Complex64>,
}

/// L3 Polychromatic PSF / OTF cache.
#[derive(Debug, Clone)]
pub struct L3PsfCache {
    pub key: u64,
    pub n_obj: usize,
    pub n_psf: usize,
    pub n_fft: usize,
    pub dx_grid: f64,
    pub z_focus: f64,
    pub effective_diameter: f64,
    pub entries: Vec<L3PsfEntry>,
}

#[allow(clippy::too_many_arguments)]
pub fn compute_l3_key(
    lens_version: u64,
    is_ideal_override: bool,
    z_focus: f64,
    dx_grid: f64,
    max_aperture_radius: f64,
    osa: TelescopeOsaConfig,
    grid_mode: WavelengthGridMode,
    filter: TelescopeFilter,
    focal_scan: bool,
    focal_scan_adaptive_osa: bool,
) -> u64 {
    let mut h = DefaultHasher::new();
    lens_version.hash(&mut h);
    is_ideal_override.hash(&mut h);
    z_focus.to_bits().hash(&mut h);
    dx_grid.to_bits().hash(&mut h);
    max_aperture_radius.to_bits().hash(&mut h);
    osa.enabled.hash(&mut h);
    if osa.enabled {
        osa.z_osa.to_bits().hash(&mut h);
        osa.r_osa.to_bits().hash(&mut h);
        osa.r_cs.to_bits().hash(&mut h);
    }
    (grid_mode as u8).hash(&mut h);
    focal_scan.hash(&mut h);
    focal_scan_adaptive_osa.hash(&mut h);
    if let Some((c, fwhm)) = filter.passband_nm() {
        1u8.hash(&mut h);
        c.to_bits().hash(&mut h);
        fwhm.to_bits().hash(&mut h);
    } else {
        0u8.hash(&mut h);
    }
    h.finish().max(1)
}

struct ActiveL3PinholeWork {
    job: PinholeRenderJob,
    lambda_m: f64,
    delta_lambda_nm: f64,
    z_k: f64,
    dx_k: f64,
    p_in: f64,
    osa_fresnel: Option<(usize, usize, usize, f64, f64, f64)>,
}

/// Incremental builder for `L3PsfCache` (computes 1 wavelength or a few pinhole chunks per step).
pub struct L3BuildJob {
    pub key: u64,
    pub lens: Lens,
    pub z_focus: f64,
    pub dx_grid: f64,
    pub n_obj: usize,
    pub n_psf: usize,
    pub n_fft: usize,
    pub r_eff: f64,
    pub osa: TelescopeOsaConfig,
    pub grid_mode: WavelengthGridMode,
    pub focal_scan: bool,
    pub focal_scan_adaptive_osa: bool,
    pub wavelengths: Vec<(f64, f64)>,
    pub next_idx: usize,
    pub entries: Vec<L3PsfEntry>,
    pub started_at: Instant,
    cached_pinhole_bank: Option<GpuPinholeCache>,
    cached_pinhole_r_cs: f64,
    cached_pinhole_has_phase: bool,
    active_pinhole: Option<ActiveL3PinholeWork>,
}

impl L3BuildJob {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        key: u64,
        lens: Lens,
        z_focus: f64,
        dx_grid: f64,
        n_obj: usize,
        n_psf: usize,
        max_aperture_radius: f64,
        osa: TelescopeOsaConfig,
        grid_mode: WavelengthGridMode,
        filter: TelescopeFilter,
        focal_scan: bool,
        focal_scan_adaptive_osa: bool,
    ) -> Self {
        let n_fft = (n_obj + n_psf - 1).next_power_of_two();
        let r_eff = lens.radius.min(max_aperture_radius).max(1e-6);
        let wavelengths = build_wavelength_grid(grid_mode, lens.lambda_0 * 1e9, filter);
        let total = wavelengths.len();
        Self {
            key,
            lens,
            z_focus: z_focus.max(1e-4),
            dx_grid,
            n_obj,
            n_psf,
            n_fft,
            r_eff,
            osa,
            grid_mode,
            focal_scan,
            focal_scan_adaptive_osa,
            wavelengths,
            next_idx: 0,
            entries: Vec::with_capacity(total),
            started_at: Instant::now(),
            cached_pinhole_bank: None,
            cached_pinhole_r_cs: -1.0,
            cached_pinhole_has_phase: false,
            active_pinhole: None,
        }
    }

    pub fn progress(&self) -> f32 {
        if self.wavelengths.is_empty() {
            return 1.0;
        }
        let total = self.wavelengths.len() as f32;
        let sub = self
            .active_pinhole
            .as_ref()
            .map_or(0.0, |w| w.job.progress());
        ((self.next_idx as f32) + sub) / total
    }

    pub fn eta_secs(&self) -> Option<f64> {
        let p = self.progress() as f64;
        if p <= 0.01 || p >= 1.0 {
            return None;
        }
        let elapsed = self.started_at.elapsed().as_secs_f64();
        Some(elapsed * (1.0 - p) / p)
    }

    pub fn status_text(&self) -> String {
        let eta = self
            .eta_secs()
            .map_or_else(String::new, |s| format!(" (~{})", crate::ui::colormap::format_eta(s)));
        if let Some(w) = &self.active_pinhole {
            format!(
                "Кэш L3: {}/{} λ ({}/{} отв.){eta}",
                self.next_idx + 1,
                self.wavelengths.len(),
                w.job.done_holes(),
                w.job.total_holes()
            )
        } else {
            format!("Кэш L3: {}/{} λ{eta}", self.next_idx, self.wavelengths.len())
        }
    }

    fn finish_cache(&mut self) -> L3PsfCache {
        L3PsfCache {
            key: self.key,
            n_obj: self.n_obj,
            n_psf: self.n_psf,
            n_fft: self.n_fft,
            dx_grid: self.dx_grid,
            z_focus: self.z_focus,
            effective_diameter: 2.0 * self.r_eff,
            entries: std::mem::take(&mut self.entries),
        }
    }

    fn effective_plane(&self, lambda_m: f64) -> (f64, f64, TelescopeOsaConfig) {
        let is_diffractive = matches!(
            self.lens.kind,
            LensKind::AmplitudeFzp | LensKind::PhaseFzp { .. } | LensKind::PhotonSieve
        );
        if self.focal_scan && is_diffractive {
            let scale = self.lens.lambda_0 / lambda_m;
            let z_k = (self.z_focus * scale).max(1e-4);
            let dx_k = self.dx_grid * scale;
            let mut osa_k = self.osa;
            if osa_k.enabled && self.focal_scan_adaptive_osa {
                osa_k.z_osa = 0.75 * z_k;
                osa_k.r_osa = 0.30 * self.r_eff;
                osa_k.r_cs = 0.40 * self.r_eff;
            }
            (z_k, dx_k, osa_k)
        } else {
            (self.z_focus, self.dx_grid, self.osa)
        }
    }

    /// Advance L3 construction by at most 1 wavelength (non-pinhole) or `chunks_per_step` pinhole chunks.
    pub fn step_work(
        &mut self,
        engine: &GpuDiffractionEngine,
        chunks_per_step: usize,
    ) -> Result<Option<L3PsfCache>, String> {
        if self.next_idx >= self.wavelengths.len() {
            return Ok(Some(self.finish_cache()));
        }

        if let LensGeometry::Pinholes(pinholes) = &self.lens.geometry {
            if self.active_pinhole.is_none() {
                let (lambda_m, delta_lambda_nm) = self.wavelengths[self.next_idx];
                let (z_k, dx_k, osa_k) = self.effective_plane(lambda_m);
                let source = Source::plane_on_axis(1.0);
                let r_cs = if osa_k.enabled { osa_k.r_cs.max(0.0) } else { 0.0 };
                let p_in = (PI * self.r_eff * self.r_eff).max(1e-18);

                let has_phase = pinholes.iter().any(|p| p.phase_design.abs() > 1e-6);
                let need_reupload = self.cached_pinhole_bank.is_none()
                    || has_phase
                    || (r_cs - self.cached_pinhole_r_cs).abs() > 1e-12;
                if need_reupload {
                    let cache = engine
                        .upload_pinholes_direct(
                            pinholes,
                            lambda_m,
                            self.lens.lambda_0,
                            &source,
                            r_cs,
                            self.r_eff,
                        )
                        .map_err(|e| e.to_string())?;
                    self.cached_pinhole_bank = Some(cache);
                    self.cached_pinhole_r_cs = r_cs;
                    self.cached_pinhole_has_phase = has_phase;
                }

                let bank = self.cached_pinhole_bank.as_ref().expect("bank uploaded");
                let use_osa = osa_k.enabled && z_k > osa_k.z_osa + 1e-6 && osa_k.r_osa > 1e-6;
                if use_osa {
                    let dz = z_k - osa_k.z_osa;
                    let high_q = self.grid_mode != WavelengthGridMode::Preview;
                    let (m, _l_osa, dx_osa, tight_grid, m_min) = select_fresnel_osa_grid(
                        2.0 * osa_k.r_osa,
                        2.0 * self.r_eff,
                        lambda_m,
                        z_k,
                        dz,
                        high_q,
                    );
                    let job = engine.begin_pinhole_xy_job_at_lambda(
                        bank,
                        &tight_grid,
                        osa_k.z_osa,
                        lambda_m,
                    );
                    self.active_pinhole = Some(ActiveL3PinholeWork {
                        job,
                        lambda_m,
                        delta_lambda_nm,
                        z_k,
                        dx_k,
                        p_in,
                        osa_fresnel: Some((m, m_min, tight_grid.nx, dx_osa, osa_k.r_osa, dz)),
                    });
                } else {
                    let half_i = (self.n_psf / 2) as f64;
                    let psf_min = -half_i * dx_k;
                    let psf_max = ((self.n_psf - 1) as f64 - half_i) * dx_k;
                    let psf_grid = Grid2D {
                        x_min: psf_min,
                        x_max: psf_max,
                        y_min: psf_min,
                        y_max: psf_max,
                        nx: self.n_psf,
                        ny: self.n_psf,
                    };
                    let job =
                        engine.begin_pinhole_xy_job_at_lambda(bank, &psf_grid, z_k, lambda_m);
                    self.active_pinhole = Some(ActiveL3PinholeWork {
                        job,
                        lambda_m,
                        delta_lambda_nm,
                        z_k,
                        dx_k,
                        p_in,
                        osa_fresnel: None,
                    });
                }
            }

            if let Some(mut work) = self.active_pinhole.take() {
                match engine.step_pinhole_job(&mut work.job, chunks_per_step.max(1)) {
                    Ok(Some(raw)) => {
                        let half_i = (self.n_psf / 2) as f64;
                        let psf_min = -half_i * work.dx_k;
                        let psf_max = ((self.n_psf - 1) as f64 - half_i) * work.dx_k;
                        let psf_grid = Grid2D {
                            x_min: psf_min,
                            x_max: psf_max,
                            y_min: psf_min,
                            y_max: psf_max,
                            nx: self.n_psf,
                            ny: self.n_psf,
                        };
                        let field_2d = if let Some((m, m_min, k_in, dx_osa, r_osa, dz)) =
                            work.osa_fresnel
                        {
                            let (field_m, dx_out) = fresnel_osa_propagate_xy(
                                &raw,
                                k_in,
                                m_min,
                                m,
                                dx_osa,
                                r_osa,
                                work.lambda_m,
                                dz,
                            );
                            resample_fresnel_osa_to_grid(&field_m, m, dx_out, &psf_grid).0
                        } else {
                            raw
                        };
                        let psf_2d: Vec<f64> =
                            field_2d.iter().map(|u| u.norm_sqr() / work.p_in).collect();
                        let otf =
                            build_otf_from_2d_psf(&psf_2d, self.n_psf, self.n_fft, work.dx_k);
                        self.entries.push(L3PsfEntry {
                            lambda_m: work.lambda_m,
                            delta_lambda_nm: work.delta_lambda_nm,
                            z_plane: work.z_k,
                            psf_1d: None,
                            psf_2d: Some((psf_2d, self.n_psf, work.dx_k)),
                            otf,
                        });
                        self.next_idx += 1;
                    }
                    Ok(None) => {
                        self.active_pinhole = Some(work);
                        return Ok(None);
                    }
                    Err(e) => return Err(e.to_string()),
                }
            }

            if self.next_idx >= self.wavelengths.len() {
                return Ok(Some(self.finish_cache()));
            }
            return Ok(None);
        }

        let (lambda_m, delta_lambda_nm) = self.wavelengths[self.next_idx];
        let (z_k, dx_k, osa_k) = self.effective_plane(lambda_m);
        let entry = compute_monochromatic_l3_entry(
            engine,
            &self.lens,
            lambda_m,
            delta_lambda_nm,
            z_k,
            dx_k,
            self.n_psf,
            self.n_fft,
            self.r_eff,
            osa_k,
        )?;
        self.entries.push(entry);
        self.next_idx += 1;

        if self.next_idx >= self.wavelengths.len() {
            Ok(Some(self.finish_cache()))
        } else {
            Ok(None)
        }
    }

    pub fn step_one_wavelength(
        &mut self,
        engine: &GpuDiffractionEngine,
    ) -> Result<Option<L3PsfCache>, String> {
        loop {
            let start_idx = self.next_idx;
            if let Some(cache) = self.step_work(engine, 4)? {
                return Ok(Some(cache));
            }
            if self.next_idx != start_idx {
                return Ok(None);
            }
            let _ = engine.wait_idle();
        }
    }

    /// Synchronous helper for tests and headless usage.
    pub fn build_all(mut self, engine: &GpuDiffractionEngine) -> Result<L3PsfCache, String> {
        loop {
            if let Some(cache) = self.step_work(engine, 4)? {
                return Ok(cache);
            }
            let _ = engine.wait_idle();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_monochromatic_l3_entry(
    engine: &GpuDiffractionEngine,
    lens: &Lens,
    lambda_m: f64,
    delta_lambda_nm: f64,
    z_focus: f64,
    dx_grid: f64,
    n_psf: usize,
    n_fft: usize,
    r_eff: f64,
    osa: TelescopeOsaConfig,
) -> Result<L3PsfEntry, String> {
    let source = Source::plane_on_axis(1.0);
    let r_cs = if osa.enabled { osa.r_cs.max(0.0) } else { 0.0 };
    let half_psf = 0.5 * ((n_psf - 1) as f64) * dx_grid;
    let rho_max_psf = half_psf * std::f64::consts::SQRT_2;

    // Physical incident power through the active aperture (before lens transmittance)
    let p_in = match &lens.geometry {
        LensGeometry::Rect { width_x, width_y } => (width_x * width_y).max(1e-18),
        _ => (PI * r_eff * r_eff).max(1e-18),
    };

    let use_osa = osa.enabled && z_focus > osa.z_osa + 1e-6 && osa.r_osa > 1e-6;

    match &lens.geometry {
        LensGeometry::Rings(rings) => {
            let mut active = clip_rings_to_radius(rings, r_eff);
            if r_cs > 0.0 {
                active = apply_central_stop_to_rings(&active, r_cs);
            }
            let n_prof = 2048usize;
            let rhos: Vec<f64> = (0..n_prof)
                .map(|i| rho_max_psf * (i as f64) / ((n_prof - 1) as f64))
                .collect();

            let profile_u = if use_osa {
                let lens_nodes = expand_rings_to_quad_nodes_masked(
                    &active,
                    lambda_m,
                    lens.lambda_0,
                    &source,
                    osa.r_osa,
                    osa.z_osa,
                    None,
                );
                let f_eff = lens.focal_length.map(|f0| f0 * (lens.lambda_0 / lambda_m));
                let n_sub = osa_radial_subintervals(
                    osa.r_osa,
                    f_eff,
                    osa.z_osa,
                    z_focus - osa.z_osa,
                    rho_max_psf,
                    lambda_m,
                );
                let (osa_rhos, osa_weights) = make_gl8_radial_grid(osa.r_osa, n_sub);
                let field_osa = engine
                    .propagate_quad_nodes_1d(&lens_nodes, lambda_m, &osa_rhos, osa.z_osa)
                    .map_err(|e| e.to_string())?;
                let osa_nodes = build_osa_quad_nodes(&osa_rhos, &osa_weights, &field_osa);
                engine
                    .propagate_quad_nodes_1d(&osa_nodes, lambda_m, &rhos, z_focus - osa.z_osa)
                    .map_err(|e| e.to_string())?
            } else {
                let nodes = expand_rings_to_quad_nodes_masked(
                    &active,
                    lambda_m,
                    lens.lambda_0,
                    &source,
                    rho_max_psf,
                    z_focus,
                    None,
                );
                engine
                    .propagate_quad_nodes_1d(&nodes, lambda_m, &rhos, z_focus)
                    .map_err(|e| e.to_string())?
            };

            let psf_1d: Vec<f64> = profile_u.iter().map(|u| u.norm_sqr() / p_in).collect();
            let airy_r = 1.22 * lambda_m * z_focus / (2.0 * r_eff);
            let otf = build_otf_from_1d_psf(&psf_1d, rho_max_psf, n_psf, n_fft, dx_grid, airy_r);
            Ok(L3PsfEntry {
                lambda_m,
                delta_lambda_nm,
                z_plane: z_focus,
                psf_1d: Some((psf_1d, rho_max_psf)),
                psf_2d: None,
                otf,
            })
        }
        LensGeometry::IdealLens {
            radius,
            focal_length,
        } => {
            let r_ap = (*radius).min(r_eff);
            let n_prof = 2048usize;
            let rhos: Vec<f64> = (0..n_prof)
                .map(|i| rho_max_psf * (i as f64) / ((n_prof - 1) as f64))
                .collect();

            let profile_u = if use_osa {
                let lens_nodes = expand_ideal_lens_to_quad_nodes_annular(
                    r_ap,
                    r_cs,
                    *focal_length,
                    lambda_m,
                    &source,
                    osa.r_osa,
                    osa.z_osa,
                    None,
                );
                let n_sub = osa_radial_subintervals(
                    osa.r_osa,
                    Some(*focal_length),
                    osa.z_osa,
                    z_focus - osa.z_osa,
                    rho_max_psf,
                    lambda_m,
                );
                let (osa_rhos, osa_weights) = make_gl8_radial_grid(osa.r_osa, n_sub);
                let field_osa = engine
                    .propagate_quad_nodes_1d(&lens_nodes, lambda_m, &osa_rhos, osa.z_osa)
                    .map_err(|e| e.to_string())?;
                let osa_nodes = build_osa_quad_nodes(&osa_rhos, &osa_weights, &field_osa);
                engine
                    .propagate_quad_nodes_1d(&osa_nodes, lambda_m, &rhos, z_focus - osa.z_osa)
                    .map_err(|e| e.to_string())?
            } else {
                let nodes = expand_ideal_lens_to_quad_nodes_annular(
                    r_ap,
                    r_cs,
                    *focal_length,
                    lambda_m,
                    &source,
                    rho_max_psf,
                    z_focus,
                    None,
                );
                engine
                    .propagate_quad_nodes_1d(&nodes, lambda_m, &rhos, z_focus)
                    .map_err(|e| e.to_string())?
            };

            let psf_1d: Vec<f64> = profile_u.iter().map(|u| u.norm_sqr() / p_in).collect();
            let airy_r = 1.22 * lambda_m * z_focus / (2.0 * r_ap);
            let otf = build_otf_from_1d_psf(&psf_1d, rho_max_psf, n_psf, n_fft, dx_grid, airy_r);
            Ok(L3PsfEntry {
                lambda_m,
                delta_lambda_nm,
                z_plane: z_focus,
                psf_1d: Some((psf_1d, rho_max_psf)),
                psf_2d: None,
                otf,
            })
        }
        LensGeometry::Pinholes(pinholes) => {
            let weights = crate::core::cpu_ref::prepare_pinhole_weights(
                &pinholes
                    .iter()
                    .copied()
                    .filter(|p| {
                        let r = p.x.hypot(p.y);
                        r <= r_eff && r >= r_cs
                    })
                    .collect::<Vec<_>>(),
                lambda_m,
                lens.lambda_0,
                &source,
            );
            let psf_grid = Grid2D {
                x_min: -half_psf,
                x_max: half_psf,
                y_min: -half_psf,
                y_max: half_psf,
                nx: n_psf,
                ny: n_psf,
            };
            let field_2d = if use_osa {
                let lens_cache = engine
                    .upload_pinhole_weights(&weights, lambda_m)
                    .map_err(|e| e.to_string())?;
                let dz = z_focus - osa.z_osa;
                let (m, _l_osa, dx_osa, tight_grid, m_min) = select_fresnel_osa_grid(
                    2.0 * osa.r_osa,
                    2.0 * r_eff,
                    lambda_m,
                    z_focus,
                    dz,
                    true,
                );
                let tight_field = engine
                    .propagate_cached_pinholes_xy(&lens_cache, &tight_grid, osa.z_osa)
                    .map_err(|e| e.to_string())?;
                let (field_m, dx_out) = fresnel_osa_propagate_xy(
                    &tight_field,
                    tight_grid.nx,
                    m_min,
                    m,
                    dx_osa,
                    osa.r_osa,
                    lambda_m,
                    dz,
                );
                resample_fresnel_osa_to_grid(&field_m, m, dx_out, &psf_grid).0
            } else {
                engine
                    .propagate_pinholes_xy(&weights, lambda_m, &psf_grid, z_focus)
                    .map_err(|e| e.to_string())?
            };
            let psf_2d: Vec<f64> = field_2d.iter().map(|u| u.norm_sqr() / p_in).collect();
            let otf = build_otf_from_2d_psf(&psf_2d, n_psf, n_fft, dx_grid);
            Ok(L3PsfEntry {
                lambda_m,
                delta_lambda_nm,
                z_plane: z_focus,
                psf_1d: None,
                psf_2d: Some((psf_2d, n_psf, dx_grid)),
                otf,
            })
        }
        LensGeometry::Rect { .. } => {
            let psf_grid = Grid2D {
                x_min: -half_psf,
                x_max: half_psf,
                y_min: -half_psf,
                y_max: half_psf,
                nx: n_psf,
                ny: n_psf,
            };
            let field_2d = propagate_xy_grid(lens, lambda_m, &source, &psf_grid, z_focus);
            let psf_2d: Vec<f64> = field_2d.iter().map(|u| u.norm_sqr() / p_in).collect();
            let otf = build_otf_from_2d_psf(&psf_2d, n_psf, n_fft, dx_grid);
            Ok(L3PsfEntry {
                lambda_m,
                delta_lambda_nm,
                z_plane: z_focus,
                psf_1d: None,
                psf_2d: Some((psf_2d, n_psf, dx_grid)),
                otf,
            })
        }
    }
}

#[inline]
pub fn sample_1d_psf_linear(psf_1d: &[f64], rho_max: f64, rho: f64) -> f64 {
    if psf_1d.is_empty() || rho > rho_max {
        return 0.0;
    }
    let t = (rho / rho_max).clamp(0.0, 1.0) * ((psf_1d.len() - 1) as f64);
    let i0 = (t.floor() as usize).min(psf_1d.len() - 1);
    let i1 = (i0 + 1).min(psf_1d.len() - 1);
    let frac = t - (i0 as f64);
    psf_1d[i0] * (1.0 - frac) + psf_1d[i1] * frac
}

fn build_otf_from_1d_psf(
    psf_1d: &[f64],
    rho_max: f64,
    n_psf: usize,
    n_fft: usize,
    dx_grid: f64,
    airy_r: f64,
) -> Vec<Complex64> {
    let sub: usize = if dx_grid > airy_r * 0.6 { 4 } else { 2 };
    let inv_sub2 = 1.0 / ((sub * sub) as f64);
    let half = (n_psf / 2) as isize;
    let n_isize = n_fft as isize;
    let d_area = dx_grid * dx_grid;

    let mut wrapped = vec![Complex64::ZERO; n_fft * n_fft];
    let rows: Vec<Vec<(usize, Complex64)>> = (0..n_psf)
        .into_par_iter()
        .map(|ky| {
            let dy_idx = (ky as isize) - half;
            let cy = (dy_idx as f64) * dx_grid;
            let mut row = Vec::with_capacity(n_psf);
            for kx in 0..n_psf {
                let dx_idx = (kx as isize) - half;
                let wx = dx_idx.rem_euclid(n_isize) as usize;
                let cx = (dx_idx as f64) * dx_grid;

                let mut sum = 0.0_f64;
                for sy in 0..sub {
                    let oy = (((sy as f64) + 0.5) / (sub as f64) - 0.5) * dx_grid;
                    for sx in 0..sub {
                        let ox = (((sx as f64) + 0.5) / (sub as f64) - 0.5) * dx_grid;
                        sum += sample_1d_psf_linear(psf_1d, rho_max, (cx + ox).hypot(cy + oy));
                    }
                }
                row.push((wx, Complex64::new(sum * inv_sub2 * d_area, 0.0)));
            }
            row
        })
        .collect();

    for (ky, row) in rows.into_iter().enumerate() {
        let wy = ((ky as isize) - half).rem_euclid(n_isize) as usize;
        let row_off = wy * n_fft;
        for (wx, val) in row {
            wrapped[row_off + wx] = val;
        }
    }

    fft_2d_inplace(&mut wrapped, n_fft, n_fft, false);
    wrapped
}

fn build_otf_from_2d_psf(
    psf_2d: &[f64],
    n_psf: usize,
    n_fft: usize,
    dx_grid: f64,
) -> Vec<Complex64> {
    let half = (n_psf / 2) as isize;
    let n_isize = n_fft as isize;
    let d_area = dx_grid * dx_grid;
    let mut wrapped = vec![Complex64::ZERO; n_fft * n_fft];

    for ky in 0..n_psf {
        let dy_idx = (ky as isize) - half;
        let wy = dy_idx.rem_euclid(n_isize) as usize;
        for kx in 0..n_psf {
            let dx_idx = (kx as isize) - half;
            let wx = dx_idx.rem_euclid(n_isize) as usize;
            wrapped[wy * n_fft + wx] = Complex64::new(psf_2d[ky * n_psf + kx] * d_area, 0.0);
        }
    }

    fft_2d_inplace(&mut wrapped, n_fft, n_fft, false);
    wrapped
}
