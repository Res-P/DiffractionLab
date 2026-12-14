use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

use egui::{Color32, ScrollArea, TextureHandle, TextureOptions};
use rayon::prelude::*;

use crate::core::Complex64;
use crate::core::cpu_ref::{
    Grid2D, prepare_pinhole_weights_masked, propagate_xy_grid, propagate_xz_slice,
};
use crate::core::fft::{
    apply_circular_aperture_2d, build_aperture_grid_2d, compute_asm_spectrum,
    fresnel_osa_propagate_x_line_prepared, fresnel_osa_propagate_xy_general, prepare_osa_stage1,
    propagate_asm_from_spectrum, resample_asm_field_to_grid, select_osa_stage1_grid,
};
use crate::core::lens::{Lens, LensGeometry, LensKind, apply_central_stop_to_rings};
use crate::core::source::{PreparedSourceMask, Source, SourceMask, SourceMaskShape};
use crate::gpu::buffers::{
    build_osa_quad_nodes, expand_ideal_lens_to_2d_pinhole_weights_annular,
    expand_ideal_lens_to_quad_nodes_annular, expand_rings_to_2d_pinhole_weights,
    expand_rings_to_quad_nodes_masked, make_gl8_radial_grid, osa_radial_subintervals,
};
use crate::gpu::{GpuDiffractionEngine, GpuPinholeCache, GpuQuadNodesCache, PinholeRenderJob};

use super::colormap::{
    DisplayMode, NormalizationMode, Palette, field_to_color_image, format_eta, format_length,
    save_color_image_png_dialog,
};
use super::schematic::{SchematicBenchInfo, show_schematic_window};
use super::viewport::{
    CursorReadout, FieldBuffer, ViewportCamera, ViewportGuides, XyMaskOverlay, show_viewport,
};

const LOD_SETTLE_MS: u64 = 120;
const PROFILE_1D_SAMPLES: usize = 4096;
const MAX_2D_RING_QUAD_POINTS: usize = 250_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    Plane,
    Spherical,
    Gaussian,
}

impl SourceKind {
    fn label(self) -> &'static str {
        match self {
            Self::Plane => "Плоская волна",
            Self::Spherical => "Сферическая волна",
            Self::Gaussian => "Гауссов пучок",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskKind {
    None,
    Circle,
    Square,
}

impl MaskKind {
    fn label(self) -> &'static str {
        match self {
            Self::None => "Без маски",
            Self::Circle => "Круглая маска",
            Self::Square => "Квадратная маска",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneMode {
    Xy,
    Xz,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BenchRenderMode {
    Interactive,
    FixedFrame,
}

struct OsaStage1Meta {
    key: u64,
    k_s1: usize,
    dx_s1: f64,
    r_osa: f64,
    z_osa: f64,
    d_foc: Option<f64>,
    lambda: f64,
}

struct CachedOsaTightField {
    key: u64,
    k_s1: usize,
    dx_s1: f64,
    r_osa: f64,
    z_osa: f64,
    field: Vec<Complex64>,
}

struct ActivePinholeJob {
    job: PinholeRenderJob,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    out_width: usize,
    out_height: usize,
    ssaa: bool,
    is_xz: bool,
    is_preview: bool,
    started_at: Instant,
    osa_stage1: Option<OsaStage1Meta>,
}

pub struct BenchFrameStatus {
    pub cursor: Option<CursorReadout>,
    pub render_ms: f64,
    pub solver_label: String,
    pub job_progress: Option<(f32, usize, usize, Option<f64>)>,
    pub is_preview: bool,
    pub is_xz: bool,
    pub error: Option<String>,
}

struct CachedAsmSpectrum {
    l2_key: u64,
    n_fft: usize,
    half_l_bits: u64,
    spectrum: Vec<Complex64>,
}

struct CachedAsmField {
    l2_key: u64,
    n_fft: usize,
    half_l_bits: u64,
    z_bits: u64,
    field: Vec<Complex64>,
}

/// Interactive state for the Optical Bench (Mode 2).
pub struct OpticalBenchState {
    source_kind: SourceKind,
    amplitude: f64,
    theta_x_mrad: f64,
    theta_y_mrad: f64,
    src_x_mm: f64,
    src_y_mm: f64,
    src_z_mm: f64,
    gauss_waist_mm: f64,
    gauss_z0_mm: f64,

    mask_kind: MaskKind,
    mask_size_mm: f64,
    mask_z_mm: f64,

    // Order-Sorting Aperture (OSA) + Central Stop (CS)
    osa_enabled: bool,
    osa_central_stop_ratio: f64,
    osa_z_mm: f64,
    osa_diameter_mm: f64,

    lambda_nm: f64,
    plane_mode: PlaneMode,
    z_mm: f64,
    xz_z_min_mm: f64,
    xz_z_max_mm: f64,
    full_resolution: usize,

    render_mode: BenchRenderMode,
    fixed_width: usize,
    fixed_height: usize,
    fixed_center_x_mm: f64,
    fixed_center_y_mm: f64,
    fixed_width_mm: f64,
    fixed_height_mm: f64,
    fixed_xz_x_half_mm: f64,
    fixed_xz_z_min_mm: f64,
    fixed_xz_z_max_mm: f64,
    anti_aliasing: bool,
    pixelated: bool,
    show_focus_guides: bool,
    show_mask_overlay: bool,

    display_mode: DisplayMode,
    norm_mode: NormalizationMode,
    exposure: f64,
    log_gamma: f64,
    palette: Palette,

    camera: ViewportCamera,
    last_interaction: Option<Instant>,
    next_gpu_allowed_at: Option<Instant>,
    need_render: bool,
    force_full_next: bool,

    // L1/L2/L4 caches
    cached_l2_key: u64,
    cached_mask: Option<PreparedSourceMask>,
    cached_pinholes: Option<GpuPinholeCache>,
    cached_quad_nodes: Option<GpuQuadNodesCache>,
    cached_quad_key: u64,
    cached_osa_quad_nodes: Option<GpuQuadNodesCache>,
    cached_osa_quad_key: u64,
    cached_osa_tight: Option<CachedOsaTightField>,
    cached_asm_spectrum: Option<CachedAsmSpectrum>,
    cached_osa_asm_spectrum: Option<CachedAsmSpectrum>,
    cached_asm_field: Option<CachedAsmField>,
    active_job: Option<ActivePinholeJob>,
    field_buffer: Option<FieldBuffer>,
    texture: Option<TextureHandle>,
    texture_dirty: bool,
    last_render_ms: f64,
    last_solver_label: String,
    last_error: Option<String>,
    show_schematic: bool,
    save_status: Option<(bool, String)>,
}

impl Default for OpticalBenchState {
    fn default() -> Self {
        Self {
            source_kind: SourceKind::Plane,
            amplitude: 1.0,
            theta_x_mrad: 0.0,
            theta_y_mrad: 0.0,
            src_x_mm: 0.0,
            src_y_mm: 0.0,
            src_z_mm: 200.0,
            gauss_waist_mm: 2.0,
            gauss_z0_mm: 0.0,
            mask_kind: MaskKind::None,
            mask_size_mm: 4.0,
            mask_z_mm: 0.0,
            osa_enabled: false,
            osa_central_stop_ratio: 0.40,
            osa_z_mm: 75.0,
            osa_diameter_mm: 1.8,
            lambda_nm: 550.0,
            plane_mode: PlaneMode::Xy,
            z_mm: 100.0,
            xz_z_min_mm: 50.0,
            xz_z_max_mm: 150.0,
            full_resolution: 512,
            render_mode: BenchRenderMode::Interactive,
            fixed_width: 512,
            fixed_height: 512,
            fixed_center_x_mm: 0.0,
            fixed_center_y_mm: 0.0,
            fixed_width_mm: 0.5,
            fixed_height_mm: 0.5,
            fixed_xz_x_half_mm: 0.5,
            fixed_xz_z_min_mm: 50.0,
            fixed_xz_z_max_mm: 150.0,
            anti_aliasing: true,
            pixelated: false,
            show_focus_guides: true,
            show_mask_overlay: true,
            display_mode: DisplayMode::Log,
            norm_mode: NormalizationMode::AutoMax,
            exposure: 1.0,
            log_gamma: 1000.0,
            palette: Palette::Wavelength,
            camera: ViewportCamera::new_xy(0.25e-3),
            last_interaction: None,
            next_gpu_allowed_at: None,
            need_render: true,
            force_full_next: true,
            cached_l2_key: 0,
            cached_mask: None,
            cached_pinholes: None,
            cached_quad_nodes: None,
            cached_quad_key: 0,
            cached_osa_quad_nodes: None,
            cached_osa_quad_key: 0,
            cached_osa_tight: None,
            cached_asm_spectrum: None,
            cached_osa_asm_spectrum: None,
            cached_asm_field: None,
            active_job: None,
            field_buffer: None,
            texture: None,
            texture_dirty: false,
            last_render_ms: 0.0,
            last_solver_label: String::new(),
            last_error: None,
            show_schematic: false,
            save_status: None,
        }
    }
}

impl OpticalBenchState {
    /// Initial setup for the very first lens on startup.
    pub fn init_for_lens(&mut self, lens: &Lens) {
        self.jump_to_design_focus(lens);
        self.copy_camera_to_fixed_bounds();
        self.cached_l2_key = 0;
        self.cached_quad_key = 0;
        self.active_job = None;
        self.need_render = true;
        self.force_full_next = true;
    }

    /// Called when the lens changes in the Designer: preserves camera, z-plane, and wavelength
    /// so different lenses can be compared side-by-side at the same position.
    pub fn on_lens_changed(&mut self, _lens: &Lens) {
        self.cached_l2_key = 0;
        self.cached_quad_key = 0;
        self.active_job = None;
        if self.render_mode == BenchRenderMode::Interactive {
            self.need_render = true;
            self.force_full_next = true;
        }
    }

    /// Jump observation plane, wavelength, and camera to the active lens's design focus.
    pub fn jump_to_design_focus(&mut self, lens: &Lens) {
        self.lambda_nm = lens.lambda_0 * 1e9;
        if let Some(f0) = lens.focal_length {
            self.z_mm = f0 * 1e3;
            self.xz_z_min_mm = (0.4 * f0 * 1e3).max(0.5);
            self.xz_z_max_mm = 1.6 * f0 * 1e3;
        } else {
            self.z_mm = 500.0;
            self.xz_z_min_mm = 100.0;
            self.xz_z_max_mm = 1000.0;
        }
        self.reset_camera(lens);
    }

    pub fn reset_camera(&mut self, lens: &Lens) {
        match self.plane_mode {
            PlaneMode::Xy => {
                let half = lens
                    .metrics
                    .rayleigh_linear
                    .map_or(lens.radius * 1.5, |d| (d * 18.0).max(50e-6));
                self.camera = ViewportCamera::new_xy(half);
            }
            PlaneMode::Xz => {
                let x_half = (lens.radius * 1.15).max(0.2e-3);
                self.camera = ViewportCamera::new_xz(
                    self.xz_z_min_mm * 1e-3,
                    self.xz_z_max_mm * 1e-3,
                    x_half,
                );
            }
        }
    }

    fn copy_camera_to_fixed_bounds(&mut self) {
        match self.plane_mode {
            PlaneMode::Xy => {
                self.fixed_center_x_mm = 0.5 * (self.camera.x_min + self.camera.x_max) * 1e3;
                self.fixed_center_y_mm = 0.5 * (self.camera.y_min + self.camera.y_max) * 1e3;
                self.fixed_width_mm = (self.camera.width() * 1e3).max(1e-4);
                self.fixed_height_mm = (self.camera.height() * 1e3).max(1e-4);
            }
            PlaneMode::Xz => {
                self.fixed_xz_z_min_mm = (self.camera.x_min * 1e3).max(0.0);
                self.fixed_xz_z_max_mm = (self.camera.x_max * 1e3).max(self.fixed_xz_z_min_mm + 0.1);
                self.fixed_xz_x_half_mm = (0.5 * self.camera.height() * 1e3).max(1e-4);
            }
        }
    }

    fn effective_focal_at_lambda(&self, lens: &Lens) -> Option<f64> {
        let f0 = lens.focal_length?;
        let lambda = self.lambda_nm * 1e-9;
        match lens.kind {
            LensKind::AmplitudeFzp | LensKind::PhaseFzp { .. } | LensKind::PhotonSieve => {
                Some(f0 * (lens.lambda_0 / lambda))
            }
            LensKind::IdealLens => Some(f0),
            LensKind::Circle | LensKind::Rect => None,
        }
    }

    fn build_guides(&self, lens: &Lens) -> ViewportGuides {
        let mut guides = ViewportGuides::default();
        let source = self.current_source();
        let f_l_opt = self.effective_focal_at_lambda(lens);
        match self.plane_mode {
            PlaneMode::Xz => {
                if self.show_focus_guides {
                    if let Some(f0) = lens.focal_length {
                        guides.xz_focus_lines.push((
                            f0,
                            format!("f0 = {}", format_length(f0)),
                            Color32::from_rgba_unmultiplied(255, 220, 110, 200),
                        ));
                    }
                    if let Some(f_l) = f_l_opt {
                        if lens
                            .focal_length
                            .is_some_and(|f0| ((f_l - f0) / f0).abs() > 1e-3)
                        {
                            guides.xz_focus_lines.push((
                                f_l,
                                format!("f(λ) = {}", format_length(f_l)),
                                Color32::from_rgba_unmultiplied(120, 230, 255, 210),
                            ));
                        }
                        if matches!(source, Source::Spherical { .. })
                            && let Some(z_img) = thin_lens_image_distance(f_l, &source)
                            && z_img > 0.0
                            && ((z_img - f_l) / f_l.abs().max(1e-9)).abs() > 1e-3
                        {
                            guides.xz_focus_lines.push((
                                z_img,
                                format!("z_img = {}", format_length(z_img)),
                                Color32::from_rgba_unmultiplied(130, 255, 165, 220),
                            ));
                        }
                        guides.xz_focus_lines.push((
                            2.0 * f_l,
                            format!("2f = {}", format_length(2.0 * f_l)),
                            Color32::from_rgba_unmultiplied(255, 165, 110, 180),
                        ));
                    }
                    if lens.focal_length.is_some() || matches!(source, Source::Spherical { .. }) {
                        let inv_z_img = thin_lens_inv_image_distance(f_l_opt, &source);
                        guides.xz_marginal_rays = Some((lens.radius, inv_z_img));
                    }
                }
                if let Some((z_osa, r_osa, _)) = self.osa_params(lens) {
                    guides.xz_osa_guide = Some((z_osa, r_osa));
                }
            }
            PlaneMode::Xy => {
                if self.show_mask_overlay
                    && let Some(mask) = self.current_mask()
                {
                    let z = self.z_mm.max(0.1) * 1e-3;
                    let (is_circle, half_0) = match mask.shape {
                        SourceMaskShape::Circle { radius } => (true, radius),
                        SourceMaskShape::Square { width } => (false, 0.5 * width),
                    };
                    let half_size = thin_lens_ray_radius(half_0, z, f_l_opt, &source);
                    let (center_x, center_y) = match source {
                        Source::Plane {
                            theta_x, theta_y, ..
                        } => (theta_x.sin() * z, theta_y.sin() * z),
                        Source::Spherical { x_s, y_s, z_s, .. } => {
                            let zs = z_s.max(1e-9);
                            (-x_s * z / zs, -y_s * z / zs)
                        }
                        Source::Gaussian { .. } => (0.0, 0.0),
                    };
                    let label = format!("Маска: ~{}", format_length(2.0 * half_size));
                    guides.xy_mask_overlay = Some(XyMaskOverlay {
                        is_circle,
                        half_size,
                        center_x,
                        center_y,
                        label,
                    });
                }
            }
        }
        guides
    }

    pub fn schematic_info(&self, lens: &Lens) -> SchematicBenchInfo {
        let lens_kind_label = lens.kind.label();
        let mask = self.current_mask();
        SchematicBenchInfo {
            lens_kind_label,
            focal_length_design: lens.focal_length,
            focal_length_lambda: self.effective_focal_at_lambda(lens),
            z_obs: self.z_mm * 1e-3,
            is_xz: self.plane_mode == PlaneMode::Xz,
            xz_z_range: if self.plane_mode == PlaneMode::Xz {
                Some((self.camera.x_min, self.camera.x_max))
            } else {
                None
            },
            mask_shape: mask.map(|m| m.shape),
            mask_z_src: mask.map_or(0.0, |m| m.z_src),
            source_label: self.source_kind.label(),
            is_pinholes: matches!(lens.geometry, LensGeometry::Pinholes(_)),
            is_rect: matches!(lens.geometry, LensGeometry::Rect { .. }),
            osa_z: self.osa_enabled.then(|| (self.osa_z_mm * 1e-3).max(1e-4)),
            osa_cs_ratio: if self.osa_enabled {
                self.osa_central_stop_ratio
            } else {
                0.0
            },
        }
    }

    /// Current OSA `(z_osa, r_osa, r_cs)` configuration if enabled.
    pub fn current_osa_config(&self, lens: &Lens) -> Option<(f64, f64, f64)> {
        self.osa_params(lens)
    }

    fn osa_params(&self, lens: &Lens) -> Option<(f64, f64, f64)> {
        if !self.osa_enabled {
            return None;
        }
        let z_osa = (self.osa_z_mm * 1e-3).max(1e-4);
        let r_osa = (0.5 * self.osa_diameter_mm * 1e-3).max(1e-5);
        let r_cs = (self.osa_central_stop_ratio.clamp(0.0, 0.9) * lens.radius).max(0.0);
        Some((z_osa, r_osa, r_cs))
    }

    fn central_stop_radius(&self, lens: &Lens) -> f64 {
        self.osa_params(lens).map_or(0.0, |(_, _, r_cs)| r_cs)
    }

    fn auto_configure_osa(&mut self, lens: &Lens) {
        let source = self.current_source();
        let f_eff = self.effective_focal_at_lambda(lens).or(lens.focal_length);
        let z_focus_eff = f_eff
            .and_then(|f| thin_lens_image_distance(f, &source))
            .filter(|&z| z > 0.0)
            .or(f_eff)
            .unwrap_or(self.z_mm.max(10.0) * 1e-3);
        self.osa_central_stop_ratio = 0.40;
        self.osa_z_mm = (0.75 * z_focus_eff * 1e3).max(0.5);
        self.osa_diameter_mm = (0.30 * 2.0 * lens.radius * 1e3).max(0.05);
    }

    fn current_source(&self) -> Source {
        match self.source_kind {
            SourceKind::Plane => Source::Plane {
                amplitude: self.amplitude,
                theta_x: self.theta_x_mrad * 1e-3,
                theta_y: self.theta_y_mrad * 1e-3,
            },
            SourceKind::Spherical => Source::Spherical {
                amplitude: self.amplitude,
                x_s: self.src_x_mm * 1e-3,
                y_s: self.src_y_mm * 1e-3,
                z_s: self.src_z_mm.max(0.1) * 1e-3,
            },
            SourceKind::Gaussian => Source::Gaussian {
                amplitude: self.amplitude,
                waist: self.gauss_waist_mm.max(0.01) * 1e-3,
                z_0: self.gauss_z0_mm * 1e-3,
                x_s: self.src_x_mm * 1e-3,
                y_s: self.src_y_mm * 1e-3,
            },
        }
    }

    fn current_mask(&self) -> Option<SourceMask> {
        match self.mask_kind {
            MaskKind::None => None,
            MaskKind::Circle => Some(SourceMask {
                shape: SourceMaskShape::Circle {
                    radius: 0.5 * self.mask_size_mm.max(0.05) * 1e-3,
                },
                z_src: self.mask_z_mm.max(0.0) * 1e-3,
            }),
            MaskKind::Square => Some(SourceMask {
                shape: SourceMaskShape::Square {
                    width: self.mask_size_mm.max(0.05) * 1e-3,
                },
                z_src: self.mask_z_mm.max(0.0) * 1e-3,
            }),
        }
    }

    fn compute_l2_key(&self, lens_version: u64) -> u64 {
        let mut h = DefaultHasher::new();
        lens_version.hash(&mut h);
        (self.source_kind as u8).hash(&mut h);
        self.amplitude.to_bits().hash(&mut h);
        self.theta_x_mrad.to_bits().hash(&mut h);
        self.theta_y_mrad.to_bits().hash(&mut h);
        self.src_x_mm.to_bits().hash(&mut h);
        self.src_y_mm.to_bits().hash(&mut h);
        self.src_z_mm.to_bits().hash(&mut h);
        self.gauss_waist_mm.to_bits().hash(&mut h);
        self.gauss_z0_mm.to_bits().hash(&mut h);
        (self.mask_kind as u8).hash(&mut h);
        self.mask_size_mm.to_bits().hash(&mut h);
        self.mask_z_mm.to_bits().hash(&mut h);
        self.osa_enabled.hash(&mut h);
        self.osa_central_stop_ratio.to_bits().hash(&mut h);
        self.osa_z_mm.to_bits().hash(&mut h);
        self.osa_diameter_mm.to_bits().hash(&mut h);
        self.lambda_nm.to_bits().hash(&mut h);
        h.finish().max(1)
    }

    fn uses_2d_ring_gpu_fallback(&self, lens: &Lens) -> bool {
        let non_axi_mask = self
            .cached_mask
            .as_ref()
            .is_some_and(|m| !m.is_axisymmetric());
        let non_paraxial = self.paraxial_shift_if_supported(lens, self.z_mm.max(0.1) * 1e-3).is_none();
        let tilted_in_xz = self.plane_mode == PlaneMode::Xz
            && self.source_kind == SourceKind::Plane
            && (self.theta_x_mrad.abs() > 1e-9 || self.theta_y_mrad.abs() > 1e-9);
        matches!(
            lens.geometry,
            LensGeometry::Rings(_) | LensGeometry::IdealLens { .. }
        ) && (non_axi_mask || non_paraxial || tilted_in_xz)
    }

    fn ensure_l2_cache(&mut self, engine: &GpuDiffractionEngine, lens: &Lens, lens_version: u64) {
        let key = self.compute_l2_key(lens_version);
        if key == self.cached_l2_key {
            return;
        }
        let lambda = self.lambda_nm * 1e-9;
        let source = self.current_source();
        self.cached_mask = self
            .current_mask()
            .map(|m| m.prepare(lambda, lens.radius));

        self.cached_pinholes = None;
        self.cached_osa_tight = None;
        self.cached_asm_spectrum = None;
        self.cached_osa_asm_spectrum = None;
        self.cached_asm_field = None;
        self.last_error = None;

        let r_cs = self.central_stop_radius(lens);
        if let LensGeometry::Pinholes(pinholes) = &lens.geometry {
            let filtered: Vec<_> = if r_cs > 0.0 {
                pinholes
                    .iter()
                    .copied()
                    .filter(|p| p.x.hypot(p.y) >= r_cs)
                    .collect()
            } else {
                pinholes.clone()
            };
            let weights = prepare_pinhole_weights_masked(
                &filtered,
                lambda,
                lens.lambda_0,
                &source,
                self.cached_mask.as_ref(),
            );
            match engine.upload_pinhole_weights(&weights, lambda) {
                Ok(cache) => self.cached_pinholes = Some(cache),
                Err(e) => self.last_error = Some(e.to_string()),
            }
        }

        self.cached_quad_nodes = None;
        self.cached_quad_key = 0;
        self.cached_osa_quad_nodes = None;
        self.cached_osa_quad_key = 0;
        self.active_job = None;
        self.cached_l2_key = key;
        if self.render_mode == BenchRenderMode::Interactive {
            self.need_render = true;
        }
    }

    fn ensure_2d_ring_pinholes_cache(&mut self, engine: &GpuDiffractionEngine, lens: &Lens) {
        if self.cached_pinholes.is_some() {
            return;
        }
        let lambda = self.lambda_nm * 1e-9;
        let source = self.current_source();
        let r_cs = self.central_stop_radius(lens);
        match &lens.geometry {
            LensGeometry::Rings(rings) => {
                let effective_rings = apply_central_stop_to_rings(rings, r_cs);
                let weights = expand_rings_to_2d_pinhole_weights(
                    &effective_rings,
                    lambda,
                    lens.lambda_0,
                    &source,
                    self.cached_mask.as_ref(),
                    MAX_2D_RING_QUAD_POINTS,
                );
                match engine.upload_pinhole_weights(&weights, lambda) {
                    Ok(cache) => self.cached_pinholes = Some(cache),
                    Err(e) => self.last_error = Some(e.to_string()),
                }
            }
            LensGeometry::IdealLens {
                radius,
                focal_length,
            } => {
                let weights = expand_ideal_lens_to_2d_pinhole_weights_annular(
                    *radius,
                    r_cs,
                    *focal_length,
                    lambda,
                    &source,
                    self.cached_mask.as_ref(),
                    MAX_2D_RING_QUAD_POINTS,
                );
                match engine.upload_pinhole_weights(&weights, lambda) {
                    Ok(cache) => self.cached_pinholes = Some(cache),
                    Err(e) => self.last_error = Some(e.to_string()),
                }
            }
            _ => {}
        }
    }

    fn select_asm_grid(
        &self,
        lens: &Lens,
        lambda: f64,
        bounds: (f64, f64, f64, f64),
        target_w: usize,
        target_h: usize,
        is_preview: bool,
    ) -> Option<(usize, f64)> {
        let (x_min, x_max, y_min, y_max) = bounds;
        let bound = match self.cached_mask.as_ref() {
            Some(m) if m.hard_clip_square_half_width().is_some() => {
                lens.radius.min(m.hard_clip_square_half_width().unwrap())
            }
            Some(m) if m.hard_clip_circle_radius().is_some() => {
                lens.radius.min(m.hard_clip_circle_radius().unwrap())
            }
            _ => lens.radius,
        }
        .max(1e-9);

        let cam_extent = x_min
            .abs()
            .max(x_max.abs())
            .max(y_min.abs())
            .max(y_max.abs());
        let mut half_l = 2.0 * bound;
        while half_l < cam_extent * 1.02 {
            half_l *= 2.0;
            if half_l > 64.0 * bound {
                return None;
            }
        }

        let mut dx_nyquist = if let Some(f_design) = lens.focal_length {
            let f_eff = if matches!(lens.kind, LensKind::IdealLens) {
                f_design
            } else {
                f_design * (lens.lambda_0 / lambda)
            };
            0.5 * lambda * f_eff.abs() / bound
        } else {
            bound / 64.0
        };

        if let Source::Plane {
            theta_x, theta_y, ..
        } = self.current_source()
        {
            let sin_t = theta_x.sin().hypot(theta_y.sin());
            if sin_t > 1e-12 {
                dx_nyquist = dx_nyquist.min(0.5 * lambda / sin_t);
            }
        }

        let cam_dx = ((x_max - x_min).abs() / (target_w.max(1) as f64))
            .min((y_max - y_min).abs() / (target_h.max(1) as f64));
        let candidates: &[usize] = if is_preview {
            &[256, 512, 1024]
        } else {
            &[256, 512, 1024, 2048]
        };

        for &n_fft in candidates {
            let dx_asm = (2.0 * half_l) / (n_fft as f64);
            if dx_asm <= dx_nyquist * 1.05 && dx_asm <= cam_dx * 2.5 {
                return Some((n_fft, half_l));
            }
        }
        None
    }

    fn paraxial_shift_if_supported(&self, lens: &Lens, z: f64) -> Option<(f64, f64)> {
        if let Some(mask) = &self.cached_mask
            && !mask.is_axisymmetric()
        {
            return None;
        }
        let source = self.current_source();
        match source {
            Source::Plane {
                theta_x, theta_y, ..
            } => {
                let sin_x = theta_x.sin();
                let sin_y = theta_y.sin();
                let na = lens.metrics.numerical_aperture.unwrap_or(0.0);
                if sin_x.hypot(sin_y) <= 0.12 && na <= 0.25 {
                    Some((sin_x * z, sin_y * z))
                } else if sin_x == 0.0 && sin_y == 0.0 {
                    Some((0.0, 0.0))
                } else {
                    None
                }
            }
            Source::Spherical { x_s, y_s, .. } | Source::Gaussian { x_s, y_s, .. } => {
                if x_s == 0.0 && y_s == 0.0 {
                    Some((0.0, 0.0))
                } else {
                    None
                }
            }
        }
    }

    fn ensure_quad_nodes_cache(
        &mut self,
        engine: &GpuDiffractionEngine,
        lens: &Lens,
        max_rho: f64,
        z_ref: f64,
    ) {
        let mut h = DefaultHasher::new();
        self.cached_l2_key.hash(&mut h);
        let qkey = h.finish().max(1);

        let valid = self.cached_quad_nodes.as_ref().is_some_and(|c| {
            self.cached_quad_key == qkey
                && max_rho <= c.max_rho_valid()
                && z_ref >= c.z_min_valid() * 0.9
        });
        if valid {
            return;
        }

        let lambda = self.lambda_nm * 1e-9;
        let source = self.current_source();
        let mask = self.cached_mask.as_ref();
        let r_cs = self.central_stop_radius(lens);
        let nodes = match &lens.geometry {
            LensGeometry::Rings(rings) => {
                let effective_rings = apply_central_stop_to_rings(rings, r_cs);
                expand_rings_to_quad_nodes_masked(
                    &effective_rings,
                    lambda,
                    lens.lambda_0,
                    &source,
                    max_rho,
                    z_ref,
                    mask,
                )
            }
            LensGeometry::IdealLens {
                radius,
                focal_length,
            } => expand_ideal_lens_to_quad_nodes_annular(
                *radius,
                r_cs,
                *focal_length,
                lambda,
                &source,
                max_rho,
                z_ref,
                mask,
            ),
            _ => Vec::new(),
        };
        match engine.upload_quad_nodes(&nodes, lambda, max_rho, z_ref) {
            Ok(cache) => {
                self.cached_quad_nodes = Some(cache);
                self.cached_quad_key = qkey;
            }
            Err(e) => self.last_error = Some(e.to_string()),
        }
    }

    fn ensure_osa_quad_nodes_cache(
        &mut self,
        engine: &GpuDiffractionEngine,
        lens: &Lens,
        dz_eff: f64,
        max_rho: f64,
    ) {
        let Some((z_osa, r_osa, _)) = self.osa_params(lens) else {
            return;
        };
        let lambda = self.lambda_nm * 1e-9;
        let f_eff = self.effective_focal_at_lambda(lens);
        let source = self.current_source();
        let z_img = f_eff
            .and_then(|f| thin_lens_image_distance(f, &source))
            .filter(|&z| z > 0.0)
            .or(f_eff);
        let n_sub = osa_radial_subintervals(r_osa, z_img, z_osa, dz_eff, max_rho, lambda);

        let mut h = DefaultHasher::new();
        self.cached_l2_key.hash(&mut h);
        n_sub.hash(&mut h);
        let key = h.finish().max(1);

        if self.cached_osa_quad_nodes.is_some() && self.cached_osa_quad_key == key {
            return;
        }
        self.ensure_quad_nodes_cache(engine, lens, r_osa.max(1e-6), z_osa);
        let Some(lens_cache) = self.cached_quad_nodes.as_ref() else {
            return;
        };
        let (rhos, r_weights) = make_gl8_radial_grid(r_osa, n_sub);
        match engine.propagate_cached_quad_nodes_1d(lens_cache, &rhos, z_osa) {
            Ok(field_osa) => {
                let osa_nodes = build_osa_quad_nodes(&rhos, &r_weights, &field_osa);
                match engine.upload_quad_nodes(&osa_nodes, lambda, r_osa, 1e-4) {
                    Ok(cache) => {
                        self.cached_osa_quad_nodes = Some(cache);
                        self.cached_osa_quad_key = key;
                    }
                    Err(e) => self.last_error = Some(e.to_string()),
                }
            }
            Err(e) => self.last_error = Some(e.to_string()),
        }
    }

    fn osa_fresnel_key(&self, k_s1: usize, r_osa: f64) -> u64 {
        let mut h = DefaultHasher::new();
        self.cached_l2_key.hash(&mut h);
        k_s1.hash(&mut h);
        r_osa.to_bits().hash(&mut h);
        h.finish().max(1)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_osa_fresnel_stage2(
        &mut self,
        tight: &CachedOsaTightField,
        d_foc: Option<f64>,
        lambda: f64,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        out_width: usize,
        out_height: usize,
        is_xz: bool,
        is_preview: bool,
        started_at: Instant,
    ) {
        if is_xz {
            let z_min = x_min;
            let z_max = x_max;
            let phys_x_min = y_min;
            let phys_x_max = y_max;
            let nz_out = out_width;
            let nx_out = out_height;
            let dz_step = if nz_out <= 1 {
                0.0
            } else {
                (z_max - z_min) / ((nz_out - 1) as f64)
            };
            let prepared = prepare_osa_stage1(
                &tight.field,
                tight.k_s1,
                tight.dx_s1,
                tight.r_osa,
                d_foc,
                lambda,
            );
            let cols: Vec<Vec<Complex64>> = (0..nz_out)
                .into_par_iter()
                .map(|iz| {
                    let z = z_min + (iz as f64) * dz_step;
                    let dz = z - tight.z_osa;
                    if dz.abs() < 2e-4 {
                        let k_s1 = tight.k_s1;
                        let cy = k_s1 / 2;
                        let dx_out = if nx_out <= 1 {
                            0.0
                        } else {
                            (phys_x_max - phys_x_min) / ((nx_out - 1) as f64)
                        };
                        (0..nx_out)
                            .map(|ix| {
                                let x = phys_x_min + (ix as f64) * dx_out;
                                if x.abs() > tight.r_osa {
                                    return Complex64::ZERO;
                                }
                                let fx = (x + tight.r_osa) / tight.dx_s1;
                                let x0 = (fx.floor() as usize).min(k_s1.saturating_sub(1));
                                let x1 = (x0 + 1).min(k_s1.saturating_sub(1));
                                let t = (fx - (x0 as f64)).clamp(0.0, 1.0);
                                tight.field[cy * k_s1 + x0].scale(1.0 - t)
                                    + tight.field[cy * k_s1 + x1].scale(t)
                            })
                            .collect()
                    } else {
                        fresnel_osa_propagate_x_line_prepared(
                            &prepared,
                            lambda,
                            dz,
                            phys_x_min,
                            phys_x_max,
                            nx_out,
                        )
                    }
                })
                .collect();
            let mut data_h = Vec::with_capacity(nz_out * nx_out);
            let mut intens_h = Vec::with_capacity(nz_out * nx_out);
            for ix in 0..nx_out {
                for col in &cols {
                    let u = col[ix];
                    data_h.push(u);
                    intens_h.push(u.norm_sqr());
                }
            }
            self.last_solver_label = "RS+OSA FFT (1D XZ)".to_string();
            self.finish_field_with_intensity(
                nz_out,
                nx_out,
                data_h,
                intens_h,
                z_min,
                z_max,
                phys_x_min,
                phys_x_max,
                true,
                is_preview,
                started_at,
            );
        } else {
            let z = self.z_mm.max(0.1) * 1e-3;
            let dz = (z - tight.z_osa).max(1e-5);
            let out_grid = Grid2D {
                x_min,
                x_max,
                y_min,
                y_max,
                nx: out_width,
                ny: out_height,
            };
            let (data, intensity, solver_label) = fresnel_osa_propagate_xy_general(
                &tight.field,
                tight.k_s1,
                tight.dx_s1,
                tight.r_osa,
                d_foc,
                lambda,
                dz,
                &out_grid,
                !is_preview,
            );
            self.last_solver_label = solver_label;
            self.finish_field_with_intensity(
                out_width,
                out_height,
                data,
                intensity,
                x_min,
                x_max,
                y_min,
                y_max,
                false,
                is_preview,
                started_at,
            );
        }
    }

    fn trigger_render(
        &mut self,
        engine: &GpuDiffractionEngine,
        lens: &Lens,
        is_preview: bool,
        target_w: usize,
        target_h: usize,
        bounds: (f64, f64, f64, f64),
    ) {
        let (x_min, x_max, y_min, y_max) = bounds;
        let lambda = self.lambda_nm * 1e-9;
        let source = self.current_source();
        let t0 = Instant::now();
        self.last_error = None;

        let use_ssaa = self.anti_aliasing && !is_preview && target_w <= 1024 && target_h <= 1024;
        let (rw, rh) = if use_ssaa {
            (target_w * 2, target_h * 2)
        } else {
            (target_w, target_h)
        };

        match self.plane_mode {
            PlaneMode::Xy => {
                let z = self.z_mm.max(0.1) * 1e-3;

                let out_grid = Grid2D {
                    x_min,
                    x_max,
                    y_min,
                    y_max,
                    nx: target_w,
                    ny: target_h,
                };

                if matches!(
                    lens.geometry,
                    LensGeometry::Rings(_) | LensGeometry::IdealLens { .. }
                ) && self.uses_2d_ring_gpu_fallback(lens)
                {
                    if let Some((n_fft, half_l)) =
                        self.select_asm_grid(lens, lambda, bounds, target_w, target_h, is_preview)
                    {
                        let l2_key = self.cached_l2_key;
                        let half_l_bits = half_l.to_bits();
                        let need_spec = self.cached_asm_spectrum.as_ref().is_none_or(|s| {
                            s.l2_key != l2_key || s.n_fft != n_fft || s.half_l_bits != half_l_bits
                        });
                        if need_spec {
                            let aperture = build_aperture_grid_2d(
                                lens,
                                lambda,
                                &source,
                                self.cached_mask.as_ref(),
                                n_fft,
                                half_l,
                                self.central_stop_radius(lens),
                            );
                            let spectrum = compute_asm_spectrum(&aperture, n_fft);
                            self.cached_asm_spectrum = Some(CachedAsmSpectrum {
                                l2_key,
                                n_fft,
                                half_l_bits,
                                spectrum,
                            });
                            self.cached_osa_asm_spectrum = None;
                            self.cached_asm_field = None;
                        }

                        let osa = self.osa_params(lens);
                        let after_osa = osa.filter(|&(z_osa, _, _)| z > z_osa + 1e-6);

                        let z_bits = z.to_bits();
                        let need_field = self.cached_asm_field.as_ref().is_none_or(|f| {
                            f.l2_key != l2_key
                                || f.n_fft != n_fft
                                || f.half_l_bits != half_l_bits
                                || f.z_bits != z_bits
                        });
                        if need_field {
                            let field_opt = if let Some((z_osa, r_osa, _)) = after_osa {
                                let need_osa_spec =
                                    self.cached_osa_asm_spectrum.as_ref().is_none_or(|s| {
                                        s.l2_key != l2_key
                                            || s.n_fft != n_fft
                                            || s.half_l_bits != half_l_bits
                                    });
                                if need_osa_spec && let Some(spec) = &self.cached_asm_spectrum {
                                    let mut field_at_osa = propagate_asm_from_spectrum(
                                        &spec.spectrum,
                                        n_fft,
                                        half_l,
                                        lambda,
                                        z_osa,
                                    );
                                    apply_circular_aperture_2d(
                                        &mut field_at_osa,
                                        n_fft,
                                        half_l,
                                        r_osa,
                                    );
                                    let osa_spec = compute_asm_spectrum(&field_at_osa, n_fft);
                                    self.cached_osa_asm_spectrum = Some(CachedAsmSpectrum {
                                        l2_key,
                                        n_fft,
                                        half_l_bits,
                                        spectrum: osa_spec,
                                    });
                                }
                                self.cached_osa_asm_spectrum.as_ref().map(|osa_spec| {
                                    propagate_asm_from_spectrum(
                                        &osa_spec.spectrum,
                                        n_fft,
                                        half_l,
                                        lambda,
                                        z - z_osa,
                                    )
                                })
                            } else {
                                self.cached_asm_spectrum.as_ref().map(|spec| {
                                    propagate_asm_from_spectrum(
                                        &spec.spectrum,
                                        n_fft,
                                        half_l,
                                        lambda,
                                        z,
                                    )
                                })
                            };
                            if let Some(field) = field_opt {
                                self.cached_asm_field = Some(CachedAsmField {
                                    l2_key,
                                    n_fft,
                                    half_l_bits,
                                    z_bits,
                                    field,
                                });
                            }
                        }

                        if let Some(asm_field) = &self.cached_asm_field {
                            let (data, intensity) = resample_asm_field_to_grid(
                                &asm_field.field,
                                n_fft,
                                half_l,
                                &out_grid,
                            );
                            self.last_solver_label = if after_osa.is_some() {
                                format!("FFT+OSA (2D ASM {n_fft}²)")
                            } else {
                                format!("FFT (2D ASM {n_fft}²)")
                            };
                            self.finish_field_with_intensity(
                                target_w, target_h, data, intensity, x_min, x_max, y_min, y_max,
                                false, is_preview, t0,
                            );
                            return;
                        }
                    } else {
                        self.ensure_2d_ring_pinholes_cache(engine, lens);
                        self.last_solver_label = "RS (2D GPU)".to_string();
                    }
                } else if matches!(lens.geometry, LensGeometry::Pinholes(_)) {
                    self.last_solver_label = "RS (Pinholes GPU)".to_string();
                }

                if self.cached_pinholes.is_some() {
                    let after_osa = self.osa_params(lens).filter(|&(z_osa, _, _)| z > z_osa + 1e-6);
                    if let Some((z_osa, r_osa, _)) = after_osa {
                        let f_eff = self.effective_focal_at_lambda(lens).or(lens.focal_length);
                        let d_foc = f_eff
                            .and_then(|f| thin_lens_image_distance(f, &source))
                            .or(f_eff)
                            .map(|zi| zi - z_osa);
                        let (k_s1, dx_s1, tight_grid) = select_osa_stage1_grid(r_osa, !is_preview);
                        let key = self.osa_fresnel_key(k_s1, r_osa);
                        if let Some(tight) = self.cached_osa_tight.take()
                            && tight.key == key
                        {
                            self.finish_osa_fresnel_stage2(
                                &tight, d_foc, lambda, x_min, x_max, y_min, y_max, target_w,
                                target_h, false, is_preview, t0,
                            );
                            self.cached_osa_tight = Some(tight);
                            return;
                        }
                        if let Some(cache) = &self.cached_pinholes {
                            let job = engine.begin_pinhole_xy_job(cache, &tight_grid, z_osa);
                            self.active_job = Some(ActivePinholeJob {
                                job,
                                x_min,
                                x_max,
                                y_min,
                                y_max,
                                out_width: target_w,
                                out_height: target_h,
                                ssaa: false,
                                is_xz: false,
                                is_preview,
                                started_at: t0,
                                osa_stage1: Some(OsaStage1Meta {
                                    key,
                                    k_s1,
                                    dx_s1,
                                    r_osa,
                                    z_osa,
                                    d_foc,
                                    lambda,
                                }),
                            });
                            return;
                        }
                    }
                    let grid = Grid2D {
                        x_min,
                        x_max,
                        y_min,
                        y_max,
                        nx: rw,
                        ny: rh,
                    };
                    if let Some(cache) = &self.cached_pinholes {
                        let job = engine.begin_pinhole_xy_job(cache, &grid, z);
                        self.active_job = Some(ActivePinholeJob {
                            job,
                            x_min,
                            x_max,
                            y_min,
                            y_max,
                            out_width: target_w,
                            out_height: target_h,
                            ssaa: use_ssaa,
                            is_xz: false,
                            is_preview,
                            started_at: t0,
                            osa_stage1: None,
                        });
                    }
                    return;
                }

                match &lens.geometry {
                    LensGeometry::Rings(_) | LensGeometry::IdealLens { .. } => {
                        if let Some((shift_x, shift_y)) = self.paraxial_shift_if_supported(lens, z) {
                            let corners = [
                                (x_min - shift_x).hypot(y_min - shift_y),
                                (x_max - shift_x).hypot(y_min - shift_y),
                                (x_min - shift_x).hypot(y_max - shift_y),
                                (x_max - shift_x).hypot(y_max - shift_y),
                            ];
                            let rho_max = corners.into_iter().fold(0.0_f64, f64::max).max(1e-9);
                            let n_prof = PROFILE_1D_SAMPLES.max(target_w.max(target_h));
                            let rhos: Vec<f64> = (0..n_prof)
                                .map(|i| rho_max * (i as f64) / ((n_prof - 1) as f64))
                                .collect();
                            let after_osa =
                                self.osa_params(lens).filter(|&(z_osa, _, _)| z > z_osa + 1e-6);
                            let prop_res = if let Some((z_osa, _, _)) = after_osa {
                                self.ensure_osa_quad_nodes_cache(engine, lens, z - z_osa, rho_max);
                                let Some(osa_cache) = self.cached_osa_quad_nodes.as_ref() else {
                                    return;
                                };
                                self.last_solver_label = "RS+OSA (1D GPU)".to_string();
                                engine.propagate_cached_quad_nodes_1d(osa_cache, &rhos, z - z_osa)
                            } else {
                                self.ensure_quad_nodes_cache(engine, lens, rho_max, z);
                                let Some(cache) = self.cached_quad_nodes.as_ref() else {
                                    return;
                                };
                                self.last_solver_label = "RS (1D GPU)".to_string();
                                engine.propagate_cached_quad_nodes_1d(cache, &rhos, z)
                            };
                            match prop_res {
                                Ok(profile) => {
                                    let (data, intensity) = expand_1d_profile_to_2d_aa(
                                        &profile,
                                        rho_max,
                                        &out_grid,
                                        shift_x,
                                        shift_y,
                                        self.anti_aliasing && !is_preview,
                                    );
                                    self.finish_field_with_intensity(
                                        target_w, target_h, data, intensity, x_min, x_max, y_min,
                                        y_max, false, is_preview, t0,
                                    );
                                }
                                Err(e) => self.last_error = Some(e.to_string()),
                            }
                        }
                    }
                    LensGeometry::Rect { .. } => {
                        let data = propagate_xy_grid(lens, lambda, &source, &out_grid, z);
                        let intensity = data.iter().map(|u| u.norm_sqr()).collect();
                        self.last_solver_label = "Fresnel (Rect CPU)".to_string();
                        self.finish_field_with_intensity(
                            target_w, target_h, data, intensity, x_min, x_max, y_min, y_max,
                            false, is_preview, t0,
                        );
                    }
                    LensGeometry::Pinholes(_) => {}
                }
            }
            PlaneMode::Xz => {
                // Horizontal XZ: bounds are (z_min, z_max, x_min, x_max)
                let z_min = x_min.max(0.0);
                let z_max = x_max.max(z_min + 1e-4);
                let phys_x_min = y_min;
                let phys_x_max = y_max;
                let nz_out = target_w;
                let nx_out = target_h;
                let nz_raw = rw;
                let nx_raw = rh;

                if matches!(
                    lens.geometry,
                    LensGeometry::Rings(_) | LensGeometry::IdealLens { .. }
                ) && self.uses_2d_ring_gpu_fallback(lens)
                {
                    self.ensure_2d_ring_pinholes_cache(engine, lens);
                    self.last_solver_label = "RS (2D GPU)".to_string();
                } else if matches!(lens.geometry, LensGeometry::Pinholes(_)) {
                    self.last_solver_label = "RS (Pinholes GPU)".to_string();
                }

                if self.cached_pinholes.is_some() {
                    if let Some((z_osa, r_osa, _)) =
                        self.osa_params(lens).filter(|&(z_osa, _, _)| z_max > z_osa + 1e-6)
                    {
                        let f_eff = self.effective_focal_at_lambda(lens).or(lens.focal_length);
                        let d_foc = f_eff
                            .and_then(|f| thin_lens_image_distance(f, &source))
                            .or(f_eff)
                            .map(|zi| zi - z_osa);
                        let (k_s1, dx_s1, tight_grid) = select_osa_stage1_grid(r_osa, !is_preview);
                        let key = self.osa_fresnel_key(k_s1, r_osa);
                        if let Some(tight) = self.cached_osa_tight.take()
                            && tight.key == key
                        {
                            self.finish_osa_fresnel_stage2(
                                &tight, d_foc, lambda, z_min, z_max, phys_x_min, phys_x_max,
                                nz_out, nx_out, true, is_preview, t0,
                            );
                            self.cached_osa_tight = Some(tight);
                            return;
                        }
                        if let Some(cache) = &self.cached_pinholes {
                            let job = engine.begin_pinhole_xy_job(cache, &tight_grid, z_osa);
                            self.active_job = Some(ActivePinholeJob {
                                job,
                                x_min: z_min,
                                x_max: z_max,
                                y_min: phys_x_min,
                                y_max: phys_x_max,
                                out_width: nz_out,
                                out_height: nx_out,
                                ssaa: false,
                                is_xz: true,
                                is_preview,
                                started_at: t0,
                                osa_stage1: Some(OsaStage1Meta {
                                    key,
                                    k_s1,
                                    dx_s1,
                                    r_osa,
                                    z_osa,
                                    d_foc,
                                    lambda,
                                }),
                            });
                            return;
                        }
                    }
                    if let Some(cache) = &self.cached_pinholes {
                        let job = engine.begin_pinhole_xz_job(
                            cache, phys_x_min, phys_x_max, nx_raw, 0.0, z_min, z_max, nz_raw,
                        );
                        self.active_job = Some(ActivePinholeJob {
                            job,
                            x_min: z_min,
                            x_max: z_max,
                            y_min: phys_x_min,
                            y_max: phys_x_max,
                            out_width: nz_out,
                            out_height: nx_out,
                            ssaa: use_ssaa,
                            is_xz: true,
                            is_preview,
                            started_at: t0,
                            osa_stage1: None,
                        });
                    }
                    return;
                }

                match &lens.geometry {
                    LensGeometry::Rings(_) | LensGeometry::IdealLens { .. } => {
                        let max_rho = phys_x_min.abs().max(phys_x_max.abs()).max(1e-9);
                        let raw_res = if let Some((z_osa, _, _)) =
                            self.osa_params(lens).filter(|&(z_osa, _, _)| z_max > z_osa + 1e-6)
                        {
                            let dz_eff = if z_min > z_osa + 1e-6 {
                                z_min - z_osa
                            } else {
                                ((z_max - z_osa) * 0.05).max(1e-3)
                            };
                            self.ensure_osa_quad_nodes_cache(engine, lens, dz_eff, max_rho);
                            if z_min > z_osa + 1e-6 {
                                let Some(osa_cache) = self.cached_osa_quad_nodes.as_ref() else {
                                    return;
                                };
                                self.last_solver_label = "RS+OSA (1D XZ GPU)".to_string();
                                engine.propagate_cached_quad_nodes_xz(
                                    osa_cache,
                                    phys_x_min,
                                    phys_x_max,
                                    nx_raw,
                                    z_min - z_osa,
                                    z_max - z_osa,
                                    nz_raw,
                                )
                            } else {
                                self.ensure_quad_nodes_cache(engine, lens, max_rho, z_min);
                                let (Some(lens_cache), Some(osa_cache)) = (
                                    self.cached_quad_nodes.as_ref(),
                                    self.cached_osa_quad_nodes.as_ref(),
                                ) else {
                                    return;
                                };
                                let dz = if nz_raw <= 1 {
                                    0.0
                                } else {
                                    (z_max - z_min) / ((nz_raw - 1) as f64)
                                };
                                let nz_before = (0..nz_raw)
                                    .take_while(|&iz| z_min + (iz as f64) * dz <= z_osa + 1e-9)
                                    .count();
                                let nz_after = nz_raw - nz_before;
                                self.last_solver_label = "RS+OSA (1D XZ GPU)".to_string();
                                if nz_before == 0 {
                                    engine.propagate_cached_quad_nodes_xz(
                                        osa_cache,
                                        phys_x_min,
                                        phys_x_max,
                                        nx_raw,
                                        (z_min - z_osa).max(1e-5),
                                        (z_max - z_osa).max(2e-5),
                                        nz_raw,
                                    )
                                } else if nz_after == 0 {
                                    engine.propagate_cached_quad_nodes_xz(
                                        lens_cache, phys_x_min, phys_x_max, nx_raw, z_min, z_max,
                                        nz_raw,
                                    )
                                } else {
                                    let z_b_max = z_min + ((nz_before - 1) as f64) * dz;
                                    let z_a_min =
                                        (z_min + (nz_before as f64) * dz - z_osa).max(1e-5);
                                    let z_a_max = (z_max - z_osa).max(z_a_min + 1e-5);
                                    match (
                                        engine.propagate_cached_quad_nodes_xz(
                                            lens_cache, phys_x_min, phys_x_max, nx_raw, z_min,
                                            z_b_max, nz_before,
                                        ),
                                        engine.propagate_cached_quad_nodes_xz(
                                            osa_cache, phys_x_min, phys_x_max, nx_raw, z_a_min,
                                            z_a_max, nz_after,
                                        ),
                                    ) {
                                        (Ok(mut before), Ok(after)) => {
                                            before.extend(after);
                                            Ok(before)
                                        }
                                        (Err(e), _) | (_, Err(e)) => Err(e),
                                    }
                                }
                            }
                        } else {
                            self.ensure_quad_nodes_cache(engine, lens, max_rho, z_min);
                            let Some(cache) = self.cached_quad_nodes.as_ref() else {
                                return;
                            };
                            self.last_solver_label = "RS (1D XZ GPU)".to_string();
                            engine.propagate_cached_quad_nodes_xz(
                                cache, phys_x_min, phys_x_max, nx_raw, z_min, z_max, nz_raw,
                            )
                        };
                        match raw_res {
                            Ok(raw) => {
                                let (data_nx_nz, intens_nx_nz) = if use_ssaa {
                                    downsample_2x2(&raw, nx_out, nz_out)
                                } else {
                                    let i = raw.iter().map(|u| u.norm_sqr()).collect();
                                    (raw, i)
                                };
                                let (data_h, intens_h) =
                                    transpose_xz_to_horiz(&data_nx_nz, &intens_nx_nz, nx_out, nz_out);
                                self.finish_field_with_intensity(
                                    nz_out, nx_out, data_h, intens_h, z_min, z_max, phys_x_min,
                                    phys_x_max, true, is_preview, t0,
                                );
                            }
                            Err(e) => self.last_error = Some(e.to_string()),
                        }
                    }
                    LensGeometry::Rect { .. } => {
                        let raw = propagate_xz_slice(
                            lens, lambda, &source, phys_x_min, phys_x_max, nx_out, z_min, z_max,
                            nz_out,
                        );
                        let intens: Vec<f64> = raw.iter().map(|u| u.norm_sqr()).collect();
                        let (data_h, intens_h) =
                            transpose_xz_to_horiz(&raw, &intens, nx_out, nz_out);
                        self.last_solver_label = "Fresnel (Rect CPU)".to_string();
                        self.finish_field_with_intensity(
                            nz_out, nx_out, data_h, intens_h, z_min, z_max, phys_x_min,
                            phys_x_max, true, is_preview, t0,
                        );
                    }
                    LensGeometry::Pinholes(_) => {}
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_field_with_intensity(
        &mut self,
        width: usize,
        height: usize,
        data: Vec<Complex64>,
        intensity: Vec<f64>,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        is_xz: bool,
        is_preview: bool,
        started_at: Instant,
    ) {
        let max_intensity = intensity
            .par_iter()
            .copied()
            .reduce(|| 0.0_f64, f64::max);
        self.field_buffer = Some(FieldBuffer {
            width,
            height,
            data,
            intensity,
            max_intensity,
            x_min,
            x_max,
            y_min,
            y_max,
            is_xz,
            is_preview,
        });
        self.texture_dirty = true;
        self.last_render_ms = started_at.elapsed().as_secs_f64() * 1000.0;
    }

    /// Render the Optical Bench UI and advance GPU/LOD state.
    pub fn show(
        &mut self,
        ui: &mut egui::Ui,
        engine: &GpuDiffractionEngine,
        lens: &Lens,
        lens_version: u64,
        gpu_load_limit_pct: u32,
    ) -> BenchFrameStatus {
        let mut interaction_happened = false;
        let mut render_fixed_clicked = false;

        egui::Panel::left("bench_controls")
            .default_size(320.0)
            .min_size(260.0)
            .resizable(true)
            .show(ui, |ui| {
                ScrollArea::vertical().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.heading("Оптический стенд");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.toggle_value(&mut self.show_schematic, "Схема")
                                .on_hover_text("Открыть наглядную схему оптического стенда");
                        });
                    });
                    ui.add_space(4.0);

                    // --- Render Mode ---
                    ui.horizontal(|ui| {
                        if ui
                            .selectable_value(
                                &mut self.render_mode,
                                BenchRenderMode::Interactive,
                                "Интерактив",
                            )
                            .on_hover_text("Автоматический пересчёт поля при каждом перемещении камеры или изменении параметров")
                            .changed()
                        {
                            self.pixelated = false;
                            self.texture_dirty = true;
                            interaction_happened = true;
                        }
                        if ui
                            .selectable_value(
                                &mut self.render_mode,
                                BenchRenderMode::FixedFrame,
                                "Фикс. кадр",
                            )
                            .on_hover_text("Рендер кадра заданного разрешения (вплоть до 8K) с последующим зумом без пересчёта")
                            .changed()
                        {
                            self.pixelated = true;
                            self.copy_camera_to_fixed_bounds();
                            self.texture_dirty = true;
                        }
                    });

                    ui.separator();
                    // --- Source ---
                    ui.label("Источник освещения");
                    egui::ComboBox::from_label("Тип волны")
                        .selected_text(self.source_kind.label())
                        .show_ui(ui, |ui| {
                            for sk in [SourceKind::Plane, SourceKind::Spherical, SourceKind::Gaussian]
                            {
                                interaction_happened |= ui
                                    .selectable_value(&mut self.source_kind, sk, sk.label())
                                    .changed();
                            }
                        })
                        .response
                        .on_hover_text("Профиль падающей на линзу волны: плоская, точечная сферическая или гауссов пучок");

                    match self.source_kind {
                        SourceKind::Plane => {
                            ui.horizontal(|ui| {
                                ui.label("Наклон θx, θy (мрад):");
                                interaction_happened |= ui
                                    .add(
                                        egui::DragValue::new(&mut self.theta_x_mrad)
                                            .speed(0.2)
                                            .range(-200.0..=200.0),
                                    )
                                    .on_hover_text("Угол наклона плоской волны по оси X (мрад)")
                                    .changed();
                                interaction_happened |= ui
                                    .add(
                                        egui::DragValue::new(&mut self.theta_y_mrad)
                                            .speed(0.2)
                                            .range(-200.0..=200.0),
                                    )
                                    .on_hover_text("Угол наклона плоской волны по оси Y (мрад)")
                                    .changed();
                            });
                        }
                        SourceKind::Spherical => {
                            ui.horizontal(|ui| {
                                ui.label("z_s (мм):");
                                interaction_happened |= ui
                                    .add(
                                        egui::DragValue::new(&mut self.src_z_mm)
                                            .speed(1.0)
                                            .range(1.0..=500_000.0),
                                    )
                                    .on_hover_text("Расстояние от точечного источника до плоскости линзы (z = 0)")
                                    .changed();
                            });
                            ui.horizontal(|ui| {
                                ui.label("xs, ys (мм):");
                                interaction_happened |= ui
                                    .add(
                                        egui::DragValue::new(&mut self.src_x_mm)
                                            .speed(0.05)
                                            .range(-5000.0..=5000.0),
                                    )
                                    .on_hover_text("Поперечное смещение точечного источника по X")
                                    .changed();
                                interaction_happened |= ui
                                    .add(
                                        egui::DragValue::new(&mut self.src_y_mm)
                                            .speed(0.05)
                                            .range(-5000.0..=5000.0),
                                    )
                                    .on_hover_text("Поперечное смещение точечного источника по Y")
                                    .changed();
                            });
                        }
                        SourceKind::Gaussian => {
                            ui.horizontal(|ui| {
                                ui.label("Перетяжка w0 (мм):");
                                interaction_happened |= ui
                                    .add(
                                        egui::DragValue::new(&mut self.gauss_waist_mm)
                                            .speed(0.05)
                                            .range(0.02..=1000.0),
                                    )
                                    .on_hover_text("Радиус перетяжки гауссова пучка (1/e по амплитуде)")
                                    .changed();
                            });
                            ui.horizontal(|ui| {
                                ui.label("Смещение z0 (мм):");
                                interaction_happened |= ui
                                    .add(
                                        egui::DragValue::new(&mut self.gauss_z0_mm)
                                            .speed(1.0)
                                            .range(-100_000.0..=100_000.0),
                                    )
                                    .on_hover_text("Положение перетяжки относительно плоскости линзы")
                                    .changed();
                            });
                        }
                    }

                    // --- Source Mask ---
                    egui::ComboBox::from_label("Маска источника")
                        .selected_text(self.mask_kind.label())
                        .show_ui(ui, |ui| {
                            for mk in [MaskKind::None, MaskKind::Circle, MaskKind::Square] {
                                interaction_happened |= ui
                                    .selectable_value(&mut self.mask_kind, mk, mk.label())
                                    .changed();
                            }
                        })
                        .response
                        .on_hover_text("Дополнительная диафрагма перед линзой (круг или квадрат)");
                    if self.mask_kind != MaskKind::None {
                        ui.horizontal(|ui| {
                            ui.label("Размер (мм):");
                            interaction_happened |= ui
                                .add(
                                    egui::DragValue::new(&mut self.mask_size_mm)
                                        .speed(0.05)
                                        .range(0.05..=2000.0),
                                )
                                .on_hover_text("Диаметр круглой или сторона квадратной маски")
                                .changed();
                            ui.label("z_src (мм):");
                            interaction_happened |= ui
                                .add(
                                    egui::DragValue::new(&mut self.mask_z_mm)
                                        .speed(0.5)
                                        .range(0.0..=100_000.0),
                                )
                                .on_hover_text("Расстояние от маски до линзы (0 — маска вплотную к линзе)")
                                .changed();
                        });
                    }

                    // --- Order-Sorting Aperture (OSA + Central Stop) ---
                    ui.add_space(4.0);
                    let prev_osa = self.osa_enabled;
                    let osa_toggled = ui
                        .checkbox(&mut self.osa_enabled, "Диафрагма порядков (OSA)")
                        .on_hover_text(
                            "Центральный экран на линзе + диафрагма OSA перед фокусом отсекают 0-й, -1-й и высшие (+3, +5) порядки, оставляя только m = +1",
                        )
                        .changed();
                    if osa_toggled {
                        if !prev_osa && self.osa_enabled {
                            self.auto_configure_osa(lens);
                        }
                        interaction_happened = true;
                    }
                    if self.osa_enabled {
                        ui.horizontal(|ui| {
                            let mut cs_pct = self.osa_central_stop_ratio * 100.0;
                            ui.label("Центр. экран (% D):");
                            if ui
                                .add(
                                    egui::DragValue::new(&mut cs_pct)
                                        .speed(1.0)
                                        .range(0.0..=85.0)
                                        .suffix("%"),
                                )
                                .on_hover_text("Доля диаметра линзы, закрытая центральным непрозрачным экраном (первый элемент OSA)")
                                .changed()
                            {
                                self.osa_central_stop_ratio = cs_pct / 100.0;
                                interaction_happened = true;
                            }
                            if ui
                                .small_button("Авто (m=+1)")
                                .on_hover_text("Автоматически подобрать экран 40%, z_OSA и D_OSA под первый порядок m=+1")
                                .clicked()
                            {
                                self.auto_configure_osa(lens);
                                interaction_happened = true;
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label("z_OSA (мм):");
                            interaction_happened |= ui
                                .add(
                                    egui::DragValue::new(&mut self.osa_z_mm)
                                        .speed(0.5)
                                        .range(0.1..=200_000.0),
                                )
                                .on_hover_text("Положение фильтрующей диафрагмы OSA за линзой")
                                .changed();
                            ui.label("D_OSA (мм):");
                            interaction_happened |= ui
                                .add(
                                    egui::DragValue::new(&mut self.osa_diameter_mm)
                                        .speed(0.05)
                                        .range(0.02..=2000.0),
                                )
                                .on_hover_text("Диаметр отверстия диафрагмы OSA")
                                .changed();
                        });

                        // Warn if mask (or spherical projection on lens) is smaller than OSA central stop
                        if self.mask_kind != MaskKind::None {
                            let r_cs = self.central_stop_radius(lens);
                            if r_cs > 0.0 {
                                let r_mask_0 = 0.5 * self.mask_size_mm * 1e-3;
                                let r_mask_on_lens = if self.source_kind == SourceKind::Spherical
                                    && self.mask_z_mm > 0.0
                                    && self.src_z_mm > self.mask_z_mm
                                {
                                    r_mask_0 * (self.src_z_mm / (self.src_z_mm - self.mask_z_mm))
                                } else {
                                    r_mask_0
                                };
                                let completely_blocked = match self.mask_kind {
                                    MaskKind::Circle => r_mask_on_lens <= r_cs,
                                    MaskKind::Square => {
                                        r_mask_on_lens * std::f64::consts::SQRT_2 <= r_cs
                                    }
                                    MaskKind::None => false,
                                };
                                if completely_blocked {
                                    ui.colored_label(
                                        Color32::from_rgb(255, 165, 60),
                                        format!(
                                            "⚠ Маска на линзе (~{}) меньше центр. экрана OSA ({}) — пучок полностью перекрыт!",
                                            format_length(2.0 * r_mask_on_lens),
                                            format_length(2.0 * r_cs),
                                        ),
                                    );
                                } else if self.mask_kind == MaskKind::Square
                                    && r_mask_on_lens < r_cs
                                {
                                    ui.colored_label(
                                        Color32::from_rgb(255, 195, 90),
                                        format!(
                                            "⚠ Маска на линзе (~{}) меньше центр. экрана OSA ({}) — почти весь свет перекрыт.",
                                            format_length(2.0 * r_mask_on_lens),
                                            format_length(2.0 * r_cs),
                                        ),
                                    );
                                }
                            }
                        }
                    }

                    ui.separator();
                    // --- Wavelength ---
                    ui.horizontal(|ui| {
                        ui.label("λ (нм):");
                        let lambda_changed = ui
                            .add(
                                egui::Slider::new(&mut self.lambda_nm, 10.0..=1500.0)
                                    .logarithmic(true),
                            )
                            .on_hover_text("Длина волны наблюдения (от 10 нм рентген/EUV до 1500 нм ИК)")
                            .changed();
                        if lambda_changed {
                            interaction_happened = true;
                            if self.palette == Palette::Wavelength {
                                self.texture_dirty = true;
                            }
                        }
                        if ui
                            .button("= λ0")
                            .on_hover_text("Установить длину волны равной расчётной λ0 линзы")
                            .clicked()
                        {
                            self.lambda_nm = lens.lambda_0 * 1e9;
                            interaction_happened = true;
                            if self.palette == Palette::Wavelength {
                                self.texture_dirty = true;
                            }
                        }
                    });

                    ui.separator();
                    // --- Observation plane ---
                    ui.label("Плоскость наблюдения");
                    ui.horizontal(|ui| {
                        if ui
                            .selectable_value(&mut self.plane_mode, PlaneMode::Xy, "Плоскость XY")
                            .on_hover_text("Поперечное сечение пучка на заданном расстоянии z")
                            .changed()
                        {
                            self.reset_camera(lens);
                            interaction_happened = true;
                        }
                        if ui
                            .selectable_value(&mut self.plane_mode, PlaneMode::Xz, "Сечение XZ")
                            .on_hover_text("Продольное сечение распространения пучка вдоль оси z")
                            .changed()
                        {
                            self.reset_camera(lens);
                            interaction_happened = true;
                        }
                    });

                    match self.plane_mode {
                        PlaneMode::Xy => {
                            let f_l_opt = self.effective_focal_at_lambda(lens);
                            let z_img_opt = if self.source_kind == SourceKind::Spherical {
                                f_l_opt
                                    .and_then(|f| thin_lens_image_distance(f, &self.current_source()))
                                    .filter(|&z| z > 0.0)
                            } else {
                                None
                            };
                            if let Some(f0) = lens.focal_length {
                                let f0_mm = f0 * 1e3;
                                ui.horizontal(|ui| {
                                    if ui.button("0.5 f0").on_hover_text("Половина фокусного расстояния линзы").clicked() {
                                        self.z_mm = 0.5 * f0_mm;
                                        interaction_happened = true;
                                    }
                                    if ui.button("1.0 f0").on_hover_text("Фокус линзы f0").clicked() {
                                        self.z_mm = f0_mm;
                                        interaction_happened = true;
                                    }
                                    if ui.button("2.0 f0").on_hover_text("Двойной фокус линзы 2·f0").clicked() {
                                        self.z_mm = 2.0 * f0_mm;
                                        interaction_happened = true;
                                    }
                                });
                            }
                            if self.source_kind == SourceKind::Spherical {
                                if let Some(z_img) = z_img_opt {
                                    let z_img_mm = z_img * 1e3;
                                    ui.horizontal(|ui| {
                                        if ui.button("0.5 z_img").on_hover_text("0.5 расстояния до фокуса изображения объекта").clicked() {
                                            self.z_mm = 0.5 * z_img_mm;
                                            interaction_happened = true;
                                        }
                                        if ui.button("1.0 z_img").on_hover_text("Плоскость резкого изображения точечного объекта z_img").clicked() {
                                            self.z_mm = z_img_mm;
                                            interaction_happened = true;
                                        }
                                        if ui.button("2.0 z_img").on_hover_text("Двойное расстояние изображения 2·z_img").clicked() {
                                            self.z_mm = 2.0 * z_img_mm;
                                            interaction_happened = true;
                                        }
                                    });
                                } else {
                                    ui.small("z_s ≤ f(λ): нет действит. фокуса объекта");
                                }
                            }
                            if let Some(f0) = lens.focal_length {
                                let f0_mm = f0 * 1e3;
                                let max_z_mm = (3.0 * f0_mm)
                                    .max(z_img_opt.map_or(0.0, |z| 2.5 * z * 1e3))
                                    .max(10.0);
                                interaction_happened |= ui
                                    .add(
                                        egui::Slider::new(
                                            &mut self.z_mm,
                                            (0.1 * f0_mm).max(0.5)..=max_z_mm,
                                        )
                                        .text("z (мм)"),
                                    )
                                    .on_hover_text("Расстояние от линзы до плоскости экрана XY")
                                    .changed();
                            } else {
                                interaction_happened |= ui
                                    .add(
                                        egui::Slider::new(&mut self.z_mm, 1.0..=50_000.0)
                                            .logarithmic(true)
                                            .text("z (мм)"),
                                    )
                                    .on_hover_text("Расстояние от апертуры до плоскости экрана XY")
                                    .changed();
                            }
                        }
                        PlaneMode::Xz => {
                            if self.render_mode == BenchRenderMode::Interactive {
                                ui.horizontal(|ui| {
                                    ui.label("z_min..z_max (мм):");
                                    let c1 = ui
                                        .add(
                                            egui::DragValue::new(&mut self.xz_z_min_mm)
                                                .speed(0.5)
                                                .range(0.0..=100_000.0),
                                        )
                                        .on_hover_text("Левая граница сечения XZ (от 0 мм)")
                                        .changed();
                                    let c2 = ui
                                        .add(
                                            egui::DragValue::new(&mut self.xz_z_max_mm)
                                                .speed(0.5)
                                                .range(1.0..=200_000.0),
                                        )
                                        .on_hover_text("Правая граница сечения XZ")
                                        .changed();
                                    if c1 || c2 {
                                        self.camera.x_min = self.xz_z_min_mm.max(0.0) * 1e-3;
                                        self.camera.x_max =
                                            (self.xz_z_max_mm.max(self.xz_z_min_mm + 0.5)) * 1e-3;
                                        interaction_happened = true;
                                    }
                                });
                            }
                        }
                    }

                    if self.render_mode == BenchRenderMode::Interactive {
                        ui.horizontal(|ui| {
                            ui.label("Разрешение:");
                            for r in [256usize, 512, 768, 1024] {
                                interaction_happened |= ui
                                    .selectable_value(&mut self.full_resolution, r, format!("{r}"))
                                    .on_hover_text("Сетка расчёта поля в интерактивном режиме (пикс.)")
                                    .changed();
                            }
                        });
                    } else {
                        ui.separator();
                        ui.label("Параметры фиксированного кадра");
                        ui.horizontal(|ui| {
                            ui.label("Размер (пикс.):");
                            ui.add(
                                egui::DragValue::new(&mut self.fixed_width)
                                    .speed(16)
                                    .range(32..=8192),
                            )
                            .on_hover_text("Ширина фиксированного кадра в пикселях (до 8192)");
                            ui.label("×");
                            ui.add(
                                egui::DragValue::new(&mut self.fixed_height)
                                    .speed(16)
                                    .range(32..=8192),
                            )
                            .on_hover_text("Высота фиксированного кадра в пикселях (до 8192)");
                        });
                        ui.horizontal(|ui| {
                            for (lbl, sz) in [("1K", 1024), ("2K", 2048), ("4K", 4096), ("8K", 8192)] {
                                if ui.small_button(lbl).on_hover_text("Установить квадратное разрешение кадра").clicked() {
                                    self.fixed_width = sz;
                                    self.fixed_height = sz;
                                }
                            }
                        });
                        if self.plane_mode == PlaneMode::Xy {
                            ui.horizontal(|ui| {
                                ui.label("Центр x, y (мм):");
                                ui.add(
                                    egui::DragValue::new(&mut self.fixed_center_x_mm)
                                        .speed(0.02)
                                        .range(-10_000.0..=10_000.0),
                                )
                                .on_hover_text("Координата X центра кадра");
                                ui.add(
                                    egui::DragValue::new(&mut self.fixed_center_y_mm)
                                        .speed(0.02)
                                        .range(-10_000.0..=10_000.0),
                                )
                                .on_hover_text("Координата Y центра кадра");
                            });
                            ui.horizontal(|ui| {
                                ui.label("Окно W×H (мм):");
                                ui.add(
                                    egui::DragValue::new(&mut self.fixed_width_mm)
                                        .speed(0.02)
                                        .range(0.001..=10_000.0),
                                )
                                .on_hover_text("Физическая ширина области кадра");
                                ui.add(
                                    egui::DragValue::new(&mut self.fixed_height_mm)
                                        .speed(0.02)
                                        .range(0.001..=10_000.0),
                                )
                                .on_hover_text("Физическая высота области кадра");
                            });
                        } else {
                            ui.horizontal(|ui| {
                                ui.label("±x (мм):");
                                ui.add(
                                    egui::DragValue::new(&mut self.fixed_xz_x_half_mm)
                                        .speed(0.05)
                                        .range(0.01..=5000.0),
                                )
                                .on_hover_text("Половина поперечной ширины сечения XZ");
                            });
                            ui.horizontal(|ui| {
                                ui.label("z_min..z_max (мм):");
                                ui.add(
                                    egui::DragValue::new(&mut self.fixed_xz_z_min_mm)
                                        .speed(0.5)
                                        .range(0.0..=100_000.0),
                                )
                                .on_hover_text("Начальное расстояние z сечения XZ (от 0 мм)");
                                ui.add(
                                    egui::DragValue::new(&mut self.fixed_xz_z_max_mm)
                                        .speed(0.5)
                                        .range(0.2..=200_000.0),
                                )
                                .on_hover_text("Конечное расстояние z сечения XZ");
                            });
                        }
                        ui.horizontal(|ui| {
                            if ui.button("Из текущего вида").on_hover_text("Скопировать границы текущей области просмотра").clicked() {
                                self.copy_camera_to_fixed_bounds();
                            }
                            if ui.button("Отрендерить кадр").on_hover_text("Запустить точный расчёт фиксированного кадра").clicked() {
                                render_fixed_clicked = true;
                            }
                        });
                    }

                    ui.separator();
                    // --- Display (L4) & AA ---
                    ui.label("Визуализация (L4)");
                    interaction_happened |= ui
                        .checkbox(&mut self.anti_aliasing, "Антиалиасинг (сглаживание муара)")
                        .on_hover_text("Субпиксельное сглаживание при отображении высокочастотных колец")
                        .changed();
                    self.texture_dirty |= ui
                        .checkbox(&mut self.pixelated, "Чёткие пиксели (Nearest)")
                        .on_hover_text("Отключить линейную интерполяцию текстуры при сильном увеличении")
                        .changed();
                    if self.plane_mode == PlaneMode::Xz {
                        ui.checkbox(&mut self.show_focus_guides, "Пунктир фокусов f0 / f(λ) / 2f")
                            .on_hover_text("Показывать направляющие линии фокусов и краевых лучей в сечении XZ");
                    } else if self.mask_kind != MaskKind::None {
                        ui.checkbox(&mut self.show_mask_overlay, "Контур маски (лин. оптика)")
                            .on_hover_text("Показывать расчётный геометрический контур маски на экране XY");
                    }

                    ui.horizontal(|ui| {
                        ui.label("Яркость:");
                        self.texture_dirty |= ui
                            .selectable_value(
                                &mut self.norm_mode,
                                NormalizationMode::AutoMax,
                                "Авто (I/Imax)",
                            )
                            .on_hover_text("Нормировать каждый кадр на его собственный пик интенсивности")
                            .changed();
                        self.texture_dirty |= ui
                            .selectable_value(
                                &mut self.norm_mode,
                                NormalizationMode::AbsoluteEye,
                                "Абсолютная (глаз)",
                            )
                            .on_hover_text("Фиксированная шкала яркости для сравнения светосилы разных линз")
                            .changed();
                    });
                    if self.norm_mode == NormalizationMode::AbsoluteEye {
                        self.texture_dirty |= ui
                            .add(
                                egui::Slider::new(&mut self.exposure, 1e-4..=1e4)
                                    .logarithmic(true)
                                    .text("Экспозиция"),
                            )
                            .on_hover_text("Множитель яркости в режиме абсолютной шкалы")
                            .changed();
                    }

                    ui.horizontal(|ui| {
                        self.texture_dirty |= ui
                            .selectable_value(&mut self.display_mode, DisplayMode::Linear, "Linear")
                            .on_hover_text("Линейная шкала интенсивности |U|²")
                            .changed();
                        self.texture_dirty |= ui
                            .selectable_value(&mut self.display_mode, DisplayMode::Log, "Log")
                            .on_hover_text("Логарифмическая шкала (делает слабые боковые порядки и кольца хорошо видимыми)")
                            .changed();
                        self.texture_dirty |= ui
                            .selectable_value(&mut self.display_mode, DisplayMode::Phase, "Phase")
                            .on_hover_text("Визуализация фазы комплексного поля arg(U) цветом")
                            .changed();
                    });
                    if self.display_mode == DisplayMode::Log {
                        self.texture_dirty |= ui
                            .add(
                                egui::Slider::new(&mut self.log_gamma, 10.0..=100_000.0)
                                    .logarithmic(true)
                                    .text("γ"),
                            )
                            .on_hover_text("Динамический диапазон логарифмической компрессии")
                            .changed();
                    }
                    if self.display_mode != DisplayMode::Phase {
                        ui.horizontal(|ui| {
                            self.texture_dirty |= ui
                                .selectable_value(&mut self.palette, Palette::Wavelength, "Спектр")
                                .on_hover_text("Цвет соответствует длине волны λ")
                                .changed();
                            self.texture_dirty |= ui
                                .selectable_value(&mut self.palette, Palette::Grayscale, "Ч/Б")
                                .on_hover_text("Оттенки серого")
                                .changed();
                            self.texture_dirty |= ui
                                .selectable_value(&mut self.palette, Palette::Inferno, "Inferno")
                                .on_hover_text("Перцептивно-равномерная палитра Inferno")
                                .changed();
                        });
                    }

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button("Reset View").on_hover_text("Сбросить масштаб и центр камеры к фокусу").clicked() {
                            if self.render_mode == BenchRenderMode::FixedFrame
                                && let Some(buf) = &self.field_buffer
                            {
                                self.camera = ViewportCamera {
                                    x_min: buf.x_min,
                                    x_max: buf.x_max,
                                    y_min: buf.y_min,
                                    y_max: buf.y_max,
                                };
                            } else {
                                self.reset_camera(lens);
                                interaction_happened = true;
                            }
                        }
                        if ui.button("К фокусу f0 / λ0").on_hover_text("Вернуться к расчётным λ0, f0 и стандартному зуму").clicked() {
                            self.jump_to_design_focus(lens);
                            interaction_happened = true;
                        }
                    });
                    if let Some(active) = &self.active_job {
                        ui.add_space(4.0);
                        let p = active.job.progress();
                        let eta_str = if p > 0.01 && p < 1.0 {
                            let eta = active.started_at.elapsed().as_secs_f64() * (1.0 - p as f64) / (p as f64);
                            format!(" (~{})", format_eta(eta))
                        } else {
                            String::new()
                        };
                        ui.add(
                            egui::ProgressBar::new(p).text(format!(
                                "{}/{} отв.{eta_str}",
                                active.job.done_holes(),
                                active.job.total_holes()
                            )),
                        );
                    } else if !self.last_solver_label.is_empty() {
                        ui.add_space(4.0);
                        ui.small(format!(
                            "Решатель: {} ({:.1} мс)",
                            self.last_solver_label, self.last_render_ms
                        ));
                    }
                    if let Some((ok, msg)) = &self.save_status {
                        let col = if *ok {
                            Color32::from_rgb(120, 220, 140)
                        } else {
                            Color32::RED
                        };
                        ui.small(egui::RichText::new(msg).color(col));
                    }
                });
            });

        let is_fixed_frame = self.render_mode == BenchRenderMode::FixedFrame;
        let guides = self.build_guides(lens);
        let mut vp_out = super::viewport::ViewportOutput::default();
        egui::CentralPanel::default().show(ui, |ui| {
            vp_out = show_viewport(
                ui,
                &mut self.camera,
                self.plane_mode == PlaneMode::Xz,
                is_fixed_frame,
                self.texture.as_ref(),
                self.field_buffer.as_ref(),
                &guides,
            );
        });

        // Top-left PNG Save button over viewport
        if self.field_buffer.is_some() && vp_out.view_rect.width() > 80.0 {
            egui::Area::new(ui.scope_id().with("bench_save_png_btn"))
                .order(egui::Order::Foreground)
                .fixed_pos(vp_out.view_rect.left_top() + egui::vec2(10.0, 10.0))
                .show(ui.ctx(), |ui| {
                    if ui
                        .small_button("Сохранить")
                        .on_hover_text("Сохранить текущее изображение без потерь в формате PNG")
                        .clicked()
                        && let Some(buf) = &self.field_buffer
                    {
                        let img = field_to_color_image(
                            buf.width,
                            buf.height,
                            &buf.data,
                            &buf.intensity,
                            buf.max_intensity,
                            self.display_mode,
                            self.log_gamma,
                            self.palette,
                            self.norm_mode,
                            self.exposure,
                            self.lambda_nm,
                        );
                        match save_color_image_png_dialog(&img, "diffraction_bench.png") {
                            Ok(Some(path)) => {
                                self.save_status = Some((true, format!("Сохранено: {path}")));
                            }
                            Ok(None) => {}
                            Err(e) => {
                                self.save_status = Some((false, e));
                            }
                        }
                    }
                });
        }

        if self.show_schematic {
            let info = self.schematic_info(lens);
            show_schematic_window(ui.ctx(), &mut self.show_schematic, &info);
        }

        // In FixedFrame mode, panning/zooming never triggers recomputation!
        if !is_fixed_frame && vp_out.camera_changed {
            interaction_happened = true;
        }
        if !is_fixed_frame && interaction_happened {
            self.last_interaction = Some(Instant::now());
            self.need_render = true;
            self.force_full_next = false;
        }

        // L2 cache sync
        self.ensure_l2_cache(engine, lens, lens_version);

        // Check GPU duty-cycle cooldown
        let now = Instant::now();
        let gpu_throttled = if gpu_load_limit_pct >= 100 {
            self.next_gpu_allowed_at = None;
            false
        } else if let Some(allowed_at) = self.next_gpu_allowed_at
            && now < allowed_at
        {
            ui.ctx().request_repaint_after(allowed_at - now);
            true
        } else {
            false
        };

        // Render dispatch
        if !gpu_throttled {
            if is_fixed_frame {
                if render_fixed_clicked {
                    let bounds = match self.plane_mode {
                        PlaneMode::Xy => {
                            let cx = self.fixed_center_x_mm * 1e-3;
                            let cy = self.fixed_center_y_mm * 1e-3;
                            let hw = 0.5 * self.fixed_width_mm.max(1e-4) * 1e-3;
                            let hh = 0.5 * self.fixed_height_mm.max(1e-4) * 1e-3;
                            (cx - hw, cx + hw, cy - hh, cy + hh)
                        }
                        PlaneMode::Xz => {
                            let xh = self.fixed_xz_x_half_mm.max(1e-4) * 1e-3;
                            let z0 = self.fixed_xz_z_min_mm.max(0.0) * 1e-3;
                            let z1 =
                                self.fixed_xz_z_max_mm.max(self.fixed_xz_z_min_mm + 0.1) * 1e-3;
                            (z0, z1, -xh, xh)
                        }
                    };
                    self.camera = ViewportCamera {
                        x_min: bounds.0,
                        x_max: bounds.1,
                        y_min: bounds.2,
                        y_max: bounds.3,
                    };
                    let t_gpu = Instant::now();
                    self.trigger_render(
                        engine,
                        lens,
                        false,
                        self.fixed_width.clamp(32, 8192),
                        self.fixed_height.clamp(32, 8192),
                        bounds,
                    );
                    if self.active_job.is_none() && gpu_load_limit_pct < 100 {
                        let cooldown = compute_gpu_cooldown(t_gpu.elapsed(), gpu_load_limit_pct);
                        self.next_gpu_allowed_at = Some(Instant::now() + cooldown);
                    }
                }
            } else if self.need_render {
                let is_preview = !self.force_full_next
                    && self
                        .last_interaction
                        .is_some_and(|t| t.elapsed() < Duration::from_millis(LOD_SETTLE_MS));
                self.need_render = false;
                self.force_full_next = false;
                let res = if is_preview {
                    (self.full_resolution / 4).max(64)
                } else {
                    self.full_resolution.max(64)
                };
                let bounds = (
                    self.camera.x_min,
                    self.camera.x_max,
                    self.camera.y_min,
                    self.camera.y_max,
                );
                let t_gpu = Instant::now();
                self.trigger_render(engine, lens, is_preview, res, res, bounds);
                if self.active_job.is_none() && gpu_load_limit_pct < 100 {
                    let cooldown = compute_gpu_cooldown(t_gpu.elapsed(), gpu_load_limit_pct);
                    self.next_gpu_allowed_at = Some(Instant::now() + cooldown);
                }
            } else if self.active_job.is_none()
                && self.field_buffer.as_ref().is_some_and(|b| b.is_preview)
                && let Some(t) = self.last_interaction
            {
                if t.elapsed() >= Duration::from_millis(LOD_SETTLE_MS) {
                    let res = self.full_resolution.max(64);
                    let bounds = (
                        self.camera.x_min,
                        self.camera.x_max,
                        self.camera.y_min,
                        self.camera.y_max,
                    );
                    let t_gpu = Instant::now();
                    self.trigger_render(engine, lens, false, res, res, bounds);
                    if self.last_error.is_some() {
                        self.last_interaction = None;
                    }
                    if self.active_job.is_none() && gpu_load_limit_pct < 100 {
                        let cooldown = compute_gpu_cooldown(t_gpu.elapsed(), gpu_load_limit_pct);
                        self.next_gpu_allowed_at = Some(Instant::now() + cooldown);
                    }
                } else {
                    ui.ctx().request_repaint_after(Duration::from_millis(30));
                }
            }
        }

        // Step incremental pinhole job in time-budgeted GPU bursts
        if !gpu_throttled && let Some(mut active) = self.active_job.take() {
            let budget = if gpu_load_limit_pct >= 100 {
                Duration::from_millis(35)
            } else {
                let ms = (28 * gpu_load_limit_pct / 100).clamp(8, 25) as u64;
                Duration::from_millis(ms)
            };
            let t_gpu = Instant::now();
            let mut finished_raw: Option<Vec<Complex64>> = None;
            let mut had_err: Option<String> = None;
            loop {
                match engine.step_pinhole_job(&mut active.job, 2) {
                    Ok(Some(raw)) => {
                        finished_raw = Some(raw);
                        break;
                    }
                    Ok(None) => {
                        if t_gpu.elapsed() >= budget {
                            break;
                        }
                    }
                    Err(e) => {
                        had_err = Some(e.to_string());
                        break;
                    }
                }
            }

            if let Some(e) = had_err {
                self.last_error = Some(e);
            } else if let Some(raw) = finished_raw {
                if let Some(meta) = active.osa_stage1 {
                    let tight = CachedOsaTightField {
                        key: meta.key,
                        k_s1: meta.k_s1,
                        dx_s1: meta.dx_s1,
                        r_osa: meta.r_osa,
                        z_osa: meta.z_osa,
                        field: raw,
                    };
                    self.finish_osa_fresnel_stage2(
                        &tight,
                        meta.d_foc,
                        meta.lambda,
                        active.x_min,
                        active.x_max,
                        active.y_min,
                        active.y_max,
                        active.out_width,
                        active.out_height,
                        active.is_xz,
                        active.is_preview,
                        active.started_at,
                    );
                    self.cached_osa_tight = Some(tight);
                } else {
                    let (data, intensity) = if active.is_xz {
                        let nx_out = active.out_height;
                        let nz_out = active.out_width;
                        let (d_nx_nz, i_nx_nz) = if active.ssaa {
                            downsample_2x2(&raw, nx_out, nz_out)
                        } else {
                            let i = raw.iter().map(|u| u.norm_sqr()).collect();
                            (raw, i)
                        };
                        transpose_xz_to_horiz(&d_nx_nz, &i_nx_nz, nx_out, nz_out)
                    } else if active.ssaa {
                        downsample_2x2(&raw, active.out_width, active.out_height)
                    } else {
                        let i = raw.iter().map(|u| u.norm_sqr()).collect();
                        (raw, i)
                    };
                    self.finish_field_with_intensity(
                        active.out_width,
                        active.out_height,
                        data,
                        intensity,
                        active.x_min,
                        active.x_max,
                        active.y_min,
                        active.y_max,
                        active.is_xz,
                        active.is_preview,
                        active.started_at,
                    );
                }
                if gpu_load_limit_pct < 100 {
                    let cooldown = compute_gpu_cooldown(t_gpu.elapsed(), gpu_load_limit_pct);
                    self.next_gpu_allowed_at = Some(Instant::now() + cooldown);
                }
            } else {
                self.active_job = Some(active);
                if gpu_load_limit_pct < 100 {
                    let _ = engine.wait_idle();
                    let cooldown = compute_gpu_cooldown(t_gpu.elapsed(), gpu_load_limit_pct);
                    self.next_gpu_allowed_at = Some(Instant::now() + cooldown);
                    ui.ctx().request_repaint_after(cooldown);
                } else {
                    ui.ctx().request_repaint();
                }
            }
        }

        // L4 texture update (downsample display texture only if > max_texture_dimension_2d)
        if self.texture_dirty
            && let Some(buf) = &self.field_buffer
        {
            self.texture_dirty = false;
            let max_tex = (engine.device().limits().max_texture_dimension_2d as usize).min(4096);
            let image = if buf.width <= max_tex && buf.height <= max_tex {
                field_to_color_image(
                    buf.width,
                    buf.height,
                    &buf.data,
                    &buf.intensity,
                    buf.max_intensity,
                    self.display_mode,
                    self.log_gamma,
                    self.palette,
                    self.norm_mode,
                    self.exposure,
                    self.lambda_nm,
                )
            } else {
                let scale = ((buf.width.max(buf.height)) as f64 / (max_tex as f64)).ceil() as usize;
                let dw = (buf.width / scale.max(1)).max(1);
                let dh = (buf.height / scale.max(1)).max(1);
                let mut d_sub = Vec::with_capacity(dw * dh);
                let mut i_sub = Vec::with_capacity(dw * dh);
                for iy in 0..dh {
                    let sy = (iy * buf.height) / dh;
                    for ix in 0..dw {
                        let sx = (ix * buf.width) / dw;
                        let idx = sy * buf.width + sx;
                        d_sub.push(buf.data[idx]);
                        i_sub.push(buf.intensity[idx]);
                    }
                }
                field_to_color_image(
                    dw,
                    dh,
                    &d_sub,
                    &i_sub,
                    buf.max_intensity,
                    self.display_mode,
                    self.log_gamma,
                    self.palette,
                    self.norm_mode,
                    self.exposure,
                    self.lambda_nm,
                )
            };
            let tex_opts = if self.pixelated {
                TextureOptions::NEAREST
            } else {
                TextureOptions::LINEAR
            };
            match &mut self.texture {
                Some(tex) => tex.set(image, tex_opts),
                None => {
                    self.texture = Some(ui.ctx().load_texture("bench_field_tex", image, tex_opts));
                }
            }
        }

        BenchFrameStatus {
            cursor: vp_out.cursor,
            render_ms: self.last_render_ms,
            solver_label: self.last_solver_label.clone(),
            job_progress: self.active_job.as_ref().map(|j| {
                let p = j.job.progress();
                let eta = (p > 0.01 && p < 1.0).then(|| {
                    j.started_at.elapsed().as_secs_f64() * (1.0 - p as f64) / (p as f64)
                });
                (p, j.job.done_holes(), j.job.total_holes(), eta)
            }),
            is_preview: self.field_buffer.as_ref().is_some_and(|b| b.is_preview),
            is_xz: self.plane_mode == PlaneMode::Xz,
            error: self.last_error.clone(),
        }
    }
}

/// Thin-lens image distance `z_img` for a given focal length `f_lambda` and `Source`.
/// Returns `None` when a spherical source sits at `z_s == f_lambda` (collimated beam).
pub fn thin_lens_image_distance(f_lambda: f64, source: &Source) -> Option<f64> {
    match *source {
        Source::Spherical { z_s, .. } => {
            let denom = z_s - f_lambda;
            if denom.abs() <= 1e-9 * f_lambda.abs().max(1.0) {
                None
            } else {
                Some((f_lambda * z_s) / denom)
            }
        }
        Source::Plane { .. } | Source::Gaussian { .. } => Some(f_lambda),
    }
}

/// Inverse thin-lens image distance `1 / z_img` (`0` for collimated, `< 0` for diverging).
pub fn thin_lens_inv_image_distance(f_lambda: Option<f64>, source: &Source) -> f64 {
    match (f_lambda, *source) {
        (Some(f), Source::Spherical { z_s, .. }) => (1.0 / f) - (1.0 / z_s.max(1e-9)),
        (Some(f), _) => 1.0 / f,
        (None, Source::Spherical { z_s, .. }) => -1.0 / z_s.max(1e-9),
        (None, _) => 0.0,
    }
}

/// Geometric linear-optics beam/mask half-size at plane `z` for initial half-size `r_0`.
pub fn thin_lens_ray_radius(r_0: f64, z: f64, f_lambda: Option<f64>, source: &Source) -> f64 {
    r_0 * (1.0 - z * thin_lens_inv_image_distance(f_lambda, source)).abs()
}

/// Compute duty-cycle GPU cooldown duration for a target GPU load limit in `10..=100%`.
pub fn compute_gpu_cooldown(gpu_elapsed: Duration, limit_pct: u32) -> Duration {
    if limit_pct >= 100 {
        return Duration::ZERO;
    }
    let pct = limit_pct.clamp(10, 99) as f64;
    let duty_idle = gpu_elapsed.as_secs_f64() * (100.0 - pct) / pct;
    Duration::from_secs_f64(duty_idle.clamp(0.001, 0.5))
}

/// Transpose a row-major `XZ` field (`iz * nx + ix`) into horizontal orientation (`ix * nz + iz`)
/// so `z` runs left-to-right and `x` runs bottom-to-top.
fn transpose_xz_to_horiz(
    data: &[Complex64],
    intensity: &[f64],
    nx: usize,
    nz: usize,
) -> (Vec<Complex64>, Vec<f64>) {
    let total = nx * nz;
    let mut out_d = vec![Complex64::ZERO; total];
    let mut out_i = vec![0.0_f64; total];
    out_d
        .par_chunks_mut(nz)
        .zip(out_i.par_chunks_mut(nz))
        .enumerate()
        .for_each(|(ix, (d_row, i_row))| {
            for iz in 0..nz {
                let src = iz * nx + ix;
                d_row[iz] = data[src];
                i_row[iz] = intensity[src];
            }
        });
    (out_d, out_i)
}

/// Box-average 2x2 intensity blocks to suppress Moire aliasing in 2D renders.
fn downsample_2x2(
    raw: &[Complex64],
    out_w: usize,
    out_h: usize,
) -> (Vec<Complex64>, Vec<f64>) {
    let raw_w = out_w * 2;
    let total = out_w * out_h;
    let mut data = vec![Complex64::ZERO; total];
    let mut intensity = vec![0.0_f64; total];
    data.par_chunks_mut(out_w)
        .zip(intensity.par_chunks_mut(out_w))
        .enumerate()
        .for_each(|(iy, (d_row, i_row))| {
            let r0 = (2 * iy) * raw_w;
            let r1 = (2 * iy + 1) * raw_w;
            for ix in 0..out_w {
                let x0 = 2 * ix;
                let u00 = raw[r0 + x0];
                let u10 = raw[r0 + x0 + 1];
                let u01 = raw[r1 + x0];
                let u11 = raw[r1 + x0 + 1];
                d_row[ix] = (u00 + u10 + u01 + u11).scale(0.25);
                i_row[ix] = 0.25 * (u00.norm_sqr() + u10.norm_sqr() + u01.norm_sqr() + u11.norm_sqr());
            }
        });
    (data, intensity)
}

/// Expand a 1D radial complex profile `U(rho)` into a 2D `XY` grid with optional
/// prefix-sum radial box anti-aliasing (eliminates Moire patterns when rings are finer than pixels).
pub fn expand_1d_profile_to_2d_aa(
    profile: &[Complex64],
    rho_max: f64,
    grid: &Grid2D,
    shift_x: f64,
    shift_y: f64,
    anti_aliasing: bool,
) -> (Vec<Complex64>, Vec<f64>) {
    let n = profile.len();
    let total = grid.nx * grid.ny;
    if n == 0 || total == 0 {
        return (vec![Complex64::ZERO; total], vec![0.0; total]);
    }
    if n == 1 || rho_max <= 0.0 {
        let i0 = profile[0].norm_sqr();
        return (vec![profile[0]; total], vec![i0; total]);
    }

    let dx = grid.dx();
    let dy = grid.dy();
    let dr_table = rho_max / ((n - 1) as f64);
    let scale = 1.0 / dr_table;
    let r_foot = 0.5 * dx.hypot(dy);

    // Prefix sum of |U(rho_k)|^2 for O(1) radial box-averaging when r_foot > dr_table
    let prefix: Vec<f64> = if anti_aliasing {
        let mut p = Vec::with_capacity(n + 1);
        p.push(0.0);
        let mut acc = 0.0;
        for u in profile {
            acc += u.norm_sqr();
            p.push(acc);
        }
        p
    } else {
        Vec::new()
    };

    let sample_field = |rho: f64| -> Complex64 {
        let pos = (rho * scale).clamp(0.0, (n - 1) as f64);
        let i1 = (pos.floor() as usize).min(n - 2);
        let t = pos - (i1 as f64);
        let i0 = i1.saturating_sub(1);
        let i2 = i1 + 1;
        let i3 = (i1 + 2).min(n - 1);
        catmull_rom_complex(profile[i0], profile[i1], profile[i2], profile[i3], t)
    };

    let mut data = vec![Complex64::ZERO; total];
    let mut intensity = vec![0.0_f64; total];
    data.par_chunks_mut(grid.nx)
        .zip(intensity.par_chunks_mut(grid.nx))
        .enumerate()
        .for_each(|(iy, (d_row, i_row))| {
            let cy = grid.y_min + (iy as f64) * dy - shift_y;
            for ix in 0..grid.nx {
                let cx = grid.x_min + (ix as f64) * dx - shift_x;
                let rho = cx.hypot(cy);
                let u_center = sample_field(rho);

                let intens = if !anti_aliasing {
                    u_center.norm_sqr()
                } else if r_foot > 1.2 * dr_table {
                    let r_lo = (rho - r_foot).max(0.0);
                    let r_hi = (rho + r_foot).min(rho_max);
                    let k_lo = ((r_lo * scale).floor() as usize).min(n - 1);
                    let k_hi = ((r_hi * scale).ceil() as usize).min(n - 1);
                    let count = (k_hi - k_lo + 1) as f64;
                    (prefix[k_hi + 1] - prefix[k_lo]) / count
                } else {
                    let offsets = [-0.25, 0.25];
                    let mut sum = 0.0;
                    for ox in offsets {
                        for oy in offsets {
                            let r_sub = (cx + ox * dx).hypot(cy + oy * dy);
                            sum += sample_field(r_sub).norm_sqr();
                        }
                    }
                    0.25 * sum
                };

                d_row[ix] = u_center;
                i_row[ix] = intens;
            }
        });

    (data, intensity)
}

#[inline]
fn catmull_rom_complex(
    p0: Complex64,
    p1: Complex64,
    p2: Complex64,
    p3: Complex64,
    t: f64,
) -> Complex64 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::math::jinc;

    #[test]
    fn cubic_1d_to_2d_expansion_matches_airy_profile() {
        let n = 512usize;
        let rho_max = 1e-3;
        let k = 2.0 * std::f64::consts::PI / 500e-9;
        let r = 0.5e-3;
        let z = 0.5;
        let profile: Vec<Complex64> = (0..n)
            .map(|i| {
                let rho = rho_max * (i as f64) / ((n - 1) as f64);
                Complex64::new(jinc(k * r * rho / z), 0.0)
            })
            .collect();

        let grid = Grid2D {
            x_min: -0.4e-3,
            x_max: 0.4e-3,
            y_min: -0.4e-3,
            y_max: 0.4e-3,
            nx: 32,
            ny: 32,
        };
        let (expanded, _) =
            expand_1d_profile_to_2d_aa(&profile, rho_max, &grid, 0.0, 0.0, false);
        for iy in 0..grid.ny {
            for ix in 0..grid.nx {
                let rho = grid.x_at(ix).hypot(grid.y_at(iy));
                let exact = jinc(k * r * rho / z);
                let got = expanded[iy * grid.nx + ix].re;
                assert!((got - exact).abs() < 1e-6, "interp diff: {got} vs {exact}");
            }
        }
    }

    #[test]
    fn aa_1d_to_2d_smooths_high_frequency_fringes() {
        let n = 4096usize;
        let rho_max = 1.0;
        // High-frequency radial oscillation cos(200 * pi * rho) -> mean intensity 0.5
        let profile: Vec<Complex64> = (0..n)
            .map(|i| {
                let rho = rho_max * (i as f64) / ((n - 1) as f64);
                Complex64::new((200.0 * std::f64::consts::PI * rho).cos(), 0.0)
            })
            .collect();

        let grid = Grid2D {
            x_min: -0.5,
            x_max: 0.5,
            y_min: -0.5,
            y_max: 0.5,
            nx: 32,
            ny: 32,
        };
        let (_, intens_aa) =
            expand_1d_profile_to_2d_aa(&profile, rho_max, &grid, 0.0, 0.0, true);
        let max_dev = intens_aa
            .iter()
            .map(|&v| (v - 0.5).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_dev < 0.08,
            "AA did not smooth Moire fringes sufficiently: max_dev = {max_dev}"
        );
    }

    #[test]
    fn gpu_cooldown_scales_with_limit_percentage() {
        let elapsed = Duration::from_millis(10);
        assert_eq!(compute_gpu_cooldown(elapsed, 100), Duration::ZERO);
        let c50 = compute_gpu_cooldown(elapsed, 50);
        let c20 = compute_gpu_cooldown(elapsed, 20);
        assert!((c50.as_secs_f64() - 0.01).abs() < 0.003);
        assert!((c20.as_secs_f64() - 0.04).abs() < 0.005);
    }

    #[test]
    fn test_spherical_wave_image_distance_and_ray_radius() {
        let f = 0.1; // 100 mm
        // z_s = 200 mm -> z_img = 200 mm
        let src_2f = Source::Spherical {
            amplitude: 1.0,
            x_s: 0.0,
            y_s: 0.0,
            z_s: 0.2,
        };
        let z_img = thin_lens_image_distance(f, &src_2f).expect("converging");
        assert!((z_img - 0.2).abs() < 1e-12);
        assert!(thin_lens_ray_radius(2e-3, 0.2, Some(f), &src_2f) < 1e-12);
        assert!((thin_lens_ray_radius(2e-3, 0.1, Some(f), &src_2f) - 1e-3).abs() < 1e-12);

        // z_s = f -> collimated
        let src_f = Source::Spherical {
            amplitude: 1.0,
            x_s: 0.0,
            y_s: 0.0,
            z_s: 0.1,
        };
        assert!(thin_lens_image_distance(f, &src_f).is_none());
        assert!((thin_lens_ray_radius(2e-3, 0.5, Some(f), &src_f) - 2e-3).abs() < 1e-12);

        // z_s < f -> diverging (virtual image z_img < 0)
        let src_near = Source::Spherical {
            amplitude: 1.0,
            x_s: 0.0,
            y_s: 0.0,
            z_s: 0.05,
        };
        assert!(thin_lens_image_distance(f, &src_near).unwrap() < 0.0);
        assert!(thin_lens_ray_radius(2e-3, 0.1, Some(f), &src_near) > 2e-3);
    }
}
