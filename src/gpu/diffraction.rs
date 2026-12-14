use std::f64::consts::PI;
use std::fmt;
use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::core::Complex64;
use crate::core::cpu_ref::{Grid2D, PinholeWeight};
use crate::core::lens::{Lens, LensGeometry, Pinhole, Ring};
use crate::core::source::Source;

use super::buffers::{
    FLAG_CLEAR, FLAG_FINALIZE, GpuComplex, GpuPinhole, GpuQuadNode, MODE_XY, MODE_XZ,
    PinholeUniforms, Rings1dUniforms, RingsXzUniforms, expand_ideal_lens_to_quad_nodes,
    expand_rings_to_quad_nodes, f64_to_df64, pack_pinhole_weights,
};

pub const DEFAULT_PINHOLE_CHUNK_SIZE: usize = 8192;
pub const DEFAULT_NODE_CHUNK_SIZE: usize = 16384;

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => thread::park(),
        }
    }
}

#[derive(Debug)]
pub enum GpuError {
    NoAdapter,
    RequestDevice(wgpu::RequestDeviceError),
    BufferMap(wgpu::BufferAsyncError),
    CallbackDropped,
    MapRange(String),
    Poll(wgpu::PollError),
    PipelineInit(String),
    WorkgroupLimitExceeded { requested: u32, limit: u32 },
    BufferTooLarge { requested: u64, limit: u64 },
    UnsupportedGeometry(&'static str),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoAdapter => write!(f, "No suitable wgpu adapter found"),
            Self::RequestDevice(e) => write!(f, "Failed to request wgpu device: {e}"),
            Self::BufferMap(e) => write!(f, "Failed to map GPU staging buffer: {e}"),
            Self::CallbackDropped => write!(f, "GPU buffer map callback dropped (device lost)"),
            Self::MapRange(e) => write!(f, "Failed to read mapped GPU buffer: {e}"),
            Self::Poll(e) => write!(f, "Device poll failed: {e}"),
            Self::PipelineInit(e) => write!(f, "Failed to compile GPU compute pipeline: {e}"),
            Self::WorkgroupLimitExceeded { requested, limit } => write!(
                f,
                "GPU workgroup dispatch ({requested}) exceeds device limit ({limit})"
            ),
            Self::BufferTooLarge { requested, limit } => write!(
                f,
                "GPU buffer size ({requested} bytes) exceeds device limit ({limit} bytes)"
            ),
            Self::UnsupportedGeometry(msg) => write!(f, "Unsupported geometry: {msg}"),
        }
    }
}

impl std::error::Error for GpuError {}

struct PinholeBank {
    buffer: wgpu::Buffer,
    count: usize,
}

/// Cached GPU storage buffers for L2 pinhole weights, split across multiple banks
/// when exceeding `max_storage_buffer_binding_size`.
pub struct GpuPinholeCache {
    banks: Vec<PinholeBank>,
    num_holes: usize,
    lambda: f64,
}

impl GpuPinholeCache {
    #[inline]
    pub fn num_holes(&self) -> usize {
        self.num_holes
    }

    #[inline]
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    #[inline]
    pub fn num_banks(&self) -> usize {
        self.banks.len()
    }
}

/// Cached GPU storage buffer for pre-expanded 1D quadrature nodes.
pub struct GpuQuadNodesCache {
    nodes_buf: Option<wgpu::Buffer>,
    num_nodes: usize,
    lambda: f64,
    max_rho_valid: f64,
    z_min_valid: f64,
}

impl GpuQuadNodesCache {
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    #[inline]
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    #[inline]
    pub fn max_rho_valid(&self) -> f64 {
        self.max_rho_valid
    }

    #[inline]
    pub fn z_min_valid(&self) -> f64 {
        self.z_min_valid
    }
}

/// Incremental chunked GPU render job for 2D pinhole arrays (prevents UI stalls & Windows TDR,
/// and tiles large 4K/8K outputs into `<= 32 MB` strips).
pub struct PinholeRenderJob {
    bank_bind_groups: Vec<(wgpu::BindGroup, usize)>,
    uniform_buf: Option<wgpu::Buffer>,
    output_buf: Option<wgpu::Buffer>,
    staging_buf: Option<wgpu::Buffer>,
    x_min: f64,
    dx: f64,
    nx: usize,
    y_min: f64,
    dy: f64,
    ny: usize,
    strip_ny: usize,
    strip_y_start: usize,
    accumulated_field: Vec<Complex64>,
    z_fixed: f64,
    lambda: f64,
    mode: u32,
    total_holes: usize,
    done_holes: usize,
    bank_idx: usize,
    offset_in_bank: usize,
    chunk_size: usize,
}

impl PinholeRenderJob {
    #[inline]
    fn cur_strip_ny(&self) -> usize {
        self.ny.saturating_sub(self.strip_y_start).min(self.strip_ny)
    }

    #[inline]
    pub fn progress(&self) -> f32 {
        if self.ny == 0 || self.total_holes == 0 {
            1.0
        } else {
            let strip_prog = (self.done_holes as f32) / (self.total_holes as f32);
            let cur_ny = self.cur_strip_ny() as f32;
            (((self.strip_y_start as f32) + cur_ny * strip_prog) / (self.ny as f32)).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub fn done_holes(&self) -> usize {
        self.done_holes
    }

    #[inline]
    pub fn total_holes(&self) -> usize {
        self.total_holes
    }

    #[inline]
    pub fn nx(&self) -> usize {
        self.nx
    }

    #[inline]
    pub fn ny(&self) -> usize {
        self.ny
    }
}

/// Check whether a `wgpu::Adapter` supports the compute-shader capabilities required by DiffractionLab.
pub fn is_compute_capable(adapter: &wgpu::Adapter) -> bool {
    let caps = adapter.get_downlevel_capabilities();
    if !caps.flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS) {
        return false;
    }
    let lim = adapter.limits();
    lim.max_storage_buffers_per_shader_stage >= 3
        && lim.max_compute_invocations_per_workgroup >= 64
        && lim.max_compute_workgroup_size_x >= 64
        && lim.max_compute_workgroup_size_y >= 8
}

/// Build portable `wgpu::Limits` clamped to the adapter's actual capabilities, avoiding
/// excessive DX12 iGPU descriptor heap allocations while enabling larger storage buffers when available.
pub fn recommended_device_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let a = adapter.limits();
    let mut lim = wgpu::Limits::downlevel_defaults().using_resolution(a.clone());
    lim.max_storage_buffers_per_shader_stage = lim.max_storage_buffers_per_shader_stage.min(a.max_storage_buffers_per_shader_stage);
    lim.max_compute_workgroups_per_dimension = lim.max_compute_workgroups_per_dimension.min(a.max_compute_workgroups_per_dimension);
    lim.max_compute_invocations_per_workgroup = 64.min(a.max_compute_invocations_per_workgroup);
    lim.max_compute_workgroup_size_x = 64.min(a.max_compute_workgroup_size_x);
    lim.max_compute_workgroup_size_y = 8.min(a.max_compute_workgroup_size_y);
    lim.max_compute_workgroup_size_z = 1.min(a.max_compute_workgroup_size_z);
    lim.max_buffer_size = a.max_buffer_size.min(1024 * 1024 * 1024);
    lim.max_storage_buffer_binding_size = a.max_storage_buffer_binding_size.min(512 * 1024 * 1024);
    lim.min_uniform_buffer_offset_alignment = lim.min_uniform_buffer_offset_alignment.max(a.min_uniform_buffer_offset_alignment);
    lim.min_storage_buffer_offset_alignment = lim.min_storage_buffer_offset_alignment.max(a.min_storage_buffer_offset_alignment);
    lim.max_non_sampler_bindings = a.max_non_sampler_bindings.min(4096);
    lim
}

/// GPU compute engine for analytical diffraction (2D pinholes and 1D concentric rings).
pub struct GpuDiffractionEngine {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    device_type: wgpu::DeviceType,
    pinholes_bgl: wgpu::BindGroupLayout,
    pinholes_pipeline: wgpu::ComputePipeline,
    rings_1d_bgl: wgpu::BindGroupLayout,
    rings_1d_pipeline: wgpu::ComputePipeline,
    rings_xz_bgl: wgpu::BindGroupLayout,
    rings_xz_pipeline: wgpu::ComputePipeline,
    pinhole_chunk_size: usize,
    node_chunk_size: usize,
}

impl GpuDiffractionEngine {
    /// Initialize from an existing `wgpu::Device` and `wgpu::Queue` (e.g., shared with `eframe`).
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        Self::new_with_device_type(device, queue, wgpu::DeviceType::IntegratedGpu)
            .expect("Failed to initialize GPU compute pipelines")
    }

    /// Initialize from an existing `wgpu::Device`, `wgpu::Queue`, and `DeviceType`, returning
    /// a `Result` instead of panicking on shader/pipeline validation errors.
    pub fn new_with_device_type(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        device_type: wgpu::DeviceType,
    ) -> Result<Self, GpuError> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pinholes_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pinholes.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/pinholes.wgsl").into()),
        });

        let pinholes_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pinholes_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pinholes_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pinholes_pipeline_layout"),
            bind_group_layouts: &[Some(&pinholes_bgl)],
            immediate_size: 0,
        });

        let pinholes_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pinholes_pipeline"),
            layout: Some(&pinholes_layout),
            module: &pinholes_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let rings_1d_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rings_1d.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/rings_1d.wgsl").into()),
        });

        let rings_1d_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rings_1d_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let rings_1d_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rings_1d_pipeline_layout"),
            bind_group_layouts: &[Some(&rings_1d_bgl)],
            immediate_size: 0,
        });

        let rings_1d_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rings_1d_pipeline"),
            layout: Some(&rings_1d_layout),
            module: &rings_1d_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let rings_xz_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("rings_xz.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/rings_xz.wgsl").into()),
        });

        let rings_xz_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rings_xz_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let rings_xz_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rings_xz_pipeline_layout"),
            bind_group_layouts: &[Some(&rings_xz_bgl)],
            immediate_size: 0,
        });

        let rings_xz_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rings_xz_pipeline"),
            layout: Some(&rings_xz_layout),
            module: &rings_xz_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        if let Some(err) = block_on(scope.pop()) {
            return Err(GpuError::PipelineInit(err.to_string()));
        }

        Ok(Self {
            device,
            queue,
            device_type,
            pinholes_bgl,
            pinholes_pipeline,
            rings_1d_bgl,
            rings_1d_pipeline,
            rings_xz_bgl,
            rings_xz_pipeline,
            pinhole_chunk_size: DEFAULT_PINHOLE_CHUNK_SIZE,
            node_chunk_size: DEFAULT_NODE_CHUNK_SIZE,
        })
    }

    /// Create a headless `wgpu` device and queue for tests and CLI usage without a window.
    pub fn new_headless() -> Result<Self, GpuError> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let hw_adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()
        .filter(is_compute_capable);

        let adapter = match hw_adapter {
            Some(a) => a,
            None => block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                ..Default::default()
            }))
            .ok()
            .filter(is_compute_capable)
            .ok_or(GpuError::NoAdapter)?,
        };

        let device_type = adapter.get_info().device_type;
        let required_limits = recommended_device_limits(&adapter);
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits,
            ..Default::default()
        }))
        .map_err(GpuError::RequestDevice)?;

        Self::new_with_device_type(Arc::new(device), Arc::new(queue), device_type)
    }

    #[inline]
    fn eval_budget(&self) -> usize {
        match self.device_type {
            wgpu::DeviceType::DiscreteGpu => 200_000_000,
            wgpu::DeviceType::IntegratedGpu
            | wgpu::DeviceType::VirtualGpu
            | wgpu::DeviceType::Other => 25_000_000,
            wgpu::DeviceType::Cpu => 8_000_000,
        }
    }

    #[must_use]
    pub fn with_pinhole_chunk_size(mut self, chunk_size: usize) -> Self {
        self.pinhole_chunk_size = chunk_size.max(1);
        self
    }

    #[must_use]
    pub fn with_node_chunk_size(mut self, chunk_size: usize) -> Self {
        self.node_chunk_size = chunk_size.max(1);
        self
    }

    #[inline]
    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    #[inline]
    pub fn queue(&self) -> &Arc<wgpu::Queue> {
        &self.queue
    }

    /// Block until all currently submitted GPU work completes (used for duty-cycle throttling).
    pub fn wait_idle(&self) -> Result<(), GpuError> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(GpuError::Poll)?;
        Ok(())
    }

    #[inline]
    fn check_storage_buffer_size(&self, requested: u64) -> Result<(), GpuError> {
        let limits = self.device.limits();
        let limit = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        if requested > limit {
            Err(GpuError::BufferTooLarge { requested, limit })
        } else {
            Ok(())
        }
    }

    /// Upload L2 pinhole weights once into reusable GPU storage banks (automatically splitting
    /// across multiple buffers if the array exceeds `max_storage_buffer_binding_size`).
    pub fn upload_pinhole_weights(
        &self,
        weights: &[PinholeWeight],
        lambda: f64,
    ) -> Result<GpuPinholeCache, GpuError> {
        if weights.is_empty() {
            return Ok(GpuPinholeCache {
                banks: Vec::new(),
                num_holes: 0,
                lambda,
            });
        }
        let packed = pack_pinhole_weights(weights);
        let limits = self.device.limits();
        let max_bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let max_per_bank = ((max_bytes as usize) / std::mem::size_of::<super::buffers::GpuPinhole>()).max(1);

        let mut banks = Vec::with_capacity(packed.len().div_ceil(max_per_bank));
        for chunk in packed.chunks(max_per_bank) {
            let buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cached_pinholes_storage_bank"),
                    contents: bytemuck::cast_slice(chunk),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            banks.push(PinholeBank {
                buffer: buf,
                count: chunk.len(),
            });
        }

        Ok(GpuPinholeCache {
            banks,
            num_holes: packed.len(),
            lambda,
        })
    }

    /// Stream filtered `Pinhole`s directly into multi-bank GPU storage (`<= 32 MB` per bank)
    /// in parallel without allocating huge intermediate `Vec<PinholeWeight>` buffers.
    pub fn upload_pinholes_direct(
        &self,
        pinholes: &[Pinhole],
        lambda: f64,
        lambda_0: f64,
        source: &Source,
        r_cs: f64,
        r_eff: f64,
    ) -> Result<GpuPinholeCache, GpuError> {
        let limits = self.device.limits();
        let max_bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let max_per_bank = ((max_bytes as usize) / std::mem::size_of::<GpuPinhole>())
            .clamp(1, 1_000_000);

        let r_cs_sq = if r_cs > 0.0 { r_cs * r_cs } else { 0.0 };
        let r_eff_sq = r_eff * r_eff;

        let packed_chunks: Vec<Vec<GpuPinhole>> = pinholes
            .par_chunks(max_per_bank)
            .map(|src_chunk| {
                let mut local = Vec::with_capacity(src_chunk.len());
                for p in src_chunk {
                    let r_sq = p.x * p.x + p.y * p.y;
                    if r_sq < r_cs_sq || r_sq > r_eff_sq {
                        continue;
                    }
                    let inc = source.evaluate(p.x, p.y, lambda);
                    let t = p.transmittance(lambda, lambda_0);
                    let area = std::f64::consts::PI * p.radius * p.radius;
                    let w = inc.field * t * area;
                    let [x_hi, x_lo] = f64_to_df64(p.x);
                    let [y_hi, y_lo] = f64_to_df64(p.y);
                    local.push(GpuPinhole {
                        x_hi,
                        x_lo,
                        y_hi,
                        y_lo,
                        radius: p.radius as f32,
                        _pad: 0.0,
                        weight_re: w.re as f32,
                        weight_im: w.im as f32,
                        alpha: inc.alpha as f32,
                        beta: inc.beta as f32,
                    });
                }
                local
            })
            .collect();

        let mut banks = Vec::new();
        let mut total_holes = 0usize;
        for chunk in packed_chunks {
            if chunk.is_empty() {
                continue;
            }
            let buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cached_pinholes_direct_bank"),
                    contents: bytemuck::cast_slice(&chunk),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            total_holes += chunk.len();
            banks.push(PinholeBank {
                buffer: buf,
                count: chunk.len(),
            });
        }

        Ok(GpuPinholeCache {
            banks,
            num_holes: total_holes,
            lambda,
        })
    }

    /// Upload pre-expanded 1D quadrature nodes once into a reusable GPU buffer cache.
    pub fn upload_quad_nodes(
        &self,
        nodes: &[GpuQuadNode],
        lambda: f64,
        max_rho_valid: f64,
        z_min_valid: f64,
    ) -> Result<GpuQuadNodesCache, GpuError> {
        if nodes.is_empty() {
            return Ok(GpuQuadNodesCache {
                nodes_buf: None,
                num_nodes: 0,
                lambda,
                max_rho_valid,
                z_min_valid,
            });
        }
        let byte_size = std::mem::size_of_val(nodes) as u64;
        self.check_storage_buffer_size(byte_size)?;

        let buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cached_quad_nodes_storage"),
                contents: bytemuck::cast_slice(nodes),
                usage: wgpu::BufferUsages::STORAGE,
            });
        Ok(GpuQuadNodesCache {
            nodes_buf: Some(buf),
            num_nodes: nodes.len(),
            lambda,
            max_rho_valid,
            z_min_valid,
        })
    }

    /// Begin an incremental chunked `XY` pinhole render job against a cached `GpuPinholeCache`.
    pub fn begin_pinhole_xy_job(
        &self,
        cache: &GpuPinholeCache,
        grid: &Grid2D,
        z: f64,
    ) -> PinholeRenderJob {
        self.begin_pinhole_xy_job_at_lambda(cache, grid, z, cache.lambda)
    }

    /// Begin an incremental chunked `XY` pinhole render job with an explicit wavelength `lambda`.
    pub fn begin_pinhole_xy_job_at_lambda(
        &self,
        cache: &GpuPinholeCache,
        grid: &Grid2D,
        z: f64,
        lambda: f64,
    ) -> PinholeRenderJob {
        self.begin_pinhole_job_inner(
            cache,
            grid.x_min,
            grid.dx(),
            grid.nx,
            grid.y_min,
            grid.dy(),
            grid.ny,
            z,
            lambda,
            MODE_XY,
        )
    }

    /// Begin an incremental chunked `XZ` pinhole render job against a cached `GpuPinholeCache`.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_pinhole_xz_job(
        &self,
        cache: &GpuPinholeCache,
        x_min: f64,
        x_max: f64,
        nx: usize,
        y_fixed: f64,
        z_min: f64,
        z_max: f64,
        nz: usize,
    ) -> PinholeRenderJob {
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
        self.begin_pinhole_job_inner(
            cache,
            x_min,
            dx,
            nx,
            z_min,
            dz,
            nz,
            y_fixed,
            cache.lambda,
            MODE_XZ,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_pinhole_job_inner(
        &self,
        cache: &GpuPinholeCache,
        x_min: f64,
        dx: f64,
        nx: usize,
        y_min: f64,
        dy: f64,
        ny: usize,
        z_fixed: f64,
        lambda: f64,
        mode: u32,
    ) -> PinholeRenderJob {
        let total_pixels = nx * ny;
        if total_pixels == 0 || cache.num_holes == 0 || cache.banks.is_empty() {
            return PinholeRenderJob {
                bank_bind_groups: Vec::new(),
                uniform_buf: None,
                output_buf: None,
                staging_buf: None,
                x_min,
                dx,
                nx,
                y_min,
                dy,
                ny,
                strip_ny: ny,
                strip_y_start: 0,
                accumulated_field: Vec::new(),
                z_fixed,
                lambda,
                mode,
                total_holes: 0,
                done_holes: 0,
                bank_idx: 0,
                offset_in_bank: 0,
                chunk_size: self.pinhole_chunk_size,
            };
        }

        let limits = self.device.limits();
        let max_out_bytes = (limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            / 2)
        .min(32 * 1024 * 1024) as usize;
        let strip_ny = (max_out_bytes / (std::mem::size_of::<GpuComplex>() * nx.max(1)))
            .max(1)
            .min(ny);
        let strip_pixels = nx * strip_ny;
        let out_size = (strip_pixels * std::mem::size_of::<GpuComplex>()) as u64;
        let adaptive_chunk = if self.pinhole_chunk_size < DEFAULT_PINHOLE_CHUNK_SIZE {
            self.pinhole_chunk_size
        } else {
            (self.eval_budget() / strip_pixels.max(1)).clamp(1024, 131_072)
        };

        let output_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pinholes_job_output"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pinholes_job_staging"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pinholes_job_uniform"),
            size: std::mem::size_of::<PinholeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bank_bind_groups = cache
            .banks
            .iter()
            .map(|bank| {
                let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("pinholes_job_bg"),
                    layout: &self.pinholes_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: bank.buffer.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: output_buf.as_entire_binding(),
                        },
                    ],
                });
                (bg, bank.count)
            })
            .collect();

        PinholeRenderJob {
            bank_bind_groups,
            uniform_buf: Some(uniform_buf),
            output_buf: Some(output_buf),
            staging_buf: Some(staging_buf),
            x_min,
            dx,
            nx,
            y_min,
            dy,
            ny,
            strip_ny,
            strip_y_start: 0,
            accumulated_field: Vec::with_capacity(total_pixels),
            z_fixed,
            lambda,
            mode,
            total_holes: cache.num_holes,
            done_holes: 0,
            bank_idx: 0,
            offset_in_bank: 0,
            chunk_size: adaptive_chunk,
        }
    }

    /// Advance a `PinholeRenderJob` by up to `max_chunks`. Returns `Ok(Some(field))` when finished.
    pub fn step_pinhole_job(
        &self,
        job: &mut PinholeRenderJob,
        max_chunks: usize,
    ) -> Result<Option<Vec<Complex64>>, GpuError> {
        let total_pixels = job.nx * job.ny;
        if total_pixels == 0 {
            return Ok(Some(Vec::new()));
        }
        if job.total_holes == 0 {
            return Ok(Some(vec![Complex64::ZERO; total_pixels]));
        }
        if job.strip_y_start >= job.ny {
            return Ok(Some(std::mem::take(&mut job.accumulated_field)));
        }

        let cur_ny = job.cur_strip_ny();
        let cur_pixels = job.nx * cur_ny;
        let strip_y_min = job.y_min + (job.strip_y_start as f64) * job.dy;

        let uniform_buf = job.uniform_buf.as_ref().unwrap();
        let output_buf = job.output_buf.as_ref().unwrap();
        let staging_buf = job.staging_buf.as_ref().unwrap();

        let wg_x = (job.nx as u32).div_ceil(8);
        let wg_y = (cur_ny as u32).div_ceil(8);
        let wg_limit = self.device.limits().max_compute_workgroups_per_dimension;
        if wg_x > wg_limit {
            return Err(GpuError::WorkgroupLimitExceeded {
                requested: wg_x,
                limit: wg_limit,
            });
        }
        if wg_y > wg_limit {
            return Err(GpuError::WorkgroupLimitExceeded {
                requested: wg_y,
                limit: wg_limit,
            });
        }
        let inv_lambda = f64_to_df64(1.0 / job.lambda);
        let k = (2.0 * PI / job.lambda) as f32;
        let out_size = (cur_pixels * std::mem::size_of::<GpuComplex>()) as u64;

        let chunks_to_run = max_chunks.max(1);
        for _ in 0..chunks_to_run {
            if job.done_holes >= job.total_holes || job.bank_idx >= job.bank_bind_groups.len() {
                break;
            }
            let (bind_group, bank_count) = &job.bank_bind_groups[job.bank_idx];
            let start_in_bank = job.offset_in_bank;
            let count = (bank_count - start_in_bank).min(job.chunk_size);
            let is_first = job.done_holes == 0;
            let is_last = job.done_holes + count >= job.total_holes;

            let mut flags = 0u32;
            if is_first {
                flags |= FLAG_CLEAR;
            }
            if is_last {
                flags |= FLAG_FINALIZE;
            }

            let uniforms = PinholeUniforms {
                x_min: f64_to_df64(job.x_min),
                dx: f64_to_df64(job.dx),
                y_min: f64_to_df64(strip_y_min),
                dy: f64_to_df64(job.dy),
                z_fixed: f64_to_df64(job.z_fixed),
                inv_lambda,
                lambda: job.lambda as f32,
                k,
                nx: job.nx as u32,
                ny: cur_ny as u32,
                chunk_start: start_in_bank as u32,
                chunk_count: count as u32,
                mode: job.mode,
                flags,
                zero_f32: 0.0,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };

            self.queue
                .write_buffer(uniform_buf, 0, bytemuck::bytes_of(&uniforms));

            let mut encoder =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("pinholes_job_encoder"),
                    });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pinholes_job_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pinholes_pipeline);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            if is_last {
                encoder.copy_buffer_to_buffer(output_buf, 0, staging_buf, 0, out_size);
            }
            self.queue.submit(Some(encoder.finish()));

            job.done_holes += count;
            job.offset_in_bank += count;
            if job.offset_in_bank >= *bank_count {
                job.bank_idx += 1;
                job.offset_in_bank = 0;
            }

            if is_last {
                let strip_field = self.read_complex_buffer(staging_buf, cur_pixels)?;
                if job.strip_y_start == 0 && cur_ny == job.ny {
                    job.strip_y_start = job.ny;
                    return Ok(Some(strip_field));
                }
                job.accumulated_field.extend_from_slice(&strip_field);
                job.strip_y_start += cur_ny;
                if job.strip_y_start >= job.ny {
                    return Ok(Some(std::mem::take(&mut job.accumulated_field)));
                }
                job.done_holes = 0;
                job.bank_idx = 0;
                job.offset_in_bank = 0;
                return Ok(None);
            }
        }

        Ok(None)
    }

    /// Synchronously evaluate a cached 2D pinhole array on an `XY` grid at plane `z`.
    pub fn propagate_cached_pinholes_xy(
        &self,
        cache: &GpuPinholeCache,
        grid: &Grid2D,
        z: f64,
    ) -> Result<Vec<Complex64>, GpuError> {
        let mut job = self.begin_pinhole_xy_job(cache, grid, z);
        loop {
            if let Some(field) = self.step_pinhole_job(&mut job, 4)? {
                return Ok(field);
            }
            self.wait_idle()?;
        }
    }

    /// Evaluate 2D pinhole array on a transverse `XY` grid at plane `z`.
    pub fn propagate_pinholes_xy(
        &self,
        weights: &[PinholeWeight],
        lambda: f64,
        grid: &Grid2D,
        z: f64,
    ) -> Result<Vec<Complex64>, GpuError> {
        self.dispatch_pinholes_2d(
            weights,
            lambda,
            grid.x_min,
            grid.dx(),
            grid.nx,
            grid.y_min,
            grid.dy(),
            grid.ny,
            z,
            MODE_XY,
        )
    }

    /// Evaluate 2D pinhole array on a longitudinal `XZ` slice at fixed `y = y_fixed`.
    #[allow(clippy::too_many_arguments)]
    pub fn propagate_pinholes_xz(
        &self,
        weights: &[PinholeWeight],
        lambda: f64,
        x_min: f64,
        x_max: f64,
        nx: usize,
        y_fixed: f64,
        z_min: f64,
        z_max: f64,
        nz: usize,
    ) -> Result<Vec<Complex64>, GpuError> {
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
        self.dispatch_pinholes_2d(
            weights,
            lambda,
            x_min,
            dx,
            nx,
            z_min,
            dz,
            nz,
            y_fixed,
            MODE_XZ,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_pinholes_2d(
        &self,
        weights: &[PinholeWeight],
        lambda: f64,
        x_min: f64,
        dx: f64,
        nx: usize,
        y_min: f64,
        dy: f64,
        ny: usize,
        z_fixed: f64,
        mode: u32,
    ) -> Result<Vec<Complex64>, GpuError> {
        let total_pixels = nx * ny;
        if total_pixels == 0 {
            return Ok(Vec::new());
        }
        if weights.is_empty() {
            return Ok(vec![Complex64::ZERO; total_pixels]);
        }
        let cache = self.upload_pinhole_weights(weights, lambda)?;
        let mut job = self.begin_pinhole_job_inner(
            &cache, x_min, dx, nx, y_min, dy, ny, z_fixed, lambda, mode,
        );
        loop {
            if let Some(field) = self.step_pinhole_job(&mut job, 4)? {
                return Ok(field);
            }
            self.wait_idle()?;
        }
    }

    /// Evaluate 1D radial profile from a cached `GpuQuadNodesCache`.
    pub fn propagate_cached_quad_nodes_1d(
        &self,
        cache: &GpuQuadNodesCache,
        rhos: &[f64],
        z: f64,
    ) -> Result<Vec<Complex64>, GpuError> {
        let num_rhos = rhos.len();
        if num_rhos == 0 {
            return Ok(Vec::new());
        }
        let Some(nodes_buf) = cache.nodes_buf.as_ref() else {
            return Ok(vec![Complex64::ZERO; num_rhos]);
        };
        let rhos_df: Vec<[f32; 2]> = rhos.iter().map(|&r| f64_to_df64(r)).collect();
        self.check_storage_buffer_size(std::mem::size_of_val(rhos_df.as_slice()) as u64)?;
        let rhos_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rings_1d_rhos"),
                contents: bytemuck::cast_slice(&rhos_df),
                usage: wgpu::BufferUsages::STORAGE,
            });
        self.dispatch_quad_nodes_1d_with_buffers(nodes_buf, cache.num_nodes, cache.lambda, &rhos_buf, num_rhos, z)
    }

    /// Evaluate 1D radial profile from pre-expanded quadrature nodes `(r_hi, r_lo, weight_re, weight_im)`.
    pub fn propagate_quad_nodes_1d(
        &self,
        nodes: &[GpuQuadNode],
        lambda: f64,
        rhos: &[f64],
        z: f64,
    ) -> Result<Vec<Complex64>, GpuError> {
        let num_rhos = rhos.len();
        if num_rhos == 0 {
            return Ok(Vec::new());
        }
        if nodes.is_empty() {
            return Ok(vec![Complex64::ZERO; num_rhos]);
        }

        let rhos_df: Vec<[f32; 2]> = rhos.iter().map(|&r| f64_to_df64(r)).collect();
        self.check_storage_buffer_size(std::mem::size_of_val(nodes) as u64)?;
        self.check_storage_buffer_size(std::mem::size_of_val(rhos_df.as_slice()) as u64)?;
        let nodes_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rings_1d_nodes"),
                contents: bytemuck::cast_slice(nodes),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let rhos_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rings_1d_rhos"),
                contents: bytemuck::cast_slice(&rhos_df),
                usage: wgpu::BufferUsages::STORAGE,
            });

        self.dispatch_quad_nodes_1d_with_buffers(&nodes_buf, nodes.len(), lambda, &rhos_buf, num_rhos, z)
    }

    fn dispatch_quad_nodes_1d_with_buffers(
        &self,
        nodes_buf: &wgpu::Buffer,
        total_nodes: usize,
        lambda: f64,
        rhos_buf: &wgpu::Buffer,
        num_rhos: usize,
        z: f64,
    ) -> Result<Vec<Complex64>, GpuError> {
        let out_size = (num_rhos * std::mem::size_of::<GpuComplex>()) as u64;
        self.check_storage_buffer_size(out_size)?;
        let output_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rings_1d_output"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rings_1d_staging"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rings_1d_uniform"),
            size: std::mem::size_of::<Rings1dUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rings_1d_bg"),
            layout: &self.rings_1d_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: rhos_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output_buf.as_entire_binding(),
                },
            ],
        });

        let wg_x = (num_rhos as u32).div_ceil(64);
        let chunk_size = self.node_chunk_size;
        let num_chunks = total_nodes.div_ceil(chunk_size);
        let z_df = f64_to_df64(z);
        let inv_lambda = f64_to_df64(1.0 / lambda);
        let k = (2.0 * PI / lambda) as f32;

        for chunk_idx in 0..num_chunks {
            let start = chunk_idx * chunk_size;
            let count = (total_nodes - start).min(chunk_size);
            let mut flags = 0u32;
            if chunk_idx == 0 {
                flags |= FLAG_CLEAR;
            }
            if chunk_idx + 1 == num_chunks {
                flags |= FLAG_FINALIZE;
            }

            let uniforms = Rings1dUniforms {
                z: z_df,
                inv_lambda,
                lambda: lambda as f32,
                k,
                num_rhos: num_rhos as u32,
                chunk_start: start as u32,
                chunk_count: count as u32,
                flags,
                zero_f32: 0.0,
                _pad1: 0,
            };

            self.queue
                .write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uniforms));

            let mut encoder =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("rings_1d_chunk_encoder"),
                    });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("rings_1d_compute_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.rings_1d_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(wg_x, 1, 1);
            }
            if chunk_idx + 1 == num_chunks {
                encoder.copy_buffer_to_buffer(&output_buf, 0, &staging_buf, 0, out_size);
            }
            self.queue.submit(Some(encoder.finish()));
        }

        self.read_complex_buffer(&staging_buf, num_rhos)
    }

    /// Evaluate an `XZ` longitudinal slice from a cached `GpuQuadNodesCache` in one GPU pass.
    #[allow(clippy::too_many_arguments)]
    pub fn propagate_cached_quad_nodes_xz(
        &self,
        cache: &GpuQuadNodesCache,
        x_min: f64,
        x_max: f64,
        nx: usize,
        z_min: f64,
        z_max: f64,
        nz: usize,
    ) -> Result<Vec<Complex64>, GpuError> {
        let total_pixels = nx * nz;
        if total_pixels == 0 {
            return Ok(Vec::new());
        }
        let Some(nodes_buf) = cache.nodes_buf.as_ref() else {
            return Ok(vec![Complex64::ZERO; total_pixels]);
        };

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

        let limits = self.device.limits();
        let max_out_bytes = (limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            / 2)
        .min(32 * 1024 * 1024) as usize;
        let strip_nz = (max_out_bytes / (std::mem::size_of::<GpuComplex>() * nx.max(1)))
            .max(1)
            .min(nz);
        let max_strip_pixels = nx * strip_nz;
        let max_out_size = (max_strip_pixels * std::mem::size_of::<GpuComplex>()) as u64;

        let output_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rings_xz_output"),
            size: max_out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rings_xz_staging"),
            size: max_out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rings_xz_uniform"),
            size: std::mem::size_of::<RingsXzUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rings_xz_bg"),
            layout: &self.rings_xz_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buf.as_entire_binding(),
                },
            ],
        });

        let wg_x = (nx as u32).div_ceil(8);
        let wg_limit = limits.max_compute_workgroups_per_dimension;
        if wg_x > wg_limit {
            return Err(GpuError::WorkgroupLimitExceeded {
                requested: wg_x,
                limit: wg_limit,
            });
        }
        let total_nodes = cache.num_nodes;
        let chunk_size = (self.eval_budget() / max_strip_pixels.max(1)).clamp(256, self.node_chunk_size);
        let num_chunks = total_nodes.div_ceil(chunk_size);
        let inv_lambda = f64_to_df64(1.0 / cache.lambda);
        let k = (2.0 * PI / cache.lambda) as f32;

        let mut all_pixels = Vec::with_capacity(total_pixels);
        let mut iz0 = 0usize;
        while iz0 < nz {
            let cur_nz = (nz - iz0).min(strip_nz);
            let cur_pixels = nx * cur_nz;
            let cur_out_size = (cur_pixels * std::mem::size_of::<GpuComplex>()) as u64;
            let wg_z = (cur_nz as u32).div_ceil(8);
            if wg_z > wg_limit {
                return Err(GpuError::WorkgroupLimitExceeded {
                    requested: wg_z,
                    limit: wg_limit,
                });
            }
            let z_start = z_min + (iz0 as f64) * dz;

            for chunk_idx in 0..num_chunks {
                let start = chunk_idx * chunk_size;
                let count = (total_nodes - start).min(chunk_size);
                let mut flags = 0u32;
                if chunk_idx == 0 {
                    flags |= FLAG_CLEAR;
                }
                if chunk_idx + 1 == num_chunks {
                    flags |= FLAG_FINALIZE;
                }

                let uniforms = RingsXzUniforms {
                    x_min: f64_to_df64(x_min),
                    dx: f64_to_df64(dx),
                    z_min: f64_to_df64(z_start),
                    dz: f64_to_df64(dz),
                    inv_lambda,
                    lambda: cache.lambda as f32,
                    k,
                    nx: nx as u32,
                    nz: cur_nz as u32,
                    chunk_start: start as u32,
                    chunk_count: count as u32,
                    flags,
                    zero_f32: 0.0,
                    _pad1: 0,
                    _pad2: 0,
                };

                self.queue
                    .write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uniforms));

                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("rings_xz_chunk_encoder"),
                        });
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("rings_xz_compute_pass"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&self.rings_xz_pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.dispatch_workgroups(wg_x, wg_z, 1);
                }
                if chunk_idx + 1 == num_chunks {
                    encoder.copy_buffer_to_buffer(&output_buf, 0, &staging_buf, 0, cur_out_size);
                }
                self.queue.submit(Some(encoder.finish()));
            }

            let strip = self.read_complex_buffer(&staging_buf, cur_pixels)?;
            all_pixels.extend_from_slice(&strip);
            iz0 += cur_nz;
        }

        Ok(all_pixels)
    }

    /// Evaluate an `XZ` longitudinal slice for any ring-based `Lens` or `IdealLens` on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn propagate_lens_xz(
        &self,
        lens: &Lens,
        lambda: f64,
        source: &Source,
        x_min: f64,
        x_max: f64,
        nx: usize,
        z_min: f64,
        z_max: f64,
        nz: usize,
    ) -> Result<Vec<Complex64>, GpuError> {
        let max_rho = x_min.abs().max(x_max.abs());
        let z_ref = z_min.min(z_max).max(1e-6);
        let nodes = match &lens.geometry {
            LensGeometry::Rings(rings) => {
                expand_rings_to_quad_nodes(rings, lambda, lens.lambda_0, source, max_rho, z_ref)
            }
            LensGeometry::IdealLens {
                radius,
                focal_length,
            } => expand_ideal_lens_to_quad_nodes(
                *radius,
                *focal_length,
                lambda,
                source,
                max_rho,
                z_ref,
            ),
            LensGeometry::Pinholes(_) => {
                return Err(GpuError::UnsupportedGeometry(
                    "Pinholes require 2D pinhole XZ propagation",
                ));
            }
            LensGeometry::Rect { .. } => {
                return Err(GpuError::UnsupportedGeometry(
                    "Rect uses analytical Fresnel formula",
                ));
            }
        };
        let cache = self.upload_quad_nodes(&nodes, lambda, max_rho, z_ref)?;
        self.propagate_cached_quad_nodes_xz(&cache, x_min, x_max, nx, z_min, z_max, nz)
    }

    /// Evaluate 1D axisymmetric propagation for concentric `Ring`s on GPU.
    pub fn propagate_rings_1d(
        &self,
        rings: &[Ring],
        lambda: f64,
        lambda_0: f64,
        source: &Source,
        rhos: &[f64],
        z: f64,
    ) -> Result<Vec<Complex64>, GpuError> {
        let max_rho = rhos.iter().copied().fold(0.0_f64, f64::max);
        let nodes = expand_rings_to_quad_nodes(rings, lambda, lambda_0, source, max_rho, z);
        self.propagate_quad_nodes_1d(&nodes, lambda, rhos, z)
    }

    /// Evaluate 1D axisymmetric propagation for an `IdealLens` on GPU.
    pub fn propagate_ideal_lens_1d(
        &self,
        radius: f64,
        focal_length: f64,
        lambda: f64,
        source: &Source,
        rhos: &[f64],
        z: f64,
    ) -> Result<Vec<Complex64>, GpuError> {
        let max_rho = rhos.iter().copied().fold(0.0_f64, f64::max);
        let nodes =
            expand_ideal_lens_to_quad_nodes(radius, focal_length, lambda, source, max_rho, z);
        self.propagate_quad_nodes_1d(&nodes, lambda, rhos, z)
    }

    /// Evaluate 1D axisymmetric propagation for any ring-based `Lens` or `IdealLens` on GPU.
    pub fn propagate_lens_1d(
        &self,
        lens: &Lens,
        lambda: f64,
        source: &Source,
        rhos: &[f64],
        z: f64,
    ) -> Result<Vec<Complex64>, GpuError> {
        match &lens.geometry {
            LensGeometry::Rings(rings) => {
                self.propagate_rings_1d(rings, lambda, lens.lambda_0, source, rhos, z)
            }
            LensGeometry::IdealLens {
                radius,
                focal_length,
            } => self.propagate_ideal_lens_1d(*radius, *focal_length, lambda, source, rhos, z),
            LensGeometry::Pinholes(_) => Err(GpuError::UnsupportedGeometry(
                "Pinholes require 2D propagation",
            )),
            LensGeometry::Rect { .. } => Err(GpuError::UnsupportedGeometry(
                "Rect uses analytical Fresnel formula",
            )),
        }
    }

    fn read_complex_buffer(
        &self,
        staging_buf: &wgpu::Buffer,
        count: usize,
    ) -> Result<Vec<Complex64>, GpuError> {
        let byte_len = (count * std::mem::size_of::<GpuComplex>()) as u64;
        let slice = staging_buf.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(GpuError::Poll)?;
        rx.recv()
            .map_err(|_| GpuError::CallbackDropped)?
            .map_err(GpuError::BufferMap)?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| GpuError::MapRange(e.to_string()))?;
        let gpu_vals: &[GpuComplex] = bytemuck::cast_slice(&data);
        let result: Vec<Complex64> = gpu_vals[..count].iter().copied().map(Complex64::from).collect();
        drop(data);
        staging_buf.unmap();
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cpu_ref::{
        prepare_pinhole_weights, propagate_lens_1d as cpu_propagate_lens_1d,
        propagate_pinholes_point_jinc, propagate_xy_grid, propagate_xz_slice,
    };
    use crate::core::lens::{
        AmplitudeFzpConfig, AngularDistribution, Apodization, Conjugate, FzpPolarity,
        PhaseFzpConfig, PhotonSieveConfig, Pinhole, zone_radius_at_order,
    };

    static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn gpu_test_guard() -> std::sync::MutexGuard<'static, ()> {
        GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn test_gpu_pinholes_xy_matches_cpu_and_chunking() {
        let _guard = gpu_test_guard();
        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let lambda = 550e-9;
        let f0 = 0.08;
        let sieve = Lens::photon_sieve(PhotonSieveConfig {
            diameter: 4e-3,
            focal_length: f0,
            lambda_0: lambda,
            d_over_w: 1.53,
            polarity: FzpPolarity::Positive,
            include_center: false, // keep all N_F <= 0.06 < 0.1 so CPU and GPU use identical jinc model
            apodization: Apodization::Flat,
            k_sep: 1.05,
            count_factor: 1.0,
            angular_distribution: AngularDistribution::UniformRandomOffset,
            seed: 42,
            conjugate: Conjugate::Infinite,
            max_hole_diameter: None,
        });

        let pinholes = match &sieve.geometry {
            LensGeometry::Pinholes(p) => p,
            _ => unreachable!(),
        };
        assert!(pinholes.len() > 500, "expected > 500 holes for chunking test");

        let source = Source::plane_tilted(1.0, 0.002, -0.001);
        let weights = prepare_pinhole_weights(pinholes, lambda, sieve.lambda_0, &source);

        let grid = Grid2D {
            x_min: -0.2e-3,
            x_max: 0.2e-3,
            y_min: -0.2e-3,
            y_max: 0.2e-3,
            nx: 32,
            ny: 32,
        };

        let gpu_single = engine
            .propagate_pinholes_xy(&weights, lambda, &grid, f0)
            .expect("gpu xy single chunk");
        let chunked_engine = GpuDiffractionEngine::new_headless()
            .expect("headless GPU init")
            .with_pinhole_chunk_size(256);
        let gpu_chunked = chunked_engine
            .propagate_pinholes_xy(&weights, lambda, &grid, f0)
            .expect("gpu xy 256-chunk");
        let cpu_vals = propagate_xy_grid(&sieve, lambda, &source, &grid, f0);

        let max_cpu = cpu_vals.iter().map(|u| u.norm()).fold(0.0_f64, f64::max);
        assert!(max_cpu > 0.0);

        let mut max_chunk_err = 0.0_f64;
        let mut max_cpu_err = 0.0_f64;
        for ((&g1, &g2), &c) in gpu_single
            .iter()
            .zip(gpu_chunked.iter())
            .zip(cpu_vals.iter())
        {
            max_chunk_err = max_chunk_err.max((g1 - g2).norm() / max_cpu);
            max_cpu_err = max_cpu_err.max((g1 - c).norm() / max_cpu);
        }

        assert!(
            max_chunk_err < 1e-5,
            "Pinholes chunking mismatch: {max_chunk_err}"
        );
        assert!(
            max_cpu_err < 1e-4,
            "Pinholes GPU vs CPU mismatch: {max_cpu_err}"
        );
    }

    #[test]
    fn test_gpu_pinholes_xz_slice_matches_cpu() {
        let _guard = gpu_test_guard();
        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let lambda = 550e-9;
        let f0 = 0.08;
        let sieve = Lens::photon_sieve(PhotonSieveConfig {
            diameter: 4e-3,
            focal_length: f0,
            lambda_0: lambda,
            include_center: false,
            seed: 99,
            ..Default::default()
        });
        let pinholes = match &sieve.geometry {
            LensGeometry::Pinholes(p) => p,
            _ => unreachable!(),
        };
        let source = Source::plane_on_axis(1.0);
        let weights = prepare_pinhole_weights(pinholes, lambda, sieve.lambda_0, &source);

        let gpu_xz = engine
            .propagate_pinholes_xz(&weights, lambda, -0.15e-3, 0.15e-3, 16, 0.0, 0.078, 0.082, 16)
            .expect("gpu xz");
        let cpu_xz =
            propagate_xz_slice(&sieve, lambda, &source, -0.15e-3, 0.15e-3, 16, 0.078, 0.082, 16);

        let max_cpu = cpu_xz.iter().map(|u| u.norm()).fold(0.0_f64, f64::max);
        let max_err = gpu_xz
            .iter()
            .zip(cpu_xz.iter())
            .map(|(&g, &c)| (g - c).norm() / max_cpu)
            .fold(0.0_f64, f64::max);

        assert!(max_err < 1e-4, "XZ slice GPU vs CPU mismatch: {max_err}");
    }

    #[test]
    fn test_gpu_rings_1d_matches_cpu() {
        let _guard = gpu_test_guard();
        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let chunked_engine = GpuDiffractionEngine::new_headless()
            .expect("headless GPU init")
            .with_node_chunk_size(64);

        let lambda_0 = 550e-9;
        let f0 = 0.08;
        let rhos: Vec<f64> = (0..64).map(|i| (i as f64) * 3e-6).collect();

        let amp_fzp = Lens::amplitude_fzp(AmplitudeFzpConfig {
            diameter: 4e-3,
            focal_length: f0,
            lambda_0,
            polarity: FzpPolarity::Positive,
            conjugate: Conjugate::Infinite,
        });
        let phase_fzp = Lens::phase_fzp(PhaseFzpConfig {
            diameter: 4e-3,
            focal_length: f0,
            lambda_0,
            levels: 4,
            conjugate: Conjugate::Infinite,
        });
        let circle = Lens::circle(0.5e-3, lambda_0);
        let ideal = Lens::ideal_lens(4e-3, f0, lambda_0);

        let cases: [(&str, &Lens, f64, Source, f64); 4] = [
            ("AmplitudeFZP", &amp_fzp, lambda_0, Source::plane_on_axis(1.0), f0),
            ("PhaseFZP_4lvl_off_lambda", &phase_fzp, 480e-9, Source::plane_on_axis(1.0), f0),
            ("Circle_farfield", &circle, 500e-9, Source::plane_on_axis(1.0), 2.0),
            (
                "IdealLens_gaussian",
                &ideal,
                lambda_0,
                Source::gaussian_on_axis(1.0, 1.5e-3, 0.2),
                f0,
            ),
        ];

        for (name, lens, lambda, source, z) in cases {
            let gpu_vals = engine
                .propagate_lens_1d(lens, lambda, &source, &rhos, z)
                .expect("gpu 1d");
            let gpu_chunked = chunked_engine
                .propagate_lens_1d(lens, lambda, &source, &rhos, z)
                .expect("gpu 1d chunked");
            let cpu_vals = cpu_propagate_lens_1d(lens, lambda, &source, &rhos, z);

            let max_cpu = cpu_vals.iter().map(|u| u.norm()).fold(0.0_f64, f64::max);
            assert!(max_cpu > 0.0, "{name}: zero reference");

            let max_chunk_err = gpu_vals
                .iter()
                .zip(gpu_chunked.iter())
                .map(|(&g1, &g2)| (g1 - g2).norm() / max_cpu)
                .fold(0.0_f64, f64::max);
            let max_cpu_err = gpu_vals
                .iter()
                .zip(cpu_vals.iter())
                .map(|(&g, &c)| (g - c).norm() / max_cpu)
                .fold(0.0_f64, f64::max);

            assert!(
                max_chunk_err < 1e-5,
                "{name}: chunking error {max_chunk_err}"
            );
            assert!(
                max_cpu_err < 1e-4,
                "{name}: GPU vs CPU error {max_cpu_err}"
            );
        }
    }

    // Section 8, Test 7: f32 + delta_R / df64 phase accuracy vs CPU f64 at z = 1 m, lambda = 500 nm, D = 50 mm
    #[test]
    fn test_section8_7_phase_precision_f32_df64_vs_cpu_f64() {
        let _guard = gpu_test_guard();
        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let z = 1.0_f64;
        let lambda = 500e-9_f64;
        let diameter = 0.050_f64; // 50 mm (R = 25 mm -> delta_R / lambda ≈ 625 waves)
        let source = Source::plane_on_axis(1.0);

        // 1) 1D Rings (Amplitude FZP & Binary Phase FZP at z = 1 m, lambda = 500 nm, D = 50 mm)
        let amp_fzp = Lens::amplitude_fzp(AmplitudeFzpConfig {
            diameter,
            focal_length: z,
            lambda_0: lambda,
            polarity: FzpPolarity::Positive,
            conjugate: Conjugate::Infinite,
        });
        let phase_fzp = Lens::phase_fzp(PhaseFzpConfig {
            diameter,
            focal_length: z,
            lambda_0: lambda,
            levels: 2,
            conjugate: Conjugate::Infinite,
        });
        let rhos: Vec<f64> = (0..16).map(|i| (i as f64) * 1.5e-6).collect();

        for (name, lens) in [("AmplitudeFZP_50mm", &amp_fzp), ("PhaseFZP_50mm", &phase_fzp)] {
            let gpu_vals = engine
                .propagate_lens_1d(lens, lambda, &source, &rhos, z)
                .expect("gpu 50mm 1d");
            let cpu_vals = cpu_propagate_lens_1d(lens, lambda, &source, &rhos, z);

            let i_gpu_0 = gpu_vals[0].norm_sqr();
            let i_cpu_0 = cpu_vals[0].norm_sqr();
            let rel_focus_err = (i_gpu_0 - i_cpu_0).abs() / i_cpu_0;
            assert!(
                rel_focus_err < 1e-4,
                "{name}: focal intensity relative error {rel_focus_err} >= 1e-4"
            );

            let max_cpu = cpu_vals[0].norm();
            let max_profile_err = gpu_vals
                .iter()
                .zip(cpu_vals.iter())
                .map(|(&g, &c)| (g - c).norm() / max_cpu)
                .fold(0.0_f64, f64::max);
            assert!(
                max_profile_err < 1e-4,
                "{name}: profile error {max_profile_err} >= 1e-4"
            );
        }

        // 2) 2D Pinholes spanning up to R = 25 mm (delta_R / lambda ≈ 625 waves)
        let mut pinholes = Vec::with_capacity(256);
        for idx in 0..256 {
            let n = 1 + idx * 4;
            let r_in = zone_radius_at_order((n - 1) as f64, z, lambda, Conjugate::Infinite);
            let r_out = zone_radius_at_order(n as f64, z, lambda, Conjugate::Infinite);
            let r_bar = 0.5 * (r_in + r_out);
            if r_bar > 0.5 * diameter {
                break;
            }
            let w_n = r_out - r_in;
            let phi = (idx as f64) * 2.399_963_229_728_653; // golden angle
            pinholes.push(Pinhole {
                x: r_bar * phi.cos(),
                y: r_bar * phi.sin(),
                radius: 0.75 * w_n,
                amp: 1.0,
                phase_design: 0.0,
            });
        }
        let weights = prepare_pinhole_weights(&pinholes, lambda, lambda, &source);
        let grid = Grid2D {
            x_min: 0.0,
            x_max: 0.0,
            y_min: 0.0,
            y_max: 0.0,
            nx: 1,
            ny: 1,
        };
        let gpu_focus = engine
            .propagate_pinholes_xy(&weights, lambda, &grid, z)
            .expect("gpu 50mm pinholes")[0];
        let cpu_focus = propagate_pinholes_point_jinc(&weights, lambda, 0.0, 0.0, z);
        let rel_pinhole_err =
            (gpu_focus.norm_sqr() - cpu_focus.norm_sqr()).abs() / cpu_focus.norm_sqr();
        assert!(
            rel_pinhole_err < 1e-4,
            "2D pinholes 50mm focal intensity relative error {rel_pinhole_err} >= 1e-4"
        );
    }

    #[test]
    fn test_gpu_pinhole_cache_and_incremental_job() {
        let _guard = gpu_test_guard();
        let engine = GpuDiffractionEngine::new_headless()
            .expect("headless GPU init")
            .with_pinhole_chunk_size(256);
        let lambda = 550e-9;
        let f0 = 0.08;
        let sieve = Lens::photon_sieve(PhotonSieveConfig {
            diameter: 4e-3,
            focal_length: f0,
            lambda_0: lambda,
            include_center: false,
            seed: 7,
            ..Default::default()
        });
        let pinholes = match &sieve.geometry {
            LensGeometry::Pinholes(p) => p,
            _ => unreachable!(),
        };
        let source = Source::plane_on_axis(1.0);
        let weights = prepare_pinhole_weights(pinholes, lambda, sieve.lambda_0, &source);
        let cache = engine
            .upload_pinhole_weights(&weights, lambda)
            .expect("upload pinholes");

        let grid = Grid2D {
            x_min: -0.15e-3,
            x_max: 0.15e-3,
            y_min: -0.15e-3,
            y_max: 0.15e-3,
            nx: 24,
            ny: 24,
        };
        let mut job = engine.begin_pinhole_xy_job(&cache, &grid, f0);
        let mut steps = 0usize;
        let result = loop {
            steps += 1;
            if let Some(done) = engine.step_pinhole_job(&mut job, 1).expect("step job") {
                break done;
            }
        };
        assert!(steps >= 2);
        assert!((job.progress() - 1.0).abs() < 1e-6);

        let direct = engine
            .propagate_pinholes_xy(&weights, lambda, &grid, f0)
            .expect("direct xy");
        let max_norm = direct.iter().map(|u| u.norm()).fold(0.0_f64, f64::max);
        let max_err = result
            .iter()
            .zip(direct.iter())
            .map(|(&a, &b)| (a - b).norm() / max_norm)
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-6, "Incremental job mismatch: {max_err}");
    }

    #[test]
    fn test_gpu_rings_xz_matches_cpu() {
        let _guard = gpu_test_guard();
        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let lambda = 550e-9;
        let f0 = 0.08;
        let source = Source::plane_on_axis(1.0);

        let fzp = Lens::amplitude_fzp(AmplitudeFzpConfig {
            diameter: 4e-3,
            focal_length: f0,
            lambda_0: lambda,
            polarity: FzpPolarity::Positive,
            conjugate: Conjugate::Infinite,
        });
        let ideal = Lens::ideal_lens(4e-3, f0, lambda);

        for (name, lens) in [("AmplitudeFZP_XZ", &fzp), ("IdealLens_XZ", &ideal)] {
            let gpu_xz = engine
                .propagate_lens_xz(lens, lambda, &source, -0.12e-3, 0.12e-3, 16, 0.075, 0.085, 16)
                .expect("gpu rings xz");
            let cpu_xz =
                propagate_xz_slice(lens, lambda, &source, -0.12e-3, 0.12e-3, 16, 0.075, 0.085, 16);
            let max_cpu = cpu_xz.iter().map(|u| u.norm()).fold(0.0_f64, f64::max);
            let max_err = gpu_xz
                .iter()
                .zip(cpu_xz.iter())
                .map(|(&g, &c)| (g - c).norm() / max_cpu)
                .fold(0.0_f64, f64::max);
            assert!(max_err < 1e-4, "{name}: XZ mismatch {max_err}");
        }
    }

    #[test]
    fn test_gpu_square_mask_is_symmetric_and_images_square() {
        let _guard = gpu_test_guard();
        use crate::core::source::{SourceMask, SourceMaskShape};
        use crate::gpu::buffers::{
            expand_ideal_lens_to_2d_pinhole_weights, expand_rings_to_2d_pinhole_weights,
        };

        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let lambda = 550e-9;
        let f0 = 0.1;
        let z = 0.2; // 2f -> 1:1 imaging of mask
        let source = Source::plane_on_axis(1.0);

        let fzp = Lens::amplitude_fzp(AmplitudeFzpConfig {
            diameter: 6e-3,
            focal_length: f0,
            lambda_0: lambda,
            polarity: FzpPolarity::Positive,
            conjugate: Conjugate::Infinite,
        });
        let mask = SourceMask {
            shape: SourceMaskShape::Square { width: 2e-3 },
            z_src: 0.0,
        }
        .prepare(lambda, 3e-3);

        let fzp_rings = match &fzp.geometry {
            LensGeometry::Rings(r) => r,
            _ => unreachable!(),
        };
        let fzp_weights = expand_rings_to_2d_pinhole_weights(
            fzp_rings,
            lambda,
            lambda,
            &source,
            Some(&mask),
            100_000,
        );
        let ideal_weights = expand_ideal_lens_to_2d_pinhole_weights(
            3e-3,
            f0,
            lambda,
            &source,
            Some(&mask),
            100_000,
        );

        let n = 33usize;
        let grid = Grid2D {
            x_min: -2.0e-3,
            x_max: 2.0e-3,
            y_min: -2.0e-3,
            y_max: 2.0e-3,
            nx: n,
            ny: n,
        };

        for (name, weights) in [("FZP_Square", fzp_weights), ("Ideal_Square", ideal_weights)] {
            let field = engine
                .propagate_pinholes_xy(&weights, lambda, &grid, z)
                .expect("gpu square xy");
            let max_i = field.iter().map(|u| u.norm_sqr()).fold(0.0_f64, f64::max);
            assert!(max_i > 0.0);

            for iy in 0..n {
                for ix in 0..n {
                    let i_xy = field[iy * n + ix].norm_sqr();
                    let i_mx = field[iy * n + (n - 1 - ix)].norm_sqr();
                    let i_my = field[(n - 1 - iy) * n + ix].norm_sqr();
                    assert!(
                        (i_xy - i_mx).abs() / max_i < 1e-4,
                        "{name}: X asymmetry at ({ix},{iy})"
                    );
                    assert!(
                        (i_xy - i_my).abs() / max_i < 1e-4,
                        "{name}: Y asymmetry at ({ix},{iy})"
                    );
                }
            }

            // Inside 2x2 mm square vs outside (|x|>1.4 mm or |y|>1.4 mm)
            let mut inside_sum = 0.0;
            let mut inside_cnt = 0usize;
            let mut outside_sum = 0.0;
            let mut outside_cnt = 0usize;
            for iy in 0..n {
                let y = grid.y_at(iy);
                for ix in 0..n {
                    let x = grid.x_at(ix);
                    let inten = field[iy * n + ix].norm_sqr();
                    if x.abs() < 0.8e-3 && y.abs() < 0.8e-3 {
                        inside_sum += inten;
                        inside_cnt += 1;
                    } else if x.abs() > 1.4e-3 || y.abs() > 1.4e-3 {
                        outside_sum += inten;
                        outside_cnt += 1;
                    }
                }
            }
            let inside_mean = inside_sum / (inside_cnt as f64);
            let outside_mean = outside_sum / (outside_cnt as f64);
            assert!(
                inside_mean > 3.0 * outside_mean,
                "{name}: square contrast too weak: inside={inside_mean}, outside={outside_mean}"
            );
        }
    }

    #[test]
    fn test_gpu_square_mask_no_grating_lobe_aliases() {
        let _guard = gpu_test_guard();
        use crate::core::source::{SourceMask, SourceMaskShape};
        use crate::gpu::buffers::{
            expand_ideal_lens_to_2d_pinhole_weights, expand_rings_to_2d_pinhole_weights,
        };

        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let lambda = 550e-9;
        let f0 = 0.1;
        let z = 0.2;
        let source = Source::plane_on_axis(1.0);
        let max_points = 100_000;

        let fzp = Lens::amplitude_fzp(AmplitudeFzpConfig {
            diameter: 6e-3,
            focal_length: f0,
            lambda_0: lambda,
            polarity: FzpPolarity::Positive,
            conjugate: Conjugate::Infinite,
        });
        let mask = SourceMask {
            shape: SourceMaskShape::Square { width: 2e-3 },
            z_src: 0.0,
        }
        .prepare(lambda, 3e-3);

        let fzp_rings = match &fzp.geometry {
            LensGeometry::Rings(r) => r,
            _ => unreachable!(),
        };
        let fzp_weights = expand_rings_to_2d_pinhole_weights(
            fzp_rings,
            lambda,
            lambda,
            &source,
            Some(&mask),
            max_points,
        );
        let ideal_weights = expand_ideal_lens_to_2d_pinhole_weights(
            3e-3,
            f0,
            lambda,
            &source,
            Some(&mask),
            max_points,
        );

        let n_side = ((max_points as f64).sqrt().floor() as usize).clamp(32, 600) & !1;
        let cell_size = (2.0 * 1e-3) / (n_side as f64);
        let x_alias = lambda * z / cell_size;

        let center_grid = Grid2D {
            x_min: -0.4e-3,
            x_max: 0.4e-3,
            y_min: -0.4e-3,
            y_max: 0.4e-3,
            nx: 9,
            ny: 9,
        };
        let alias_grid = Grid2D {
            x_min: x_alias - 0.4e-3,
            x_max: x_alias + 0.4e-3,
            y_min: -0.4e-3,
            y_max: 0.4e-3,
            nx: 9,
            ny: 9,
        };

        for (name, weights) in [("FZP_Square", fzp_weights), ("Ideal_Square", ideal_weights)] {
            let center_field = engine
                .propagate_pinholes_xy(&weights, lambda, &center_grid, z)
                .expect("gpu center xy");
            let alias_field = engine
                .propagate_pinholes_xy(&weights, lambda, &alias_grid, z)
                .expect("gpu alias xy");

            let center_i = center_field
                .iter()
                .map(|u| u.norm_sqr())
                .sum::<f64>()
                / (center_field.len() as f64);
            let alias_i = alias_field
                .iter()
                .map(|u| u.norm_sqr())
                .sum::<f64>()
                / (alias_field.len() as f64);

            assert!(
                alias_i < 1e-3 * center_i,
                "{name}: grating-lobe alias too strong at x_alias={x_alias}: alias_i={alias_i}, center_i={center_i}"
            );
        }
    }

    #[test]
    fn test_gpu_osa_blocks_zeroth_and_passes_first_order_on_fzp() {
        let _guard = gpu_test_guard();
        use crate::core::lens::apply_central_stop_to_rings;
        use crate::gpu::buffers::{
            build_osa_quad_nodes, expand_rings_to_quad_nodes_masked, make_gl8_radial_grid,
        };

        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let lambda = 550e-9;
        let f0 = 0.1;
        let diameter = 6e-3;
        let radius = 0.5 * diameter;
        let source = Source::plane_on_axis(1.0);

        let fzp = Lens::amplitude_fzp(AmplitudeFzpConfig {
            diameter,
            focal_length: f0,
            lambda_0: lambda,
            polarity: FzpPolarity::Positive,
            conjugate: Conjugate::Infinite,
        });
        let rings = match &fzp.geometry {
            LensGeometry::Rings(r) => r,
            _ => unreachable!(),
        };

        // Optimal OSA geometry: CS = 0.40 R, z_osa = 0.75 f0, r_osa = 0.30 R
        let r_cs = 0.40 * radius;
        let z_osa = 0.75 * f0;
        let r_osa = 0.30 * radius;

        // Without OSA (full FZP)
        let full_nodes =
            expand_rings_to_quad_nodes_masked(rings, lambda, lambda, &source, 2.5e-3, f0, None);
        let full_cache = engine
            .upload_quad_nodes(&full_nodes, lambda, 2.5e-3, f0)
            .expect("upload full");
        let full_focus = engine
            .propagate_cached_quad_nodes_1d(&full_cache, &[0.0, 2.0e-3], f0)
            .expect("prop full");

        // With CS + OSA
        let cs_rings = apply_central_stop_to_rings(rings, r_cs);
        let cs_nodes =
            expand_rings_to_quad_nodes_masked(&cs_rings, lambda, lambda, &source, r_osa, z_osa, None);
        let cs_cache = engine
            .upload_quad_nodes(&cs_nodes, lambda, r_osa, z_osa)
            .expect("upload cs");
        let (osa_rhos, osa_weights) = make_gl8_radial_grid(r_osa, 96);
        let field_at_osa = engine
            .propagate_cached_quad_nodes_1d(&cs_cache, &osa_rhos, z_osa)
            .expect("prop to osa");
        let osa_nodes = build_osa_quad_nodes(&osa_rhos, &osa_weights, &field_at_osa);
        let osa_cache = engine
            .upload_quad_nodes(&osa_nodes, lambda, r_osa, 1e-4)
            .expect("upload osa");
        let osa_focus = engine
            .propagate_cached_quad_nodes_1d(&osa_cache, &[0.0, 2.0e-3], f0 - z_osa)
            .expect("prop after osa");

        let full_peak = full_focus[0].norm_sqr();
        let osa_peak = osa_focus[0].norm_sqr();
        // Annular FZP with 40% CS has open area (1 - 0.16) = 84% -> peak intensity ~ 0.84^2 = 70%
        assert!(
            osa_peak > 0.55 * full_peak,
            "OSA attenuated +1st order focus too much: osa_peak={osa_peak}, full_peak={full_peak}"
        );

        // Off-axis at rho = 2.0 mm (inside 0th-order beam R = 3 mm, far outside +1st focus):
        // without OSA, 0th order has intensity ~ 0.25; with OSA, 0th order is blocked!
        let full_bg = full_focus[1].norm_sqr();
        let osa_bg = osa_focus[1].norm_sqr();
        assert!(
            osa_bg < 0.05 * full_bg,
            "OSA did not suppress 0th-order background: osa_bg={osa_bg}, full_bg={full_bg}"
        );
    }

    #[test]
    fn test_gpu_osa_ideal_lens_matches_single_step() {
        let _guard = gpu_test_guard();
        use crate::core::math::{delta_r, gl8_integrate_complex};
        use crate::gpu::buffers::{
            build_osa_quad_nodes, expand_ideal_lens_to_quad_nodes_annular, make_gl8_radial_grid,
            osa_radial_subintervals,
        };

        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let lambda = 550e-9;
        let k = 2.0 * PI / lambda;
        let f0 = 0.1; // 100 mm
        let radius = 2e-3; // D = 4 mm
        let r_cs = 0.8e-3; // central_stop diameter = 1.6 mm
        let z_osa = 0.075; // 75 mm
        let r_osa = 0.7e-3; // d_osa = 1.4 mm (cone at 75 mm has outer radius 0.5 mm)
        let source = Source::plane_on_axis(1.0);

        // Single-step CPU reference for annular IdealLens [r_cs, radius]
        let cpu_annular_axis = |z: f64| -> Complex64 {
            let n_sub = 256usize;
            let dr = (radius - r_cs) / (n_sub as f64);
            let mut sum = Complex64::ZERO;
            for s in 0..n_sub {
                let a = r_cs + (s as f64) * dr;
                let b = a + dr;
                sum += gl8_integrate_complex(a, b, |r| {
                    let (r0, dr0) = delta_r(r * r, z);
                    let (_, dr_lens) = delta_r(r * r, f0);
                    Complex64::cis(k * (dr0 - dr_lens)).scale(r / (r0 * r0))
                });
            }
            sum * Complex64::new(0.0, -2.0 * PI * z / lambda)
        };

        // Single-step GPU reference (no OSA, only central stop)
        let ref_nodes = expand_ideal_lens_to_quad_nodes_annular(
            radius, r_cs, f0, lambda, &source, 3.0e-3, z_osa, None,
        );
        let ref_cache = engine
            .upload_quad_nodes(&ref_nodes, lambda, 3.0e-3, z_osa)
            .expect("upload ref");

        // Two-step with wide OSA at z_osa = 75 mm, r_osa = 0.7 mm
        let n_sub_osa = osa_radial_subintervals(r_osa, Some(f0), z_osa, 5e-3, 3.0e-3, lambda);
        let (osa_rhos, osa_weights) = make_gl8_radial_grid(r_osa, n_sub_osa);
        let field_at_osa = engine
            .propagate_cached_quad_nodes_1d(&ref_cache, &osa_rhos, z_osa)
            .expect("prop to osa");
        let osa_nodes = build_osa_quad_nodes(&osa_rhos, &osa_weights, &field_at_osa);
        let osa_cache = engine
            .upload_quad_nodes(&osa_nodes, lambda, r_osa, 1e-4)
            .expect("upload osa");

        // 1. Axial peak around z = 100 mm (scan 90..115 mm) via 1D and via XZ
        let nz_scan = 251usize;
        let z_start = 0.090;
        let z_end = 0.115;
        let mut best_z_osa = z_start;
        let mut best_i_osa = -1.0_f64;
        for iz in 0..nz_scan {
            let z = z_start + (z_end - z_start) * (iz as f64) / ((nz_scan - 1) as f64);
            let u = engine
                .propagate_cached_quad_nodes_1d(&osa_cache, &[0.0], z - z_osa)
                .expect("axial osa")[0];
            let inten = u.norm_sqr();
            if inten > best_i_osa {
                best_i_osa = inten;
                best_z_osa = z;
            }
        }
        eprintln!(
            "OSA 1D axial peak at z = {:.3} mm (expected 100.0 mm), I_peak = {:.4e}",
            best_z_osa * 1e3,
            best_i_osa
        );

        let xz_osa = engine
            .propagate_cached_quad_nodes_xz(
                &osa_cache,
                0.0,
                0.0,
                1,
                z_start - z_osa,
                z_end - z_osa,
                nz_scan,
            )
            .expect("xz axial osa");
        let mut best_z_xz = z_start;
        let mut best_i_xz = -1.0_f64;
        for (iz, u) in xz_osa.iter().enumerate() {
            let z = z_start + (z_end - z_start) * (iz as f64) / ((nz_scan - 1) as f64);
            if u.norm_sqr() > best_i_xz {
                best_i_xz = u.norm_sqr();
                best_z_xz = z;
            }
        }
        eprintln!(
            "OSA XZ axial peak at z = {:.3} mm (expected 100.0 mm), I_peak = {:.4e}",
            best_z_xz * 1e3,
            best_i_xz
        );

        // 2. Focus intensity at (0, 0, 100 mm)
        let i_cpu_focus = cpu_annular_axis(f0).norm_sqr();
        let i_ref_focus = engine
            .propagate_cached_quad_nodes_1d(&ref_cache, &[0.0], f0)
            .expect("ref focus")[0]
            .norm_sqr();
        let i_osa_focus = engine
            .propagate_cached_quad_nodes_1d(&osa_cache, &[0.0], f0 - z_osa)
            .expect("osa focus")[0]
            .norm_sqr();
        let rel_focus_err = (i_osa_focus - i_ref_focus).abs() / i_ref_focus;
        let rel_cpu_err = (i_osa_focus - i_cpu_focus).abs() / i_cpu_focus;
        eprintln!(
            "Focus intensity: cpu={:.4e}, ref_gpu={:.4e}, osa_gpu={:.4e}, vs_ref={:.3}%, vs_cpu={:.3}%",
            i_cpu_focus,
            i_ref_focus,
            i_osa_focus,
            rel_focus_err * 100.0,
            rel_cpu_err * 100.0
        );

        // 3. Ring profile at z = 200 mm (geometric cone outer radius = 2.0 mm)
        let rhos_200: Vec<f64> = (0..121).map(|i| 3.0e-3 * (i as f64) / 120.0).collect();
        let prof_ref_200 = engine
            .propagate_cached_quad_nodes_1d(&ref_cache, &rhos_200, 0.2)
            .expect("ref 200");
        let prof_osa_200 = engine
            .propagate_cached_quad_nodes_1d(&osa_cache, &rhos_200, 0.2 - z_osa)
            .expect("osa 200");

        let max_in_cone_osa = rhos_200
            .iter()
            .zip(prof_osa_200.iter())
            .filter(|&(&r, _)| (0.8e-3..=2.0e-3).contains(&r))
            .map(|(_, u)| u.norm_sqr())
            .fold(0.0_f64, f64::max);
        let max_outside_cone_osa = rhos_200
            .iter()
            .zip(prof_osa_200.iter())
            .filter(|&(&r, _)| r > 2.15e-3)
            .map(|(_, u)| u.norm_sqr())
            .fold(0.0_f64, f64::max);
        let max_in_cone_ref = rhos_200
            .iter()
            .zip(prof_ref_200.iter())
            .filter(|&(&r, _)| (0.8e-3..=2.0e-3).contains(&r))
            .map(|(_, u)| u.norm_sqr())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "z=200mm: ref_in_cone={:.4e}, osa_in_cone={:.4e}, osa_outside_cone(>2.15mm)={:.4e}",
            max_in_cone_ref, max_in_cone_osa, max_outside_cone_osa
        );

        assert!(
            (best_z_osa - f0).abs() < 0.2e-3,
            "OSA 1D axial focus shifted to {:.3} mm (expected 100.0 mm)",
            best_z_osa * 1e3
        );
        assert!(
            (best_z_xz - f0).abs() < 0.2e-3,
            "OSA XZ axial focus shifted to {:.3} mm (expected 100.0 mm)",
            best_z_xz * 1e3
        );
        assert!(
            rel_focus_err < 0.02,
            "OSA focus intensity mismatch: ref={i_ref_focus:.4e}, osa={i_osa_focus:.4e} (err={:.2}%)",
            rel_focus_err * 100.0
        );
        assert!(
            rel_cpu_err < 0.02,
            "OSA vs CPU focus mismatch: cpu={i_cpu_focus:.4e}, osa={i_osa_focus:.4e} (err={:.2}%)",
            rel_cpu_err * 100.0
        );
        assert!(
            max_outside_cone_osa < 0.05 * max_in_cone_osa,
            "OSA ring leaked outside geometric cone r=2.0mm at z=200mm: out={max_outside_cone_osa:.4e}, in={max_in_cone_osa:.4e}"
        );
    }

    #[test]
    fn test_gpu_photon_sieve_osa_fresnel_fft_no_ghosts() {
        let _guard = gpu_test_guard();
        use crate::core::fft::{fresnel_osa_propagate_xy, select_fresnel_osa_grid};

        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let lambda = 550e-9;
        let f0 = 1.0; // 1000 mm
        let source = Source::plane_on_axis(1.0);

        for (diameter, count_factor) in [(0.020, 0.5), (0.200, 0.05)] {
            let sieve = Lens::photon_sieve(PhotonSieveConfig {
                diameter,
                focal_length: f0,
                lambda_0: lambda,
                include_center: false,
                count_factor,
                seed: 42,
                ..Default::default()
            });
            let pinholes = match &sieve.geometry {
                LensGeometry::Pinholes(p) => p,
                _ => unreachable!(),
            };

            let r_lens = 0.5 * diameter;
            let r_cs = 0.40 * r_lens;
            let z_osa = 0.75 * f0;
            let r_osa = 0.30 * r_lens;
            let dz = f0 - z_osa;

            let cache = engine
                .upload_pinholes_direct(pinholes, lambda, lambda, &source, r_cs, r_lens)
                .expect("upload pinholes direct");

            let (m, _l_osa, dx_osa, tight_grid, m_min) =
                select_fresnel_osa_grid(2.0 * r_osa, diameter, lambda, f0, dz, false);
            let tight_field = engine
                .propagate_cached_pinholes_xy(&cache, &tight_grid, z_osa)
                .expect("gpu osa stage1");

            let (field_m, dx_out) = fresnel_osa_propagate_xy(
                &tight_field,
                tight_grid.nx,
                m_min,
                m,
                dx_osa,
                r_osa,
                lambda,
                dz,
            );

            let half_m = (m / 2) as isize;
            let center_i = field_m[(m / 2) * m + (m / 2)].norm_sqr();
            let delta_rayleigh = 1.22 * lambda * f0 / diameter;
            let min_ghost_r = 10.0 * delta_rayleigh;
            let half_w = 0.5 * (m as f64) * dx_out;

            let mut global_max = 0.0_f64;
            let mut max_outside = 0.0_f64;
            for q in 0..m {
                let y = ((q as isize - half_m) as f64) * dx_out;
                for p in 0..m {
                    let x = ((p as isize - half_m) as f64) * dx_out;
                    let inten = field_m[q * m + p].norm_sqr();
                    global_max = global_max.max(inten);
                    let r = x.hypot(y);
                    if r > min_ghost_r && x.abs() < 0.9 * half_w && y.abs() < 0.9 * half_w {
                        max_outside = max_outside.max(inten);
                    }
                }
            }

            assert!(
                center_i > 0.9 * global_max && center_i > 0.0,
                "D={diameter}: main peak not at center: center={center_i:.4e}, global_max={global_max:.4e}"
            );
            assert!(
                max_outside < 0.01 * center_i,
                "D={diameter}: ghost peak outside 10*Rayleigh: max_outside={max_outside:.4e}, center={center_i:.4e}"
            );
        }
    }

    #[test]
    fn test_gpu_telescope_osa_no_spherical_aberration_blur() {
        let _guard = gpu_test_guard();
        use crate::core::lens::{AmplitudeFzpConfig, FzpPolarity, apply_central_stop_to_rings};
        use crate::gpu::buffers::{
            build_osa_quad_nodes, expand_ideal_lens_to_quad_nodes_annular,
            expand_rings_to_quad_nodes_masked, make_gl8_radial_grid, osa_radial_subintervals,
        };

        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let lambda = 550e-9;
        let diameter = 0.100; // 100 mm telescope objective
        let radius = 0.5 * diameter;
        let f0 = 0.500; // 500 mm (f/5)
        let r_cs = 0.40 * radius; // 20 mm
        let z_osa = 0.75 * f0; // 375 mm
        let r_osa = 0.30 * radius; // 15 mm (m=+1 cone outer radius is 12.5 mm)
        let source = Source::plane_on_axis(1.0);
        let delta_rayleigh = 1.22 * lambda * f0 / diameter;
        let probe_rhos = [0.0, 2.0 * delta_rayleigh];

        // 1. IdealLens
        let ideal_ref_nodes = expand_ideal_lens_to_quad_nodes_annular(
            radius,
            r_cs,
            f0,
            lambda,
            &source,
            probe_rhos[1],
            f0,
            None,
        );
        let ideal_ref_prof = engine
            .propagate_quad_nodes_1d(&ideal_ref_nodes, lambda, &probe_rhos, f0)
            .expect("ideal ref");

        let ideal_stage1_nodes = expand_ideal_lens_to_quad_nodes_annular(
            radius, r_cs, f0, lambda, &source, r_osa, z_osa, None,
        );
        let n_sub = osa_radial_subintervals(r_osa, Some(f0), z_osa, f0 - z_osa, probe_rhos[1], lambda);
        let (osa_rhos, osa_weights) = make_gl8_radial_grid(r_osa, n_sub);
        let ideal_at_osa = engine
            .propagate_quad_nodes_1d(&ideal_stage1_nodes, lambda, &osa_rhos, z_osa)
            .expect("ideal stage1");
        let ideal_osa_nodes = build_osa_quad_nodes(&osa_rhos, &osa_weights, &ideal_at_osa);
        let ideal_osa_prof = engine
            .propagate_quad_nodes_1d(&ideal_osa_nodes, lambda, &probe_rhos, f0 - z_osa)
            .expect("ideal stage2");

        let i_ref = ideal_ref_prof[0].norm_sqr();
        let i_osa = ideal_osa_prof[0].norm_sqr();
        let rel_err = (i_osa - i_ref).abs() / i_ref;
        assert!(
            rel_err < 0.05,
            "IdealLens telescope OSA peak mismatch: ref={i_ref:.4e}, osa={i_osa:.4e}, err={:.2}%",
            rel_err * 100.0
        );
        assert!(
            ideal_osa_prof[1].norm_sqr() < 0.10 * i_osa,
            "IdealLens telescope OSA blur halo at 2*Rayleigh: ring={:.4e}, peak={i_osa:.4e}",
            ideal_osa_prof[1].norm_sqr()
        );

        // 2. AmplitudeFzp
        let fzp = Lens::amplitude_fzp(AmplitudeFzpConfig {
            diameter,
            focal_length: f0,
            lambda_0: lambda,
            polarity: FzpPolarity::Positive,
            conjugate: Default::default(),
        });
        let rings = match &fzp.geometry {
            LensGeometry::Rings(r) => apply_central_stop_to_rings(r, r_cs),
            _ => unreachable!(),
        };
        let fzp_ref_nodes = expand_rings_to_quad_nodes_masked(
            &rings,
            lambda,
            lambda,
            &source,
            probe_rhos[1],
            f0,
            None,
        );
        let fzp_ref_prof = engine
            .propagate_quad_nodes_1d(&fzp_ref_nodes, lambda, &probe_rhos, f0)
            .expect("fzp ref");

        let fzp_stage1_nodes = expand_rings_to_quad_nodes_masked(
            &rings, lambda, lambda, &source, r_osa, z_osa, None,
        );
        let fzp_at_osa = engine
            .propagate_quad_nodes_1d(&fzp_stage1_nodes, lambda, &osa_rhos, z_osa)
            .expect("fzp stage1");
        let fzp_osa_nodes = build_osa_quad_nodes(&osa_rhos, &osa_weights, &fzp_at_osa);
        let fzp_osa_prof = engine
            .propagate_quad_nodes_1d(&fzp_osa_nodes, lambda, &probe_rhos, f0 - z_osa)
            .expect("fzp stage2");

        let fzp_i_ref = fzp_ref_prof[0].norm_sqr();
        let fzp_i_osa = fzp_osa_prof[0].norm_sqr();
        let fzp_rel_err = (fzp_i_osa - fzp_i_ref).abs() / fzp_i_ref;
        assert!(
            fzp_rel_err < 0.05,
            "AmplitudeFzp telescope OSA peak mismatch: ref={fzp_i_ref:.4e}, osa={fzp_i_osa:.4e}, err={:.2}%",
            fzp_rel_err * 100.0
        );
        assert!(
            fzp_osa_prof[1].norm_sqr() < 0.10 * fzp_i_osa,
            "AmplitudeFzp telescope OSA blur halo at 2*Rayleigh: ring={:.4e}, peak={fzp_i_osa:.4e}",
            fzp_osa_prof[1].norm_sqr()
        );
    }

    #[test]
    fn test_gpu_photon_sieve_osa_defocused_no_square_clipping() {
        let _guard = gpu_test_guard();
        use crate::core::fft::{fresnel_osa_propagate_xy_general, select_osa_stage1_grid};

        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let lambda = 550e-9;
        let diameter = 0.200; // 200 mm
        let r_lens = 0.5 * diameter;
        let f0 = 5.0; // 5000 mm
        let z_s = 10.0; // 10000 mm -> z_img = 10000 mm
        let source = Source::spherical_on_axis(1.0, z_s);

        let sieve = Lens::photon_sieve(PhotonSieveConfig {
            diameter,
            focal_length: f0,
            lambda_0: lambda,
            include_center: false,
            count_factor: 0.15,
            seed: 42,
            ..Default::default()
        });
        let pinholes = match &sieve.geometry {
            LensGeometry::Pinholes(p) => p,
            _ => unreachable!(),
        };

        let r_cs = 0.40 * r_lens; // 40 mm
        let z_osa = 5.0; // 5000 mm
        let r_osa = 0.030; // D_osa = 60 mm (radius 30 mm)
        let z_obs = 15.0; // 15000 mm -> defocused ring r in [20mm, 25mm]
        let dz = z_obs - z_osa; // 10000 mm
        let d_foc = Some(10.0 - z_osa); // z_img - z_osa = 5000 mm

        let cache = engine
            .upload_pinholes_direct(pinholes, lambda, lambda, &source, r_cs, r_lens)
            .expect("upload pinholes");
        let (k_s1, dx_s1, tight_grid) = select_osa_stage1_grid(r_osa, false);
        let stage1 = engine
            .propagate_cached_pinholes_xy(&cache, &tight_grid, z_osa)
            .expect("stage1");

        let out_grid = Grid2D {
            x_min: -0.040,
            x_max: 0.040,
            y_min: -0.040,
            y_max: 0.040,
            nx: 65,
            ny: 65,
        };
        let (_, intens, _) = fresnel_osa_propagate_xy_general(
            &stage1,
            k_s1,
            dx_s1,
            r_osa,
            d_foc,
            lambda,
            dz,
            &out_grid,
            false,
        );

        let mut max_in_ring = 0.0_f64;
        let mut max_outside = 0.0_f64;
        let mut sum_x_ring = 0.0_f64;
        let mut cnt_x_ring = 0usize;
        let mut sum_y_ring = 0.0_f64;
        let mut cnt_y_ring = 0usize;
        for iy in 0..out_grid.ny {
            let y = out_grid.y_at(iy);
            for ix in 0..out_grid.nx {
                let x = out_grid.x_at(ix);
                let r = x.hypot(y);
                let val = intens[iy * out_grid.nx + ix];
                if (0.018..=0.030).contains(&r) {
                    max_in_ring = max_in_ring.max(val);
                    if y.abs() < 1e-6 && x > 0.018 {
                        sum_x_ring += val;
                        cnt_x_ring += 1;
                    }
                    if x.abs() < 1e-6 && y > 0.018 {
                        sum_y_ring += val;
                        cnt_y_ring += 1;
                    }
                } else if r > 0.033 {
                    max_outside = max_outside.max(val);
                }
            }
        }
        let mean_x_ring = sum_x_ring / (cnt_x_ring.max(1) as f64);
        let mean_y_ring = sum_y_ring / (cnt_y_ring.max(1) as f64);
        assert!(
            max_in_ring > 0.0 && mean_x_ring > 0.1 * max_in_ring && mean_y_ring > 0.1 * max_in_ring,
            "Expected circular ring in r=[18mm, 30mm] (far outside old 6.44mm square): max_ring={max_in_ring:.4e}, mean_x={mean_x_ring:.4e}, mean_y={mean_y_ring:.4e}"
        );
        assert!(
            max_outside < 0.15 * max_in_ring,
            "Unexpected energy outside r=33mm: out={max_outside:.4e}, ring={max_in_ring:.4e}"
        );
    }

    #[test]
    fn test_gpu_rings_1d_negative_rho_symmetry_and_single_strip_job_completion() {
        let _guard = gpu_test_guard();
        let engine = GpuDiffractionEngine::new_headless().expect("headless GPU init");
        let lambda = 550e-9;
        let lens = Lens::circle(4e-3, lambda);
        let rings = match &lens.geometry {
            LensGeometry::Rings(r) => r,
            _ => unreachable!(),
        };
        let source = Source::plane_on_axis(1.0);
        let rhos = [0.0, 50e-6, -50e-6, 150e-6, -150e-6];
        let prof = engine
            .propagate_rings_1d(rings, lambda, lambda, &source, &rhos, 0.1)
            .expect("rings 1d");
        assert!((prof[1] - prof[2]).norm() < 1e-6 * prof[1].norm().max(1.0));
        assert!((prof[3] - prof[4]).norm() < 1e-6 * prof[3].norm().max(1.0));

        // Verify single-strip PinholeRenderJob completes cleanly and stays complete if polled again
        let holes = vec![PinholeWeight {
            x: 0.0,
            y: 0.0,
            radius: 50e-6,
            weight: Complex64::new(std::f64::consts::PI * 2500e-12, 0.0),
            alpha: 0.0,
            beta: 0.0,
        }];
        let cache = engine.upload_pinhole_weights(&holes, lambda).expect("upload");
        let grid = Grid2D {
            x_min: -1e-4,
            x_max: 1e-4,
            y_min: -1e-4,
            y_max: 1e-4,
            nx: 16,
            ny: 16,
        };
        let mut job = engine.begin_pinhole_xy_job(&cache, &grid, 0.05);
        let first = engine.step_pinhole_job(&mut job, 4).expect("first step");
        assert!(first.is_some());
        let second = engine.step_pinhole_job(&mut job, 4).expect("second step");
        assert!(second.is_some());
    }
}
