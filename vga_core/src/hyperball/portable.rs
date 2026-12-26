//! HyperBall on any GPU with Vulkan, Metal or DirectX 12, through wgpu.
//!
//! The counters stay on the GPU. The encoded graph does too if it fits; otherwise
//! it's sent in batches every step. Which one is logged. The kernels are in
//! `kernels/hll.wgsl`; its header explains how they do without 64-bit numbers.
//!
//! A binding can only be so big (often 2 or 4 GB), so the counters are split over up
//! to MAX_SHARDS buffers. There's deliberately no fallback: if they don't fit, that's
//! an error.

use super::{Backend, Growth, BATCH_NODES};
use crate::edge::Sums;
use crate::graph::VisibilityGraph;
use crate::hll::{self, Estimator};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use wgpu::util::DeviceExt;
use wgpu::{BindGroup, BindGroupLayout, Buffer, BufferUsages, ComputePipeline};

const KERNELS: &str = include_str!("../kernels/hll.wgsl");
const NODES_PER_GROUP: u32 = 256;
const MAX_GROUPS_ACROSS: u32 = 65_535;

/// Buffers per set of counters. Must match hll.wgsl.
const MAX_SHARDS: usize = 8;
/// Bindings in hll.wgsl: 0 is the settings, then the shards of the current counters, the
/// shards of the next ones, and the buffers in `Buffers::bound`.
const FIRST_SHARD: usize = 1;
const FIRST_BUFFER: usize = FIRST_SHARD + 2 * MAX_SHARDS;
/// Which of the buffers in `Buffers::bound` the kernels only read.
const READ_ONLY: [bool; 10] = [true, true, true, false, false, false, false, false, true, true];

const STORAGE: BufferUsages = BufferUsages::STORAGE;

fn read_write() -> BufferUsages {
    STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC
}

fn megabytes(bytes: u64) -> f64 {
    bytes as f64 / 1e6
}

struct Gpu {
    name: String,
    /// Most bytes in one storage binding.
    binding_limit: u64,
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Held while allocating: the device keeps one stack of error scopes for all threads.
    allocating: Mutex<()>,
    /// Set if the driver drops the device, after a crash or a reset for example.
    lost: Arc<AtomicBool>,
}

impl Gpu {
    /// The GPU, opened the first time and then shared. Opening it for every run fails after about
    /// ten: NVIDIA's driver stops answering, and Vulkan offers a software renderer instead. Some
    /// drivers also crash if two threads open it at once, and QGIS can run two analyses together.
    fn shared() -> Result<Arc<Self>, String> {
        static GPU: Mutex<Option<Arc<Gpu>>> = Mutex::new(None);
        let mut opened = GPU.lock().unwrap_or_else(PoisonError::into_inner);
        match &*opened {
            Some(gpu) if !gpu.lost.load(Ordering::Relaxed) => Ok(gpu.clone()),
            _ => Ok(opened.insert(Arc::new(Self::open()?)).clone()),
        }
    }

    fn open() -> Result<Self, String> {
        // PRIMARY is Vulkan, Metal and DX12. OpenGL is slow to look for and lacks the limits needed.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok_or("no GPU found with Vulkan, Metal or DirectX 12")?;
        let limits = adapter.limits();
        let info = adapter.get_info();
        let name = info.name;
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(format!("no GPU found, only '{name}', which runs on the processor"));
        }
        eprintln!("    [hyperball] GPU: {name} ({:?})", info.backend);
        let binding_limit = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
        let wanted = wgpu::DeviceDescriptor {
            label: Some("enfilade"),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wanted, None))
            .map_err(|e| format!("could not open '{name}': {e}"))?;
        let lost = Arc::new(AtomicBool::new(false));
        let flag = lost.clone();
        device.set_device_lost_callback(move |_, _| flag.store(true, Ordering::Relaxed));
        Ok(Gpu { name, binding_limit, device, queue, allocating: Mutex::new(()), lost })
    }

    fn empty(&self, label: &str, bytes: u64, usage: BufferUsages) -> Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(4),
            usage,
            mapped_at_creation: false,
        })
    }

    fn filled<T: bytemuck::Pod>(&self, label: &str, data: &[T], usage: BufferUsages) -> Buffer {
        if data.is_empty() {
            return self.empty(label, 4, usage);
        }
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage,
        })
    }

    /// Run something that allocates, and report running out of memory as an error.
    fn allocating<T>(&self, allocate: impl FnOnce() -> T) -> Result<T, String> {
        let _turn = self.allocating.lock().unwrap_or_else(PoisonError::into_inner);
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let made = allocate();
        self.wait();
        match pollster::block_on(self.device.pop_error_scope()) {
            None => Ok(made),
            Some(e) => Err(e.to_string()),
        }
    }

    /// Run a kernel over `groups` workgroups.
    fn run(&self, kernel: &ComputePipeline, bindings: &BindGroup, groups: u32) {
        let mut commands = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = commands.begin_compute_pass(&Default::default());
            pass.set_pipeline(kernel);
            pass.set_bind_group(0, bindings, &[]);
            pass.dispatch_workgroups(groups.clamp(1, MAX_GROUPS_ACROSS), groups.div_ceil(MAX_GROUPS_ACROSS).max(1), 1);
        }
        self.queue.submit(Some(commands.finish()));
    }

    /// Write bytes to the start of a buffer, padded to whole words as wgpu requires.
    fn write_padded(&self, buffer: &Buffer, bytes: &[u8]) {
        let mut padded = bytes.to_vec();
        padded.resize(bytes.len().next_multiple_of(4).max(4), 0);
        self.queue.write_buffer(buffer, 0, &padded);
    }

    /// Copy the start of a buffer back, by way of `mailbox`.
    fn read<T: bytemuck::Pod>(&self, from: &Buffer, mailbox: &Buffer, count: usize) -> Result<Vec<T>, String> {
        let bytes = (count * std::mem::size_of::<T>()) as u64;
        let mut commands = self.device.create_command_encoder(&Default::default());
        commands.copy_buffer_to_buffer(from, 0, mailbox, 0, bytes);
        self.queue.submit(Some(commands.finish()));
        let slice = mailbox.slice(0..bytes);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.wait();
        let mapped = receiver.recv().map_err(|e| e.to_string()).and_then(|r| r.map_err(|e| e.to_string()));
        mapped.map_err(|e| format!("could not read results from '{}': {e}", self.name))?;
        let values = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        mailbox.unmap();
        Ok(values)
    }

    fn wait(&self) {
        self.device.poll(wgpu::Maintain::Wait);
    }
}

/// How the counters are split over buffers: 2^shift nodes in each, so that the kernels can
/// find a node's shard with a shift and a mask.
struct Shards {
    shift: u32,
    nodes: usize,
    counter_bytes: usize,
}

impl Shards {
    /// `limit` is the most bytes in one shard.
    fn plan(nodes: usize, counter_bytes: usize, limit: u64, gpu: &str) -> Result<Self, String> {
        let nodes_at_most = limit / counter_bytes as u64;
        if nodes_at_most == 0 {
            return Err(format!("one counter ({counter_bytes} B) is too big for a shard ({limit} B)"));
        }
        let shards = Shards { shift: nodes_at_most.ilog2().min(31), nodes, counter_bytes };
        let needed = nodes.div_ceil(shards.size());
        if needed > MAX_SHARDS {
            return Err(format!(
                "the counters need {needed} shards of {:.0} MB, but '{gpu}' can only use {MAX_SHARDS}. \
                 Lower the precision, or analyse a smaller area",
                megabytes((shards.size() * counter_bytes) as u64),
            ));
        }
        Ok(shards)
    }

    fn size(&self) -> usize {
        1 << self.shift
    }

    /// Always MAX_SHARDS buffers, since each needs something bound; the spare ones are tiny.
    fn allocate(&self, gpu: &Gpu, label: &str) -> Vec<Buffer> {
        (0..MAX_SHARDS)
            .map(|k| {
                let nodes = self.nodes.saturating_sub(k * self.size()).min(self.size());
                gpu.empty(&format!("{label} {k}"), (nodes * self.counter_bytes) as u64, read_write())
            })
            .collect()
    }
}

/// The encoded graph on the GPU.
struct EncodedGraph {
    buffer: Buffer,
    /// Whether all of it is there. If not, `buffer` holds one batch at a time.
    resident: bool,
}

impl EncodedGraph {
    fn new(gpu: &Gpu, graph: &VisibilityGraph) -> Result<Self, String> {
        let bytes = graph.encoded().len() as u64;
        if bytes > 0 && bytes <= gpu.binding_limit {
            match gpu.allocating(|| Self::upload(gpu, graph.encoded())) {
                Ok(buffer) => {
                    eprintln!("    [hyperball] graph: {:.0} MB, kept on the GPU", megabytes(bytes));
                    return Ok(EncodedGraph { buffer, resident: true });
                }
                Err(e) => eprintln!("    [hyperball] graph doesn't fit on the GPU ({e})"),
            }
        }
        let batch = graph.largest_batch(BATCH_NODES).next_multiple_of(4) as u64;
        if batch > gpu.binding_limit {
            return Err(format!("a batch of the graph ({:.0} MB) is too big for '{}'", megabytes(batch), gpu.name));
        }
        eprintln!("    [hyperball] graph: {:.0} MB, sent in batches every step", megabytes(bytes));
        let buffer = gpu.empty("graph batch", batch, STORAGE | BufferUsages::COPY_DST);
        Ok(EncodedGraph { buffer, resident: false })
    }

    fn upload(gpu: &Gpu, encoded: &[u8]) -> Buffer {
        let size = encoded.len().next_multiple_of(4) as u64;
        let buffer = gpu.empty("graph", size, STORAGE | BufferUsages::COPY_DST);
        gpu.write_padded(&buffer, encoded);
        buffer
    }
}

/// Settings for the kernels. Must match hll.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Settings {
    nodes: u32,
    precision: u32,
    counter_words: u32,
    batch_start: u32,
    batch_nodes: u32,
    /// Where the batch starts in the encoded graph, wrapped to 32 bits like the offsets.
    batch_offset: u32,
    step: u32,
    bias_entries: u32,
    linear_up_to: f32,
    alpha: f32,
    registers: f32,
    shard_shift: u32,
}

struct Buffers {
    settings: Buffer,
    /// Two sets of counters and counts. They swap between current and next every step.
    counters: [Vec<Buffer>; 2],
    reached: [Buffer; 2],
    offsets: Buffer,
    degrees: Buffer,
    depths: Buffer,
    shells: Buffer,
    changed: Buffer,
    raw_estimates: Buffer,
    biases: Buffer,
    /// For reading back a value for every node, or just one.
    mailbox: Buffer,
    small_mailbox: Buffer,
}

impl Buffers {
    fn new(gpu: &Gpu, graph: &VisibilityGraph, shards: &Shards, estimator: &Estimator) -> Result<Self, String> {
        let n = graph.n_nodes() as u64;
        let counters = gpu
            .allocating(|| [shards.allocate(gpu, "counters a"), shards.allocate(gpu, "counters b")])
            .map_err(|e| format!("the counters don't fit on '{}': {e}", gpu.name))?;
        // The first step is known exactly: a node's neighbours are one step away
        let depths: Vec<f32> = graph.degrees.iter().map(|&d| d as f32).collect();
        let shells: Vec<f32> = depths.iter().map(|&d| if d > 0.0 { d * d.log2() } else { 0.0 }).collect();
        let offsets: Vec<u32> = graph.byte_offsets.iter().map(|&o| o as u32).collect();
        let for_mailbox = BufferUsages::MAP_READ | BufferUsages::COPY_DST;
        Ok(Buffers {
            settings: gpu.empty(
                "settings",
                std::mem::size_of::<Settings>() as u64,
                BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            ),
            counters,
            reached: [gpu.empty("reached a", n * 4, read_write()), gpu.empty("reached b", n * 4, read_write())],
            offsets: gpu.filled("offsets", &offsets, STORAGE),
            degrees: gpu.filled("degrees", &graph.degrees, STORAGE),
            depths: gpu.filled("depths", &depths, read_write()),
            shells: gpu.filled("shells", &shells, read_write()),
            changed: gpu.empty("changed", 4, read_write()),
            raw_estimates: gpu.filled("raw estimates", &to_f32(estimator.bias.raw_estimates), STORAGE),
            biases: gpu.filled("biases", &to_f32(estimator.bias.biases), STORAGE),
            mailbox: gpu.empty("mailbox", n * 4, for_mailbox),
            small_mailbox: gpu.empty("small mailbox", 4, for_mailbox),
        })
    }

    /// The buffers from binding FIRST_BUFFER on, when set `current` holds the current counters.
    fn bound<'b>(&'b self, graph: &'b EncodedGraph, current: usize) -> [&'b Buffer; READ_ONLY.len()] {
        [
            &graph.buffer,
            &self.offsets,
            &self.degrees,
            &self.reached[current],
            &self.reached[1 - current],
            &self.depths,
            &self.shells,
            &self.changed,
            &self.raw_estimates,
            &self.biases,
        ]
    }

    fn bind(&self, gpu: &Gpu, layout: &BindGroupLayout, graph: &EncodedGraph, current: usize) -> BindGroup {
        let shards = self.counters[current].iter().chain(&self.counters[1 - current]);
        let buffers = std::iter::once(&self.settings).chain(shards).chain(self.bound(graph, current));
        let entries: Vec<_> = buffers
            .zip(0..)
            .map(|(buffer, binding)| wgpu::BindGroupEntry { binding, resource: buffer.as_entire_binding() })
            .collect();
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout, entries: &entries })
    }
}

struct Kernels {
    layout: BindGroupLayout,
    init: ComputePipeline,
    join: ComputePipeline,
    count: ComputePipeline,
    accumulate: ComputePipeline,
}

impl Kernels {
    fn new(gpu: &Gpu) -> Self {
        let layout = binding_layout(gpu);
        let pipeline_layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hll.wgsl"),
            source: wgpu::ShaderSource::Wgsl(KERNELS.into()),
        });
        let kernel = |name: &str| {
            gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Kernels {
            init: kernel("hll_init"),
            join: kernel("hll_decode_union"),
            count: kernel("hll_cardinality"),
            accumulate: kernel("hll_accumulate"),
            layout,
        }
    }
}

fn binding_layout(gpu: &Gpu) -> BindGroupLayout {
    let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
    let mut types = vec![wgpu::BufferBindingType::Uniform];
    types.extend([storage(true); MAX_SHARDS]);
    types.extend([storage(false); MAX_SHARDS]);
    debug_assert_eq!(types.len(), FIRST_BUFFER);
    types.extend(READ_ONLY.map(storage));
    let entries: Vec<_> = types
        .into_iter()
        .zip(0..)
        .map(|(ty, binding)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        })
        .collect();
    gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries })
}

pub struct WgpuBackend<'a> {
    graph: &'a VisibilityGraph,
    gpu: Arc<Gpu>,
    kernels: Kernels,
    buffers: Buffers,
    encoded: EncodedGraph,
    settings: Settings,
    /// Bindings for when each set of counters is the current one.
    bindings: [BindGroup; 2],
    current: usize,
}

impl<'a> WgpuBackend<'a> {
    /// `shard_limit` caps the size of a shard below what the GPU allows. Tests use it to get
    /// several shards from a small graph.
    pub fn new(graph: &'a VisibilityGraph, precision: u8, shard_limit: Option<u64>) -> Result<Self, String> {
        let gpu = Gpu::shared()?;
        let counter_bytes = hll::bytes_per_counter(precision);
        let limit = shard_limit.map_or(gpu.binding_limit, |limit| limit.min(gpu.binding_limit));
        let shards = Shards::plan(graph.n_nodes(), counter_bytes, limit, &gpu.name)?;
        let estimator = Estimator::new(precision);
        let buffers = Buffers::new(&gpu, graph, &shards, &estimator)?;
        let encoded = EncodedGraph::new(&gpu, graph)?;
        let kernels = Kernels::new(&gpu);
        let bindings = [0, 1].map(|current| buffers.bind(&gpu, &kernels.layout, &encoded, current));
        let settings = Settings {
            nodes: graph.n_nodes() as u32,
            precision: precision as u32,
            counter_words: (counter_bytes / 4) as u32,
            batch_start: 0,
            batch_nodes: 0,
            batch_offset: 0,
            step: 0,
            bias_entries: estimator.bias.raw_estimates.len() as u32,
            linear_up_to: estimator.bias.linear_up_to as f32,
            alpha: estimator.alpha as f32,
            registers: (1u32 << precision) as f32,
            shard_shift: shards.shift,
        };
        let backend = WgpuBackend { graph, gpu, kernels, buffers, encoded, settings, bindings, current: 0 };
        backend.count_self();
        Ok(backend)
    }

    /// Start every counter with its own node. The kernels write to the next counters, so this
    /// runs as if the others were current.
    fn count_self(&self) {
        self.send_settings();
        let others = &self.bindings[1 - self.current];
        self.gpu.run(&self.kernels.init, others, self.node_groups());
        self.gpu.run(&self.kernels.count, others, self.settings.nodes);
        self.gpu.wait();
    }

    /// Workgroups for the kernels that handle NODES_PER_GROUP nodes in each.
    fn node_groups(&self) -> u32 {
        self.settings.nodes.div_ceil(NODES_PER_GROUP)
    }

    fn send_settings(&self) {
        self.gpu.queue.write_buffer(&self.buffers.settings, 0, bytemuck::bytes_of(&self.settings));
    }

    /// Join neighbours' counters for a run of nodes, whose encoded neighbours start at `offset`
    /// in the graph buffer's own terms.
    fn join(&mut self, nodes: Range<usize>, offset: u64) {
        self.settings.batch_start = nodes.start as u32;
        self.settings.batch_nodes = nodes.len() as u32;
        self.settings.batch_offset = offset as u32;
        self.send_settings();
        self.gpu.run(&self.kernels.join, &self.bindings[self.current], nodes.len() as u32);
    }

    fn join_all(&mut self) {
        let graph = self.graph;
        if self.encoded.resident {
            self.join(0..graph.n_nodes(), 0);
            self.gpu.wait();
            return;
        }
        for nodes in graph.batches(BATCH_NODES) {
            self.gpu.write_padded(&self.encoded.buffer, graph.encoded_for(&nodes));
            let offset = graph.byte_offsets[nodes.start];
            self.join(nodes, offset);
            // Metal, unlike Vulkan, doesn't hold the next upload back until this has been read
            self.gpu.wait();
        }
    }

    fn read_nodes(&self, buffer: &Buffer) -> Result<Vec<f64>, String> {
        let values: Vec<f32> = self.gpu.read(buffer, &self.buffers.mailbox, self.graph.n_nodes())?;
        Ok(values.into_iter().map(f64::from).collect())
    }
}

impl Backend for WgpuBackend<'_> {
    fn grow(&mut self, step: usize) -> Result<Growth, String> {
        self.join_all();
        // The first step's sums are there already, so 0 tells the kernel only to look for changes
        self.settings.step = if step == 1 { 0 } else { step as u32 };
        self.send_settings();
        self.gpu.queue.write_buffer(&self.buffers.changed, 0, &[0; 4]);
        let bindings = &self.bindings[self.current];
        self.gpu.run(&self.kernels.count, bindings, self.settings.nodes);
        self.gpu.run(&self.kernels.accumulate, bindings, self.node_groups());
        let changed: Vec<u32> = self.gpu.read(&self.buffers.changed, &self.buffers.small_mailbox, 1)?;
        self.current = 1 - self.current;
        Ok(Growth { reached: self.read_nodes(&self.buffers.reached[self.current])?, any: changed[0] != 0 })
    }

    fn sums(&mut self) -> Result<Sums, String> {
        Ok(Sums { depths: self.read_nodes(&self.buffers.depths)?, shells: self.read_nodes(&self.buffers.shells)? })
    }
}

fn to_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

/// Whether there's a GPU to test on.
#[cfg(test)]
pub fn available() -> bool {
    Gpu::shared().is_ok()
}
