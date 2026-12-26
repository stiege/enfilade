//! HyperBall on an NVIDIA GPU, through CUDA.
//!
//! The counters stay in GPU memory. If they'd take more than MEMORY_SHARE of what's
//! free, they go in unified memory instead, which can spill into the computer's own at
//! the cost of speed; that is logged. The encoded graph is sent in batches every step.

use super::{shell_term, Backend, Growth, BATCH_NODES};
use crate::edge::Sums;
use crate::graph::VisibilityGraph;
use crate::hll::{self, Estimator};
use cudarc::driver::result::mem_get_info;
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DriverError, LaunchArgs, LaunchConfig,
    PinnedHostSlice, PushKernelArg, UnifiedSlice,
};
use cudarc::nvrtc::Ptx;
use std::ops::Range;
use std::sync::Arc;

const KERNELS: &str = include_str!(concat!(env!("OUT_DIR"), "/hll.ptx"));
const MEMORY_SHARE: f64 = 0.85;
/// Threads in a block: for kernels that handle a node in each, and at most for those that
/// spread one node's counter over them.
const BLOCK: u32 = 256;

type Driver<T> = Result<T, DriverError>;

fn explain(doing: &str) -> impl Fn(DriverError) -> String + '_ {
    move |e| format!("CUDA failed while {doing}: {e}")
}

/// Whether there's a CUDA device to use.
pub fn check() -> Result<(), String> {
    CudaContext::new(0).map(|_| ()).map_err(|e| format!("no CUDA device: {e}"))
}

fn blocks(count: u32, threads: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (count, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }
}

/// Every node's counter, in either kind of memory.
enum Counters {
    Device(CudaSlice<u8>),
    Unified(UnifiedSlice<u8>),
}

impl Counters {
    /// Room for the current counters and the next ones, of `bytes` each.
    fn pair(context: &Arc<CudaContext>, bytes: usize) -> Driver<[Self; 2]> {
        let free = mem_get_info()?.0;
        let unified = (2 * bytes) as f64 > free as f64 * MEMORY_SHARE;
        eprintln!(
            "    [hyperball] CUDA: counters take {:.0} MB of {:.0} MB free{}",
            2.0 * bytes as f64 / 1e6,
            free as f64 / 1e6,
            if unified { ", so some will be kept in the computer's memory, which is slower" } else { "" }
        );
        Ok([Self::allocate(context, bytes, unified)?, Self::allocate(context, bytes, unified)?])
    }

    fn allocate(context: &Arc<CudaContext>, bytes: usize, unified: bool) -> Driver<Self> {
        if unified {
            // Safety: every counter is written by the first kernel before anything reads it.
            Ok(Counters::Unified(unsafe { context.alloc_unified(bytes, true) }?))
        } else {
            Ok(Counters::Device(context.default_stream().alloc_zeros(bytes)?))
        }
    }

    fn pass<'a, 'b: 'a>(&'b self, launch: &mut LaunchArgs<'a>) {
        match self {
            Counters::Device(counters) => launch.arg(counters),
            Counters::Unified(counters) => launch.arg(counters),
        };
    }

    fn pass_mut<'a, 'b: 'a>(&'b mut self, launch: &mut LaunchArgs<'a>) {
        match self {
            Counters::Device(counters) => launch.arg(counters),
            Counters::Unified(counters) => launch.arg(counters),
        };
    }
}

struct Kernels {
    init: CudaFunction,
    join: CudaFunction,
    count: CudaFunction,
    accumulate: CudaFunction,
}

impl Kernels {
    fn load(context: &Arc<CudaContext>) -> Driver<Self> {
        let module = context.load_module(Ptx::from_src(KERNELS))?;
        Ok(Kernels {
            init: module.load_function("hll_init_kernel")?,
            join: module.load_function("hll_decode_union_kernel")?,
            count: module.load_function("hll_cardinality_kernel")?,
            accumulate: module.load_function("hll_accumulate_kernel")?,
        })
    }
}

/// The bias table on the GPU.
struct Bias {
    raw_estimates: CudaSlice<f64>,
    biases: CudaSlice<f64>,
    entries: u32,
    linear_up_to: f64,
}

impl Bias {
    fn upload(stream: &Arc<CudaStream>, precision: u8) -> Driver<Self> {
        let table = Estimator::new(precision).bias;
        Ok(Bias {
            raw_estimates: stream.memcpy_stod(table.raw_estimates)?,
            biases: stream.memcpy_stod(table.biases)?,
            entries: table.raw_estimates.len() as u32,
            linear_up_to: table.linear_up_to,
        })
    }
}

/// One buffer on each side for sending batches, and what must finish before they can be reused.
struct Slot {
    host: PinnedHostSlice<u8>,
    device: CudaSlice<u8>,
    sent: Option<CudaEvent>,
    read: Option<CudaEvent>,
}

impl Slot {
    fn new(context: &Arc<CudaContext>, sender: &Arc<CudaStream>, bytes: usize) -> Driver<Self> {
        // Safety: both are written before they're read.
        let (host, device) = unsafe { (context.alloc_pinned(bytes)?, sender.alloc(bytes)?) };
        Ok(Slot { host, device, sent: None, read: None })
    }

    fn send(&mut self, sender: &Arc<CudaStream>, bytes: &[u8]) -> Driver<()> {
        if bytes.is_empty() {
            return Ok(()); // none of these nodes sees anything, so the kernel won't look
        }
        self.stage(bytes)?;
        if let Some(read) = &self.read {
            sender.wait(read)?;
        }
        sender.memcpy_htod(&self.host.as_slice()?[..bytes.len()], &mut self.device.slice_mut(..bytes.len()))?;
        self.sent = Some(sender.record_event(None)?);
        Ok(())
    }

    /// Fill the host buffer, once the batch in it has gone. This reads the graph from disk, while
    /// the GPU is busy with the last batch.
    fn stage(&mut self, bytes: &[u8]) -> Driver<()> {
        if let Some(sent) = self.sent.take() {
            sent.synchronize()?;
        }
        self.host.as_mut_slice()?[..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
}

/// Sends the encoded graph over in batches, one while the kernel works on the one before.
struct Sender {
    stream: Arc<CudaStream>,
    slots: [Slot; 2],
    /// Where each node's neighbours start in the encoded graph, and how many there are. All of
    /// this stays on the GPU.
    offsets: CudaSlice<u64>,
    degrees: CudaSlice<u32>,
}

impl Sender {
    fn new(context: &Arc<CudaContext>, graph: &VisibilityGraph) -> Driver<Self> {
        let stream = context.new_stream()?;
        let bytes = graph.largest_batch(BATCH_NODES).max(1);
        Ok(Sender {
            slots: [Slot::new(context, &stream, bytes)?, Slot::new(context, &stream, bytes)?],
            offsets: context.default_stream().memcpy_stod(&graph.byte_offsets)?,
            degrees: context.default_stream().memcpy_stod(&graph.degrees)?,
            stream,
        })
    }
}

/// What a run keeps for each node.
struct State {
    counters: Counters,
    next_counters: Counters,
    reached: CudaSlice<f64>,
    next_reached: CudaSlice<f64>,
    depths: CudaSlice<f64>,
    shells: CudaSlice<f64>,
}

impl State {
    fn new(context: &Arc<CudaContext>, graph: &VisibilityGraph, precision: u8) -> Driver<Self> {
        let (stream, n) = (context.default_stream(), graph.n_nodes());
        let [counters, next_counters] = Counters::pair(context, n * hll::bytes_per_counter(precision))?;
        // The first step is known exactly: a node's neighbours are one step away
        let depths: Vec<f64> = graph.degrees.iter().map(|&d| d as f64).collect();
        let shells: Vec<f64> = depths.iter().map(|&d| shell_term(d)).collect();
        Ok(State {
            counters,
            next_counters,
            reached: stream.alloc_zeros(n)?,
            next_reached: stream.alloc_zeros(n)?,
            depths: stream.memcpy_stod(&depths)?,
            shells: stream.memcpy_stod(&shells)?,
        })
    }

    /// What was next is now current.
    fn turn(&mut self) {
        std::mem::swap(&mut self.counters, &mut self.next_counters);
        std::mem::swap(&mut self.reached, &mut self.next_reached);
    }
}

pub struct CudaBackend<'a> {
    graph: &'a VisibilityGraph,
    stream: Arc<CudaStream>,
    sender: Sender,
    kernels: Kernels,
    bias: Bias,
    precision: u8,
    nodes: u32,
    state: State,
    changed: CudaSlice<u32>,
}

impl<'a> CudaBackend<'a> {
    pub fn new(graph: &'a VisibilityGraph, precision: u8) -> Result<Self, String> {
        let mut backend = Self::allocate(graph, precision).map_err(explain("setting up"))?;
        backend.count_self().map_err(explain("starting the counters"))?;
        Ok(backend)
    }

    fn allocate(graph: &'a VisibilityGraph, precision: u8) -> Driver<Self> {
        let context = CudaContext::new(0)?;
        context.set_blocking_synchronize()?;
        let stream = context.default_stream();
        Ok(CudaBackend {
            graph,
            sender: Sender::new(&context, graph)?,
            kernels: Kernels::load(&context)?,
            bias: Bias::upload(&stream, precision)?,
            precision,
            nodes: graph.n_nodes() as u32,
            state: State::new(&context, graph, precision)?,
            changed: stream.alloc_zeros(1)?,
            stream,
        })
    }

    /// Start every counter with its own node.
    fn count_self(&mut self) -> Driver<()> {
        let mut launch = self.stream.launch_builder(&self.kernels.init);
        self.state.next_counters.pass_mut(&mut launch);
        launch.arg(&self.nodes).arg(&self.precision);
        // Safety, here and below: the arguments match the kernel's in hll.cu.
        unsafe { launch.launch(blocks(self.nodes.div_ceil(BLOCK), BLOCK)) }?;
        self.count_next()?;
        self.state.turn();
        self.stream.synchronize()
    }

    fn threads_per_counter(&self) -> u32 {
        (hll::bytes_per_counter(self.precision) as u32).min(BLOCK)
    }

    fn join_all(&mut self) -> Driver<()> {
        for (nodes, i) in self.graph.batches(BATCH_NODES).zip(0..) {
            self.join(nodes, i % 2)?;
        }
        self.stream.synchronize()
    }

    /// Join neighbours' counters for a batch of nodes, sent by way of the given slot.
    fn join(&mut self, nodes: Range<usize>, slot: usize) -> Driver<()> {
        let threads = self.threads_per_counter();
        let slot = &mut self.sender.slots[slot];
        slot.send(&self.sender.stream, self.graph.encoded_for(&nodes))?;
        self.stream.join(&self.sender.stream)?;

        let (start, count) = (nodes.start as u32, nodes.len() as u32);
        let offset = self.graph.byte_offsets[nodes.start];
        let registers = 1u32 << self.precision;
        let mut launch = self.stream.launch_builder(&self.kernels.join);
        self.state.counters.pass(&mut launch);
        self.state.next_counters.pass_mut(&mut launch);
        launch.arg(&slot.device).arg(&self.sender.offsets).arg(&self.sender.degrees);
        launch.arg(&start).arg(&count).arg(&offset).arg(&registers);
        unsafe { launch.launch(blocks(count, threads)) }?;
        slot.read = Some(self.stream.record_event(None)?);
        Ok(())
    }

    /// Work out how many nodes the next counters have counted.
    fn count_next(&mut self) -> Driver<()> {
        let threads = self.threads_per_counter();
        let mut launch = self.stream.launch_builder(&self.kernels.count);
        self.state.next_counters.pass(&mut launch);
        launch.arg(&mut self.state.next_reached).arg(&self.nodes).arg(&self.precision);
        launch.arg(&self.bias.raw_estimates).arg(&self.bias.biases);
        launch.arg(&self.bias.entries).arg(&self.bias.linear_up_to);
        unsafe { launch.launch(blocks(self.nodes, threads)) }.map(|_| ())
    }

    /// Add the step's growth to the sums. Returns whether there was any.
    fn accumulate(&mut self, step: usize) -> Driver<bool> {
        // The first step's sums are there already, so 0 tells the kernel only to look for changes
        let step = if step == 1 { 0u32 } else { step as u32 };
        self.stream.memset_zeros(&mut self.changed)?;
        let mut launch = self.stream.launch_builder(&self.kernels.accumulate);
        launch.arg(&self.state.reached).arg(&self.state.next_reached);
        launch.arg(&mut self.state.depths).arg(&mut self.state.shells).arg(&mut self.changed);
        launch.arg(&self.nodes).arg(&step);
        unsafe { launch.launch(blocks(self.nodes.div_ceil(BLOCK), BLOCK)) }?;
        Ok(self.read(&self.changed)?[0] != 0)
    }

    fn read<T: cudarc::driver::DeviceRepr>(&self, from: &CudaSlice<T>) -> Driver<Vec<T>> {
        let values = self.stream.memcpy_dtov(from)?;
        self.stream.synchronize()?;
        Ok(values)
    }
}

impl Backend for CudaBackend<'_> {
    fn grow(&mut self, step: usize) -> Result<Growth, String> {
        self.join_all().map_err(explain("joining counters"))?;
        self.count_next().map_err(explain("counting"))?;
        let any = self.accumulate(step).map_err(explain("adding up"))?;
        self.state.turn();
        let reached = self.read(&self.state.reached).map_err(explain("reading counts"))?;
        Ok(Growth { reached, any })
    }

    fn sums(&mut self) -> Result<Sums, String> {
        let read = |from| self.read(from).map_err(explain("reading sums"));
        Ok(Sums { depths: read(&self.state.depths)?, shells: read(&self.state.shells)? })
    }
}
