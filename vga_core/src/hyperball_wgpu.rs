//! Portable GPU HyperBall via wgpu (Vulkan / Metal / DX12 / GL).
//!
//! Same algorithm and data flow as `hyperball_gpu.rs` (CUDA): 4-bit packed HLL
//! registers stay on the device, the delta-compressed CSR is streamed in
//! batches and decoded inside the union kernel, and the host loop tracks
//! convergence, depth checkpoints, CV-based early stopping and boundary
//! detection. Kernels live in `kernels/hll.wgsl`; see its header for the WGSL
//! constraints (no u64/f64, no warp shuffles) and how they are met.
//!
//! A storage binding is capped at 4 GiB, so each register set is split into up
//! to `MAX_SHARDS` power-of-two node shards (see hll.wgsl). Deliberately no
//! fallback: if the shards can't hold the registers, or the device can't
//! allocate them, this returns an error instead of paging (CUDA unified memory
//! has no portable equivalent).

use crate::compressed_csr::CompressedCsr;
use crate::edge::EdgeWatch;
use crate::hll_bias;
use crate::metrics;
use wgpu::util::DeviceExt;

const WGSL_SRC: &str = include_str!("kernels/hll.wgsl");
const WG: u32 = 256;
const GRID_X: u32 = 65535;
const BATCH_SIZE: usize = 10_000;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    p: u32,
    m_words: u32,
    batch_start: u32,
    batch_count: u32,
    chunk_base_lo: u32,
    iteration: u32,
    table_size: u32,
    lc_threshold: f32,
    alpha: f32,
    m_f: f32,
    shard_shift: u32,
}

/// Register shards per register set; must match the regs_cur*/regs_next*
/// bindings in hll.wgsl.
const MAX_SHARDS: usize = 8;

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl Gpu {
    fn buffer(&self, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(4),
            usage,
            mapped_at_creation: false,
        })
    }

    fn buffer_init<T: bytemuck::Pod>(&self, label: &str, data: &[T], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.is_empty() {
            return self.buffer(label, 4, usage);
        }
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage,
        })
    }

    fn dispatch(&self, pipeline: &wgpu::ComputePipeline, bg: &wgpu::BindGroup, x: u32, y: u32) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(x, y, 1);
        }
        self.queue.submit(Some(enc.finish()));
    }

    /// Copy `n` elements of `src` through `staging` (MAP_READ) to the host.
    fn read<T: bytemuck::Pod>(&self, src: &wgpu::Buffer, staging: &wgpu::Buffer, n: usize) -> Result<Vec<T>, String> {
        let bytes = (n * std::mem::size_of::<T>()) as u64;
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, staging, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = staging.slice(0..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("map channel: {}", e))?
            .map_err(|e| format!("map_async: {:?}", e))?;
        let out = bytemuck::cast_slice::<u8, T>(&slice.get_mapped_range()).to_vec();
        staging.unmap();
        Ok(out)
    }

    fn wait(&self) {
        self.device.poll(wgpu::Maintain::Wait);
    }
}

/// 2-D dispatch geometry for `count` workgroups (x ≤ 65535).
fn grid(count: u32) -> (u32, u32) {
    let x = count.min(GRID_X).max(1);
    let y = (count + GRID_X - 1) / GRID_X;
    (x, y.max(1))
}

fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| x as f64).collect()
}

/// Compute HyperBall metrics on any wgpu-supported GPU.
pub fn compute_hyperball_metrics_wgpu(
    graph: &CompressedCsr,
    precision: u8,
    max_depth: usize,
    depth_checkpoints: &[usize],
    early_stopping: bool,
    watch: EdgeWatch<'_>,
) -> Result<Vec<(String, Vec<f64>)>, String> {
    compute_hyperball_metrics_wgpu_sharded(
        graph, precision, max_depth, depth_checkpoints, early_stopping, watch, None,
    )
}

/// As `compute_hyperball_metrics_wgpu`, with `max_shard_bytes` capping each
/// register shard below the adapter's binding limit (tests use it to force
/// many shards on small graphs).
#[allow(clippy::too_many_arguments)]
fn compute_hyperball_metrics_wgpu_sharded(
    graph: &CompressedCsr,
    precision: u8,
    max_depth: usize,
    depth_checkpoints: &[usize],
    early_stopping: bool,
    mut watch: EdgeWatch<'_>,
    max_shard_bytes: Option<u64>,
) -> Result<Vec<(String, Vec<f64>)>, String> {
    let p = precision.clamp(4, 16);
    let m = 1usize << p;
    let m_bytes = m / 2;
    let m_words = (m_bytes / 4) as u32;
    let n = graph.n_nodes;
    let n_u32 = n as u32;

    // ── Device ─────────────────────────────────────────────────────────
    let t_setup = std::time::Instant::now();
    eprintln!("    [rust/hyperball-wgpu] Initializing wgpu...");
    // PRIMARY = Vulkan / Metal / DX12; skips GL enumeration (slow, and GL
    // lacks the storage-buffer limits this needs anyway).
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::PRIMARY,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "no wgpu adapter found (no Vulkan/Metal/DX12 device)".to_string())?;
    let info = adapter.get_info();
    let limits = adapter.limits();
    eprintln!(
        "    [rust/hyperball-wgpu] Adapter: {} ({:?}, {:?})",
        info.name, info.backend, info.device_type
    );
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("vga_core hyperball"),
            required_features: wgpu::Features::empty(),
            required_limits: limits.clone(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .map_err(|e| format!("request_device: {}", e))?;
    let gpu = Gpu { device, queue };

    // ── Register sharding (no paging fallback) ─────────────────────────
    // Each register set is split into shards of 2^shard_shift nodes, each
    // shard within one storage binding. Power-of-two shards keep the shader's
    // node → (shard, local) mapping to a shift and a mask.
    let reg_bytes = (n * m_bytes) as u64;
    let binding_limit = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
    let shard_cap = max_shard_bytes.map_or(binding_limit, |b| b.min(binding_limit));
    let nodes_cap = shard_cap / m_bytes as u64;
    if nodes_cap == 0 {
        return Err(format!("one node's registers ({} B) exceed the shard limit ({} B)", m_bytes, shard_cap));
    }
    let shard_shift = (63 - nodes_cap.leading_zeros()).min(31);
    let shard_nodes = 1usize << shard_shift;
    let n_shards = n.div_ceil(shard_nodes).max(1);
    if n_shards > MAX_SHARDS {
        return Err(format!(
            "HLL registers need {:.1} MB per set = {} shards of {:.1} MB, but adapter '{}' \
             (storage binding limit {:.1} MB) only has {} shard bindings; \
             lower --hyperball-precision or use a smaller section",
            reg_bytes as f64 / 1e6,
            n_shards,
            (shard_nodes * m_bytes) as f64 / 1e6,
            info.name,
            binding_limit as f64 / 1e6,
            MAX_SHARDS
        ));
    }
    eprintln!(
        "    [rust/hyperball-wgpu] Registers: {:.1} MB (p={}, m={}, packed={}B/node), {} shard(s) of up to {} nodes per set",
        reg_bytes as f64 * 2.0 / 1e6, p, m, m_bytes, n_shards, shard_nodes
    );

    let comp_id = &graph.comp_id;
    let comp_sizes = &graph.comp_sizes;
    eprintln!(
        "    [rust/hyperball-wgpu] {} components (largest: {})",
        comp_sizes.len(),
        comp_sizes.iter().max().unwrap_or(&0)
    );

    // ── Buffers ────────────────────────────────────────────────────────
    use wgpu::BufferUsages as U;
    let rw = U::STORAGE | U::COPY_DST | U::COPY_SRC;
    // Shards past n_shards are 4-byte dummies, one per set: a buffer can't be
    // bound read-only (cur) and read-write (next) in the same bind group.
    gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let make_shards = |set: &str| -> Vec<wgpu::Buffer> {
        (0..MAX_SHARDS)
            .map(|k| {
                let nodes = n.saturating_sub(k * shard_nodes).min(shard_nodes);
                gpu.buffer(&format!("regs_{}{}", set, k), (nodes * m_bytes) as u64, rw)
            })
            .collect()
    };
    let regs_a = make_shards("a");
    let regs_b = make_shards("b");
    gpu.wait();
    if let Some(e) = pollster::block_on(gpu.device.pop_error_scope()) {
        return Err(format!(
            "allocating {:.1} MB of HLL registers on '{}' failed: {}",
            reg_bytes as f64 * 2.0 / 1e6, info.name, e
        ));
    }
    let card_a = gpu.buffer("card_a", (n * 4) as u64, rw);
    let card_b = gpu.buffer("card_b", (n * 4) as u64, rw);

    // Hop-1 seeded exactly from degrees (as in the CUDA path).
    let hop1: Vec<f32> = graph.degrees.iter().map(|&d| d as f32).collect();
    let hop1_sls: Vec<f32> = hop1.iter().map(|&d| if d > 0.0 { d * d.log2() } else { 0.0 }).collect();
    let sod = gpu.buffer_init("sum_of_distances", &hop1, rw);
    let sls = gpu.buffer_init("sum_s_log_s", &hop1_sls, rw);
    let changed = gpu.buffer("changed", 4, rw);

    let offsets_lo: Vec<u32> = graph.byte_offsets.iter().map(|&o| o as u32).collect();
    let d_offsets = gpu.buffer_init("byte_offsets_lo", &offsets_lo, U::STORAGE);
    let d_degrees = gpu.buffer_init("degrees", &graph.degrees, U::STORAGE);

    let (raw_est, bias, lc_threshold) = hll_bias::get_tables(p);
    let d_raw_est = gpu.buffer_init("raw_est_table", &f32s(raw_est), U::STORAGE);
    let d_bias = gpu.buffer_init("bias_table", &f32s(bias), U::STORAGE);

    // Graph residency: if the whole compressed CSR fits in one storage binding
    // and the device accepts the allocation, upload it once and run each
    // iteration as a single dispatch. Otherwise stream it in batches per
    // iteration exactly like the CUDA path. Which mode is in use is logged.
    let compressed_len = graph.data.as_slice().len();
    let n_batches = (n + BATCH_SIZE - 1) / BATCH_SIZE;
    let max_batch_bytes = (0..n_batches)
        .map(|b| {
            let s = b * BATCH_SIZE;
            let e = (s + BATCH_SIZE).min(n);
            (graph.byte_offsets[e] - graph.byte_offsets[s]) as usize
        })
        .max()
        .unwrap_or(0);
    if max_batch_bytes as u64 > binding_limit {
        return Err(format!(
            "largest compressed batch ({:.1} MB) exceeds storage binding limit ({:.1} MB)",
            max_batch_bytes as f64 / 1e6,
            binding_limit as f64 / 1e6
        ));
    }
    let mut resident = (compressed_len as u64) <= binding_limit && compressed_len > 0;
    let d_compressed = if resident {
        gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let padded = (compressed_len + 3) / 4 * 4;
        let buf = gpu.buffer("compressed (resident)", padded as u64, U::STORAGE | U::COPY_DST);
        let mut bytes = Vec::with_capacity(padded);
        bytes.extend_from_slice(graph.data.as_slice());
        bytes.resize(padded, 0);
        gpu.queue.write_buffer(&buf, 0, &bytes);
        gpu.wait();
        match pollster::block_on(gpu.device.pop_error_scope()) {
            None => Some(buf),
            Some(e) => {
                eprintln!(
                    "    [rust/hyperball-wgpu] Resident graph allocation failed ({:.1} MB): {} — streaming instead",
                    compressed_len as f64 / 1e6, e
                );
                resident = false;
                None
            }
        }
    } else {
        None
    };
    let d_compressed = match d_compressed {
        Some(b) => b,
        None => {
            let staging_size = ((max_batch_bytes + 3) / 4 * 4).max(4) as u64;
            gpu.buffer("compressed (batch staging)", staging_size, U::STORAGE | U::COPY_DST)
        }
    };
    eprintln!(
        "    [rust/hyperball-wgpu] Compressed graph: {:.1} MB, {}",
        compressed_len as f64 / 1e6,
        if resident { "resident on device".to_string() } else { format!("streamed in {} batches/iter", n_batches) }
    );

    let alpha = match m {
        16 => 0.673,
        32 => 0.697,
        64 => 0.709,
        _ => 0.7213 / (1.0 + 1.079 / m as f64),
    } as f32;
    let mut params = Params {
        n: n_u32,
        p: p as u32,
        m_words,
        batch_start: 0,
        batch_count: 0,
        chunk_base_lo: 0,
        iteration: 0,
        table_size: raw_est.len() as u32,
        lc_threshold: lc_threshold as f32,
        alpha,
        m_f: m as f32,
        shard_shift,
    };
    let d_params = gpu.buffer_init("params", &[params], U::UNIFORM | U::COPY_DST);

    let readback_n = gpu.buffer("readback_n", (n * 4) as u64, U::MAP_READ | U::COPY_DST);
    let readback_1 = gpu.buffer("readback_1", 4, U::MAP_READ | U::COPY_DST);

    // ── Pipelines and the two bind-group orientations ──────────────────
    let shader = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("hll.wgsl"),
        source: wgpu::ShaderSource::Wgsl(WGSL_SRC.into()),
    });
    let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    // Binding numbers match hll.wgsl: 1..=8 regs_cur shards, 9..=16 regs_next
    // shards, then the fixed buffers from 17.
    let shard_cur = |k: usize| 1 + k as u32;
    let shard_next = |k: usize| 1 + (MAX_SHARDS + k) as u32;
    let mut layout_entries = vec![wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }];
    layout_entries.extend((0..MAX_SHARDS).map(|k| storage(shard_cur(k), true)));
    layout_entries.extend((0..MAX_SHARDS).map(|k| storage(shard_next(k), false)));
    layout_entries.extend([
        storage(17, true),
        storage(18, true),
        storage(19, true),
        storage(20, false),
        storage(21, false),
        storage(22, false),
        storage(23, false),
        storage(24, false),
        storage(25, true),
        storage(26, true),
    ]);
    let bgl = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("hll layout"),
        entries: &layout_entries,
    });
    let layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[&bgl],
        push_constant_ranges: &[],
    });
    let pipeline = |entry: &str| {
        gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let k_init = pipeline("hll_init");
    let k_decode_union = pipeline("hll_decode_union");
    let k_cardinality = pipeline("hll_cardinality");
    let k_accumulate = pipeline("hll_accumulate");

    // orientation 0: cur=A next=B old=card_a new=card_b; orientation 1: swapped
    let make_bg = |cur: &[wgpu::Buffer], next: &[wgpu::Buffer], old: &wgpu::Buffer, new: &wgpu::Buffer| {
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: d_params.as_entire_binding() }];
        entries.extend(cur.iter().enumerate().map(|(k, b)| wgpu::BindGroupEntry {
            binding: shard_cur(k),
            resource: b.as_entire_binding(),
        }));
        entries.extend(next.iter().enumerate().map(|(k, b)| wgpu::BindGroupEntry {
            binding: shard_next(k),
            resource: b.as_entire_binding(),
        }));
        entries.extend([
            wgpu::BindGroupEntry { binding: 17, resource: d_compressed.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 18, resource: d_offsets.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 19, resource: d_degrees.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 20, resource: old.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 21, resource: new.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 22, resource: sod.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 23, resource: sls.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 24, resource: changed.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 25, resource: d_raw_est.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 26, resource: d_bias.as_entire_binding() },
        ]);
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &entries,
        })
    };
    let bgs = [
        make_bg(&regs_a, &regs_b, &card_a, &card_b),
        make_bg(&regs_b, &regs_a, &card_b, &card_a),
    ];
    // "current" registers of orientation o live in set index o; post-iteration
    // cardinalities of orientation o are in `new` = card of the other index.
    let regs = [&regs_a, &regs_b];
    let cards = [&card_a, &card_b];

    // ── Init: orientation 1 writes regs_next = A, cardinality → card_new = card_a ──
    let write_params = |params: &Params| gpu.queue.write_buffer(&d_params, 0, bytemuck::bytes_of(params));
    write_params(&params);
    let (gx, gy) = grid((n_u32 + WG - 1) / WG);
    gpu.dispatch(&k_init, &bgs[1], gx, gy);
    let (cx, cy) = grid(n_u32);
    gpu.dispatch(&k_cardinality, &bgs[1], cx, cy);
    gpu.wait();
    let _ = regs; // A holds current registers, card_a holds current cardinalities

    // ── Host-side control state (mirrors hyperball_gpu.rs) ────────────
    let snapshot_all = depth_checkpoints.contains(&0);
    let sorted_checkpoints: Vec<usize> = if snapshot_all {
        Vec::new()
    } else {
        let mut cp = depth_checkpoints.to_vec();
        cp.sort_unstable();
        cp.dedup();
        cp
    };
    let mut snapshots: Vec<(usize, Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::new();
    if snapshot_all {
        eprintln!("    [rust/hyperball-wgpu] Snapshotting every iteration");
    } else if !sorted_checkpoints.is_empty() {
        eprintln!("    [rust/hyperball-wgpu] Depth checkpoints: {:?}", sorted_checkpoints);
    }
    let mut cv_history: Vec<f64> = Vec::new();

    // ── Iteration loop ─────────────────────────────────────────────────
    let t_start = std::time::Instant::now();
    let mut iteration = 0u32;
    let mut orient = 0usize;
    eprintln!(
        "    [rust/hyperball-wgpu] Setup (device, pipelines, uploads, init) took {:.2}s",
        t_setup.elapsed().as_secs_f64()
    );
    eprintln!(
        "    [rust/hyperball-wgpu] Starting iterations ({} nodes, {} batches/iter)...",
        n, n_batches
    );

    loop {
        iteration += 1;
        if max_depth > 0 && iteration as usize > max_depth {
            break;
        }
        let bg = &bgs[orient];

        let t_batches = std::time::Instant::now();
        let mut bytes_read: u64 = 0;
        if resident {
            // One dispatch over all nodes; offsets are absolute (chunk base 0).
            bytes_read = compressed_len as u64;
            params.batch_start = 0;
            params.batch_count = n_u32;
            params.chunk_base_lo = 0;
            write_params(&params);
            let (bx, by) = grid(n_u32);
            gpu.dispatch(&k_decode_union, bg, bx, by);
        } else {
            for batch_idx in 0..n_batches {
                let start = batch_idx * BATCH_SIZE;
                let end = (start + BATCH_SIZE).min(n);
                let chunk_base = graph.byte_offsets[start];
                let chunk_end = graph.byte_offsets[end];
                let slice = &graph.data.as_slice()[chunk_base as usize..chunk_end as usize];
                bytes_read += slice.len() as u64;

                // Upload the batch's compressed bytes, padded to a u32 multiple.
                let padded = (slice.len() + 3) / 4 * 4;
                let mut buf = Vec::with_capacity(padded.max(4));
                buf.extend_from_slice(slice);
                buf.resize(padded.max(4), 0);
                gpu.queue.write_buffer(&d_compressed, 0, &buf);

                params.batch_start = start as u32;
                params.batch_count = (end - start) as u32;
                params.chunk_base_lo = chunk_base as u32;
                write_params(&params);
                let (bx, by) = grid(params.batch_count);
                gpu.dispatch(&k_decode_union, bg, bx, by);
                // The next batch overwrites d_compressed. Metal doesn't order
                // that upload after this dispatch's reads (Vulkan does), so
                // wait for the dispatch before reusing the buffer.
                gpu.wait();
            }
        }
        gpu.wait();
        let t_batches_s = t_batches.elapsed().as_secs_f64();

        // Cardinalities of the freshly unioned registers, then accumulate.
        // iteration 1 only checks convergence (hop 1 seeded exactly).
        params.iteration = if iteration == 1 { 0 } else { iteration };
        write_params(&params);
        gpu.queue.write_buffer(&changed, 0, &[0u8; 4]);
        gpu.dispatch(&k_cardinality, bg, cx, cy);
        gpu.dispatch(&k_accumulate, bg, gx, gy);
        let flag: Vec<u32> = gpu.read(&changed, &readback_1, 1)?;

        // Diagnostics: pre- and post-iteration cardinalities.
        let host_cards_pre: Vec<f32> = gpu.read(cards[orient], &readback_n, n)?;
        let host_cards_post: Vec<f32> = gpu.read(cards[1 - orient], &readback_n, n)?;

        // Swap orientation: post-iteration registers/cardinalities become "current".
        orient = 1 - orient;

        if snapshot_all || sorted_checkpoints.contains(&(iteration as usize)) {
            let snap_dist: Vec<f32> = gpu.read(&sod, &readback_n, n)?;
            let snap_sls: Vec<f32> = gpu.read(&sls, &readback_n, n)?;
            eprintln!("    [rust/hyperball-wgpu] Snapshot at depth {}", iteration);
            snapshots.push((iteration as usize, f64s(&host_cards_post), f64s(&snap_dist), f64s(&snap_sls)));
        }

        // CV of cardinality deltas (early stopping)
        {
            let (mut sum, mut sum_sq, mut count) = (0.0f64, 0.0f64, 0usize);
            for i in 0..n {
                let delta = (host_cards_post[i] - host_cards_pre[i]) as f64;
                if delta > 0.0 {
                    sum += delta;
                    sum_sq += delta * delta;
                    count += 1;
                }
            }
            if count > 1 {
                let mean = sum / count as f64;
                let var = sum_sq / count as f64 - mean * mean;
                let cv = if mean > 0.0 { var.max(0.0).sqrt() / mean } else { 0.0 };
                cv_history.push(cv);
                let past_first_checkpoint =
                    sorted_checkpoints.is_empty() || iteration as usize > sorted_checkpoints[0];
                if cv_history.len() >= 4 && past_first_checkpoint {
                    let len = cv_history.len();
                    let increasing = cv_history[len - 1] > cv_history[len - 2]
                        && cv_history[len - 2] > cv_history[len - 3]
                        && cv_history[len - 3] > cv_history[len - 4];
                    if increasing {
                        if early_stopping {
                            eprintln!(
                                "    [rust/hyperball-wgpu] Early stopping: CV increasing for 3 iters (CV={:.4})",
                                cv_history[len - 1]
                            );
                            let snap_dist: Vec<f32> = gpu.read(&sod, &readback_n, n)?;
                            let snap_sls: Vec<f32> = gpu.read(&sls, &readback_n, n)?;
                            snapshots.push((iteration as usize, f64s(&host_cards_post), f64s(&snap_dist), f64s(&snap_sls)));
                            break;
                        } else {
                            eprintln!(
                                "    [rust/hyperball-wgpu] CV trigger at iter {} (CV={:.4}, would early-stop)",
                                iteration, cv_history[len - 1]
                            );
                        }
                    }
                }
            }
        }

        let stop = watch.after_step(iteration as usize, &f64s(&host_cards_post), comp_id, comp_sizes, || {
            let distances: Vec<f32> = gpu.read(&sod, &readback_n, n)?;
            let entropies: Vec<f32> = gpu.read(&sls, &readback_n, n)?;
            Ok((f64s(&distances), f64s(&entropies)))
        })?;
        if stop {
            eprintln!("    [rust/hyperball-wgpu] Stopped after {} iterations", iteration);
            break;
        }

        let elapsed = t_start.elapsed().as_secs_f64();
        let gb = bytes_read as f64 / 1e9;
        eprintln!(
            "    [rust/hyperball-wgpu] Iter {}: batches={:.2}s ({:.2} GB, {:.2} GB/s) other={:.2}s elapsed={:.1}s",
            iteration, t_batches_s, gb,
            if t_batches_s > 0.0 { gb / t_batches_s } else { 0.0 },
            elapsed - t_batches_s, elapsed
        );

        if flag[0] == 0 {
            eprintln!("    [rust/hyperball-wgpu] Converged after {} iterations", iteration);
            break;
        }
    }

    // ── Results ────────────────────────────────────────────────────────
    let c: Vec<f32> = gpu.read(cards[orient], &readback_n, n)?;
    let d: Vec<f32> = gpu.read(&sod, &readback_n, n)?;
    let s: Vec<f32> = gpu.read(&sls, &readback_n, n)?;
    let last = (iteration as usize, f64s(&c), f64s(&d), f64s(&s));
    let ((_, host_cards, host_sod, host_sls), cut_short) = watch.finish(last, &mut snapshots);
    eprintln!(
        "    [rust/hyperball-wgpu] Done in {:.1}s ({} iterations)",
        t_start.elapsed().as_secs_f64(),
        iteration
    );

    let truncated = max_depth > 0 || cut_short;
    let mut results = metrics::derive_hyperball_metrics(
        graph, &host_cards, &host_sod, &host_sls, comp_id, comp_sizes, truncated,
    );
    for (depth, sc, sd, ss) in &snapshots {
        results.extend(metrics::derive_hyperball_metrics_at_depth(
            graph, sc, sd, ss, comp_id, comp_sizes, *depth,
        ));
    }
    if let Some(ref inv) = graph.inv_permutation {
        crate::hilbert::unpermute_metrics(&mut results, inv);
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compressed_csr::CompressedCsr;

    /// The system Vulkan loader segfaults when several threads create
    /// instances at once (vkEnumerateInstanceExtensionProperties), which
    /// cargo's parallel tests do. Each wgpu test holds this for its duration.
    static INSTANCE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn instance_lock() -> std::sync::MutexGuard<'static, ()> {
        INSTANCE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn adapter_available() -> bool {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).is_some()
    }

    /// Line graph 0-1-2-3-4: exact node counts and mean depths are known;
    /// HLL at p=16 reproduces small cardinalities exactly via linear counting.
    #[test]
    fn test_wgpu_line_graph_matches_cpu() {
        let _lock = instance_lock();
        if !adapter_available() {
            eprintln!("Skipping wgpu test: no adapter");
            return;
        }
        let neighbors = vec![vec![1i32], vec![0i32, 2], vec![1i32, 3], vec![2i32, 4], vec![3i32]];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 8);
        let gpu = compute_hyperball_metrics_wgpu(&graph, 12, 0, &[], false, EdgeWatch::off()).unwrap();
        // CPU path seeds hop 1 from HLL rather than exact degrees and runs in
        // f64, so allow 1%; Integration [HH] amplifies tiny mean-depth deltas.
        let cpu = crate::hyperball::compute_hyperball_metrics(&graph, 12, 0, &[], false, EdgeWatch::off());
        for (name, vals) in &gpu {
            let cpu_vals = &cpu.iter().find(|(n, _)| n == name).unwrap().1;
            for (i, (a, b)) in vals.iter().zip(cpu_vals.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-2 * b.abs().max(1.0),
                    "{} node {}: wgpu {} vs cpu {}", name, i, a, b
                );
            }
        }
        // CUDA path is the same algorithm (exact hop-1 seed, same hash), so
        // only f32-vs-f64 cardinality rounding separates them. Linear counting
        // m·ln(m/z) with z ≈ m is where f32 hurts most (~1e-4 relative).
        #[cfg(cuda)]
        if let Ok(cuda) = crate::hyperball_gpu::compute_hyperball_metrics_gpu(&graph, 12, 0, &[], false, EdgeWatch::off()) {
            for (name, vals) in &gpu {
                let cuda_vals = &cuda.iter().find(|(n, _)| n == name).unwrap().1;
                for (i, (a, b)) in vals.iter().zip(cuda_vals.iter()).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-3 * b.abs().max(1.0),
                        "{} node {}: wgpu {} vs cuda {}", name, i, a, b
                    );
                }
            }
        }
        // Node 0 reaches 4 others at depths 1..4 → mean depth 2.5
        let md = &gpu.iter().find(|(n, _)| n == "Visual Mean Depth").unwrap().1;
        assert!((md[0] - 2.5).abs() < 0.05, "mean depth of node 0: {}", md[0]);
    }

    /// Undirected random graph, deterministic (LCG), every node with ≥ 1 edge.
    fn random_graph(n: usize, avg_degree: usize, seed: u64) -> CompressedCsr {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let mut adj = vec![std::collections::BTreeSet::new(); n];
        for v in 0..n {
            for _ in 0..avg_degree / 2 {
                let u = next() % n;
                if u != v {
                    adj[v].insert(u as i32);
                    adj[u].insert(v as i32);
                }
            }
        }
        let neighbors: Vec<Vec<i32>> = adj.into_iter().map(|s| s.into_iter().collect()).collect();
        let total_edges = neighbors.iter().map(|l| l.len()).sum();
        CompressedCsr::from_sorted_neighbor_lists(&neighbors, total_edges)
    }

    /// Splitting the registers across shards must not change any result:
    /// same kernels, same arithmetic, only the addressing differs.
    #[test]
    fn test_wgpu_sharded_registers_match_single_shard() {
        let _lock = instance_lock();
        if !adapter_available() {
            eprintln!("Skipping wgpu test: no adapter");
            return;
        }
        let graph = random_graph(3000, 12, 7);
        let single = compute_hyperball_metrics_wgpu(&graph, 12, 0, &[], false, EdgeWatch::off()).unwrap();
        // p=12 → 2 KiB/node; 1 MiB shards → 512 nodes each → 6 shards
        let sharded =
            compute_hyperball_metrics_wgpu_sharded(&graph, 12, 0, &[], false, EdgeWatch::off(), Some(1 << 20)).unwrap();
        assert_eq!(single.len(), sharded.len());
        for ((name_a, a), (name_b, b)) in single.iter().zip(sharded.iter()) {
            assert_eq!(name_a, name_b);
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert!(x == y || (x.is_nan() && y.is_nan()), "{} node {}: single {} vs sharded {}", name_a, i, x, y);
            }
        }
    }

    #[test]
    fn test_wgpu_too_many_shards_is_an_error() {
        let _lock = instance_lock();
        if !adapter_available() {
            eprintln!("Skipping wgpu test: no adapter");
            return;
        }
        // 5000 nodes in 512-node shards needs 10 > MAX_SHARDS
        let graph = random_graph(5000, 4, 11);
        let err = compute_hyperball_metrics_wgpu_sharded(&graph, 12, 0, &[], false, EdgeWatch::off(), Some(1 << 20))
            .unwrap_err();
        assert!(err.contains("shard"), "unexpected error: {}", err);
    }
}
