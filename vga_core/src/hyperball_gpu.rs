//! GPU-accelerated HyperBall via CUDA streaming.
//!
//! Keeps HLL registers in VRAM where the RTX 3080 Ti's 448 GB/s bandwidth
//! handles register access. Streams compressed graph data directly to GPU,
//! where a fused kernel decodes LEB128 varints and performs HLL unions in one pass.
//!
//! When the register buffers exceed ~85% of free VRAM, automatically falls back
//! to CUDA Unified Memory which pages between VRAM and system RAM over PCIe.

use crate::compressed_csr::CompressedCsr;
use crate::edge::EdgeWatch;
use crate::hll_bias;
use crate::metrics;
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, LaunchArgs, LaunchConfig, PushKernelArg,
    UnifiedSlice,
};
use cudarc::nvrtc::Ptx;

const PTX_SRC: &str = include_str!(concat!(env!("OUT_DIR"), "/hll.ptx"));

/// Register buffer: device memory (fast, VRAM-limited) or unified memory
/// (can overcommit VRAM, pages to system RAM via PCIe on demand).
enum RegBuf {
    Dev(CudaSlice<u8>),
    Uni(UnifiedSlice<u8>),
}

impl RegBuf {
    /// Push as read-only kernel argument.
    fn push_arg<'a, 'b: 'a>(&'b self, builder: &mut LaunchArgs<'a>) {
        match self {
            RegBuf::Dev(s) => { builder.arg(s); }
            RegBuf::Uni(s) => { builder.arg(s); }
        }
    }

    /// Push as mutable kernel argument.
    fn push_arg_mut<'a, 'b: 'a>(&'b mut self, builder: &mut LaunchArgs<'a>) {
        match self {
            RegBuf::Dev(s) => { builder.arg(s); }
            RegBuf::Uni(s) => { builder.arg(s); }
        }
    }
}

/// GPU kernel handles loaded from PTX.
struct GpuKernels {
    init: CudaFunction,
    decode_union: CudaFunction,
    cardinality: CudaFunction,
    accumulate: CudaFunction,
}

/// Load all kernel functions from a compiled PTX module.
fn load_kernels(module: &std::sync::Arc<cudarc::driver::CudaModule>) -> Result<GpuKernels, String> {
    Ok(GpuKernels {
        init: module
            .load_function("hll_init_kernel")
            .map_err(|e| format!("load hll_init_kernel: {}", e))?,
        decode_union: module
            .load_function("hll_decode_union_kernel")
            .map_err(|e| format!("load hll_decode_union_kernel: {}", e))?,
        cardinality: module
            .load_function("hll_cardinality_kernel")
            .map_err(|e| format!("load hll_cardinality_kernel: {}", e))?,
        accumulate: module
            .load_function("hll_accumulate_kernel")
            .map_err(|e| format!("load hll_accumulate_kernel: {}", e))?,
    })
}

/// HLL++ bias correction tables uploaded to GPU device memory.
struct GpuBiasTables {
    raw_est: cudarc::driver::CudaSlice<f64>,
    bias: cudarc::driver::CudaSlice<f64>,
    table_size: u32,
    lc_threshold: f64,
}

/// Upload HLL++ bias correction tables for the given precision to GPU.
fn upload_bias_tables(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    p: u8,
) -> Result<GpuBiasTables, String> {
    let (raw_est, bias, threshold) = hll_bias::get_tables(p);
    let d_raw_est = stream
        .memcpy_stod(raw_est)
        .map_err(|e| format!("htod raw_est_table: {}", e))?;
    let d_bias = stream
        .memcpy_stod(bias)
        .map_err(|e| format!("htod bias_table: {}", e))?;
    Ok(GpuBiasTables {
        raw_est: d_raw_est,
        bias: d_bias,
        table_size: raw_est.len() as u32,
        lc_threshold: threshold,
    })
}

/// Compute HyperBall metrics on GPU.
///
/// Returns `Err` if no GPU is available (caller should fall back to CPU).
pub fn compute_hyperball_metrics_gpu(
    graph: &CompressedCsr,
    precision: u8,
    max_depth: usize,
    depth_checkpoints: &[usize],
    early_stopping: bool,
    mut watch: EdgeWatch<'_>,
) -> Result<Vec<(String, Vec<f64>)>, String> {
    let p = precision.clamp(4, 16);
    let m = 1usize << p;
    let m_bytes = m / 2; // packed: 2 registers per byte
    let n = graph.n_nodes;

    // Step 1: Initialize CUDA
    eprintln!("    [rust/hyperball-gpu] Initializing CUDA...");
    let ctx = CudaContext::new(0).map_err(|e| format!("CUDA init failed: {}", e))?;
    ctx.set_blocking_synchronize()
        .map_err(|e| format!("set blocking sync: {}", e))?;
    let stream = ctx.default_stream();

    // Load PTX and get kernel functions
    let ptx = Ptx::from_src(PTX_SRC);
    let module = ctx
        .load_module(ptx)
        .map_err(|e| format!("PTX load failed: {}", e))?;

    let kernels = load_kernels(&module)?;

    // Upload HLL++ bias correction tables for this precision
    let bias_tables = upload_bias_tables(&stream, p)?;

    // Step 2: Use pre-computed connected components
    let comp_id = &graph.comp_id;
    let comp_sizes = &graph.comp_sizes;
    eprintln!(
        "    [rust/hyperball-gpu] {} components (largest: {})",
        comp_sizes.len(),
        comp_sizes.iter().max().unwrap_or(&0)
    );

    // Step 3: Allocate register buffers (packed: m_bytes per node)
    // Auto-detect: use unified memory when registers exceed ~85% of free VRAM.
    let total_regs = n * m_bytes;
    let (free_vram, _total_vram) = cudarc::driver::result::mem_get_info()
        .map_err(|e| format!("mem_get_info: {}", e))?;
    let need_bytes = total_regs * 2; // both register buffers
    let use_unified = need_bytes > (free_vram as f64 * 0.85) as usize;

    eprintln!(
        "    [rust/hyperball-gpu] Registers: {:.1} MB (p={}, m={}, packed={}B/node), VRAM free: {:.1} MB{}",
        need_bytes as f64 / 1e6,
        p,
        m,
        m_bytes,
        free_vram as f64 / 1e6,
        if use_unified { " → unified memory (PCIe paging)" } else { "" }
    );

    let (mut current_regs, mut next_regs) = if use_unified {
        let c = unsafe { ctx.alloc_unified::<u8>(total_regs, true) }
            .map_err(|e| format!("alloc_unified current_regs: {}", e))?;
        let n = unsafe { ctx.alloc_unified::<u8>(total_regs, true) }
            .map_err(|e| format!("alloc_unified next_regs: {}", e))?;
        (RegBuf::Uni(c), RegBuf::Uni(n))
    } else {
        let c = stream
            .alloc_zeros::<u8>(total_regs)
            .map_err(|e| format!("alloc current_regs: {}", e))?;
        let n = stream
            .alloc_zeros::<u8>(total_regs)
            .map_err(|e| format!("alloc next_regs: {}", e))?;
        (RegBuf::Dev(c), RegBuf::Dev(n))
    };
    let mut old_cardinalities = stream
        .alloc_zeros::<f64>(n)
        .map_err(|e| format!("alloc old_cardinalities: {}", e))?;
    let mut new_cardinalities = stream
        .alloc_zeros::<f64>(n)
        .map_err(|e| format!("alloc new_cardinalities: {}", e))?;
    let mut changed_flag = stream
        .alloc_zeros::<u32>(1)
        .map_err(|e| format!("alloc changed_flag: {}", e))?;

    // Step 4: Initialize registers — each node inserts itself
    eprintln!("    [rust/hyperball-gpu] Initializing HLL registers on GPU...");
    let init_threads = 256u32;
    let init_blocks = (n as u32 + init_threads - 1) / init_threads;
    let n_u32 = n as u32;
    let p_u8 = p as u8;
    unsafe {
        let mut builder = stream.launch_builder(&kernels.init);
        current_regs.push_arg_mut(&mut builder);
        builder
            .arg(&n_u32)
            .arg(&p_u8)
            .launch(LaunchConfig {
                grid_dim: (init_blocks, 1, 1),
                block_dim: (init_threads, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(|e| format!("hll_init_kernel launch: {}", e))?;
    }

    // Block size for per-node kernels: cap at 256 (8 warps), stride over m_bytes packed bytes
    let per_node_threads = (m_bytes as u32).min(256);

    // Compute initial cardinalities
    unsafe {
        let mut builder = stream.launch_builder(&kernels.cardinality);
        current_regs.push_arg(&mut builder);
        builder
            .arg(&mut old_cardinalities)
            .arg(&n_u32)
            .arg(&p_u8)
            .arg(&bias_tables.raw_est)
            .arg(&bias_tables.bias)
            .arg(&bias_tables.table_size)
            .arg(&bias_tables.lc_threshold)
            .launch(LaunchConfig {
                grid_dim: (n as u32, 1, 1),
                block_dim: (per_node_threads, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(|e| format!("hll_cardinality_kernel launch: {}", e))?;
    }

    stream
        .synchronize()
        .map_err(|e| format!("sync after init: {}", e))?;

    // Seed sum_of_distances with exact degree (hop-1 neighbor count).
    // This eliminates HLL estimation error for the largest single contribution
    // to each node's total depth. The HyperBall loop then accumulates hops 2+.
    let exact_hop1: Vec<f64> = graph.degrees.iter().map(|&d| d as f64).collect();
    let mut sum_of_distances = stream
        .memcpy_stod(&exact_hop1)
        .map_err(|e| format!("htod exact_hop1 seed: {}", e))?;
    // Σ s_t·log2(s_t) over per-depth shells (entropy accumulator), seeded with
    // the exact hop-1 shell like sum_of_distances.
    let exact_hop1_slogs: Vec<f64> = exact_hop1
        .iter()
        .map(|&d| if d > 0.0 { d * d.log2() } else { 0.0 })
        .collect();
    let mut sum_s_log_s = stream
        .memcpy_stod(&exact_hop1_slogs)
        .map_err(|e| format!("htod sum_s_log_s seed: {}", e))?;

    // Step 5: Upload graph structure to device (once, before iteration loop)
    let d_byte_offsets = stream
        .memcpy_stod(&graph.byte_offsets)
        .map_err(|e| format!("htod byte_offsets: {}", e))?;
    let d_degrees = stream
        .memcpy_stod(&graph.degrees)
        .map_err(|e| format!("htod degrees: {}", e))?;

    // Depth checkpoint setup: 0 in the list means snapshot every iteration
    let snapshot_all = depth_checkpoints.contains(&0);
    let sorted_checkpoints: Vec<usize> = if snapshot_all {
        Vec::new() // not needed when snapshotting every iter
    } else {
        let mut cp = depth_checkpoints.to_vec();
        cp.sort_unstable();
        cp.dedup();
        cp
    };
    let mut snapshots: Vec<(usize, Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::new();
    if snapshot_all {
        eprintln!("    [rust/hyperball-gpu] Snapshotting every iteration");
    } else if !sorted_checkpoints.is_empty() {
        eprintln!(
            "    [rust/hyperball-gpu] Depth checkpoints: {:?}",
            sorted_checkpoints
        );
    }

    // Early stopping state
    let mut cv_history: Vec<f64> = Vec::new();

    // Step 6: Iteration loop
    let batch_size = 10_000usize; // nodes per batch
    let n_batches = (n + batch_size - 1) / batch_size;
    let t_start = std::time::Instant::now();
    let mut iteration = 0u32;

    // Create a second stream for async transfers
    let transfer_stream = ctx
        .new_stream()
        .map_err(|e| format!("create transfer stream: {}", e))?;

    // Double-buffered upload of the compressed graph. The graph is an mmap'd tempfile;
    // copying straight from it with memcpy_stod is pageable (the driver stages it on the
    // calling thread, so the host cannot run ahead of the GPU) and allocates a device
    // buffer per batch. Instead: copy each batch into one of two pinned host buffers
    // (this is where the file's pages fault in, while the GPU runs the previous batch),
    // then an async HtoD into one of two reused device buffers. Events keep a slot from
    // being overwritten while its copy or kernel is still in flight.
    let max_chunk = (0..n_batches)
        .map(|b| {
            let s = b * batch_size;
            let e = (s + batch_size).min(n);
            (graph.byte_offsets[e] - graph.byte_offsets[s]) as usize
        })
        .max()
        .unwrap_or(0)
        .max(1);
    let mut h_stage = [
        unsafe { ctx.alloc_pinned::<u8>(max_chunk) }.map_err(|e| format!("alloc pinned stage 0: {}", e))?,
        unsafe { ctx.alloc_pinned::<u8>(max_chunk) }.map_err(|e| format!("alloc pinned stage 1: {}", e))?,
    ];
    let mut d_stage = [
        unsafe { transfer_stream.alloc::<u8>(max_chunk) }.map_err(|e| format!("alloc device stage 0: {}", e))?,
        unsafe { transfer_stream.alloc::<u8>(max_chunk) }.map_err(|e| format!("alloc device stage 1: {}", e))?,
    ];
    let mut copy_done: [Option<CudaEvent>; 2] = [None, None];
    let mut kernel_done: [Option<CudaEvent>; 2] = [None, None];
    eprintln!(
        "    [rust/hyperball-gpu] Upload staging: 2 x {:.1} MB pinned + device (largest batch)",
        max_chunk as f64 / 1e6
    );

    eprintln!(
        "    [rust/hyperball-gpu] Starting iterations ({} nodes, {} batches/iter)...",
        n, n_batches
    );

    loop {
        iteration += 1;

        if max_depth > 0 && iteration as usize > max_depth {
            break;
        }

        // Time the batch loop (read + PCIe + GPU compute, pipelined)
        let t_batches = std::time::Instant::now();
        let mut bytes_read: u64 = 0;

        // Process batches: stream compressed data to GPU, fused decode+union
        for batch_idx in 0..n_batches {
            let start = batch_idx * batch_size;
            let end = (start + batch_size).min(n);
            let batch_count = (end - start) as u32;

            // Slice compressed data for this batch
            let chunk_base = graph.byte_offsets[start];
            let chunk_end = graph.byte_offsets[end];
            let compressed_slice =
                &graph.data.as_slice()[chunk_base as usize..chunk_end as usize];
            bytes_read += compressed_slice.len() as u64;

            // Upload compressed chunk via this batch's staging slot (all-isolated batches
            // have nothing to upload; the kernel does not read the buffer for them).
            let slot = batch_idx & 1;
            let len = compressed_slice.len();
            if len > 0 {
                // Host slot is free once its previous HtoD has finished.
                if let Some(ev) = copy_done[slot].take() {
                    ev.synchronize().map_err(|e| format!("wait stage copy: {}", e))?;
                }
                let host = h_stage[slot]
                    .as_mut_slice()
                    .map_err(|e| format!("pinned stage: {}", e))?;
                host[..len].copy_from_slice(compressed_slice);
                // Device slot is free once the kernel that read it (two batches ago) is done.
                if let Some(ev) = &kernel_done[slot] {
                    transfer_stream.wait(ev).map_err(|e| format!("wait stage kernel: {}", e))?;
                }
                let mut dst = d_stage[slot].slice_mut(..len);
                transfer_stream
                    .memcpy_htod(&host[..len], &mut dst)
                    .map_err(|e| format!("htod compressed: {}", e))?;
                copy_done[slot] = Some(
                    transfer_stream
                        .record_event(None)
                        .map_err(|e| format!("record copy event: {}", e))?,
                );
            }
            let d_compressed = &d_stage[slot];

            // Wait for transfer to complete before launching kernel
            stream
                .join(&transfer_stream)
                .map_err(|e| format!("stream join: {}", e))?;

            let batch_start_u32 = start as u32;
            let m_u32 = m as u32;

            unsafe {
                let mut builder = stream.launch_builder(&kernels.decode_union);
                current_regs.push_arg(&mut builder);
                next_regs.push_arg_mut(&mut builder);
                builder
                    .arg(d_compressed)
                    .arg(&d_byte_offsets)
                    .arg(&d_degrees)
                    .arg(&batch_start_u32)
                    .arg(&batch_count)
                    .arg(&chunk_base)
                    .arg(&m_u32)
                    .launch(LaunchConfig {
                        grid_dim: (batch_count, 1, 1),
                        block_dim: (per_node_threads, 1, 1),
                        shared_mem_bytes: 0,
                    })
                    .map_err(|e| format!("hll_decode_union_kernel launch: {}", e))?;
            }
            kernel_done[slot] = Some(
                stream
                    .record_event(None)
                    .map_err(|e| format!("record kernel event: {}", e))?,
            );
        }
        // Sync once after all batches to get accurate batch loop time
        stream.synchronize().map_err(|e| format!("sync after batches: {}", e))?;
        let t_batches_s = t_batches.elapsed().as_secs_f64();

        // Compute new cardinalities from next registers
        unsafe {
            let mut builder = stream.launch_builder(&kernels.cardinality);
            next_regs.push_arg(&mut builder);
            builder
                .arg(&mut new_cardinalities)
                .arg(&n_u32)
                .arg(&p_u8)
                .arg(&bias_tables.raw_est)
                .arg(&bias_tables.bias)
                .arg(&bias_tables.table_size)
                .arg(&bias_tables.lc_threshold)
                .launch(LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (per_node_threads, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| format!("hll_cardinality_kernel launch: {}", e))?;
        }

        // Reset changed flag
        stream
            .memset_zeros(&mut changed_flag)
            .map_err(|e| format!("memset changed_flag: {}", e))?;

        // Accumulate distances and check convergence.
        // Skip accumulation for iteration 1: sum_of_distances was seeded with
        // exact degrees (hop-1 counts) on the host, so we only need HLL-based
        // accumulation from iteration 2 onward.  We still run the kernel to
        // check convergence (changed_flag).
        let acc_threads = 256u32;
        let acc_blocks = (n as u32 + acc_threads - 1) / acc_threads;
        let acc_iteration = if iteration == 1 { 0u32 } else { iteration };
        unsafe {
            stream
                .launch_builder(&kernels.accumulate)
                .arg(&old_cardinalities)
                .arg(&new_cardinalities)
                .arg(&mut sum_of_distances)
                .arg(&mut sum_s_log_s)
                .arg(&mut changed_flag)
                .arg(&n_u32)
                .arg(&acc_iteration)
                .launch(LaunchConfig {
                    grid_dim: (acc_blocks, 1, 1),
                    block_dim: (acc_threads, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| format!("hll_accumulate_kernel launch: {}", e))?;
        }

        // Copy changed_flag to host
        let mut host_flag = vec![0u32; 1];
        stream
            .memcpy_dtoh(&changed_flag, &mut host_flag)
            .map_err(|e| format!("dtoh changed_flag: {}", e))?;
        stream
            .synchronize()
            .map_err(|e| format!("sync after iteration: {}", e))?;

        // Swap current ↔ next (and old ↔ new cardinalities)
        std::mem::swap(&mut current_regs, &mut next_regs);
        std::mem::swap(&mut old_cardinalities, &mut new_cardinalities);

        // Snapshot at depth checkpoints (after swap: old_cardinalities has post-iteration values)
        if snapshot_all || sorted_checkpoints.contains(&(iteration as usize)) {
            let snap_card = stream
                .memcpy_dtov(&old_cardinalities)
                .map_err(|e| format!("dtoh snapshot cardinalities: {}", e))?;
            let snap_dist = stream
                .memcpy_dtov(&sum_of_distances)
                .map_err(|e| format!("dtoh snapshot sum_of_distances: {}", e))?;
            let snap_sls = stream
                .memcpy_dtov(&sum_s_log_s)
                .map_err(|e| format!("dtoh snapshot sum_s_log_s: {}", e))?;
            stream
                .synchronize()
                .map_err(|e| format!("sync snapshot: {}", e))?;
            eprintln!(
                "    [rust/hyperball-gpu] Snapshot at depth {} ({:.1} MB D2H)",
                iteration,
                (n * 16) as f64 / 1e6
            );
            snapshots.push((iteration as usize, snap_card, snap_dist, snap_sls));
        }

        // Download cardinalities for diagnostics (CV tracking + boundary detection)
        let host_cards_pre = stream
            .memcpy_dtov(&new_cardinalities) // new_cards after swap = pre-iteration values
            .map_err(|e| format!("dtoh diag pre: {}", e))?;
        let host_cards_post = stream
            .memcpy_dtov(&old_cardinalities) // old_cards after swap = post-iteration values
            .map_err(|e| format!("dtoh diag post: {}", e))?;
        stream
            .synchronize()
            .map_err(|e| format!("sync diag: {}", e))?;

        // Track CV of cardinality deltas
        {
            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;
            let mut count = 0usize;
            for i in 0..n {
                let delta = host_cards_post[i] - host_cards_pre[i];
                if delta > 0.0 {
                    sum += delta;
                    sum_sq += delta * delta;
                    count += 1;
                }
            }
            if count > 1 {
                let mean = sum / count as f64;
                let var = sum_sq / count as f64 - mean * mean;
                let cv = if mean > 0.0 { var.sqrt() / mean } else { 0.0 };
                cv_history.push(cv);

                let past_first_checkpoint = sorted_checkpoints.is_empty()
                    || iteration as usize > sorted_checkpoints[0];
                if cv_history.len() >= 4 && past_first_checkpoint {
                    let len = cv_history.len();
                    let increasing = cv_history[len - 1] > cv_history[len - 2]
                        && cv_history[len - 2] > cv_history[len - 3]
                        && cv_history[len - 3] > cv_history[len - 4];
                    if increasing {
                        if early_stopping {
                            eprintln!(
                                "    [rust/hyperball-gpu] Early stopping: CV increasing for 3 iters (CV={:.4})",
                                cv_history[len - 1]
                            );
                            let snap_dist = stream
                                .memcpy_dtov(&sum_of_distances)
                                .map_err(|e| format!("dtoh early_stop snapshot: {}", e))?;
                            let snap_sls = stream
                                .memcpy_dtov(&sum_s_log_s)
                                .map_err(|e| format!("dtoh early_stop snapshot sls: {}", e))?;
                            stream.synchronize()
                                .map_err(|e| format!("sync early_stop snapshot: {}", e))?;
                            eprintln!(
                                "    [rust/hyperball-gpu] Snapshot at early-stop depth {}",
                                iteration
                            );
                            snapshots.push((iteration as usize, host_cards_post.clone(), snap_dist, snap_sls));
                            break;
                        } else {
                            eprintln!(
                                "    [rust/hyperball-gpu] CV trigger at iter {} (CV={:.4}, would early-stop)",
                                iteration, cv_history[len - 1]
                            );
                        }
                    }
                }
            }
        }

        let stop = watch.after_step(iteration as usize, &host_cards_post, comp_id, comp_sizes, || {
            let distances = stream
                .memcpy_dtov(&sum_of_distances)
                .map_err(|e| format!("dtoh edge snapshot: {}", e))?;
            let entropies = stream
                .memcpy_dtov(&sum_s_log_s)
                .map_err(|e| format!("dtoh edge snapshot sls: {}", e))?;
            stream.synchronize().map_err(|e| format!("sync edge snapshot: {}", e))?;
            Ok((distances, entropies))
        })?;
        if stop {
            eprintln!("    [rust/hyperball-gpu] Stopped after {} iterations", iteration);
            break;
        }

        let elapsed = t_start.elapsed().as_secs_f64();
        let bytes_gb = bytes_read as f64 / 1e9;
        let throughput = if t_batches_s > 0.0 { bytes_gb / t_batches_s } else { 0.0 };
        let t_other_s = elapsed - t_batches_s; // cardinality + accumulate + convergence check
        eprintln!(
            "    [rust/hyperball-gpu] Iter {}: batches={:.2}s ({:.2} GB, {:.2} GB/s) other={:.2}s elapsed={:.1}s",
            iteration, t_batches_s, bytes_gb, throughput, t_other_s, elapsed,
        );

        // Convergence: no node's cardinality increased by > 0.5
        if host_flag[0] == 0 {
            eprintln!(
                "    [rust/hyperball-gpu] Converged after {} iterations",
                iteration
            );
            break;
        }
    }

    // Step 7: Copy results back to host
    eprintln!("    [rust/hyperball-gpu] Copying results to host...");
    let hc = stream
        .memcpy_dtov(&old_cardinalities)
        .map_err(|e| format!("dtoh cardinalities: {}", e))?;
    let hd = stream
        .memcpy_dtov(&sum_of_distances)
        .map_err(|e| format!("dtoh sum_of_distances: {}", e))?;
    let hs = stream
        .memcpy_dtov(&sum_s_log_s)
        .map_err(|e| format!("dtoh sum_s_log_s: {}", e))?;
    stream
        .synchronize()
        .map_err(|e| format!("final sync: {}", e))?;
    let ((_, host_cardinalities, host_sum_of_distances, host_sum_s_log_s), cut_short) =
        watch.finish((iteration as usize, hc, hd, hs), &mut snapshots);

    let total_elapsed = t_start.elapsed().as_secs_f64();
    eprintln!(
        "    [rust/hyperball-gpu] Done in {:.1}s ({} iterations)",
        total_elapsed, iteration
    );

    // Step 8: Derive metrics using shared function
    let truncated = max_depth > 0 || cut_short;
    let mut results = metrics::derive_hyperball_metrics(
        graph,
        &host_cardinalities,
        &host_sum_of_distances,
        &host_sum_s_log_s,
        &comp_id,
        &comp_sizes,
        truncated,
    );

    // Derive depth-tagged metrics from snapshots
    for (depth, snap_card, snap_dist, snap_sls) in &snapshots {
        let depth_results = metrics::derive_hyperball_metrics_at_depth(
            graph, snap_card, snap_dist, snap_sls, &comp_id, &comp_sizes, *depth,
        );
        results.extend(depth_results);
    }

    // Un-permute ALL columns (including depth-tagged) from Hilbert order
    if let Some(ref inv) = graph.inv_permutation {
        crate::hilbert::unpermute_metrics(&mut results, inv);
    }

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compressed_csr::CompressedCsr;

    fn gpu_available() -> bool {
        CudaContext::new(0).is_ok()
    }

    #[test]
    fn test_gpu_triangle() {
        if !gpu_available() {
            eprintln!("Skipping GPU test: no CUDA device");
            return;
        }
        let neighbors = vec![vec![1i32, 2], vec![0i32, 2], vec![0i32, 1]];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);

        let cpu = crate::hyperball::compute_hyperball_metrics(&graph, 14, 0, &[], false, EdgeWatch::off());
        let gpu = compute_hyperball_metrics_gpu(&graph, 14, 0, &[], false, EdgeWatch::off()).unwrap();

        // Compare all 8 metrics
        for i in 0..8 {
            for v in 0..3 {
                let c = cpu[i].1[v];
                let g = gpu[i].1[v];
                if c.is_nan() && g.is_nan() {
                    continue;
                }
                // Skip sentinel values: -1.0 means "undefined" for integration
                // metrics. HLL noise can push mean_depth just above/below 1.0 on
                // tiny graphs, flipping between a huge value and -1.0.
                if c == -1.0 || g == -1.0 {
                    continue;
                }
                assert!(
                    (c - g).abs() < 0.3,
                    "Metric '{}' node {}: cpu={:.3}, gpu={:.3}",
                    cpu[i].0,
                    v,
                    c,
                    g
                );
            }
        }
    }

    #[test]
    fn test_gpu_line_graph() {
        if !gpu_available() {
            eprintln!("Skipping GPU test: no CUDA device");
            return;
        }
        let neighbors = vec![vec![1i32], vec![0i32, 2], vec![1i32, 3], vec![2i32]];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);

        let results = compute_hyperball_metrics_gpu(&graph, 14, 0, &[], false, EdgeWatch::off()).unwrap();
        // Node 0: MD ≈ 2.0
        let md_0 = results[1].1[0];
        assert!(
            (md_0 - 2.0).abs() < 0.3,
            "Node 0 MD should be ~2.0, got {}",
            md_0
        );
        // Node 1: MD ≈ 4/3
        let md_1 = results[1].1[1];
        assert!(
            (md_1 - 4.0 / 3.0).abs() < 0.3,
            "Node 1 MD should be ~1.33, got {}",
            md_1
        );
    }

    #[test]
    fn test_gpu_star_graph() {
        if !gpu_available() {
            eprintln!("Skipping GPU test: no CUDA device");
            return;
        }
        let neighbors = vec![
            vec![1i32, 2, 3, 4],
            vec![0i32],
            vec![0i32],
            vec![0i32],
            vec![0i32],
        ];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 8);

        let exact = metrics::compute_all_metrics(&graph, &[0, 1, 2, 3, 4], 0, true);
        let gpu = compute_hyperball_metrics_gpu(&graph, 14, 0, &[], false, EdgeWatch::off()).unwrap();

        // Compare mean depth
        for v in 0..5 {
            let exact_md = exact[2].1[v];
            let gpu_md = gpu[1].1[v]; // "Visual Mean Depth" is index 1 in hyperball output
            assert!(
                (exact_md - gpu_md).abs() < 0.3,
                "Node {} MD: exact={:.3}, gpu={:.3}",
                v,
                exact_md,
                gpu_md
            );
        }
    }

    #[test]
    fn test_gpu_disconnected() {
        if !gpu_available() {
            eprintln!("Skipping GPU test: no CUDA device");
            return;
        }
        let neighbors = vec![vec![1i32], vec![0i32], vec![3i32], vec![2i32]];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 4);

        let results = compute_hyperball_metrics_gpu(&graph, 14, 0, &[], false, EdgeWatch::off()).unwrap();

        // Each component has 2 nodes
        for v in 0..4 {
            assert_eq!(results[0].1[v], 2.0, "Node {} should be in comp of size 2", v);
        }
        // MD ≈ 1.0
        for v in 0..4 {
            let md = results[1].1[v];
            assert!(
                (md - 1.0).abs() < 0.15,
                "Node {} MD should be ~1.0, got {}",
                v,
                md
            );
        }
    }

    #[test]
    fn test_gpu_max_depth() {
        if !gpu_available() {
            eprintln!("Skipping GPU test: no CUDA device");
            return;
        }
        let neighbors = vec![vec![1i32], vec![0i32, 2], vec![1i32, 3], vec![2i32]];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);

        let results = compute_hyperball_metrics_gpu(&graph, 14, 1, &[], false, EdgeWatch::off()).unwrap();
        // With max_depth=1, node 0 only sees node 1 → MD ≈ 1.0
        let md_0 = results[1].1[0];
        assert!(
            (md_0 - 1.0).abs() < 0.15,
            "Node 0 with max_depth=1 should have MD ~1.0, got {}",
            md_0
        );
    }

    #[test]
    fn test_gpu_matches_cpu() {
        if !gpu_available() {
            eprintln!("Skipping GPU test: no CUDA device");
            return;
        }
        // Build a random 100-node graph
        let n = 100usize;
        let mut rng_state = 12345u64;
        let mut neighbors: Vec<Vec<i32>> = vec![Vec::new(); n];
        let mut total_edges = 0usize;

        for i in 0..n {
            for j in (i + 1)..n {
                // Simple LCG pseudo-random
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                if (rng_state >> 33) % 10 < 3 {
                    // ~30% edge probability
                    neighbors[i].push(j as i32);
                    neighbors[j].push(i as i32);
                    total_edges += 2;
                }
            }
        }
        for nbs in &mut neighbors {
            nbs.sort_unstable();
        }
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, total_edges);

        let cpu = crate::hyperball::compute_hyperball_metrics(&graph, 14, 0, &[], false, EdgeWatch::off());
        let gpu = compute_hyperball_metrics_gpu(&graph, 14, 0, &[], false, EdgeWatch::off()).unwrap();

        // Compare mean depth — should agree within HLL tolerance
        for v in 0..n {
            let c = cpu[1].1[v]; // Visual Mean Depth
            let g = gpu[1].1[v];
            if c.is_nan() && g.is_nan() {
                continue;
            }
            let tol = 0.3f64.max(c.abs() * 0.1);
            assert!(
                (c - g).abs() < tol,
                "Node {} MD: cpu={:.3}, gpu={:.3}, diff={:.3}",
                v,
                c,
                g,
                (c - g).abs()
            );
        }
    }

    #[test]
    fn test_gpu_hilbert_unpermutes_correctly() {
        if !gpu_available() {
            eprintln!("Skipping GPU test: no CUDA device");
            return;
        }
        // Build a 4×4 grid graph (16 nodes, 4-connected)
        let n = 16usize;
        let mut neighbors: Vec<Vec<i32>> = vec![Vec::new(); n];
        for y in 0..4i32 {
            for x in 0..4i32 {
                let i = (y * 4 + x) as usize;
                if x > 0 { neighbors[i].push(i as i32 - 1); }
                if x < 3 { neighbors[i].push(i as i32 + 1); }
                if y > 0 { neighbors[i].push(i as i32 - 4); }
                if y < 3 { neighbors[i].push(i as i32 + 4); }
            }
        }
        for nbs in &mut neighbors { nbs.sort_unstable(); }
        let total_edges: usize = neighbors.iter().map(|v| v.len()).sum();
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, total_edges);

        // CPU baseline (no permutation) — use exact BFS for ground truth
        let cpu_exact = metrics::compute_all_metrics(
            &graph, &(0..n as i32).collect::<Vec<_>>(), 0, true,
        );

        // Hilbert-permute the graph
        let mut coords_data = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                coords_data.push(x as f64);
                coords_data.push(y as f64);
            }
        }
        let coords = ndarray::Array2::from_shape_vec((16, 2), coords_data).unwrap();
        let (fwd, inv) = crate::hilbert::hilbert_order(&coords.view(), 1.0);
        let permuted = crate::hilbert::permute_csr(&graph, &fwd, &inv).expect("permute_csr failed");
        assert!(permuted.inv_permutation.is_some());

        // GPU HyperBall on the permuted graph — should un-permute internally.
        // Use p=6 (m=64) to keep tiled kernel shared memory within GPU limits
        // for this small test graph.
        let gpu = compute_hyperball_metrics_gpu(&permuted, 6, 0, &[], false, EdgeWatch::off()).unwrap();

        // Compare Visual Mean Depth (index 1 in hyperball output = index 2 in exact)
        // Results should be in original coordinate order after un-permutation
        for orig_node in 0..n {
            let exact_md = cpu_exact[2].1[orig_node]; // "Visual Mean Depth"
            let gpu_md = gpu[1].1[orig_node];         // "Visual Mean Depth"
            let tol = 0.3f64.max(exact_md.abs() * 0.15);
            assert!(
                (exact_md - gpu_md).abs() < tol,
                "Node {} (orig coords): exact MD={:.4}, gpu MD={:.4}",
                orig_node, exact_md, gpu_md
            );
        }

        // Also verify node count metric aligns (less HLL variance)
        for orig_node in 0..n {
            let exact_nc = cpu_exact[1].1[orig_node]; // "Visual Node Count"
            let gpu_nc = gpu[0].1[orig_node];         // "Visual Node Count"
            let tol = 1.5; // HLL can be off by ~1 at n=16
            assert!(
                (exact_nc - gpu_nc).abs() < tol,
                "Node {} node count: exact={:.1}, gpu={:.1}",
                orig_node, exact_nc, gpu_nc
            );
        }
    }

    #[test]
    fn test_fused_decode_union_small_graph() {
        if !gpu_available() {
            eprintln!("Skipping GPU test: no CUDA device");
            return;
        }
        // Graph with isolated node: 0-1-2 triangle, node 3 is isolated
        let neighbors = vec![
            vec![1i32, 2],
            vec![0i32, 2],
            vec![0i32, 1],
            vec![], // isolated node
        ];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);

        let cpu = crate::hyperball::compute_hyperball_metrics(&graph, 14, 0, &[], false, EdgeWatch::off());
        let gpu = compute_hyperball_metrics_gpu(&graph, 14, 0, &[], false, EdgeWatch::off()).unwrap();

        // Compare all metrics
        for i in 0..cpu.len().min(gpu.len()) {
            for v in 0..4 {
                let c = cpu[i].1[v];
                let g = gpu[i].1[v];
                if c.is_nan() && g.is_nan() {
                    continue;
                }
                if c == -1.0 || g == -1.0 {
                    continue;
                }
                assert!(
                    (c - g).abs() < 0.3,
                    "Metric '{}' node {}: cpu={:.3}, gpu={:.3}",
                    cpu[i].0,
                    v,
                    c,
                    g
                );
            }
        }
    }
}
