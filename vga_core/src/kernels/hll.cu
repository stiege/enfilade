/// HyperBall CUDA kernels for GPU-accelerated HLL propagation.
///
/// Register layout: AoS — registers[v * m + j] for node v, register j.
/// m = 2^p registers per node (typically 256 for p=8).
///
/// All kernels support m > blockDim.x by striding: each thread handles
/// registers j, j+blockDim.x, j+2*blockDim.x, etc. This allows
/// precisions up to p=16 (m=65536) with block sizes up to 1024.

extern "C" {

// ─── Hash function (identical to Rust SplitMix64) ─────────────────────

__device__ __forceinline__ unsigned long long hash_node(unsigned int node) {
    unsigned long long x = (unsigned long long)node;
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return x;
}

/// Count leading zeros + 1 in the non-index bits of the hash.
/// w = hash >> p, so top p bits are artificial zeros from the shift.
/// Clamped to 15 for 4-bit packed register storage.
__device__ __forceinline__ unsigned char rho(unsigned long long w, unsigned char p) {
    unsigned char r;
    if (w == 0) r = 64 - p;
    else r = (unsigned char)(__clzll(w) - p + 1);
    return (r < 15) ? r : 15;
}

// ─── Kernel 1: Initialize HLL registers (4-bit packed) ───────────────
/// One thread per node. Inserts node v into its own packed HLL registers.
/// m_bytes = m/2 packed bytes per node. Even idx → low nibble, odd → high nibble.
__global__ void hll_init_kernel(
    unsigned char* __restrict__ registers,
    unsigned int n,
    unsigned char p
) {
    unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;

    unsigned int m = 1u << p;
    unsigned int m_bytes = m >> 1;
    unsigned long long h = hash_node(v);
    unsigned int idx = (unsigned int)(h & ((1ULL << p) - 1));
    unsigned long long w = h >> p;
    unsigned char r = rho(w, p);

    size_t base = (size_t)v * m_bytes;
    for (unsigned int j = 0; j < m_bytes; j++) {
        registers[base + j] = 0;
    }
    // Write r into the appropriate nibble
    unsigned int byte_pos = idx / 2;
    unsigned int shift = (idx & 1) * 4;
    registers[base + byte_pos] = (unsigned char)(r << shift);
}

// ─── Kernel 2: HLL Union (critical path, 4-bit packed) ───────────────
/// One block per node in batch. Threads stride over m_bytes packed bytes.
/// Nibble-wise max: max(lo_a, lo_b) | max(hi_a, hi_b).
__global__ void hll_union_kernel(
    const unsigned char* __restrict__ current,
    unsigned char* __restrict__ next,
    const unsigned int* __restrict__ batch_node_ids,
    const unsigned int* __restrict__ batch_offsets,
    const unsigned int* __restrict__ batch_neighbors,
    unsigned int m
) {
    unsigned int batch_idx = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int stride = blockDim.x;
    unsigned int m_bytes = m >> 1;

    unsigned int v = batch_node_ids[batch_idx];
    unsigned int nb_start = batch_offsets[batch_idx];
    unsigned int nb_end = batch_offsets[batch_idx + 1];

    // Stride over packed bytes
    for (unsigned int j = tid; j < m_bytes; j += stride) {
        unsigned char val = current[(size_t)v * m_bytes + j];

        for (unsigned int e = nb_start; e < nb_end; e++) {
            unsigned int w = batch_neighbors[e];
            unsigned char nb_byte = current[(size_t)w * m_bytes + j];
            // Nibble-wise max
            unsigned char lo = max(val & 0x0F, nb_byte & 0x0F);
            unsigned char hi = max(val & 0xF0, nb_byte & 0xF0);
            val = lo | hi;
        }

        next[(size_t)v * m_bytes + j] = val;
    }
}

// ─── Kernel 3: Cardinality estimation (HLL++, 4-bit packed) ──────────
/// One block per node. Threads stride over m_bytes packed bytes,
/// extract lo/hi nibbles, accumulate locally, then reduce via warp
/// shuffle + shared memory.
/// Uses interpolated bias correction for the medium-cardinality range.
__global__ void hll_cardinality_kernel(
    const unsigned char* __restrict__ registers,
    double* __restrict__ cardinalities,
    unsigned int n,
    unsigned char p,
    const double* __restrict__ raw_est_table,
    const double* __restrict__ bias_table,
    unsigned int table_size,
    double lc_threshold
) {
    unsigned int v = blockIdx.x;
    if (v >= n) return;

    unsigned int m = 1u << p;
    unsigned int m_bytes = m >> 1;
    unsigned int tid = threadIdx.x;
    unsigned int stride = blockDim.x;
    size_t base = (size_t)v * m_bytes;

    // Each thread accumulates over its strided packed bytes (2 registers each)
    double contribution = 0.0;
    unsigned int is_zero = 0;
    for (unsigned int j = tid; j < m_bytes; j += stride) {
        unsigned char byte = registers[base + j];
        unsigned char lo = byte & 0x0F;
        unsigned char hi = byte >> 4;
        contribution += exp2((double)(-(int)lo));
        contribution += exp2((double)(-(int)hi));
        if (lo == 0) is_zero++;
        if (hi == 0) is_zero++;
    }

    // Warp-level reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        contribution += __shfl_down_sync(0xFFFFFFFF, contribution, offset);
        is_zero += __shfl_down_sync(0xFFFFFFFF, is_zero, offset);
    }

    // Cross-warp reduction via shared memory (max 32 warps = 1024 threads)
    __shared__ double warp_sums[32];
    __shared__ unsigned int warp_zeros[32];

    unsigned int warp_id = tid / 32;
    unsigned int lane = tid % 32;

    if (lane == 0) {
        warp_sums[warp_id] = contribution;
        warp_zeros[warp_id] = is_zero;
    }
    __syncthreads();

    // Thread 0 does final reduction + HLL++ bias correction
    if (tid == 0) {
        unsigned int n_warps = (blockDim.x + 31) / 32;
        double sum = 0.0;
        unsigned int zeros = 0;
        for (unsigned int w = 0; w < n_warps; w++) {
            sum += warp_sums[w];
            zeros += warp_zeros[w];
        }

        double mf = (double)m;
        double alpha_m;
        if (m == 16) alpha_m = 0.673;
        else if (m == 32) alpha_m = 0.697;
        else if (m == 64) alpha_m = 0.709;
        else alpha_m = 0.7213 / (1.0 + 1.079 / mf);

        double raw_estimate = alpha_m * mf * mf / sum;

        // HLL++ bias correction (Heule et al. 2013)
        double est;
        if (raw_estimate <= 5.0 * mf && table_size > 0) {
            // Interpolate bias from lookup table
            double bias;
            if (raw_estimate <= raw_est_table[0]) {
                bias = bias_table[0];
            } else if (raw_estimate >= raw_est_table[table_size - 1]) {
                bias = bias_table[table_size - 1];
            } else {
                // Binary search for interpolation bracket
                unsigned int lo = 0, hi = table_size - 1;
                while (lo + 1 < hi) {
                    unsigned int mid = (lo + hi) / 2;
                    if (raw_est_table[mid] <= raw_estimate)
                        lo = mid;
                    else
                        hi = mid;
                }
                double e1 = raw_est_table[lo], e2 = raw_est_table[hi];
                double b1 = bias_table[lo], b2 = bias_table[hi];
                double c = (raw_estimate - e1) / (e2 - e1);
                bias = b1 * (1.0 - c) + b2 * c;
            }
            est = raw_estimate - bias;
        } else {
            est = raw_estimate;
        }

        // Linear counting for small cardinalities
        if (zeros > 0) {
            double lc = mf * log(mf / (double)zeros);
            if (lc <= lc_threshold) {
                cardinalities[v] = lc;
                return;
            }
        }

        cardinalities[v] = est;
    }
}

// ─── Kernel 4: Fused varint decode + HLL Union (4-bit packed) ────────
/// Decodes LEB128 delta-compressed neighbors directly on GPU and performs
/// nibble-wise HLL register max-union in one pass.
///
/// Grid: 1 block per node in batch
/// Block: min(m_bytes, 256) threads striding over packed bytes
/// Shared memory: static 4096 × 4 bytes for decoded neighbor buffer
__global__ void hll_decode_union_kernel(
    const unsigned char* __restrict__ current,
    unsigned char* __restrict__ next,
    const unsigned char* __restrict__ compressed,
    const unsigned long long* __restrict__ byte_offsets,
    const unsigned int* __restrict__ degrees,
    unsigned int batch_start,
    unsigned int batch_count,
    unsigned long long chunk_base,
    unsigned int m
) {
    __shared__ unsigned int smem[4096];
    const unsigned int CHUNK_SIZE = 4096;
    unsigned int m_bytes = m >> 1;

    unsigned int batch_idx = blockIdx.x;
    if (batch_idx >= batch_count) return;

    unsigned int v = batch_start + batch_idx;
    unsigned int tid = threadIdx.x;
    unsigned int stride = blockDim.x;
    size_t base_v = (size_t)v * m_bytes;

    // Initialize next[v] from current[v]
    for (unsigned int j = tid; j < m_bytes; j += stride) {
        next[base_v + j] = current[base_v + j];
    }

    unsigned int deg = degrees[v];
    if (deg == 0) return;

    __syncthreads();

    unsigned int remaining = deg;
    unsigned int pos = (unsigned int)(byte_offsets[v] - chunk_base);
    unsigned long long prev = 0;

    while (remaining > 0) {
        unsigned int this_chunk = min(CHUNK_SIZE, remaining);

        // Thread 0: decode LEB128 varints into shared memory
        if (tid == 0) {
            unsigned long long local_prev = prev;
            unsigned int local_pos = pos;
            for (unsigned int i = 0; i < this_chunk; i++) {
                unsigned long long val = 0;
                unsigned int shift = 0;
                while (1) {
                    unsigned char b = compressed[local_pos++];
                    val |= ((unsigned long long)(b & 0x7F)) << shift;
                    if ((b & 0x80) == 0) break;
                    shift += 7;
                }
                local_prev += val;
                smem[i] = (unsigned int)local_prev;
            }
            prev = local_prev;
            pos = local_pos;
        }

        __syncthreads();

        // All threads: nibble-wise max-union for neighbors in this chunk
        for (unsigned int j = tid; j < m_bytes; j += stride) {
            unsigned char val = next[base_v + j];
            for (unsigned int i = 0; i < this_chunk; i++) {
                unsigned int w = smem[i];
                unsigned char nb_byte = current[(size_t)w * m_bytes + j];
                unsigned char lo = max(val & 0x0F, nb_byte & 0x0F);
                unsigned char hi = max(val & 0xF0, nb_byte & 0xF0);
                val = lo | hi;
            }
            next[base_v + j] = val;
        }

        remaining -= this_chunk;

        __syncthreads();
    }
}

// ─── Kernel 5: Accumulate distances and check convergence ────────────
/// One thread per node.
/// sum_s_log_s accumulates Σ s_t·log2(s_t) over the per-depth shell sizes
/// s_t = card_t − card_{t−1}; the depth-distribution entropy is then
/// log2(R) − sum_s_log_s / R with R the number of reached nodes (see
/// metrics.rs derive_hyperball_metrics). iteration == 0 means "convergence
/// check only" (hop 1 was seeded exactly on the host).
__global__ void hll_accumulate_kernel(
    const double* __restrict__ old_cardinalities,
    const double* __restrict__ new_cardinalities,
    double* __restrict__ sum_of_distances,
    double* __restrict__ sum_s_log_s,
    unsigned int* __restrict__ changed_flag,
    unsigned int n,
    unsigned int iteration
) {
    unsigned int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= n) return;

    double delta = new_cardinalities[v] - old_cardinalities[v];
    if (delta > 0.0 && iteration > 0) {
        sum_of_distances[v] += (double)iteration * delta;
        sum_s_log_s[v] += delta * log2(delta);
    }
    if (delta > 0.5) {
        atomicOr(changed_flag, 1u);
    }
}

}  // extern "C"
