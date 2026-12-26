// HyperBall / HyperLogLog kernels in WGSL — portable GPU backend (wgpu:
// Vulkan / Metal / DX12). Mirrors kernels/hll.cu; differences forced by WGSL:
//   * no u64  → SplitMix64 hash emulated on (lo, hi) u32 pairs
//   * no f64  → cardinalities and accumulators are f32 (HLL noise ≫ f32 error)
//   * no warp shuffles → workgroup shared-memory reductions
//   * registers are 4-bit packed as in CUDA, addressed as u32 words (8 nibbles)
//   * a storage binding is capped at 4 GiB, so each register set is split into
//     MAX_SHARDS buffers of 2^shard_shift nodes; node v lives in shard
//     v >> shard_shift at local node v & mask. Unused shards are 4-byte dummies.
//
// Bindings (one layout shared by all entry points; the host swaps the
// "current"/"next" register buffers and old/new cardinality buffers by
// rebinding, so a kernel never reads and writes the same buffer):
//   0     params            uniform
//   1-8   regs_cur0..7      storage read       (u32 words, m_words per node)
//   9-16  regs_next0..7     storage read_write
//  17     compressed        storage read       (varint bytes of the current batch, packed 4/u32)
//  18     byte_offsets_lo   storage read       (low 32 bits of CSR byte offsets)
//  19     degrees           storage read
//  20     card_old          storage read_write (f32)
//  21     card_new          storage read_write (f32)
//  22     sum_of_distances  storage read_write (f32)
//  23     sum_s_log_s       storage read_write (f32)
//  24     changed           storage read_write (atomic u32[1])
//  25     raw_est_table     storage read       (f32, HLL++ bias correction)
//  26     bias_table        storage read

struct Params {
    n: u32,
    p: u32,
    m_words: u32,        // 2^p registers / 8 nibbles per word
    batch_start: u32,
    batch_count: u32,
    chunk_base_lo: u32,
    iteration: u32,      // 0 = convergence check only (hop 1 seeded on host)
    table_size: u32,
    lc_threshold: f32,
    alpha: f32,
    m_f: f32,
    shard_shift: u32,    // log2(nodes per register shard)
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> regs_cur0: array<u32>;
@group(0) @binding(2) var<storage, read> regs_cur1: array<u32>;
@group(0) @binding(3) var<storage, read> regs_cur2: array<u32>;
@group(0) @binding(4) var<storage, read> regs_cur3: array<u32>;
@group(0) @binding(5) var<storage, read> regs_cur4: array<u32>;
@group(0) @binding(6) var<storage, read> regs_cur5: array<u32>;
@group(0) @binding(7) var<storage, read> regs_cur6: array<u32>;
@group(0) @binding(8) var<storage, read> regs_cur7: array<u32>;
@group(0) @binding(9) var<storage, read_write> regs_next0: array<u32>;
@group(0) @binding(10) var<storage, read_write> regs_next1: array<u32>;
@group(0) @binding(11) var<storage, read_write> regs_next2: array<u32>;
@group(0) @binding(12) var<storage, read_write> regs_next3: array<u32>;
@group(0) @binding(13) var<storage, read_write> regs_next4: array<u32>;
@group(0) @binding(14) var<storage, read_write> regs_next5: array<u32>;
@group(0) @binding(15) var<storage, read_write> regs_next6: array<u32>;
@group(0) @binding(16) var<storage, read_write> regs_next7: array<u32>;
@group(0) @binding(17) var<storage, read> compressed: array<u32>;
@group(0) @binding(18) var<storage, read> byte_offsets_lo: array<u32>;
@group(0) @binding(19) var<storage, read> degrees: array<u32>;
@group(0) @binding(20) var<storage, read_write> card_old: array<f32>;
@group(0) @binding(21) var<storage, read_write> card_new: array<f32>;
@group(0) @binding(22) var<storage, read_write> sum_of_distances: array<f32>;
@group(0) @binding(23) var<storage, read_write> sum_s_log_s: array<f32>;
@group(0) @binding(24) var<storage, read_write> changed: array<atomic<u32>>;
@group(0) @binding(25) var<storage, read> raw_est_table: array<f32>;
@group(0) @binding(26) var<storage, read> bias_table: array<f32>;

// ─── Sharded register access: word j of node v ──────────────────────

fn local_word(v: u32, j: u32) -> u32 {
    return (v & ((1u << params.shard_shift) - 1u)) * params.m_words + j;
}

fn cur_word(v: u32, j: u32) -> u32 {
    let i = local_word(v, j);
    switch (v >> params.shard_shift) {
        case 0u: { return regs_cur0[i]; }
        case 1u: { return regs_cur1[i]; }
        case 2u: { return regs_cur2[i]; }
        case 3u: { return regs_cur3[i]; }
        case 4u: { return regs_cur4[i]; }
        case 5u: { return regs_cur5[i]; }
        case 6u: { return regs_cur6[i]; }
        default: { return regs_cur7[i]; }
    }
}

fn next_word(v: u32, j: u32) -> u32 {
    let i = local_word(v, j);
    switch (v >> params.shard_shift) {
        case 0u: { return regs_next0[i]; }
        case 1u: { return regs_next1[i]; }
        case 2u: { return regs_next2[i]; }
        case 3u: { return regs_next3[i]; }
        case 4u: { return regs_next4[i]; }
        case 5u: { return regs_next5[i]; }
        case 6u: { return regs_next6[i]; }
        default: { return regs_next7[i]; }
    }
}

fn set_next_word(v: u32, j: u32, val: u32) {
    let i = local_word(v, j);
    switch (v >> params.shard_shift) {
        case 0u: { regs_next0[i] = val; }
        case 1u: { regs_next1[i] = val; }
        case 2u: { regs_next2[i] = val; }
        case 3u: { regs_next3[i] = val; }
        case 4u: { regs_next4[i] = val; }
        case 5u: { regs_next5[i] = val; }
        case 6u: { regs_next6[i] = val; }
        default: { regs_next7[i] = val; }
    }
}

const WG: u32 = 256u;
const SMEM: u32 = 2048u;          // neighbours decoded per chunk (8 KB)
const GRID_X: u32 = 65535u;       // 2-D dispatch: node = wg.x + wg.y * GRID_X

// ─── 64-bit helpers on (lo, hi) pairs ───────────────────────────────

fn mul32x32_64(a: u32, b: u32) -> vec2<u32> {
    let a_lo = a & 0xFFFFu; let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu; let b_hi = b >> 16u;
    let ll = a_lo * b_lo;
    let lh = a_lo * b_hi;
    let hl = a_hi * b_lo;
    let hh = a_hi * b_hi;
    let mid = (ll >> 16u) + (lh & 0xFFFFu) + (hl & 0xFFFFu);
    let lo = (ll & 0xFFFFu) | (mid << 16u);
    let hi = hh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

// low 64 bits of a * b
fn mul64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let p0 = mul32x32_64(a.x, b.x);
    let hi = p0.y + a.x * b.y + a.y * b.x;
    return vec2<u32>(p0.x, hi);
}

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn shr64(a: vec2<u32>, s: u32) -> vec2<u32> {
    // 0 < s < 32
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}

fn xor64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x ^ b.x, a.y ^ b.y);
}

// SplitMix64, identical to Rust/CUDA hash_node
fn hash_node(node: u32) -> vec2<u32> {
    var x = add64(vec2<u32>(node, 0u), vec2<u32>(0x7f4a7c15u, 0x9e3779b9u));
    x = mul64(xor64(x, shr64(x, 30u)), vec2<u32>(0x1ce4e5b9u, 0xbf58476du));
    x = mul64(xor64(x, shr64(x, 27u)), vec2<u32>(0x133111ebu, 0x94d049bbu));
    x = xor64(x, shr64(x, 31u));
    return x;
}

fn clz64(w: vec2<u32>) -> u32 {
    if (w.y == 0u) { return 32u + countLeadingZeros(w.x); }
    return countLeadingZeros(w.y);
}

// leading zeros + 1 of the non-index bits (top p bits are artificial zeros)
fn rho(w: vec2<u32>, p: u32) -> u32 {
    var r: u32;
    if (w.x == 0u && w.y == 0u) { r = 64u - p; } else { r = clz64(w) - p + 1u; }
    return min(r, 15u);
}

// nibble-wise max of two packed words
fn nib_max(a: u32, b: u32) -> u32 {
    var r = 0u;
    for (var s = 0u; s < 32u; s += 4u) {
        r |= max((a >> s) & 0xFu, (b >> s) & 0xFu) << s;
    }
    return r;
}

fn byte_at(i: u32) -> u32 {
    return (compressed[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
}

// ─── Kernel 1: init — insert node v into its own registers (writes regs_next) ──

@compute @workgroup_size(256)
fn hll_init(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let v = gid.x + gid.y * (nwg.x * WG);
    if (v >= params.n) { return; }
    let m_words = params.m_words;
    for (var j = 0u; j < m_words; j++) { set_next_word(v, j, 0u); }
    let h = hash_node(v);
    let idx = h.x & ((1u << params.p) - 1u);
    let w = shr64(h, params.p);
    let r = rho(w, params.p);
    set_next_word(v, idx >> 3u, r << ((idx & 7u) * 4u));
}

// ─── Kernel 2: fused varint decode + HLL union (one workgroup per batch node) ──

var<workgroup> smem: array<u32, 2048>;
var<workgroup> wg_state: array<u32, 2>;   // [0] = pos, [1] = prev (node ids < 2^32)

@compute @workgroup_size(256)
fn hll_decode_union(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let batch_idx = wg.x + wg.y * GRID_X;
    let tid = lid.x;
    let m_words = params.m_words;
    // batch_idx >= batch_count only when the 2-D grid over-covers; still uniform per workgroup
    let is_active = batch_idx < params.batch_count;
    let v = select(0u, params.batch_start + batch_idx, is_active);

    if (is_active) {
        for (var j = tid; j < m_words; j += WG) { set_next_word(v, j, cur_word(v, j)); }
    }
    var remaining = select(0u, degrees[v], is_active);
    if (tid == 0u) {
        wg_state[0] = byte_offsets_lo[v] - params.chunk_base_lo;
        wg_state[1] = 0u;
    }
    workgroupBarrier();

    while (remaining > 0u) {
        let this_chunk = min(SMEM, remaining);
        if (tid == 0u) {
            var pos = wg_state[0];
            var prev = wg_state[1];
            for (var i = 0u; i < this_chunk; i++) {
                var val = 0u;
                var shift = 0u;
                loop {
                    let b = byte_at(pos);
                    pos += 1u;
                    val |= (b & 0x7Fu) << shift;
                    if ((b & 0x80u) == 0u) { break; }
                    shift += 7u;
                }
                prev += val;
                smem[i] = prev;
            }
            wg_state[0] = pos;
            wg_state[1] = prev;
        }
        workgroupBarrier();

        for (var j = tid; j < m_words; j += WG) {
            var val = next_word(v, j);
            for (var i = 0u; i < this_chunk; i++) {
                val = nib_max(val, cur_word(smem[i], j));
            }
            set_next_word(v, j, val);
        }
        remaining -= this_chunk;
        workgroupBarrier();
    }
}

// ─── Kernel 3: cardinality (HLL++), one workgroup per node, reads regs_next → card_new ──

var<workgroup> red_sum: array<f32, 256>;
var<workgroup> red_zero: array<u32, 256>;

@compute @workgroup_size(256)
fn hll_cardinality(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let v = wg.x + wg.y * GRID_X;
    let tid = lid.x;
    let m_words = params.m_words;
    let is_active = v < params.n;

    var sum = 0.0;
    var zeros = 0u;
    if (is_active) {
        for (var j = tid; j < m_words; j += WG) {
            let w = next_word(v, j);
            for (var s = 0u; s < 32u; s += 4u) {
                let r = (w >> s) & 0xFu;
                sum += exp2(-f32(r));
                zeros += select(0u, 1u, r == 0u);
            }
        }
    }
    red_sum[tid] = sum;
    red_zero[tid] = zeros;
    workgroupBarrier();
    for (var stride = WG / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            red_sum[tid] += red_sum[tid + stride];
            red_zero[tid] += red_zero[tid + stride];
        }
        workgroupBarrier();
    }

    if (tid == 0u && is_active) {
        let mf = params.m_f;
        let raw_estimate = params.alpha * mf * mf / red_sum[0];
        var est = raw_estimate;
        let ts = params.table_size;
        if (raw_estimate <= 5.0 * mf && ts > 0u) {
            var bias: f32;
            if (raw_estimate <= raw_est_table[0]) {
                bias = bias_table[0];
            } else if (raw_estimate >= raw_est_table[ts - 1u]) {
                bias = bias_table[ts - 1u];
            } else {
                var lo = 0u;
                var hi = ts - 1u;
                while (lo + 1u < hi) {
                    let mid = (lo + hi) / 2u;
                    if (raw_est_table[mid] <= raw_estimate) { lo = mid; } else { hi = mid; }
                }
                let e1 = raw_est_table[lo]; let e2 = raw_est_table[hi];
                let b1 = bias_table[lo]; let b2 = bias_table[hi];
                let c = (raw_estimate - e1) / (e2 - e1);
                bias = b1 * (1.0 - c) + b2 * c;
            }
            est = raw_estimate - bias;
        }
        let z = red_zero[0];
        if (z > 0u) {
            let lc = mf * log(mf / f32(z));
            if (lc <= params.lc_threshold) { est = lc; }
        }
        card_new[v] = est;
    }
}

// ─── Kernel 4: accumulate distances / entropy terms, convergence flag ──

@compute @workgroup_size(256)
fn hll_accumulate(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let v = gid.x + gid.y * (nwg.x * WG);
    if (v >= params.n) { return; }
    let delta = card_new[v] - card_old[v];
    if (delta > 0.0 && params.iteration > 0u) {
        sum_of_distances[v] += f32(params.iteration) * delta;
        sum_s_log_s[v] += delta * log2(delta);
    }
    if (delta > 0.5) {
        atomicOr(&changed[0], 1u);
    }
}
