//! Delta-compressed CSR graph using LEB128 varint encoding.
//!
//! Stores sorted neighbor lists as varint-encoded deltas from the previous
//! neighbor index. First neighbor per row is stored as an absolute index.
//! Achieves ~4x compression on regular grids where deltas are small.
//!
//! Graph data can be either in-memory (`Vec<u8>`) or memory-mapped from a
//! temporary file, allowing graphs larger than available RAM.

use memmap2::{Mmap, MmapOptions};
use pyo3::prelude::*;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

/// Backing storage for compressed graph data.
/// `InMemory` keeps data in a `Vec<u8>` (used for small graphs and tests).
/// `Mapped` uses a memory-mapped temp file (used for large graphs).
pub enum GraphData {
    InMemory(Vec<u8>),
    Mapped(Mmap),
}

// Safety: Mmap is Send+Sync, Vec<u8> is Send+Sync, so GraphData is too.
// PyO3 requires Send for #[pyclass].
unsafe impl Send for GraphData {}

impl GraphData {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            GraphData::InMemory(v) => v,
            GraphData::Mapped(m) => m,
        }
    }

    pub fn len(&self) -> usize {
        self.as_slice().len()
    }
}

/// Sort and delta-encode a neighbor list to varint bytes.
/// Returns (compressed_bytes, degree).
pub fn encode_neighbor_list(neighbours: &mut Vec<i32>) -> (Vec<u8>, u32) {
    neighbours.sort_unstable();
    let deg = neighbours.len() as u32;
    let mut buf = Vec::with_capacity(neighbours.len() * 2);
    let mut prev = 0u64;
    for (i, &nb) in neighbours.iter().enumerate() {
        let nb = nb as u64;
        if i == 0 {
            encode_varint(nb, &mut buf);
        } else {
            encode_varint(nb - prev, &mut buf);
        }
        prev = nb;
    }
    (buf, deg)
}

/// Encode a u64 value as LEB128 unsigned varint into `buf`.
/// Returns the number of bytes written.
#[inline]
pub fn encode_varint(mut val: u64, buf: &mut Vec<u8>) -> usize {
    let start = buf.len();
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        if val == 0 {
            buf.push(byte);
            break;
        } else {
            buf.push(byte | 0x80);
        }
    }
    buf.len() - start
}

/// Decode a LEB128 unsigned varint from `data` starting at `pos`.
/// Returns (value, new_pos).
#[inline]
pub fn decode_varint(data: &[u8], mut pos: usize) -> (u64, usize) {
    let mut val: u64 = 0;
    let mut shift = 0u32;
    loop {
        let byte = data[pos];
        pos += 1;
        val |= ((byte & 0x7F) as u64) << shift;
        if byte & 0x80 == 0 {
            break;
        }
        shift += 7;
    }
    (val, pos)
}

/// Iterator over neighbors of a node, decoding varint deltas on the fly.
pub struct NeighborIter<'a> {
    data: &'a [u8],
    pos: usize,
    prev: u64,
    remaining: u32,
    started: bool,
}

impl<'a> NeighborIter<'a> {
    fn new(data: &'a [u8], start: usize, degree: u32) -> Self {
        NeighborIter {
            data,
            pos: start,
            prev: 0,
            remaining: degree,
            started: false,
        }
    }
}

impl<'a> Iterator for NeighborIter<'a> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let (val, new_pos) = decode_varint(self.data, self.pos);
        self.pos = new_pos;
        if !self.started {
            self.started = true;
            self.prev = val;
        } else {
            self.prev += val;
        }
        Some(self.prev as usize)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let r = self.remaining as usize;
        (r, Some(r))
    }
}

impl<'a> ExactSizeIterator for NeighborIter<'a> {}

/// Delta-compressed CSR graph.
///
/// Stores neighbor indices as varint-encoded deltas. Neighbors must be sorted
/// ascending within each row. First neighbor is stored as absolute index;
/// subsequent neighbors as delta from previous.
#[pyclass]
pub struct CompressedCsr {
    /// Byte offset into `data` for each node (length N+1).
    pub byte_offsets: Vec<u64>,
    /// Varint-encoded delta data (in-memory or memory-mapped).
    pub data: GraphData,
    /// Degree of each node (length N).
    pub degrees: Vec<u32>,
    /// Number of nodes.
    pub n_nodes: usize,
    /// Total directed edge count (sum of degrees).
    pub n_edges: usize,
    /// Component ID per node (length N), computed at construction time.
    pub comp_id: Vec<u32>,
    /// Size of each component.
    pub comp_sizes: Vec<usize>,
    /// Inverse Hilbert permutation: inv[hilbert_idx] = row_major_idx.
    /// Present when the graph has been Hilbert-reordered.
    pub inv_permutation: Option<Vec<u32>>,
    /// Time spent on Hilbert reordering (seconds). Set by lib.rs after reorder.
    pub hilbert_time: f64,
}

impl CompressedCsr {
    /// Compute connected components using Union-Find with path halving and
    /// union by rank. Returns (comp_id_per_node, comp_sizes).
    fn union_find_components(n_nodes: usize, edges: impl Iterator<Item = (usize, usize)>) -> (Vec<u32>, Vec<usize>) {
        let mut parent: Vec<u32> = (0..n_nodes as u32).collect();
        let mut rank = vec![0u8; n_nodes];

        // Find with path halving
        #[inline]
        fn find(parent: &mut [u32], mut x: u32) -> u32 {
            while parent[x as usize] != x {
                parent[x as usize] = parent[parent[x as usize] as usize]; // path halving
                x = parent[x as usize];
            }
            x
        }

        for (u, v) in edges {
            let ru = find(&mut parent, u as u32);
            let rv = find(&mut parent, v as u32);
            if ru != rv {
                // Union by rank
                match rank[ru as usize].cmp(&rank[rv as usize]) {
                    std::cmp::Ordering::Less => parent[ru as usize] = rv,
                    std::cmp::Ordering::Greater => parent[rv as usize] = ru,
                    std::cmp::Ordering::Equal => {
                        parent[rv as usize] = ru;
                        rank[ru as usize] += 1;
                    }
                }
            }
        }

        // Flatten parents and assign sequential component IDs
        let mut comp_id = vec![u32::MAX; n_nodes];
        let mut comp_sizes = Vec::new();
        let mut next_id = 0u32;

        for i in 0..n_nodes {
            let root = find(&mut parent, i as u32);
            if comp_id[root as usize] == u32::MAX {
                comp_id[root as usize] = next_id;
                comp_sizes.push(0);
                next_id += 1;
            }
            comp_id[i] = comp_id[root as usize];
            comp_sizes[comp_id[i] as usize] += 1;
        }

        (comp_id, comp_sizes)
    }

    /// Compute connected components by BFS over the compressed graph.
    /// Used as fallback when loading old VGACSR01 files.
    pub fn compute_components(&self) -> (Vec<u32>, Vec<usize>) {
        use std::collections::VecDeque;
        let n_total = self.n_nodes;
        let mut comp_id = vec![u32::MAX; n_total];
        let mut comp_sizes = Vec::new();
        let mut current_id = 0u32;
        let mut queue = VecDeque::with_capacity(1024);

        for start in 0..n_total {
            if comp_id[start] != u32::MAX {
                continue;
            }
            let mut size = 0usize;
            queue.push_back(start);
            comp_id[start] = current_id;
            while let Some(node) = queue.pop_front() {
                size += 1;
                for nb in self.neighbors(node) {
                    if nb < n_total && comp_id[nb] == u32::MAX {
                        comp_id[nb] = current_id;
                        queue.push_back(nb);
                    }
                }
            }
            comp_sizes.push(size);
            current_id += 1;
        }

        (comp_id, comp_sizes)
    }

    /// Build from pre-compressed per-node chunks.
    /// Each element is (varint_bytes, degree) for one node, in node order.
    /// If `components` is None, components are computed via BFS over the
    /// compressed data. Pass pre-computed components to avoid that cost.
    pub fn from_compressed_chunks(
        chunks: Vec<(Vec<u8>, u32)>,
        components: Option<(Vec<u32>, Vec<usize>)>,
    ) -> Self {
        let n_nodes = chunks.len();
        let total_bytes: usize = chunks.iter().map(|(b, _)| b.len()).sum();
        let n_edges: usize = chunks.iter().map(|(_, d)| *d as usize).sum();

        let mut byte_offsets = Vec::with_capacity(n_nodes + 1);
        let mut degrees = Vec::with_capacity(n_nodes);
        let mut data = Vec::with_capacity(total_bytes);

        byte_offsets.push(0u64);
        for (bytes, deg) in chunks {
            degrees.push(deg);
            data.extend_from_slice(&bytes);
            byte_offsets.push(data.len() as u64);
        }

        let mut csr = CompressedCsr {
            byte_offsets,
            data: GraphData::InMemory(data),
            degrees,
            n_nodes,
            n_edges,
            comp_id: Vec::new(),
            comp_sizes: Vec::new(),
            inv_permutation: None,
            hilbert_time: 0.0,
        };

        let (comp_id, comp_sizes) = components.unwrap_or_else(|| csr.compute_components());
        csr.comp_id = comp_id;
        csr.comp_sizes = comp_sizes;
        csr
    }

    /// Build a CompressedCsr from per-node sorted neighbor lists.
    ///
    /// Each inner Vec must be sorted ascending. `total_edges` is the sum of
    /// all neighbor list lengths (used for capacity hint).
    /// Connected components are computed via Union-Find over the same neighbor
    /// data — essentially free since we already iterate every edge.
    pub fn from_sorted_neighbor_lists(neighbors: &[Vec<i32>], total_edges: usize) -> Self {
        let n_nodes = neighbors.len();
        let mut byte_offsets = Vec::with_capacity(n_nodes + 1);
        let mut degrees = Vec::with_capacity(n_nodes);
        // Estimate ~1.5 bytes per edge for varint encoding
        let mut data = Vec::with_capacity(total_edges * 3 / 2);

        byte_offsets.push(0u64);

        for nbs in neighbors {
            degrees.push(nbs.len() as u32);
            let mut prev = 0u64;
            for (i, &nb) in nbs.iter().enumerate() {
                let nb = nb as u64;
                if i == 0 {
                    encode_varint(nb, &mut data);
                    prev = nb;
                } else {
                    debug_assert!(
                        nb >= prev,
                        "neighbors must be sorted: {} < {}",
                        nb,
                        prev
                    );
                    encode_varint(nb - prev, &mut data);
                    prev = nb;
                }
            }
            byte_offsets.push(data.len() as u64);
        }

        // Compute components via Union-Find over neighbor lists (no decoding needed).
        // Filter to valid node indices (neighbor lists may reference nodes beyond n_nodes
        // in degenerate test cases, though real graphs are always 0..n_nodes-1).
        let edge_iter = neighbors.iter().enumerate().flat_map(|(u, nbs)| {
            nbs.iter().filter_map(move |&v| {
                let v = v as usize;
                if v < n_nodes { Some((u, v)) } else { None }
            })
        });
        let (comp_id, comp_sizes) = Self::union_find_components(n_nodes, edge_iter);

        CompressedCsr {
            byte_offsets,
            data: GraphData::InMemory(data),
            degrees,
            n_nodes,
            n_edges: total_edges,
            comp_id,
            comp_sizes,
            inv_permutation: None,
            hilbert_time: 0.0,
        }
    }

    /// Iterate over neighbors of `node`, decoding on the fly.
    #[inline]
    pub fn neighbors(&self, node: usize) -> NeighborIter<'_> {
        let start = self.byte_offsets[node] as usize;
        let deg = self.degrees[node];
        NeighborIter::new(self.data.as_slice(), start, deg)
    }

    /// Get degree (number of neighbors) for a node.
    #[inline]
    pub fn degree(&self, node: usize) -> usize {
        self.degrees[node] as usize
    }

    /// Decompress one row into a sorted Vec<i32> (for binary_search in clustering).
    pub fn neighbors_sorted_vec(&self, node: usize) -> Vec<i32> {
        self.neighbors(node).map(|n| n as i32).collect()
    }

    /// Backward-compatible alias: returns references to stored components.
    pub fn find_components(&self) -> (&Vec<u32>, &Vec<usize>) {
        (&self.comp_id, &self.comp_sizes)
    }

    /// Total size in bytes (data + offsets + degrees + components).
    /// For mmap-backed graphs, data size is on disk, not in RSS.
    pub fn memory_bytes_value(&self) -> usize {
        self.data.len()
            + self.byte_offsets.len() * std::mem::size_of::<u64>()
            + self.degrees.len() * std::mem::size_of::<u32>()
            + self.comp_id.len() * std::mem::size_of::<u32>()
            + self.comp_sizes.len() * std::mem::size_of::<usize>()
    }

    /// Save the graph to a binary file.
    ///
    /// Format (VGACSR02):
    /// ```text
    /// [magic: 8 bytes "VGACSR02"]
    /// [n_nodes: u64]
    /// [n_edges: u64]
    /// [data_len: u64]
    /// [byte_offsets: (n_nodes+1) × u64]
    /// [degrees: n_nodes × u32]
    /// [data: data_len bytes]
    /// [n_components: u64]
    /// [comp_id: n_nodes × u32]
    /// [comp_sizes: n_components × u64]
    /// ```
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let f = File::create(path)?;
        let mut w = BufWriter::new(f);

        // Magic — use VGACSR03 if we have a Hilbert permutation, else VGACSR02
        if self.inv_permutation.is_some() {
            w.write_all(b"VGACSR03")?;
        } else {
            w.write_all(b"VGACSR02")?;
        }

        // Header
        let data_slice = self.data.as_slice();
        w.write_all(&(self.n_nodes as u64).to_le_bytes())?;
        w.write_all(&(self.n_edges as u64).to_le_bytes())?;
        w.write_all(&(data_slice.len() as u64).to_le_bytes())?;

        // byte_offsets: (n_nodes+1) × u64
        for &off in &self.byte_offsets {
            w.write_all(&off.to_le_bytes())?;
        }

        // degrees: n_nodes × u32
        for &deg in &self.degrees {
            w.write_all(&deg.to_le_bytes())?;
        }

        // Compressed varint data
        w.write_all(data_slice)?;

        // Component data (new in VGACSR02)
        let n_components = self.comp_sizes.len() as u64;
        w.write_all(&n_components.to_le_bytes())?;

        for &cid in &self.comp_id {
            w.write_all(&cid.to_le_bytes())?;
        }

        for &size in &self.comp_sizes {
            w.write_all(&(size as u64).to_le_bytes())?;
        }

        // VGACSR03: write Hilbert permutation
        if let Some(ref inv) = self.inv_permutation {
            w.write_all(&[1u8])?; // has_permutation flag
            for &idx in inv {
                w.write_all(&idx.to_le_bytes())?;
            }
        }

        w.flush()?;
        Ok(())
    }

    /// Load a graph from a binary file, memory-mapping the data section.
    ///
    /// Supports both VGACSR01 (legacy, components computed on load) and
    /// VGACSR02 (components stored in file).
    pub fn load(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;

        // Magic
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        let version = match &magic {
            b"VGACSR01" => 1,
            b"VGACSR02" => 2,
            b"VGACSR03" => 3,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("bad magic: expected VGACSR01/02/03, got {:?}", &magic),
                ));
            }
        };

        // Header
        let mut buf8 = [0u8; 8];
        f.read_exact(&mut buf8)?;
        let n_nodes = u64::from_le_bytes(buf8) as usize;
        f.read_exact(&mut buf8)?;
        let n_edges = u64::from_le_bytes(buf8) as usize;
        f.read_exact(&mut buf8)?;
        let data_len = u64::from_le_bytes(buf8) as usize;

        // byte_offsets: (n_nodes+1) × u64
        let mut byte_offsets = Vec::with_capacity(n_nodes + 1);
        for _ in 0..=n_nodes {
            f.read_exact(&mut buf8)?;
            byte_offsets.push(u64::from_le_bytes(buf8));
        }

        // degrees: n_nodes × u32
        let mut degrees = Vec::with_capacity(n_nodes);
        let mut buf4 = [0u8; 4];
        for _ in 0..n_nodes {
            f.read_exact(&mut buf4)?;
            degrees.push(u32::from_le_bytes(buf4));
        }

        // mmap the data section
        // data starts at: 8 (magic) + 24 (header) + (n_nodes+1)*8 (offsets) + n_nodes*4 (degrees)
        let data_offset = 8 + 24 + (n_nodes + 1) * 8 + n_nodes * 4;
        let data = unsafe {
            MmapOptions::new()
                .offset(data_offset as u64)
                .len(data_len)
                .map(&f)?
        };

        let mut csr = CompressedCsr {
            byte_offsets,
            data: GraphData::Mapped(data),
            degrees,
            n_nodes,
            n_edges,
            comp_id: Vec::new(),
            comp_sizes: Vec::new(),
            inv_permutation: None,
            hilbert_time: 0.0,
        };

        if version >= 2 {
            // Read component data appended after the varint data.
            // We need to seek past the mmap'd region to read from the file.
            use std::io::Seek;
            let comp_offset = data_offset + data_len;
            f.seek(std::io::SeekFrom::Start(comp_offset as u64))?;

            f.read_exact(&mut buf8)?;
            let n_components = u64::from_le_bytes(buf8) as usize;

            let mut comp_id = Vec::with_capacity(n_nodes);
            for _ in 0..n_nodes {
                f.read_exact(&mut buf4)?;
                comp_id.push(u32::from_le_bytes(buf4));
            }

            let mut comp_sizes = Vec::with_capacity(n_components);
            for _ in 0..n_components {
                f.read_exact(&mut buf8)?;
                comp_sizes.push(u64::from_le_bytes(buf8) as usize);
            }

            csr.comp_id = comp_id;
            csr.comp_sizes = comp_sizes;
        } else {
            // VGACSR01: compute components on load (backward compat)
            eprintln!("    [compressed_csr] VGACSR01 file — computing components on load...");
            let (comp_id, comp_sizes) = csr.compute_components();
            csr.comp_id = comp_id;
            csr.comp_sizes = comp_sizes;
        }

        // VGACSR03: read Hilbert permutation if present
        if version >= 3 {
            // File position is already past component data
            let mut has_perm = [0u8; 1];
            if f.read_exact(&mut has_perm).is_ok() && has_perm[0] == 1 {
                let mut inv_perm = Vec::with_capacity(n_nodes);
                for _ in 0..n_nodes {
                    f.read_exact(&mut buf4)?;
                    inv_perm.push(u32::from_le_bytes(buf4));
                }
                csr.inv_permutation = Some(inv_perm);
            }
        }

        Ok(csr)
    }
}

#[pymethods]
impl CompressedCsr {
    /// Number of nodes in the graph.
    #[getter]
    fn node_count(&self) -> usize {
        self.n_nodes
    }

    /// Total number of directed edges (sum of degrees).
    #[getter]
    fn edge_count(&self) -> usize {
        self.n_edges
    }

    /// Approximate memory usage in bytes.
    #[getter]
    fn memory_bytes(&self) -> usize {
        self.memory_bytes_value()
    }

    /// Time spent on Hilbert reordering (seconds), 0.0 if not reordered.
    #[getter]
    fn hilbert_time(&self) -> f64 {
        self.hilbert_time
    }

    /// Component ID per node (u32 array, length = n_nodes).
    #[getter]
    fn comp_id_array<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<u32>> {
        numpy::PyArray1::from_slice_bound(py, &self.comp_id)
    }

    /// Sorted neighbour list of one node (i32 array). Diagnostic accessor.
    fn neighbor_list<'py>(&self, py: Python<'py>, node: usize) -> PyResult<Bound<'py, numpy::PyArray1<i32>>> {
        if node >= self.n_nodes {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "node {} out of range (n_nodes = {})", node, self.n_nodes
            )));
        }
        Ok(numpy::PyArray1::from_vec_bound(py, self.neighbors_sorted_vec(node)))
    }

    /// Save the graph to a binary file.
    fn save_graph(&self, path: &str) -> PyResult<()> {
        self.save(Path::new(path))
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    /// Load a graph from a binary file.
    #[staticmethod]
    fn load_graph(path: &str) -> PyResult<Self> {
        Self::load(Path::new(path))
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
    }

    fn __repr__(&self) -> String {
        let mb = self.memory_bytes_value() as f64 / 1e6;
        let avg_deg = if self.n_nodes > 0 {
            self.n_edges as f64 / self.n_nodes as f64
        } else {
            0.0
        };
        format!(
            "CompressedCsr(nodes={}, edges={}, avg_degree={:.1}, memory={:.1} MB)",
            self.n_nodes, self.n_edges, avg_deg, mb
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_varint_roundtrip() {
        let values: Vec<u64> = vec![0, 1, 127, 128, 255, 256, 16383, 16384, 1_000_000, u32::MAX as u64];
        let mut buf = Vec::new();
        for &v in &values {
            buf.clear();
            encode_varint(v, &mut buf);
            let (decoded, end) = decode_varint(&buf, 0);
            assert_eq!(decoded, v, "roundtrip failed for {}", v);
            assert_eq!(end, buf.len());
        }
    }

    #[test]
    fn test_varint_sizes() {
        let mut buf = Vec::new();

        // 0-127 should be 1 byte
        buf.clear();
        encode_varint(127, &mut buf);
        assert_eq!(buf.len(), 1);

        // 128 should be 2 bytes
        buf.clear();
        encode_varint(128, &mut buf);
        assert_eq!(buf.len(), 2);

        // 16383 should be 2 bytes
        buf.clear();
        encode_varint(16383, &mut buf);
        assert_eq!(buf.len(), 2);

        // 16384 should be 3 bytes
        buf.clear();
        encode_varint(16384, &mut buf);
        assert_eq!(buf.len(), 3);
    }

    #[test]
    fn test_triangle_compressed() {
        // Triangle: 0-1, 0-2, 1-2 (sorted neighbor lists)
        let neighbors = vec![
            vec![1i32, 2],  // node 0
            vec![0i32, 2],  // node 1
            vec![0i32, 1],  // node 2
        ];
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);

        assert_eq!(csr.n_nodes, 3);
        assert_eq!(csr.n_edges, 6);

        // Check neighbors
        let n0: Vec<usize> = csr.neighbors(0).collect();
        assert_eq!(n0, vec![1, 2]);

        let n1: Vec<usize> = csr.neighbors(1).collect();
        assert_eq!(n1, vec![0, 2]);

        let n2: Vec<usize> = csr.neighbors(2).collect();
        assert_eq!(n2, vec![0, 1]);

        // Check degrees
        assert_eq!(csr.degree(0), 2);
        assert_eq!(csr.degree(1), 2);
        assert_eq!(csr.degree(2), 2);
    }

    #[test]
    fn test_line_graph_compressed() {
        // Line: 0-1-2-3
        let neighbors = vec![
            vec![1i32],        // node 0
            vec![0i32, 2],     // node 1
            vec![1i32, 3],     // node 2
            vec![2i32],        // node 3
        ];
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);

        assert_eq!(csr.n_nodes, 4);
        assert_eq!(csr.n_edges, 6);
        assert_eq!(csr.degree(0), 1);
        assert_eq!(csr.degree(1), 2);
        assert_eq!(csr.degree(2), 2);
        assert_eq!(csr.degree(3), 1);

        let n1: Vec<usize> = csr.neighbors(1).collect();
        assert_eq!(n1, vec![0, 2]);
    }

    #[test]
    fn test_neighbors_sorted_vec() {
        let neighbors = vec![
            vec![1i32, 2, 5, 10],
            vec![0i32],
        ];
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 5);
        let v = csr.neighbors_sorted_vec(0);
        assert_eq!(v, vec![1i32, 2, 5, 10]);
    }

    #[test]
    fn test_empty_node() {
        // Node 1 has no neighbors (isolated)
        let neighbors = vec![
            vec![2i32],
            vec![],
            vec![0i32],
        ];
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 2);

        assert_eq!(csr.degree(1), 0);
        let n1: Vec<usize> = csr.neighbors(1).collect();
        assert!(n1.is_empty());
    }

    #[test]
    fn test_exact_size_iterator() {
        let neighbors = vec![
            vec![1i32, 2, 3],
        ];
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 3);
        let iter = csr.neighbors(0);
        assert_eq!(iter.len(), 3);
    }

    #[test]
    fn test_compression_ratio() {
        // Simulate a regular grid row: neighbors at indices 100, 101, 200, 201, 300
        // Deltas: 100, 1, 99, 1, 99 — all fit in 1-2 bytes
        let neighbors = vec![
            vec![100i32, 101, 200, 201, 300],
        ];
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 5);

        // Uncompressed would be 5 * 4 = 20 bytes (i32)
        // Compressed should be much less
        let compressed_bytes = csr.data.as_slice().len();
        assert!(
            compressed_bytes < 20,
            "Expected compression, got {} bytes vs 20 uncompressed",
            compressed_bytes
        );
    }

    #[test]
    fn test_save_load_roundtrip() {
        let neighbors = vec![
            vec![1i32, 2, 5, 10],
            vec![0i32, 3],
            vec![0i32, 4, 7, 8, 9],
            vec![],
            vec![100i32, 101, 200, 201, 300],
        ];
        let total_edges: usize = neighbors.iter().map(|v| v.len()).sum();
        let original = CompressedCsr::from_sorted_neighbor_lists(&neighbors, total_edges);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test_graph.bin");

        original.save(&path).unwrap();
        let loaded = CompressedCsr::load(&path).unwrap();

        assert_eq!(original.n_nodes, loaded.n_nodes);
        assert_eq!(original.n_edges, loaded.n_edges);
        assert_eq!(original.byte_offsets, loaded.byte_offsets);
        assert_eq!(original.degrees, loaded.degrees);
        assert_eq!(original.data.as_slice(), loaded.data.as_slice());

        // Verify decoded neighbors match
        for node in 0..neighbors.len() {
            let a: Vec<usize> = original.neighbors(node).collect();
            let b: Vec<usize> = loaded.neighbors(node).collect();
            assert_eq!(a, b, "Mismatch at node {}", node);
        }

        // Verify component data survives roundtrip
        assert_eq!(original.comp_id, loaded.comp_id);
        assert_eq!(original.comp_sizes, loaded.comp_sizes);
    }

    #[test]
    fn test_from_compressed_chunks_matches_from_sorted() {
        // Multi-node graph with varying degrees
        let neighbors = vec![
            vec![1i32, 2, 5, 10],
            vec![0i32, 3],
            vec![0i32, 4, 7, 8, 9],
            vec![],
            vec![100i32, 101, 200, 201, 300],
        ];
        let total_edges: usize = neighbors.iter().map(|v| v.len()).sum();
        let csr_sorted = CompressedCsr::from_sorted_neighbor_lists(&neighbors, total_edges);

        // Build via encode_neighbor_list + from_compressed_chunks
        let chunks: Vec<(Vec<u8>, u32)> = neighbors
            .iter()
            .map(|nbs| {
                let mut nbs = nbs.clone();
                encode_neighbor_list(&mut nbs)
            })
            .collect();
        let csr_chunks = CompressedCsr::from_compressed_chunks(chunks, None);

        assert_eq!(csr_sorted.n_nodes, csr_chunks.n_nodes);
        assert_eq!(csr_sorted.n_edges, csr_chunks.n_edges);
        assert_eq!(csr_sorted.data.as_slice(), csr_chunks.data.as_slice());
        assert_eq!(csr_sorted.byte_offsets, csr_chunks.byte_offsets);
        assert_eq!(csr_sorted.degrees, csr_chunks.degrees);

        // Verify decoded neighbors match
        for node in 0..neighbors.len() {
            let a: Vec<usize> = csr_sorted.neighbors(node).collect();
            let b: Vec<usize> = csr_chunks.neighbors(node).collect();
            assert_eq!(a, b, "Mismatch at node {}", node);
        }

        // Verify components match
        assert_eq!(csr_sorted.comp_id, csr_chunks.comp_id);
        assert_eq!(csr_sorted.comp_sizes, csr_chunks.comp_sizes);
    }

    #[test]
    fn test_union_find_components() {
        // Two disconnected components: {0,1} and {2,3}
        let neighbors = vec![
            vec![1i32],
            vec![0i32],
            vec![3i32],
            vec![2i32],
        ];
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 4);

        assert_eq!(csr.comp_id[0], csr.comp_id[1]);
        assert_eq!(csr.comp_id[2], csr.comp_id[3]);
        assert_ne!(csr.comp_id[0], csr.comp_id[2]);
        assert_eq!(csr.comp_sizes.len(), 2);
        assert_eq!(csr.comp_sizes[0], 2);
        assert_eq!(csr.comp_sizes[1], 2);
    }

    #[test]
    fn test_components_with_isolated_node() {
        // Node 1 is isolated: {0,2} and {1}
        let neighbors = vec![
            vec![2i32],
            vec![],
            vec![0i32],
        ];
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 2);

        assert_eq!(csr.comp_id[0], csr.comp_id[2]);
        assert_ne!(csr.comp_id[0], csr.comp_id[1]);
        assert_eq!(csr.comp_sizes.len(), 2);
        // Sizes: component containing {0,2} has size 2, {1} has size 1
        let comp_0_size = csr.comp_sizes[csr.comp_id[0] as usize];
        let comp_1_size = csr.comp_sizes[csr.comp_id[1] as usize];
        assert_eq!(comp_0_size, 2);
        assert_eq!(comp_1_size, 1);
    }

    #[test]
    fn test_single_component() {
        // Triangle: all connected
        let neighbors = vec![
            vec![1i32, 2],
            vec![0i32, 2],
            vec![0i32, 1],
        ];
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);

        assert_eq!(csr.comp_sizes.len(), 1);
        assert_eq!(csr.comp_sizes[0], 3);
        assert_eq!(csr.comp_id[0], csr.comp_id[1]);
        assert_eq!(csr.comp_id[1], csr.comp_id[2]);
    }

    #[test]
    fn test_components_populated_at_construction() {
        // Verify comp_id and comp_sizes are filled immediately —
        // not empty, not deferred. This is the whole point: no post-hoc BFS.
        let neighbors = vec![
            vec![1i32],
            vec![0i32],
            vec![3i32],
            vec![2i32],
        ];
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 4);

        assert_eq!(csr.comp_id.len(), 4, "comp_id should have one entry per node");
        assert!(!csr.comp_sizes.is_empty(), "comp_sizes should be non-empty");
        // Every ID should be a valid index into comp_sizes
        for &id in &csr.comp_id {
            assert!(
                (id as usize) < csr.comp_sizes.len(),
                "comp_id {} out of range for {} components",
                id, csr.comp_sizes.len()
            );
        }
        // Sizes should sum to n_nodes
        let total: usize = csr.comp_sizes.iter().sum();
        assert_eq!(total, csr.n_nodes, "component sizes must sum to n_nodes");
    }

    #[test]
    fn test_union_find_matches_bfs() {
        // Build a graph, get Union-Find components from construction,
        // then verify they match the BFS fallback (compute_components).
        // 3 components: {0,1,2} triangle, {3,4} edge, {5} isolated
        let neighbors = vec![
            vec![1i32, 2],
            vec![0i32, 2],
            vec![0i32, 1],
            vec![4i32],
            vec![3i32],
            vec![],
        ];
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 10);

        let (bfs_id, bfs_sizes) = csr.compute_components();

        // Both should find exactly 3 components
        assert_eq!(csr.comp_sizes.len(), 3);
        assert_eq!(bfs_sizes.len(), 3);

        // Same groupings: nodes in the same UF component must also be in the
        // same BFS component, and vice versa
        for i in 0..6 {
            for j in (i + 1)..6 {
                assert_eq!(
                    csr.comp_id[i] == csr.comp_id[j],
                    bfs_id[i] == bfs_id[j],
                    "UF and BFS disagree on whether nodes {} and {} share a component",
                    i, j
                );
            }
        }

        // Same sizes (sorted, since component numbering may differ)
        let mut uf_sorted: Vec<usize> = csr.comp_sizes.clone();
        let mut bfs_sorted: Vec<usize> = bfs_sizes.clone();
        uf_sorted.sort_unstable();
        bfs_sorted.sort_unstable();
        assert_eq!(uf_sorted, bfs_sorted);
    }

    #[test]
    fn test_union_find_matches_bfs_random_graph() {
        // Larger random graph: 200 nodes, ~15% edge probability → multiple components
        let n = 200usize;
        let mut rng = 98765u64;
        let mut neighbors: Vec<Vec<i32>> = vec![Vec::new(); n];
        let mut total_edges = 0usize;

        for i in 0..n {
            for j in (i + 1)..n {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                if (rng >> 33) % 100 < 15 {
                    neighbors[i].push(j as i32);
                    neighbors[j].push(i as i32);
                    total_edges += 2;
                }
            }
        }
        for nbs in &mut neighbors {
            nbs.sort_unstable();
        }

        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, total_edges);
        let (bfs_id, bfs_sizes) = csr.compute_components();

        // Same number of components
        assert_eq!(csr.comp_sizes.len(), bfs_sizes.len());

        // Same groupings
        for i in 0..n {
            for j in (i + 1)..n {
                assert_eq!(
                    csr.comp_id[i] == csr.comp_id[j],
                    bfs_id[i] == bfs_id[j],
                    "Disagreement on nodes {}, {} (UF comp {}/{}, BFS comp {}/{})",
                    i, j, csr.comp_id[i], csr.comp_id[j], bfs_id[i], bfs_id[j]
                );
            }
        }
    }

    #[test]
    fn test_all_isolated_nodes() {
        // Every node is its own component
        let neighbors: Vec<Vec<i32>> = vec![vec![]; 5];
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 0);

        assert_eq!(csr.comp_sizes.len(), 5);
        for &size in &csr.comp_sizes {
            assert_eq!(size, 1);
        }
        // All IDs distinct
        let mut ids: Vec<u32> = csr.comp_id.clone();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 5);
    }

    #[test]
    fn test_chain_components() {
        // Long chain: 0-1-2-...-49, exercises Union-Find path compression
        let n = 50;
        let mut neighbors: Vec<Vec<i32>> = vec![Vec::new(); n];
        for i in 0..(n - 1) {
            neighbors[i].push((i + 1) as i32);
            neighbors[i + 1].push(i as i32);
        }
        let total_edges = (n - 1) * 2;
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, total_edges);

        assert_eq!(csr.comp_sizes.len(), 1, "chain should be a single component");
        assert_eq!(csr.comp_sizes[0], n);
        // All nodes share the same component ID
        let id = csr.comp_id[0];
        for i in 1..n {
            assert_eq!(csr.comp_id[i], id);
        }
    }

    #[test]
    fn test_save_load_roundtrip_multi_component() {
        // Multiple components: {0,1,2} triangle, {3,4} edge, {5} isolated
        let neighbors = vec![
            vec![1i32, 2],
            vec![0i32, 2],
            vec![0i32, 1],
            vec![4i32],
            vec![3i32],
            vec![],
        ];
        let original = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 10);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi_comp.bin");

        original.save(&path).unwrap();
        let loaded = CompressedCsr::load(&path).unwrap();

        assert_eq!(original.comp_id, loaded.comp_id);
        assert_eq!(original.comp_sizes, loaded.comp_sizes);

        // Verify the semantics survived, not just the bytes
        assert_eq!(loaded.comp_sizes.len(), 3);
        assert_eq!(loaded.comp_id[0], loaded.comp_id[1]);
        assert_eq!(loaded.comp_id[0], loaded.comp_id[2]);
        assert_eq!(loaded.comp_id[3], loaded.comp_id[4]);
        assert_ne!(loaded.comp_id[0], loaded.comp_id[3]);
        assert_ne!(loaded.comp_id[0], loaded.comp_id[5]);
        assert_ne!(loaded.comp_id[3], loaded.comp_id[5]);
    }

    #[test]
    fn test_load_v1_computes_components_on_load() {
        // Simulate a VGACSR01 file by writing the old format manually,
        // then verify load() falls back to computing components.
        let neighbors = vec![
            vec![1i32],
            vec![0i32],
            vec![3i32],
            vec![2i32],
        ];
        let csr = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 4);

        // Write VGACSR01 format (no component data)
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v1_graph.bin");
        {
            let f = File::create(&path).unwrap();
            let mut w = BufWriter::new(f);
            w.write_all(b"VGACSR01").unwrap();
            let data_slice = csr.data.as_slice();
            w.write_all(&(csr.n_nodes as u64).to_le_bytes()).unwrap();
            w.write_all(&(csr.n_edges as u64).to_le_bytes()).unwrap();
            w.write_all(&(data_slice.len() as u64).to_le_bytes()).unwrap();
            for &off in &csr.byte_offsets {
                w.write_all(&off.to_le_bytes()).unwrap();
            }
            for &deg in &csr.degrees {
                w.write_all(&deg.to_le_bytes()).unwrap();
            }
            w.write_all(data_slice).unwrap();
            w.flush().unwrap();
        }

        let loaded = CompressedCsr::load(&path).unwrap();

        // Components should have been computed from the graph structure
        assert_eq!(loaded.comp_id.len(), 4);
        assert_eq!(loaded.comp_sizes.len(), 2);
        assert_eq!(loaded.comp_id[0], loaded.comp_id[1]);
        assert_eq!(loaded.comp_id[2], loaded.comp_id[3]);
        assert_ne!(loaded.comp_id[0], loaded.comp_id[2]);
    }

    #[test]
    fn test_from_compressed_chunks_with_precomputed_components() {
        // Verify the Some(...) path: pass pre-computed components directly
        let neighbors = vec![
            vec![1i32, 2],
            vec![0i32, 2],
            vec![0i32, 1],
            vec![],
        ];
        let chunks: Vec<(Vec<u8>, u32)> = neighbors
            .iter()
            .map(|nbs| {
                let mut nbs = nbs.clone();
                encode_neighbor_list(&mut nbs)
            })
            .collect();

        let comp_id = vec![0u32, 0, 0, 1];
        let comp_sizes = vec![3usize, 1];

        let csr = CompressedCsr::from_compressed_chunks(
            chunks,
            Some((comp_id.clone(), comp_sizes.clone())),
        );

        // Should use our supplied components verbatim, not recompute
        assert_eq!(csr.comp_id, comp_id);
        assert_eq!(csr.comp_sizes, comp_sizes);
    }

    #[test]
    fn test_component_sizes_sum_invariant() {
        // For any graph, component sizes must sum to n_nodes.
        // Test across several topologies.
        let graphs: Vec<(&str, Vec<Vec<i32>>)> = vec![
            ("empty", vec![vec![]; 10]),
            ("single_edge", vec![vec![1], vec![0]]),
            ("triangle", vec![vec![1, 2], vec![0, 2], vec![0, 1]]),
            ("two_triangles", vec![
                vec![1, 2], vec![0, 2], vec![0, 1],  // {0,1,2}
                vec![4, 5], vec![3, 5], vec![3, 4],  // {3,4,5}
            ]),
        ];

        for (name, neighbors) in &graphs {
            let total_edges: usize = neighbors.iter().map(|v| v.len()).sum();
            let csr = CompressedCsr::from_sorted_neighbor_lists(neighbors, total_edges);

            let sum: usize = csr.comp_sizes.iter().sum();
            assert_eq!(
                sum, csr.n_nodes,
                "{}: component sizes sum to {} but n_nodes={}",
                name, sum, csr.n_nodes
            );
            assert_eq!(
                csr.comp_id.len(), csr.n_nodes,
                "{}: comp_id length mismatch", name
            );
        }
    }
}
