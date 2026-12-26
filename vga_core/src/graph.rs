//! The visibility graph: for each node, the nodes it can see.
//!
//! City graphs have billions of edges, so neighbours are stored as the gaps
//! between sorted node numbers, each in as few bytes as it needs (LEB128), in a
//! memory-mapped temporary file. That's about 2 bytes an edge.

use crate::components::{Components, UnionFind};
use memmap2::Mmap;
use numpy::PyArray1;
use pyo3::prelude::*;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::ops::Range;

const WRITE_BUFFER: usize = 8 * 1024 * 1024;

#[pyclass]
pub struct VisibilityGraph {
    /// Where each node's encoded neighbours start, plus the end of the last.
    pub byte_offsets: Vec<u64>,
    encoded: Encoded,
    /// Number of neighbours of each node.
    pub degrees: Vec<u32>,
    pub components: Components,
}

/// The encoded neighbours. An empty file can't be mapped, hence `Empty`.
enum Encoded {
    Empty,
    Mapped(Mmap),
}

impl VisibilityGraph {
    pub fn n_nodes(&self) -> usize {
        self.degrees.len()
    }

    pub fn degree(&self, node: usize) -> usize {
        self.degrees[node] as usize
    }

    /// The nodes that `node` sees, in ascending order.
    #[inline]
    pub fn neighbors(&self, node: usize) -> Neighbors<'_> {
        Neighbors {
            encoded: self.encoded(),
            position: self.byte_offsets[node] as usize,
            previous: 0,
            remaining: self.degrees[node],
        }
    }

    pub fn encoded(&self) -> &[u8] {
        match &self.encoded {
            Encoded::Empty => &[],
            Encoded::Mapped(file) => file,
        }
    }

    /// Encoded neighbours of a run of nodes.
    pub fn encoded_for(&self, nodes: &Range<usize>) -> &[u8] {
        &self.encoded()[self.byte_offsets[nodes.start] as usize..self.byte_offsets[nodes.end] as usize]
    }

    /// All the nodes, in runs of `size`.
    pub fn batches(&self, size: usize) -> impl Iterator<Item = Range<usize>> {
        let n = self.n_nodes();
        (0..n).step_by(size).map(move |start| start..(start + size).min(n))
    }

    /// Bytes needed to hold any one batch.
    pub fn largest_batch(&self, size: usize) -> usize {
        self.batches(size).map(|nodes| self.encoded_for(&nodes).len()).max().unwrap_or(0)
    }

    #[cfg(test)]
    pub fn from_neighbors(neighbors: &[Vec<i32>]) -> Self {
        let mut builder = GraphBuilder::new(neighbors.len()).unwrap();
        for list in neighbors {
            builder.push(&encode(list), list).unwrap();
        }
        builder.finish().unwrap()
    }
}

#[pymethods]
impl VisibilityGraph {
    #[getter]
    fn node_count(&self) -> usize {
        self.n_nodes()
    }

    /// Number of pairs of nodes that see each other.
    #[getter]
    fn edge_count(&self) -> usize {
        self.degrees.iter().map(|&d| d as usize).sum::<usize>() / 2
    }

    /// Component of each node (uint32).
    #[getter]
    fn component_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice_bound(py, &self.components.of_node)
    }

    fn __repr__(&self) -> String {
        format!("VisibilityGraph({} nodes, {} edges)", self.n_nodes(), self.edge_count())
    }
}

/// Decodes one node's neighbours as it goes.
pub struct Neighbors<'a> {
    encoded: &'a [u8],
    position: usize,
    previous: u64,
    remaining: u32,
}

impl Iterator for Neighbors<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        self.previous += read_varint(self.encoded, &mut self.position);
        Some(self.previous as usize)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining as usize, Some(self.remaining as usize))
    }
}

impl ExactSizeIterator for Neighbors<'_> {}

/// Encode an ascending list of node numbers.
pub fn encode(neighbors: &[i32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(neighbors.len() * 2);
    let mut previous = 0;
    for &node in neighbors {
        debug_assert!(node >= previous, "neighbours must be sorted");
        write_varint((node - previous) as u64, &mut bytes);
        previous = node;
    }
    bytes
}

fn write_varint(mut value: u64, bytes: &mut Vec<u8>) {
    while value >= 0x80 {
        bytes.push(value as u8 | 0x80);
        value >>= 7;
    }
    bytes.push(value as u8);
}

#[inline]
fn read_varint(bytes: &[u8], position: &mut usize) -> u64 {
    let mut value = 0;
    let mut shift = 0;
    loop {
        let byte = bytes[*position];
        *position += 1;
        value |= ((byte & 0x7F) as u64) << shift;
        if byte & 0x80 == 0 {
            return value;
        }
        shift += 7;
    }
}

/// Writes a graph to a temporary file one node at a time, in order.
pub struct GraphBuilder {
    file: BufWriter<File>,
    byte_offsets: Vec<u64>,
    degrees: Vec<u32>,
    connected: UnionFind,
}

impl GraphBuilder {
    pub fn new(n_nodes: usize) -> io::Result<Self> {
        let mut byte_offsets = Vec::with_capacity(n_nodes + 1);
        byte_offsets.push(0);
        Ok(GraphBuilder {
            file: BufWriter::with_capacity(WRITE_BUFFER, tempfile::tempfile()?),
            byte_offsets,
            degrees: Vec::with_capacity(n_nodes),
            connected: UnionFind::new(n_nodes),
        })
    }

    /// Add the next node. `encoded` is `encode(neighbors)`, so that callers can encode in parallel.
    pub fn push(&mut self, encoded: &[u8], neighbors: &[i32]) -> io::Result<()> {
        let node = self.degrees.len() as u32;
        for &neighbor in neighbors {
            self.connected.join(node, neighbor as u32);
        }
        self.degrees.push(neighbors.len() as u32);
        self.byte_offsets.push(self.bytes_written() + encoded.len() as u64);
        self.file.write_all(encoded)
    }

    pub fn bytes_written(&self) -> u64 {
        self.byte_offsets[self.byte_offsets.len() - 1]
    }

    pub fn finish(self) -> io::Result<VisibilityGraph> {
        let empty = self.bytes_written() == 0;
        let file = self.file.into_inner()?;
        // Safety: the file is unlinked and this is its only handle, so nothing else can change it.
        let encoded = if empty { Encoded::Empty } else { Encoded::Mapped(unsafe { Mmap::map(&file) }?) };
        Ok(VisibilityGraph {
            byte_offsets: self.byte_offsets,
            encoded,
            degrees: self.degrees,
            components: self.connected.into_components(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varints_round_trip_in_few_bytes() {
        for (value, size) in [(0, 1), (127, 1), (128, 2), (16_383, 2), (16_384, 3), (u64::MAX, 10)] {
            let mut bytes = Vec::new();
            write_varint(value, &mut bytes);
            assert_eq!(bytes.len(), size, "{value}");
            let mut position = 0;
            assert_eq!(read_varint(&bytes, &mut position), value);
            assert_eq!(position, size);
        }
    }

    #[test]
    fn neighbors_come_back_as_given() {
        let lists = vec![vec![1, 300], vec![0], vec![], vec![4], vec![3]];
        let mut padded = lists.clone();
        padded.resize(301, vec![]);
        padded[300] = vec![0];
        let graph = VisibilityGraph::from_neighbors(&padded);
        for (node, list) in lists.iter().enumerate() {
            let decoded: Vec<i32> = graph.neighbors(node).map(|n| n as i32).collect();
            assert_eq!(&decoded, list);
            assert_eq!(graph.degree(node), list.len());
            assert_eq!(graph.neighbors(node).len(), list.len());
        }
        assert_eq!(graph.edge_count(), 3);
        assert_eq!(graph.components.of_node[..5], [0, 0, 1, 2, 2]);
        assert_eq!(graph.components.of_node[300], 0);
    }

    #[test]
    fn batches_cover_every_node_once() {
        let graph = VisibilityGraph::from_neighbors(&[vec![1], vec![0, 2], vec![1], vec![], vec![]]);
        assert_eq!(graph.batches(2).collect::<Vec<_>>(), [0..2, 2..4, 4..5]);
        let joined: Vec<u8> = graph.batches(2).flat_map(|b| graph.encoded_for(&b).to_vec()).collect();
        assert_eq!(joined, graph.encoded());
        assert_eq!(graph.largest_batch(2), 3);
    }

    #[test]
    fn a_graph_without_edges() {
        let graph = VisibilityGraph::from_neighbors(&[vec![], vec![]]);
        assert_eq!((graph.edge_count(), graph.encoded().len()), (0, 0));
        assert_eq!(graph.components.sizes, [1, 1]);
    }
}
