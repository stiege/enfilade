//! Connected components: which nodes can reach each other at all.

use std::cmp::Ordering;

/// The component each node is in, and how big each one is. Components are
/// numbered in order of their first node.
#[derive(Debug, PartialEq)]
pub struct Components {
    pub of_node: Vec<u32>,
    pub sizes: Vec<usize>,
}

impl Components {
    /// Number of nodes in the same component as `node`, itself included.
    pub fn size_around(&self, node: usize) -> usize {
        self.sizes[self.of_node[node] as usize]
    }

    /// Id of the biggest component (the last one, if several are as big).
    pub fn largest(&self) -> Option<u32> {
        (0..self.sizes.len()).max_by_key(|&c| self.sizes[c]).map(|c| c as u32)
    }
}

/// Union-find with path halving and union by rank.
pub struct UnionFind {
    parent: Vec<u32>,
    rank: Vec<u8>,
}

impl UnionFind {
    pub fn new(n: usize) -> Self {
        UnionFind { parent: (0..n as u32).collect(), rank: vec![0; n] }
    }

    fn root(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            self.parent[x as usize] = self.parent[self.parent[x as usize] as usize];
            x = self.parent[x as usize];
        }
        x
    }

    pub fn join(&mut self, a: u32, b: u32) {
        let (a, b) = (self.root(a), self.root(b));
        if a == b {
            return;
        }
        match self.rank[a as usize].cmp(&self.rank[b as usize]) {
            Ordering::Less => self.parent[a as usize] = b,
            Ordering::Greater => self.parent[b as usize] = a,
            Ordering::Equal => {
                self.parent[b as usize] = a;
                self.rank[a as usize] += 1;
            }
        }
    }

    pub fn into_components(mut self) -> Components {
        let n = self.parent.len();
        let mut id_of_root = vec![u32::MAX; n];
        let mut sizes = Vec::new();
        let of_node = (0..n as u32)
            .map(|node| {
                let root = self.root(node) as usize;
                if id_of_root[root] == u32::MAX {
                    id_of_root[root] = sizes.len() as u32;
                    sizes.push(0);
                }
                sizes[id_of_root[root] as usize] += 1;
                id_of_root[root]
            })
            .collect();
        Components { of_node, sizes }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn components(n: usize, edges: &[(u32, u32)]) -> Components {
        let mut sets = UnionFind::new(n);
        for &(a, b) in edges {
            sets.join(a, b);
        }
        sets.into_components()
    }

    #[test]
    fn numbered_by_first_node() {
        let c = components(6, &[(5, 1), (2, 3), (3, 4)]);
        assert_eq!(c, Components { of_node: vec![0, 1, 2, 2, 2, 1], sizes: vec![1, 2, 3] });
        assert_eq!(c.largest(), Some(2));
        assert_eq!(c.size_around(5), 2);
    }

    #[test]
    fn a_long_chain_is_one_component() {
        let edges: Vec<_> = (0..999).rev().map(|i| (i, i + 1)).collect();
        assert_eq!(components(1000, &edges).sizes, [1000]);
    }

    #[test]
    fn no_nodes() {
        assert_eq!(components(0, &[]).largest(), None);
    }
}
