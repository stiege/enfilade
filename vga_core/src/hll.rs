//! HyperLogLog counters: how many different nodes a node has reached, in a few
//! hundred bytes whatever the answer. A counter is 2^precision registers of 4
//! bits, two to a byte. Joining two counters counts their nodes together, each
//! once, which is what lets HyperBall spread them along the graph.
//!
//! Estimates use the bias corrections of HyperLogLog++ (Heule, Nunkesser and
//! Hall, 2013). The GPU kernels in `kernels/` do the same arithmetic.

use crate::hll_bias::BiasTable;

pub const PRECISIONS: std::ops::RangeInclusive<u8> = 4..=16;

/// Largest rank that fits in 4 bits.
const MAX_RANK: u8 = 15;

pub fn bytes_per_counter(precision: u8) -> usize {
    (1 << precision) / 2
}

/// SplitMix64's mixing function.
fn hash(node: u32) -> u64 {
    let mut x = (node as u64).wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Count a node.
pub fn insert(counter: &mut [u8], node: u32, precision: u8) {
    let hash = hash(node);
    let register = (hash & ((1 << precision) - 1)) as usize;
    // One more than the leading zeros in the part of the hash that didn't pick the register
    let rest = hash >> precision;
    let rank = if rest == 0 { 64 - precision } else { rest.leading_zeros() as u8 - precision + 1 }.min(MAX_RANK);
    let shift = (register % 2) * 4;
    let byte = &mut counter[register / 2];
    if rank > (*byte >> shift) & 0x0F {
        *byte = (*byte & !(0x0F << shift)) | (rank << shift);
    }
}

/// Count everything `other` has counted.
#[inline]
pub fn join(counter: &mut [u8], other: &[u8]) {
    for (byte, &other) in counter.iter_mut().zip(other) {
        *byte = (*byte & 0x0F).max(other & 0x0F) | (*byte & 0xF0).max(other & 0xF0);
    }
}

/// Turns counters of one precision into numbers.
pub struct Estimator {
    registers: f64,
    pub alpha: f64,
    pub bias: BiasTable,
}

impl Estimator {
    pub fn new(precision: u8) -> Self {
        let registers = (1u32 << precision) as f64;
        let alpha = match precision {
            4 => 0.673,
            5 => 0.697,
            6 => 0.709,
            _ => 0.7213 / (1.0 + 1.079 / registers),
        };
        Estimator { registers, alpha, bias: BiasTable::new(precision) }
    }

    pub fn count(&self, counter: &[u8]) -> f64 {
        let (harmonic_sum, zeros) = summarise(counter);
        if zeros > 0 {
            let linear = self.registers * (self.registers / zeros as f64).ln();
            if linear <= self.bias.linear_up_to {
                return linear;
            }
        }
        let raw = self.alpha * self.registers * self.registers / harmonic_sum;
        if raw <= 5.0 * self.registers { raw - self.bias.at(raw) } else { raw }
    }
}

/// The sum of 2^-register, and how many registers are 0.
fn summarise(counter: &[u8]) -> (f64, u32) {
    let mut sum = 0.0;
    let mut zeros = 0;
    for &byte in counter {
        for register in [byte & 0x0F, byte >> 4] {
            sum += 2f64.powi(-(register as i32));
            zeros += (register == 0) as u32;
        }
    }
    (sum, zeros)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counting(nodes: std::ops::Range<u32>, precision: u8) -> Vec<u8> {
        let mut counter = vec![0; bytes_per_counter(precision)];
        nodes.for_each(|node| insert(&mut counter, node, precision));
        counter
    }

    #[test]
    fn counts_are_close_at_every_precision() {
        for precision in PRECISIONS {
            let estimator = Estimator::new(precision);
            let standard_error = 1.04 / ((1u32 << precision) as f64).sqrt();
            for nodes in [1, 100, 5000, 100_000] {
                let error = (estimator.count(&counting(0..nodes, precision)) / nodes as f64 - 1.0).abs();
                assert!(error < 4.0 * standard_error, "{nodes} nodes at p={precision}: {:.1}% off", error * 100.0);
            }
        }
    }

    #[test]
    fn counting_twice_changes_nothing() {
        let once = counting(0..500, 10);
        let mut twice = once.clone();
        (0..500).for_each(|node| insert(&mut twice, node, 10));
        assert_eq!(once, twice);
    }

    #[test]
    fn joining_is_the_same_as_counting_everything() {
        let mut joined = counting(0..600, 10);
        join(&mut joined, &counting(400..1000, 10));
        assert_eq!(joined, counting(0..1000, 10));
    }
}
