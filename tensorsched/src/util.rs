//! Deterministic hashing, randomness and collections.
//!
//! Never use `std::collections::HashMap`/`HashSet` (their iteration order
//! is randomized per process, which breaks reproducible runs). Use the
//! aliases here: iteration order is a pure function of insertion history.

use indexmap::{IndexMap, IndexSet};
use rustc_hash::FxBuildHasher;

pub type FxMap<K, V> = std::collections::HashMap<K, V, FxBuildHasher>;
pub type FxSet<K> = std::collections::HashSet<K, FxBuildHasher>;
/// Insertion-ordered, deterministic. Prefer these when you iterate.
pub type OrdMap<K, V> = IndexMap<K, V, FxBuildHasher>;
pub type OrdSet<K> = IndexSet<K, FxBuildHasher>;

pub fn ord_map<K, V>() -> OrdMap<K, V> {
    IndexMap::with_hasher(FxBuildHasher)
}
pub fn ord_set<K>() -> OrdSet<K> {
    IndexSet::with_hasher(FxBuildHasher)
}

#[inline]
pub fn mix64(mut x: u64) -> u64 {
    // splitmix64 finalizer
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// A stable (version-independent) hash of a string.
pub fn hash_str(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    mix64(h)
}

/// Combine hashes (order-sensitive).
pub fn hash_combine(a: u64, b: u64) -> u64 {
    mix64(a ^ mix64(b).rotate_left(17))
}

/// xoshiro256++ seeded through splitmix64. Fast, small, reproducible.
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut x = seed;
        let mut s = [0u64; 4];
        for slot in &mut s {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            *slot = mix64(x);
        }
        Rng { s }
    }

    /// A stream for `(seed, parts...)`. Use distinct `purpose` strings so one
    /// component's draws never perturb another's.
    pub fn seeded(seed: u64, parts: &[u64], purpose: &str) -> Rng {
        let mut h = hash_combine(seed, hash_str(purpose));
        for p in parts {
            h = hash_combine(h, *p);
        }
        Rng::new(h)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0].wrapping_add(self.s[3]).rotate_left(23).wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform in [0, 1).
    #[inline]
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    #[inline]
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }

    /// Uniform in [0, n). Panics if n == 0.
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0, "below(0)");
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }

    pub fn expovariate(&mut self, rate: f64) -> f64 {
        -(1.0 - self.f64()).ln() / rate
    }

    pub fn choice<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }

    /// `k` distinct items (all of them if fewer), in random order.
    pub fn sample<T: Clone>(&mut self, items: &[T], k: usize) -> Vec<T> {
        let mut pool: Vec<T> = items.to_vec();
        let k = k.min(pool.len());
        for i in 0..k {
            let j = i + self.below(pool.len() - i);
            pool.swap(i, j);
        }
        pool.truncate(k);
        pool
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_distinct() {
        let mut a = Rng::seeded(1, &[2], "x");
        let mut b = Rng::seeded(1, &[2], "x");
        let mut c = Rng::seeded(1, &[2], "y");
        assert_eq!(a.next_u64(), b.next_u64());
        assert_ne!(a.next_u64(), c.next_u64());
    }

    #[test]
    fn ranges() {
        let mut r = Rng::new(7);
        for _ in 0..1000 {
            assert!(r.f64() < 1.0);
            assert!(r.below(5) < 5);
        }
        assert_eq!(r.sample(&[1, 2, 3], 10).len(), 3);
    }
}
