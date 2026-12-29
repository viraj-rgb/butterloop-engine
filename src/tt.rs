//! Lock-free shared transposition table. Entries are two words; the key is
//! stored XORed with the data so a torn read simply fails to match.

use crate::types::Move;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    None = 0,
    Upper = 1,
    Lower = 2,
    Exact = 3,
}

#[derive(Clone, Copy)]
pub struct Entry {
    pub best: Move,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: Bound,
    pub pv: bool,
    age: u8,
}

const AGE_MASK: u8 = 31;
const SLOTS: usize = 4;

#[derive(Default)]
struct Slot {
    check: AtomicU64,
    data: AtomicU64,
}

#[derive(Default)]
#[repr(align(64))]
struct Cluster([Slot; SLOTS]);

pub struct Table {
    clusters: Vec<Cluster>,
    age: AtomicU8,
}

fn pack(e: &Entry) -> u64 {
    let flags = e.bound as u8 | (e.pv as u8) << 2 | e.age << 3;
    e.best.0 as u64
        | (e.score as i16 as u16 as u64) << 16
        | (e.eval as i16 as u16 as u64) << 32
        | (e.depth as u8 as u64) << 48
        | (flags as u64) << 56
}

fn unpack(data: u64) -> Entry {
    let flags = (data >> 56) as u8;
    Entry {
        best: Move(data as u16),
        score: (data >> 16) as i16 as i32,
        eval: (data >> 32) as i16 as i32,
        depth: (data >> 48) as u8 as i32,
        bound: [Bound::None, Bound::Upper, Bound::Lower, Bound::Exact][(flags & 3) as usize],
        pv: flags & 4 != 0,
        age: flags >> 3,
    }
}

impl Table {
    pub fn new(megabytes: usize) -> Table {
        let count = (megabytes.max(1) << 20) / std::mem::size_of::<Cluster>();
        let mut clusters = Vec::new();
        clusters.resize_with(count, Cluster::default);
        Table { clusters, age: AtomicU8::new(0) }
    }

    pub fn clear(&self) {
        for slot in self.clusters.iter().flat_map(|c| &c.0) {
            slot.check.store(0, Relaxed);
            slot.data.store(0, Relaxed);
        }
    }

    pub fn new_search(&self) {
        self.age.store((self.age.load(Relaxed) + 1) & AGE_MASK, Relaxed);
    }

    #[inline(always)]
    fn cluster(&self, key: u64) -> &Cluster {
        &self.clusters[((key as u128 * self.clusters.len() as u128) >> 64) as usize]
    }

    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: prefetching a valid reference has no side effects.
        unsafe {
            use std::arch::x86_64::*;
            _mm_prefetch::<_MM_HINT_T0>((self.cluster(key) as *const Cluster).cast());
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    pub fn probe(&self, key: u64) -> Option<Entry> {
        self.cluster(key).0.iter().find_map(|slot| {
            let data = slot.data.load(Relaxed);
            (data != 0 && slot.check.load(Relaxed) ^ data == key).then(|| unpack(data))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn store(&self, key: u64, best: Move, score: i32, eval: i32, depth: i32, bound: Bound, pv: bool) {
        let age = self.age.load(Relaxed);
        let mut target = &self.cluster(key).0[0];
        let mut worst = i32::MAX;
        let mut best = best;
        for slot in &self.cluster(key).0 {
            let data = slot.data.load(Relaxed);
            let old = unpack(data);
            if data != 0 && slot.check.load(Relaxed) ^ data == key {
                // Keep deeper information about the same position unless it is stale.
                if bound != Bound::Exact && old.age == age && depth + 4 < old.depth {
                    return;
                }
                if best == Move::NONE {
                    best = old.best;
                }
                target = slot;
                break;
            }
            let staleness = (age.wrapping_sub(old.age) & AGE_MASK) as i32;
            let worth = if data == 0 { i32::MIN } else { old.depth - 4 * staleness };
            if worth < worst {
                worst = worth;
                target = slot;
            }
        }
        let data = pack(&Entry { best, score, eval, depth: depth.clamp(0, 255), bound, pv, age });
        target.data.store(data, Relaxed);
        target.check.store(key ^ data, Relaxed);
    }

    /// Permille of sampled slots written during the current search.
    pub fn fullness(&self) -> usize {
        let age = self.age.load(Relaxed);
        let used = |s: &&Slot| {
            let data = s.data.load(Relaxed);
            data != 0 && unpack(data).age == age
        };
        self.clusters.iter().take(250).flat_map(|c| &c.0).filter(used).count()
    }
}
