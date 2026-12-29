//! Zobrist keys, generated at compile time from a fixed seed.

const fn splitmix(state: u64) -> u64 {
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

const fn keys<const N: usize>(stream: u64) -> [u64; N] {
    let mut out = [0; N];
    let mut i = 0;
    while i < N {
        out[i] = splitmix((stream * 100_000 + i as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15));
        i += 1;
    }
    out
}

/// Indexed by `piece * 64 + square`, piece = color * 6 + type.
pub static PIECES: [u64; 768] = keys(1);
pub static CASTLING: [u64; 16] = keys(2);
pub static EP_FILE: [u64; 8] = keys(3);
pub const SIDE: u64 = keys::<1>(4)[0];
