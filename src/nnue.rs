//! Neural evaluation: (768 mirrored by king side -> hidden)x2 -> 1x8, SCReLU, integer inference.
//! Input weights are stored in 8 bits to keep the program small and widened at startup.

use crate::board::Board;
use crate::types::*;
use std::sync::LazyLock;

/// Hidden layer width, derived from the network file so any trained width can be dropped in.
pub const HIDDEN: usize = include_bytes!("../nets/butterloop.nnue").len() / (768 + 2 + 4 * BUCKETS);
const BUCKETS: usize = 8;
const SCALE: i32 = 400;
const QA: i32 = 255;
const QB: i32 = 64;

/// The network file. Fields are in file order.
#[repr(C, align(64))]
struct Stored {
    feature_weights: [[i8; HIDDEN]; 768],
    feature_bias: [i16; HIDDEN],
    output_weights: [[i16; HIDDEN * 2]; BUCKETS],
    output_bias: [i16; BUCKETS],
}

// SAFETY: every bit pattern is a valid integer, and `transmute` rejects a size mismatch at compile time.
static STORED: Stored = unsafe { std::mem::transmute(*include_bytes!("../nets/butterloop.nnue")) };

#[repr(C, align(64))]
struct Weights([i16; HIDDEN]);

/// Input weights widened to 16 bits, shared by all threads.
static WEIGHTS: LazyLock<Vec<Weights>> =
    LazyLock::new(|| STORED.feature_weights.iter().map(|row| Weights(row.map(i16::from))).collect());

/// Hidden layer values seen from one side.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Accumulator([i16; HIDDEN]);

/// Piece changes made by one move: at most two removed and two added
/// (castling), or two removed and one added (captures).
#[derive(Clone, Copy, Default)]
struct Delta {
    added: [(u8, Square); 2],
    removed: [(u8, Square); 2],
    added_len: u8,
    removed_len: u8,
}

/// The board is mirrored so each side's king is always on files a-d.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct View {
    mirrored: bool,
}

impl View {
    #[inline(always)]
    fn of(board: &Board, perspective: usize) -> View {
        View { mirrored: board.king(perspective) % 8 > 3 }
    }

    #[inline(always)]
    fn weights(self, net: &[Weights], perspective: usize, piece: u8, square: Square) -> &[i16; HIDDEN] {
        let (color, kind) = (piece as usize / 6, piece as usize % 6);
        let square = square as usize ^ (56 * perspective) ^ if self.mirrored { 7 } else { 0 };
        &net[(color ^ perspective) * 384 + kind * 64 + square].0
    }
}

#[derive(Clone)]
struct Layer {
    values: [Accumulator; 2],
    views: [View; 2],
    delta: Delta,
    ready: [bool; 2],
}

/// Last accumulator built for a view, so returning to it only needs the differences.
#[derive(Clone)]
struct Cached {
    values: Accumulator,
    pieces: [[Bitboard; 6]; 2],
}

/// Accumulators along the current line, brought up to date only when evaluated.
pub struct Evaluator {
    layers: Vec<Layer>,
    top: usize,
    cache: Vec<Cached>,
    net: &'static [Weights],
}

impl Evaluator {
    pub fn new(max_depth: usize) -> Evaluator {
        let blank = Layer {
            values: [Accumulator([0; HIDDEN]); 2],
            views: [View::default(); 2],
            delta: Delta::default(),
            ready: [false; 2],
        };
        let empty = Cached { values: Accumulator(STORED.feature_bias), pieces: [[0; 6]; 2] };
        Evaluator { layers: vec![blank; max_depth], top: 0, cache: vec![empty; 4], net: &WEIGHTS }
    }

    pub fn reset(&mut self, board: &Board) {
        self.top = 0;
        for perspective in [WHITE, BLACK] {
            self.layers[0].views[perspective] = View::of(board, perspective);
            self.rebuild(board, perspective);
        }
    }

    /// Records the difference between two positions one move apart.
    #[inline]
    pub fn push(&mut self, before: &Board, after: &Board) {
        self.top += 1;
        let mut delta = Delta::default();
        let changed = (before.colors[0] ^ after.colors[0]) | (before.colors[1] ^ after.colors[1]);
        for square in Squares(changed) {
            let (old, new) = (before.mailbox[square as usize], after.mailbox[square as usize]);
            if old != NO_PIECE {
                delta.removed[delta.removed_len as usize] = (old, square);
                delta.removed_len += 1;
            }
            if new != NO_PIECE {
                delta.added[delta.added_len as usize] = (new, square);
                delta.added_len += 1;
            }
        }
        let layer = &mut self.layers[self.top];
        layer.delta = delta;
        layer.ready = [false; 2];
        layer.views = [View::of(after, WHITE), View::of(after, BLACK)];
    }

    #[inline]
    pub fn pop(&mut self) {
        self.top -= 1;
    }

    /// Computes the top accumulator from the cache instead of from its parent.
    fn rebuild(&mut self, board: &Board, perspective: usize) {
        let net = self.net;
        let layer = &mut self.layers[self.top];
        let view = layer.views[perspective];
        let slot = view.mirrored as usize * 2 + perspective;
        let cached = &mut self.cache[slot];
        for color in [WHITE, BLACK] {
            for kind in PAWN..=KING {
                let (old, new) = (cached.pieces[color][kind], board.of(color, kind));
                let piece = (color * 6 + kind) as u8;
                for square in Squares(new & !old) {
                    let w = view.weights(net, perspective, piece, square);
                    cached.values.0.iter_mut().zip(w).for_each(|(v, w)| *v += w);
                }
                for square in Squares(old & !new) {
                    let w = view.weights(net, perspective, piece, square);
                    cached.values.0.iter_mut().zip(w).for_each(|(v, w)| *v -= w);
                }
                cached.pieces[color][kind] = new;
            }
        }
        layer.values[perspective] = cached.values;
        layer.ready[perspective] = true;
    }

    fn refresh(&mut self, board: &Board, perspective: usize) {
        let mut first = self.top;
        while !self.layers[first].ready[perspective] {
            // Layer 0 is always ready, so `first` stays above zero here.
            if self.layers[first].views[perspective] != self.layers[first - 1].views[perspective] {
                return self.rebuild(board, perspective);
            }
            first -= 1;
        }
        for i in first..self.top {
            let (done, rest) = self.layers.split_at_mut(i + 1);
            update(self.net, &done[i].values[perspective], &mut rest[0], perspective);
        }
    }

    /// Centipawn-like score from the side to move's point of view.
    pub fn evaluate(&mut self, board: &Board) -> i32 {
        self.refresh(board, WHITE);
        self.refresh(board, BLACK);
        let bucket = (board.occupied().count_ones() as usize - 2) / 4;
        let values = &self.layers[self.top].values;
        let (own, other) = STORED.output_weights[bucket].split_at(HIDDEN);
        let sum = activate(&values[board.side].0, own.try_into().expect("half of the weights"))
            + activate(&values[board.side ^ 1].0, other.try_into().expect("half of the weights"));
        (sum / QA + STORED.output_bias[bucket] as i32) * SCALE / (QA * QB)
    }
}

fn update(net: &[Weights], from: &Accumulator, to: &mut Layer, perspective: usize) {
    let d = to.delta;
    let view = to.views[perspective];
    let w = |(piece, square): (u8, Square)| view.weights(net, perspective, piece, square);
    let (src, dst) = (&from.0, &mut to.values[perspective].0);
    match (d.added_len, d.removed_len) {
        (1, 1) => {
            let (a, r) = (w(d.added[0]), w(d.removed[0]));
            for i in 0..HIDDEN {
                dst[i] = src[i] + a[i] - r[i];
            }
        }
        (1, 2) => {
            let (a, r, s) = (w(d.added[0]), w(d.removed[0]), w(d.removed[1]));
            for i in 0..HIDDEN {
                dst[i] = src[i] + a[i] - r[i] - s[i];
            }
        }
        (2, 2) => {
            let (a, b, r, s) = (w(d.added[0]), w(d.added[1]), w(d.removed[0]), w(d.removed[1]));
            for i in 0..HIDDEN {
                dst[i] = src[i] + a[i] + b[i] - r[i] - s[i];
            }
        }
        _ => *dst = *src, // null move
    }
    to.ready[perspective] = true;
}

/// Sum of clamp(v, 0, 255)^2 * w.
#[cfg(target_feature = "avx2")]
#[inline]
fn activate(values: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 is enabled at compile time and every load stays inside the arrays.
    unsafe {
        let (zero, max) = (_mm256_setzero_si256(), _mm256_set1_epi16(QA as i16));
        let mut sum = zero;
        for i in (0..HIDDEN).step_by(16) {
            let v = _mm256_loadu_si256(values.as_ptr().add(i).cast());
            let w = _mm256_loadu_si256(weights.as_ptr().add(i).cast());
            let v = _mm256_min_epi16(_mm256_max_epi16(v, zero), max);
            // Training clips |w| to 127, so v * w fits in 16 bits.
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_mullo_epi16(v, w), v));
        }
        let half = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
        let half = _mm_add_epi32(half, _mm_shuffle_epi32::<0b01_00_11_10>(half));
        _mm_cvtsi128_si32(_mm_add_epi32(half, _mm_shuffle_epi32::<0b10_11_00_01>(half)))
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline]
fn activate(values: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i32 {
    activate_scalar(values, weights)
}

#[cfg(any(test, not(target_feature = "avx2")))]
fn activate_scalar(values: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i32 {
    values
        .iter()
        .zip(weights)
        .map(|(&v, &w)| {
            let v = (v as i32).clamp(0, QA);
            v * v * w as i32
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::legal_moves;

    #[test]
    fn output_weights_fit_the_simd_shortcut() {
        assert!(STORED.output_weights.iter().flatten().all(|w| w.abs() <= 127));
    }

    /// Plays pseudo-random games, checking lazy updates and SIMD against a scalar rebuild.
    #[test]
    fn incremental_matches_rebuild() {
        let mut seed = 7u64;
        for _ in 0..60 {
            let mut board = Board::start();
            let mut lazy = Evaluator::new(256);
            lazy.reset(&board);
            for ply in 0..200 {
                let moves = legal_moves(&board);
                if moves.is_empty() {
                    break;
                }
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let next = board.make(moves[(seed >> 33) as usize % moves.len()]);
                lazy.push(&board, &next);
                board = next;
                if ply % 3 == 0 {
                    let mut fresh = Evaluator::new(1);
                    fresh.reset(&board);
                    assert_eq!(lazy.evaluate(&board), fresh.evaluate(&board), "{}", board.to_fen());
                    let (v, w) = (&fresh.layers[0].values[0].0, STORED.output_weights[0][..HIDDEN].try_into().unwrap());
                    assert_eq!(activate(v, w), activate_scalar(v, w));
                }
            }
        }
    }
}
