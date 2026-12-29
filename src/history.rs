//! Statistics learned during search that steer move ordering and evaluation.

use crate::board::Board;
use crate::types::*;

const LIMIT: i32 = 16384;
const CORRECTION_SIZE: usize = 16384;
const CORRECTION_LIMIT: i32 = 1024;
/// Index of a piece landing on a square.
pub type Landing = usize;
pub const LANDINGS: usize = 768;

/// Earlier moves plus the squares the opponent attacks.
pub type Context = ([Option<Landing>; 2], u64);

pub struct History {
    quiet: Vec<i16>,
    capture: Vec<i16>,
    follow: Vec<i16>,
    correction: Vec<i16>,
}

impl Default for History {
    fn default() -> Self {
        History {
            quiet: vec![0; 4 * 2 * 4096],
            capture: vec![0; LANDINGS * 6],
            follow: vec![0; LANDINGS * LANDINGS],
            correction: vec![0; 3 * 2 * CORRECTION_SIZE],
        }
    }
}

#[inline(always)]
pub fn landing(board: &Board, m: Move) -> Landing {
    board.mailbox[m.from() as usize] as usize * 64 + m.to() as usize
}

#[inline(always)]
fn nudge(value: &mut i16, bonus: i32, limit: i32) {
    let old = *value as i32;
    *value = (old + bonus - old * bonus.abs() / limit) as i16;
}

fn quiet_index(board: &Board, m: Move, threats: u64) -> usize {
    let danger = (threats >> m.from() & 1) as usize * 2 + (threats >> m.to() & 1) as usize;
    danger * 8192 + board.side * 4096 + (m.0 as usize & 4095)
}

fn capture_index(board: &Board, m: Move) -> usize {
    landing(board, m) * 6 + board.captured(m).unwrap_or(PAWN)
}

/// Hash of the non-pawn pieces of one color, cheap and good enough for bucketing.
fn piece_key(board: &Board, color: usize) -> u64 {
    let mut key = 0u64;
    for kind in KNIGHT..=KING {
        key = (key ^ board.of(color, kind)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
    key ^ key >> 32
}

impl History {
    #[inline(always)]
    pub fn quiet(&self, board: &Board, m: Move, (previous, threats): Context) -> i32 {
        let here = landing(board, m);
        let follow = previous.iter().flatten().map(|&p| self.follow[p * LANDINGS + here] as i32).sum::<i32>();
        self.quiet[quiet_index(board, m, threats)] as i32 + follow
    }

    #[inline(always)]
    pub fn capture(&self, board: &Board, m: Move) -> i32 {
        self.capture[capture_index(board, m)] as i32
    }

    pub fn reward_quiet(&mut self, board: &Board, m: Move, (previous, threats): Context, bonus: i32) {
        nudge(&mut self.quiet[quiet_index(board, m, threats)], bonus, LIMIT);
        let here = landing(board, m);
        for p in previous.into_iter().flatten() {
            nudge(&mut self.follow[p * LANDINGS + here], bonus, LIMIT);
        }
    }

    pub fn reward_capture(&mut self, board: &Board, m: Move, bonus: i32) {
        nudge(&mut self.capture[capture_index(board, m)], bonus, LIMIT);
    }

    fn correction_slots(board: &Board) -> [usize; 3] {
        let keys = [board.pawn_hash, piece_key(board, WHITE), piece_key(board, BLACK)];
        std::array::from_fn(|i| {
            (i * 2 + board.side) * CORRECTION_SIZE + keys[i] as usize % CORRECTION_SIZE
        })
    }

    /// How far search results have differed from static evaluation in similar positions.
    pub fn correction(&self, board: &Board) -> i32 {
        Self::correction_slots(board).iter().map(|&i| self.correction[i] as i32).sum::<i32>() / 11
    }

    pub fn learn_correction(&mut self, board: &Board, depth: i32, difference: i32) {
        let bonus = (difference * depth / 8).clamp(-CORRECTION_LIMIT / 4, CORRECTION_LIMIT / 4);
        for i in Self::correction_slots(board) {
            nudge(&mut self.correction[i], bonus, CORRECTION_LIMIT);
        }
    }
}
