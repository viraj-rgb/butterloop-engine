//! Basic value types. Squares are 0..64 with a1 = 0, h1 = 7, h8 = 63.

pub type Square = u8;
pub type Bitboard = u64;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
/// Marker for an empty square in the mailbox.
pub const NO_PIECE: u8 = 12;

#[inline(always)]
pub const fn bit(square: Square) -> Bitboard {
    1u64 << square
}

/// Iterates over the set squares of a bitboard.
pub struct Squares(pub Bitboard);

impl Iterator for Squares {
    type Item = Square;
    #[inline(always)]
    fn next(&mut self) -> Option<Square> {
        if self.0 == 0 {
            return None;
        }
        let square = self.0.trailing_zeros() as Square;
        self.0 &= self.0 - 1;
        Some(square)
    }
}

/// Move packed as from (6 bits), to (6 bits), flag (4 bits).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Move(pub u16);

pub const QUIET: u16 = 0;
pub const DOUBLE_PUSH: u16 = 1;
pub const CASTLE_KING: u16 = 2;
pub const CASTLE_QUEEN: u16 = 3;
pub const CAPTURE: u16 = 4;
pub const EN_PASSANT: u16 = 5;
pub const PROMOTION: u16 = 8;

impl Move {
    pub const NONE: Move = Move(0);

    #[inline(always)]
    pub const fn new(from: Square, to: Square, flag: u16) -> Move {
        Move(from as u16 | (to as u16) << 6 | flag << 12)
    }
    #[inline(always)]
    pub const fn from(self) -> Square {
        (self.0 & 63) as Square
    }
    #[inline(always)]
    pub const fn to(self) -> Square {
        (self.0 >> 6 & 63) as Square
    }
    #[inline(always)]
    pub const fn flag(self) -> u16 {
        self.0 >> 12
    }
    #[inline(always)]
    pub const fn is_capture(self) -> bool {
        self.flag() & CAPTURE != 0
    }
    #[inline(always)]
    pub const fn is_promotion(self) -> bool {
        self.flag() & PROMOTION != 0
    }
    #[inline(always)]
    pub const fn is_quiet(self) -> bool {
        self.flag() & (CAPTURE | PROMOTION) == 0
    }
    /// Piece type promoted to. Only meaningful when `is_promotion`.
    #[inline(always)]
    pub const fn promoted(self) -> usize {
        KNIGHT + (self.flag() & 3) as usize
    }
}

impl std::fmt::Display for Move {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if *self == Move::NONE {
            return f.write_str("0000");
        }
        let name = |s: Square| [(b'a' + s % 8) as char, (b'1' + s / 8) as char];
        for c in name(self.from()).into_iter().chain(name(self.to())) {
            write!(f, "{c}")?;
        }
        if self.is_promotion() {
            write!(f, "{}", ['n', 'b', 'r', 'q'][self.promoted() - KNIGHT])?;
        }
        Ok(())
    }
}

pub const MAX_MOVES: usize = 256;

/// Fixed-capacity list, so move generation never allocates.
pub struct MoveList {
    moves: [Move; MAX_MOVES],
    len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> Self {
        MoveList { moves: [Move::NONE; MAX_MOVES], len: 0 }
    }
    #[inline(always)]
    pub fn push(&mut self, m: Move) {
        self.moves[self.len] = m;
        self.len += 1;
    }
}

impl std::ops::Deref for MoveList {
    type Target = [Move];
    #[inline(always)]
    fn deref(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}
