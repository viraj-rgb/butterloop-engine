//! Position state. Boards are small and `Copy`: making a move returns a new board.

use crate::attacks;
use crate::types::*;
use crate::zobrist;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const PIECE_CHARS: &[u8; 12] = b"PNBRQKpnbrqk";

pub const CASTLE_WK: u8 = 1;
pub const CASTLE_WQ: u8 = 2;
pub const CASTLE_BK: u8 = 4;
pub const CASTLE_BQ: u8 = 8;

/// Castling rights that survive a move touching each square.
const RIGHTS_KEPT: [u8; 64] = {
    let mut kept = [15u8; 64];
    kept[0] = !CASTLE_WQ & 15;
    kept[4] = !(CASTLE_WK | CASTLE_WQ) & 15;
    kept[7] = !CASTLE_WK & 15;
    kept[56] = !CASTLE_BQ & 15;
    kept[60] = !(CASTLE_BK | CASTLE_BQ) & 15;
    kept[63] = !CASTLE_BK & 15;
    kept
};

#[derive(Clone, Copy)]
pub struct Board {
    pub pieces: [Bitboard; 6],
    pub colors: [Bitboard; 2],
    /// color * 6 + type, or `NO_PIECE`.
    pub mailbox: [u8; 64],
    pub hash: u64,
    pub pawn_hash: u64,
    /// Enemy pieces giving check to the side to move.
    pub checkers: Bitboard,
    /// Pieces of the side to move that are pinned to their king.
    pub pinned: Bitboard,
    pub side: usize,
    pub castling: u8,
    /// Set only when an en passant capture is pseudo-legally available.
    pub ep: Option<Square>,
    pub halfmove: u16,
    pub fullmove: u16,
}

impl Board {
    fn empty() -> Board {
        Board {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [NO_PIECE; 64],
            hash: 0,
            pawn_hash: 0,
            checkers: 0,
            pinned: 0,
            side: WHITE,
            castling: 0,
            ep: None,
            halfmove: 0,
            fullmove: 1,
        }
    }

    pub fn start() -> Board {
        Board::from_fen(START_FEN).expect("start position is valid")
    }

    pub fn from_fen(fen: &str) -> Result<Board, String> {
        let mut fields = fen.split_whitespace();
        let placement = fields.next().ok_or("empty FEN")?;
        let mut board = Board::empty();

        let ranks: Vec<&str> = placement.split('/').collect();
        if ranks.len() != 8 {
            return Err(format!("expected 8 ranks, found {}", ranks.len()));
        }
        for (i, rank) in ranks.iter().enumerate() {
            let mut file = 0u8;
            for c in rank.bytes() {
                if (b'1'..=b'8').contains(&c) {
                    file += c - b'0';
                } else {
                    let piece = PIECE_CHARS
                        .iter()
                        .position(|&p| p == c)
                        .ok_or_else(|| format!("bad piece '{}'", c as char))?;
                    if file > 7 {
                        return Err("rank too long".into());
                    }
                    board.toggle(piece, (7 - i as u8) * 8 + file);
                    file += 1;
                }
            }
            if file != 8 {
                return Err(format!("rank '{rank}' does not cover 8 files"));
            }
        }
        for color in [WHITE, BLACK] {
            if board.of(color, KING).count_ones() != 1 {
                return Err("each side needs exactly one king".into());
            }
        }
        if board.pieces[PAWN] & 0xFF00_0000_0000_00FF != 0 {
            return Err("pawn on first or last rank".into());
        }

        board.side = match fields.next().unwrap_or("w") {
            "w" => WHITE,
            "b" => BLACK,
            other => return Err(format!("bad side to move '{other}'")),
        };
        for c in fields.next().unwrap_or("-").chars() {
            let (right, king, rook, color) = match c {
                'K' => (CASTLE_WK, 4, 7, WHITE),
                'Q' => (CASTLE_WQ, 4, 0, WHITE),
                'k' => (CASTLE_BK, 60, 63, BLACK),
                'q' => (CASTLE_BQ, 60, 56, BLACK),
                '-' => continue,
                other => return Err(format!("bad castling right '{other}'")),
            };
            // Drop rights the placement cannot support rather than trusting them.
            if board.of(color, KING) & bit(king) != 0 && board.of(color, ROOK) & bit(rook) != 0 {
                board.castling |= right;
            }
        }
        let ep = fields.next().unwrap_or("-");
        if ep != "-" {
            let square = parse_square(ep).ok_or_else(|| format!("bad en passant '{ep}'"))?;
            board.ep = board.ubutterloop_ep(square);
        }
        board.halfmove = fields.next().and_then(|f| f.parse().ok()).unwrap_or(0);
        board.fullmove = fields.next().and_then(|f| f.parse().ok()).unwrap_or(1);

        board.hash ^= zobrist::CASTLING[board.castling as usize];
        if board.side == BLACK {
            board.hash ^= zobrist::SIDE;
        }
        if let Some(square) = board.ep {
            board.hash ^= zobrist::EP_FILE[square as usize % 8];
        }
        if board.attackers(board.king(board.side ^ 1), board.occupied()) & board.colors[board.side] != 0 {
            return Err("side not to move is in check".into());
        }
        board.refresh_checks();
        Ok(board)
    }

    pub fn to_fen(&self) -> String {
        let mut out = String::new();
        for rank in (0..8).rev() {
            let mut gap = 0;
            for file in 0..8 {
                let piece = self.mailbox[rank * 8 + file];
                if piece == NO_PIECE {
                    gap += 1;
                    continue;
                }
                if gap > 0 {
                    out += &gap.to_string();
                    gap = 0;
                }
                out.push(PIECE_CHARS[piece as usize] as char);
            }
            if gap > 0 {
                out += &gap.to_string();
            }
            if rank > 0 {
                out.push('/');
            }
        }
        out += if self.side == WHITE { " w " } else { " b " };
        if self.castling == 0 {
            out.push('-');
        }
        for (i, c) in "KQkq".chars().enumerate() {
            if self.castling & (1 << i) != 0 {
                out.push(c);
            }
        }
        match self.ep {
            Some(s) => out += &format!(" {}{}", (b'a' + s % 8) as char, s / 8 + 1),
            None => out += " -",
        }
        out + &format!(" {} {}", self.halfmove, self.fullmove)
    }

    #[inline(always)]
    pub fn occupied(&self) -> Bitboard {
        self.colors[0] | self.colors[1]
    }
    #[inline(always)]
    pub fn of(&self, color: usize, kind: usize) -> Bitboard {
        self.colors[color & 1] & self.pieces[kind]
    }
    #[inline(always)]
    pub fn king(&self, color: usize) -> Square {
        self.of(color, KING).trailing_zeros() as Square
    }
    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.checkers != 0
    }
    /// True when the side to move has something besides pawns and king.
    #[inline(always)]
    pub fn has_pieces(&self) -> bool {
        self.colors[self.side] & !(self.pieces[PAWN] | self.pieces[KING]) != 0
    }
    /// Type of the piece a move captures.
    #[inline(always)]
    pub fn captured(&self, m: Move) -> Option<usize> {
        match m.flag() {
            EN_PASSANT => Some(PAWN),
            _ if m.is_capture() => Some(self.mailbox[m.to() as usize] as usize % 6),
            _ => None,
        }
    }

    /// Pieces of both colors attacking `square` given an occupancy.
    #[inline]
    pub fn attackers(&self, square: Square, occupied: Bitboard) -> Bitboard {
        let diagonal = self.pieces[BISHOP] | self.pieces[QUEEN];
        let straight = self.pieces[ROOK] | self.pieces[QUEEN];
        (attacks::pawn(WHITE, square) & self.of(BLACK, PAWN))
            | (attacks::pawn(BLACK, square) & self.of(WHITE, PAWN))
            | (attacks::knight(square) & self.pieces[KNIGHT])
            | (attacks::king(square) & self.pieces[KING])
            | (attacks::bishop(square, occupied) & diagonal)
            | (attacks::rook(square, occupied) & straight)
    }

    /// Squares attacked by the side not to move.
    pub fn threats(&self) -> Bitboard {
        let (them, occupied) = (self.side ^ 1, self.occupied());
        let mut all = 0;
        for kind in PAWN..=KING {
            for from in Squares(self.of(them, kind)) {
                all |= if kind == PAWN { attacks::pawn(them, from) } else { attacks::piece(kind, from, occupied) };
            }
        }
        all
    }

    /// Adds or removes a piece, keeping bitboards, mailbox and hashes in step.
    #[inline(always)]
    fn toggle(&mut self, piece: usize, square: Square) {
        let b = bit(square);
        self.pieces[piece % 6] ^= b;
        self.colors[piece / 6] ^= b;
        let present = self.colors[piece / 6] & b != 0;
        self.mailbox[square as usize] = if present { piece as u8 } else { NO_PIECE };
        let key = zobrist::PIECES[piece * 64 + square as usize];
        self.hash ^= key;
        if piece % 6 == PAWN {
            self.pawn_hash ^= key;
        }
    }

    /// `square` if a pawn of the side to move could capture there en passant.
    fn ubutterloop_ep(&self, square: Square) -> Option<Square> {
        let them = self.side ^ 1;
        let expected_rank = if self.side == WHITE { 5 } else { 2 };
        if square / 8 != expected_rank {
            return None;
        }
        let victim = square ^ 8;
        let ubutterloop = self.of(them, PAWN) & bit(victim) != 0
            && self.occupied() & bit(square) == 0
            && attacks::pawn(them, square) & self.of(self.side, PAWN) != 0;
        ubutterloop.then_some(square)
    }

    fn refresh_checks(&mut self) {
        let us = self.side;
        let king = self.king(us);
        let theirs = self.colors[us ^ 1];
        let occupied = self.occupied();
        self.checkers = self.attackers(king, occupied) & theirs;
        self.pinned = 0;
        let diagonal = (self.pieces[BISHOP] | self.pieces[QUEEN]) & theirs;
        let straight = (self.pieces[ROOK] | self.pieces[QUEEN]) & theirs;
        let snipers = (attacks::bishop(king, theirs) & diagonal) | (attacks::rook(king, theirs) & straight);
        for sniper in Squares(snipers) {
            let blockers = attacks::between(king, sniper) & occupied;
            if blockers.count_ones() == 1 {
                self.pinned |= blockers & self.colors[us];
            }
        }
    }

    /// Clears en passant and passes the turn, fixing the hash.
    fn pass_turn(&mut self) {
        if let Some(square) = self.ep.take() {
            self.hash ^= zobrist::EP_FILE[square as usize % 8];
        }
        self.hash ^= zobrist::SIDE;
        self.side ^= 1;
    }

    /// Returns the position after a legal move.
    #[must_use]
    pub fn make(&self, m: Move) -> Board {
        let mut next = *self;
        let (from, to, us) = (m.from(), m.to(), self.side);
        let piece = self.mailbox[from as usize] as usize;
        next.halfmove += 1;
        next.fullmove += us as u16;

        if m.flag() == EN_PASSANT {
            next.toggle((us ^ 1) * 6 + PAWN, to ^ 8);
        } else if m.is_capture() {
            next.toggle(self.mailbox[to as usize] as usize, to);
        }
        if piece % 6 == PAWN || m.is_capture() {
            next.halfmove = 0;
        }
        next.toggle(piece, from);
        next.toggle(if m.is_promotion() { us * 6 + m.promoted() } else { piece }, to);
        if m.flag() == CASTLE_KING || m.flag() == CASTLE_QUEEN {
            let (rook_from, rook_to) = castle_rook(m);
            next.toggle(us * 6 + ROOK, rook_from);
            next.toggle(us * 6 + ROOK, rook_to);
        }

        next.hash ^= zobrist::CASTLING[next.castling as usize];
        next.castling &= RIGHTS_KEPT[from as usize] & RIGHTS_KEPT[to as usize];
        next.hash ^= zobrist::CASTLING[next.castling as usize];

        next.pass_turn();
        if m.flag() == DOUBLE_PUSH {
            next.ep = next.ubutterloop_ep((from + to) / 2);
            if let Some(square) = next.ep {
                next.hash ^= zobrist::EP_FILE[square as usize % 8];
            }
        }
        next.refresh_checks();
        next
    }

    /// Returns the position after passing. Must not be called while in check.
    #[must_use]
    pub fn make_null(&self) -> Board {
        let mut next = *self;
        next.halfmove += 1;
        next.pass_turn();
        next.refresh_checks();
        next
    }

    /// Neither side can possibly give mate (bare kings or one minor piece).
    pub fn insufficient_material(&self) -> bool {
        self.pieces[PAWN] | self.pieces[ROOK] | self.pieces[QUEEN] == 0
            && self.occupied().count_ones() <= 3
    }
}

/// Rook origin and destination for a castling move.
#[inline(always)]
pub fn castle_rook(m: Move) -> (Square, Square) {
    let to = m.to();
    if m.flag() == CASTLE_KING { (to + 1, to - 1) } else { (to - 2, to + 1) }
}

pub fn parse_square(text: &str) -> Option<Square> {
    match text.as_bytes() {
        [f @ b'a'..=b'h', r @ b'1'..=b'8'] => Some((r - b'1') * 8 + f - b'a'),
        _ => None,
    }
}
