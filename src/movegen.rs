//! Fully legal move generation using check masks and pins.

use crate::attacks;
use crate::board::*;
use crate::types::*;

const RANK_3: Bitboard = 0xFF << 16;
const RANK_6: Bitboard = 0xFF << 40;
const RANK_1_8: Bitboard = 0xFF00_0000_0000_00FF;
const FILE_A: Bitboard = 0x0101_0101_0101_0101;
const FILE_H: Bitboard = FILE_A << 7;

pub fn legal_moves(board: &Board) -> MoveList {
    generate::<false>(board)
}

/// Captures and promotions only.
pub fn noisy_moves(board: &Board) -> MoveList {
    generate::<true>(board)
}

fn generate<const NOISY: bool>(board: &Board) -> MoveList {
    let mut list = MoveList::new();
    let us = board.side;
    let ours = board.colors[us];
    let theirs = board.colors[us ^ 1];
    let occupied = ours | theirs;
    let king = board.king(us);

    let wanted = if NOISY { theirs } else { !ours };
    for to in Squares(attacks::king(king) & wanted) {
        // Remove our king so it cannot hide behind itself on a slider's ray.
        if board.attackers(to, occupied ^ bit(king)) & theirs == 0 {
            list.push(Move::new(king, to, capture_flag(theirs, to)));
        }
    }
    if board.checkers.count_ones() > 1 {
        return list;
    }
    let evasion = match board.checkers {
        0 => !0,
        checker => checker | attacks::between(king, checker.trailing_zeros() as Square),
    };

    for kind in [KNIGHT, BISHOP, ROOK, QUEEN] {
        for from in Squares(ours & board.pieces[kind]) {
            let mut targets = attacks::piece(kind, from, occupied) & wanted & evasion;
            if board.pinned & bit(from) != 0 {
                targets &= attacks::line(king, from);
            }
            for to in Squares(targets) {
                list.push(Move::new(from, to, capture_flag(theirs, to)));
            }
        }
    }
    pawn_moves::<NOISY>(board, king, evasion, &mut list);
    if !NOISY && board.checkers == 0 {
        castling_moves(board, king, &mut list);
    }
    list
}

#[inline(always)]
fn capture_flag(theirs: Bitboard, to: Square) -> u16 {
    if theirs & bit(to) != 0 { CAPTURE } else { QUIET }
}

fn pawn_moves<const NOISY: bool>(board: &Board, king: Square, evasion: Bitboard, list: &mut MoveList) {
    let us = board.side;
    let pawns = board.of(us, PAWN);
    let theirs = board.colors[us ^ 1];
    let empty = !board.occupied();
    // Shifts a bitboard one step towards the enemy side.
    let forward = |b: Bitboard| if us == WHITE { b << 8 } else { b >> 8 };
    let up: i8 = if us == WHITE { 8 } else { -8 };
    let third = if us == WHITE { RANK_3 } else { RANK_6 };

    let mut emit = |targets: Bitboard, delta: i8, flag: u16| {
        for to in Squares(targets & evasion) {
            let from = (to as i8 - delta) as Square;
            if board.pinned & bit(from) != 0 && attacks::line(king, from) & bit(to) == 0 {
                continue;
            }
            if bit(to) & RANK_1_8 != 0 {
                for kind in (0..4).rev() {
                    list.push(Move::new(from, to, flag | PROMOTION | kind));
                }
            } else {
                list.push(Move::new(from, to, flag));
            }
        }
    };

    let single = forward(pawns) & empty;
    if NOISY {
        emit(single & RANK_1_8, up, QUIET);
    } else {
        emit(single, up, QUIET);
        emit(forward(single & third) & empty, 2 * up, DOUBLE_PUSH);
    }
    emit(forward((pawns & !FILE_A) >> 1) & theirs, up - 1, CAPTURE);
    emit(forward((pawns & !FILE_H) << 1) & theirs, up + 1, CAPTURE);

    let Some(ep) = board.ep else { return };
    let victim = bit(ep ^ 8);
    for from in Squares(attacks::pawn(us ^ 1, ep) & pawns) {
        // Two pawns leave one rank at once, so test the resulting position directly.
        let after = (board.occupied() ^ bit(from) ^ victim) | bit(ep);
        if board.attackers(king, after) & theirs & !victim == 0 {
            list.push(Move::new(from, ep, EN_PASSANT));
        }
    }
}

fn castling_moves(board: &Board, king: Square, list: &mut MoveList) {
    let us = board.side;
    let occupied = board.occupied();
    let safe = |s: Square| board.attackers(s, occupied) & board.colors[us ^ 1] == 0;
    let rights = board.castling >> (2 * us);
    if rights & CASTLE_WK != 0
        && occupied & (bit(king + 1) | bit(king + 2)) == 0
        && safe(king + 1)
        && safe(king + 2)
    {
        list.push(Move::new(king, king + 2, CASTLE_KING));
    }
    if rights & CASTLE_WQ != 0
        && occupied & (bit(king - 1) | bit(king - 2) | bit(king - 3)) == 0
        && safe(king - 1)
        && safe(king - 2)
    {
        list.push(Move::new(king, king - 2, CASTLE_QUEEN));
    }
}

/// Finds the legal move matching UCI text such as `e2e4` or `a7a8q`.
pub fn parse_move(board: &Board, text: &str) -> Option<Move> {
    legal_moves(board).iter().copied().find(|m| m.to_string() == text)
}

/// Counts leaf positions at `depth`, the standard check of move generation.
pub fn perft(board: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = legal_moves(board);
    if depth == 1 {
        return moves.len() as u64;
    }
    moves.iter().map(|&m| perft(&board.make(m), depth - 1)).sum()
}
