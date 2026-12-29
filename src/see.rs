//! Static exchange evaluation: does a capture sequence win at least `threshold`?

use crate::attacks;
use crate::board::Board;
use crate::types::*;

pub const VALUES: [i32; 6] = [100, 320, 330, 500, 950, 0];

pub fn see_at_least(board: &Board, m: Move, threshold: i32) -> bool {
    let (from, to) = (m.from(), m.to());
    if m.flag() == CASTLE_KING || m.flag() == CASTLE_QUEEN {
        return threshold <= 0;
    }
    let mut gain = board.captured(m).map_or(0, |kind| VALUES[kind]) - threshold;
    let mut next = board.mailbox[from as usize] as usize % 6;
    if m.is_promotion() {
        next = m.promoted();
        gain += VALUES[next] - VALUES[PAWN];
    }
    if gain < 0 {
        return false;
    }
    gain -= VALUES[next];
    if gain >= 0 {
        return true;
    }

    let mut occupied = (board.occupied() ^ bit(from)) | bit(to);
    if m.flag() == EN_PASSANT {
        occupied ^= bit(to ^ 8);
    }
    let diagonal = board.pieces[BISHOP] | board.pieces[QUEEN];
    let straight = board.pieces[ROOK] | board.pieces[QUEEN];
    let mut attackers = board.attackers(to, occupied) & occupied;
    let mut side = board.side ^ 1;
    loop {
        let ours = attackers & board.colors[side];
        if ours == 0 {
            break;
        }
        let kind = (PAWN..=KING).find(|&k| ours & board.pieces[k] != 0).unwrap_or(KING);
        side ^= 1;
        gain = -gain - 1 - VALUES[kind];
        if gain >= 0 {
            // A king may not recapture onto a square that is still defended.
            if kind == KING && attackers & board.colors[side] != 0 {
                side ^= 1;
            }
            break;
        }
        occupied ^= bit((ours & board.pieces[kind]).trailing_zeros() as Square);
        if matches!(kind, PAWN | BISHOP | QUEEN) {
            attackers |= attacks::bishop(to, occupied) & diagonal;
        }
        if matches!(kind, ROOK | QUEEN) {
            attackers |= attacks::rook(to, occupied) & straight;
        }
        attackers &= occupied;
    }
    side != board.side
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::parse_move;

    #[test]
    fn exchange_values() {
        for (fen, text, value) in [
            ("1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1", "e1e5", 100),
            ("1k1r3q/1ppn3p/p4b2/4p3/8/P2N2P1/1PP1R1BP/2K1Q3 w - - 0 1", "d3e5", -220),
            ("4k3/8/3p4/4p3/8/8/8/4K2R w - - 0 1", "h1h8", 0),
            ("4k3/8/3p4/4p3/3P4/8/8/4K3 w - - 0 1", "d4e5", 0),
        ] {
            let board = Board::from_fen(fen).unwrap();
            let m = parse_move(&board, text).unwrap();
            assert!(see_at_least(&board, m, value), "{fen} {text}");
            if text != "h1h8" {
                assert!(!see_at_least(&board, m, value + 1), "{fen} {text}");
            }
        }
    }
}
