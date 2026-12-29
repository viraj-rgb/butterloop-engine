//! Published perft counts (chessprogramming.org "Perft Results").

use butterloop::board::{Board, START_FEN};
use butterloop::movegen::{legal_moves, noisy_moves, perft};

fn check(fen: &str, expected: &[u64]) {
    let board = Board::from_fen(fen).unwrap();
    for (i, &count) in expected.iter().enumerate() {
        assert_eq!(perft(&board, i as u32 + 1), count, "{fen} depth {}", i + 1);
    }
}

#[test]
fn start_position() {
    check(START_FEN, &[20, 400, 8902, 197281, 4865609, 119060324]);
}
#[test]
fn kiwipete() {
    check("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        &[48, 2039, 97862, 4085603, 193690690]);
}
#[test]
fn en_passant_pins() {
    check("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2812, 43238, 674624, 11030083]);
}
#[test]
fn promotions() {
    check("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        &[6, 264, 9467, 422333, 15833292]);
}
#[test]
fn position_five() {
    check("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        &[44, 1486, 62379, 2103487, 89941194]);
}
#[test]
fn position_six() {
    check("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        &[46, 2079, 89890, 3894594, 164075551]);
}

/// Walks a tree confirming incremental state equals state rebuilt from the FEN.
fn consistent(board: &Board, depth: u32) {
    let rebuilt = Board::from_fen(&board.to_fen()).unwrap();
    assert_eq!(rebuilt.hash, board.hash, "{}", board.to_fen());
    assert_eq!(rebuilt.pawn_hash, board.pawn_hash);
    assert_eq!(rebuilt.to_fen(), board.to_fen());
    let moves = legal_moves(board);
    let noisy = moves.iter().filter(|m| !m.is_quiet()).count();
    assert_eq!(noisy, noisy_moves(board).len(), "{}", board.to_fen());
    if depth > 0 {
        moves.iter().for_each(|&m| consistent(&board.make(m), depth - 1));
    }
}
#[test]
fn incremental_state_matches_rebuild() {
    for fen in ["r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"] {
        consistent(&Board::from_fen(fen).unwrap(), 3);
    }
}
#[test]
fn rejects_malformed_fens() {
    for fen in ["", "8/8/8 w - - 0 1", "9/8/8/8/8/8/8/8 w - - 0 1",
        "8/8/8/8/8/8/8/8 w - - 0 1", "k7/8/8/8/8/8/8/KQ6 x - - 0 1", "P6k/8/8/8/8/8/8/K7 w - - 0 1"] {
        assert!(Board::from_fen(fen).is_err(), "{fen}");
    }
}
