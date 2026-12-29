//! Behaviour that must hold whatever network is loaded.
//! Selective pruning can hide short mates at low depth, so mates get a deeper search.

use butterloop::board::Board;
use butterloop::history::History;
use butterloop::search::{Limits, MATE, Outcome, Shared, Worker};
use std::time::{Duration, Instant};

const MATE_DEPTH: i32 = 40;

fn think_with(fen: &str, limits: Limits, keys: Vec<u64>) -> Outcome {
    let board = Board::from_fen(fen).unwrap();
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(move || {
            let shared = Shared::new(16);
            let mut history = History::default();
            Worker::new(&shared, &mut history, keys, limits, Instant::now(), true).run(&board, false)
        })
        .unwrap()
        .join()
        .unwrap()
}

fn think(fen: &str, depth: i32) -> Outcome {
    think_with(fen, Limits { depth, ..Limits::default() }, Vec::new())
}

#[test]
fn finds_forced_mates() {
    for (fen, best, plies) in [
        ("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", "a1a8", 1),
        ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7", 1),
        ("kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1", "a1a6", 3),
    ] {
        let outcome = think(fen, MATE_DEPTH);
        assert_eq!(outcome.best.to_string(), best, "{fen}");
        assert_eq!(outcome.score, MATE - plies, "{fen}");
    }
}

#[test]
fn sees_being_mated_and_has_a_legal_move() {
    let outcome = think("7k/8/5K2/6Q1/8/8/8/8 b - - 0 1", MATE_DEPTH);
    assert_eq!(outcome.best.to_string(), "h8h7");
    assert_eq!(outcome.score, 2 - MATE);
}

#[test]
fn reports_no_move_when_game_is_over() {
    assert_eq!(think("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 4).best.to_string(), "0000");
}

#[test]
fn respects_the_hard_time_limit() {
    let start = Instant::now();
    let limits = Limits { hard: Some(Duration::from_millis(100)), ..Limits::default() };
    think_with(butterloop::board::START_FEN, limits, Vec::new());
    assert!(start.elapsed() < Duration::from_millis(250), "{:?}", start.elapsed());
}
