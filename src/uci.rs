//! Universal Chess Interface: the text protocol chess programs use.

use crate::board::Board;
use crate::history::History;
use crate::movegen::{legal_moves, parse_move, perft};
use crate::search::{Limits, Shared, Worker};
use crate::types::Move;
use std::io::BufRead;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const STACK_BYTES: usize = 32 << 20;
const DEFAULT_HASH: usize = 16;
const MAX_HASH: usize = 65536;
const MAX_THREADS: usize = 256;
const DEFAULT_OVERHEAD_MS: u64 = 10;

const BENCH: [&str; 8] = [
    crate::board::START_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
    "2r3k1/pp3ppp/4p3/3pP3/3P4/1P3N2/r4PPP/1R3RK1 b - - 0 20",
    "8/5pk1/6p1/3R4/5P2/1r4P1/6K1/8 w - - 0 45",
    "3r2k1/1p3ppp/p1p5/4P3/1P1n4/P1N5/5PPP/2R3K1 b - - 1 26",
];

struct Engine {
    shared: Arc<Shared>,
    histories: Arc<Mutex<Vec<History>>>,
    board: Board,
    keys: Vec<u64>,
    overhead: u64,
    running: Option<JoinHandle<()>>,
}

fn histories(threads: usize) -> Arc<Mutex<Vec<History>>> {
    Arc::new(Mutex::new((0..threads).map(|_| History::default()).collect()))
}

/// Runs every thread and returns the main thread's move.
fn think(shared: &Shared, all: &mut [History], board: &Board, keys: &[u64], limits: &Limits, start: Instant, report: bool) -> Move {
    shared.table.new_search();
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for (i, history) in all.iter_mut().enumerate() {
            let limits = if i == 0 { limits.clone() } else { Limits::default() };
            let task = move || Worker::new(shared, history, keys.to_vec(), limits, start, i == 0).run(board, report).best;
            handles.push(
                thread::Builder::new().stack_size(STACK_BYTES).spawn_scoped(scope, task).expect("spawn search thread"),
            );
        }
        let results: Vec<Move> = handles.into_iter().map(|h| h.join().expect("search thread finished")).collect();
        results[0]
    })
}

impl Engine {
    fn new() -> Engine {
        Engine {
            shared: Arc::new(Shared::new(DEFAULT_HASH)),
            histories: histories(1),
            board: Board::start(),
            keys: Vec::new(),
            overhead: DEFAULT_OVERHEAD_MS,
            running: None,
        }
    }

    fn halt(&mut self) {
        self.shared.stop.store(true, Relaxed);
        if let Some(handle) = self.running.take() {
            if handle.join().is_err() {
                eprintln!("search thread panicked");
            }
        }
    }

    fn position(&mut self, words: &[&str]) -> Result<(), String> {
        let split = words.iter().position(|&w| w == "moves").unwrap_or(words.len());
        let mut board = match words.first() {
            Some(&"startpos") => Board::start(),
            Some(&"fen") => Board::from_fen(&words[1..split].join(" "))?,
            _ => return Err("expected 'startpos' or 'fen'".into()),
        };
        let mut keys = Vec::new();
        for text in words.iter().skip(split + 1) {
            let m = parse_move(&board, text).ok_or_else(|| format!("illegal move '{text}'"))?;
            keys.push(board.hash);
            board = board.make(m);
        }
        (self.board, self.keys) = (board, keys);
        Ok(())
    }

    fn limits(&self, words: &[&str]) -> Limits {
        let value = |name: &str| -> Option<u64> {
            let i = words.iter().position(|&w| w == name)?;
            // Clocks can go negative when a GUI allows overstepping.
            words.get(i + 1)?.parse::<i64>().ok().map(|v| v.max(0) as u64)
        };
        let (clock, increment) = if self.board.side == 0 { ("wtime", "winc") } else { ("btime", "binc") };
        let mut limits = Limits::default();
        if let Some(depth) = value("depth") {
            limits.depth = depth.clamp(1, 100) as i32;
        }
        limits.nodes = value("nodes").unwrap_or(u64::MAX);
        if let Some(ms) = value("movetime") {
            limits.hard = Some(Duration::from_millis(ms.saturating_sub(self.overhead).max(1)));
        } else if let Some(left) = value(clock) {
            let left = left.saturating_sub(self.overhead).max(1);
            let moves = value("movestogo").unwrap_or(22).clamp(1, 22);
            let share = left as f64 / moves as f64 + value(increment).unwrap_or(0) as f64 * 0.75;
            let ceiling = left as f64 * if moves == 1 { 0.9 } else { 0.5 };
            limits.soft = Some(Duration::from_secs_f64((share * 0.65).min(ceiling) / 1000.0));
            limits.hard = Some(Duration::from_secs_f64((share * 3.5).min(ceiling) / 1000.0));
        }
        limits
    }

    fn go(&mut self, words: &[&str], start: Instant) {
        self.halt();
        let limits = self.limits(words);
        let (shared, all) = (self.shared.clone(), self.histories.clone());
        let (board, keys) = (self.board, self.keys.clone());
        shared.stop.store(false, Relaxed);
        shared.nodes.store(0, Relaxed);
        self.running = Some(thread::spawn(move || {
            let mut all = all.lock().unwrap_or_else(|e| e.into_inner());
            println!("bestmove {}", think(&shared, &mut all, &board, &keys, &limits, start, true));
        }));
    }

    fn set_option(&mut self, words: &[&str]) -> Result<(), String> {
        let ["name", name, "value", value, ..] = words else {
            return Err("expected 'name <id> value <x>'".into());
        };
        let number: usize = value.parse().map_err(|_| format!("bad value '{value}'"))?;
        match name.to_ascii_lowercase().as_str() {
            "hash" => {
                self.shared = Arc::new(Shared::new(number.clamp(1, MAX_HASH)));
            }
            "threads" => self.histories = histories(number.clamp(1, MAX_THREADS)),
            "moveoverhead" => self.overhead = number as u64,
            _ => return Err(format!("unknown option '{name}'")),
        }
        Ok(())
    }

    fn new_game(&mut self) {
        self.halt();
        self.shared.table.clear();
        let threads = self.histories.lock().unwrap_or_else(|e| e.into_inner()).len();
        self.histories = histories(threads);
    }
}

fn bench(depth: i32) {
    let start = Instant::now();
    let mut nodes = 0;
    for fen in BENCH {
        let shared = Shared::new(DEFAULT_HASH);
        let board = Board::from_fen(fen).expect("bench positions are valid");
        let limits = Limits { depth, ..Limits::default() };
        think(&shared, &mut [History::default()], &board, &[], &limits, Instant::now(), false);
        nodes += shared.nodes.load(Relaxed);
    }
    println!("{nodes} nodes {} nps", (nodes as f64 / start.elapsed().as_secs_f64()) as u64);
}

fn split_perft(board: &Board, depth: u32) {
    let start = Instant::now();
    let mut total = 0;
    for &m in legal_moves(board).iter() {
        let count = perft(&board.make(m), depth.saturating_sub(1));
        println!("{m}: {count}");
        total += count;
    }
    println!("total {total} in {:?}", start.elapsed());
}

pub fn run() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "bench") {
        return bench(args.get(1).and_then(|d| d.parse().ok()).unwrap_or(13));
    }
    let mut engine = Engine::new();
    for line in std::io::stdin().lock().lines() {
        let start = Instant::now();
        let Ok(line) = line else { break };
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some((&command, rest)) = words.split_first() else { continue };
        let result = match command {
            "uci" => {
                println!("id name Butterloop {}\nid author Viraj Gawande", env!("CARGO_PKG_VERSION"));
                println!("option name Hash type spin default {DEFAULT_HASH} min 1 max {MAX_HASH}");
                println!("option name Threads type spin default 1 min 1 max {MAX_THREADS}");
                println!("option name MoveOverhead type spin default {DEFAULT_OVERHEAD_MS} min 0 max 5000");
                println!("uciok");
                Ok(())
            }
            "isready" => {
                println!("readyok");
                Ok(())
            }
            "ucinewgame" => {
                engine.new_game();
                Ok(())
            }
            "position" => {
                engine.halt();
                engine.position(rest)
            }
            "setoption" => {
                engine.halt();
                engine.set_option(rest)
            }
            "go" => match rest {
                ["perft", depth] => {
                    split_perft(&engine.board, depth.parse().unwrap_or(1));
                    Ok(())
                }
                _ => {
                    engine.go(rest, start);
                    Ok(())
                }
            },
            "stop" => {
                engine.halt();
                Ok(())
            }
            "bench" => {
                bench(13);
                Ok(())
            }
            "quit" => break,
            _ => Err(format!("unknown command '{command}'")),
        };
        if let Err(message) = result {
            println!("info string error: {message}");
        }
    }
    engine.halt();
}
