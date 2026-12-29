//! Principal variation search with iterative deepening and shared-table threads.

use crate::board::Board;
use crate::history::{Context, History, Landing, landing};
use crate::movegen::{legal_moves, noisy_moves};
use crate::nnue::Evaluator;
use crate::see::{VALUES, see_at_least};
use crate::tt::{Bound, Table};
use crate::types::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

pub const MAX_PLY: usize = 200;
pub const INFINITE: i32 = 32001;
pub const MATE: i32 = 32000;
/// Scores beyond this are forced mates.
pub const MATE_BOUND: i32 = MATE - MAX_PLY as i32 * 2;
const NO_EVAL: i32 = -32002;
const NULL_VERIFY_DEPTH: i32 = 14;

#[derive(Clone, Debug)]
pub struct Limits {
    pub depth: i32,
    pub nodes: u64,
    /// Preferred and absolute thinking time.
    pub soft: Option<Duration>,
    pub hard: Option<Duration>,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { depth: MAX_PLY as i32 / 2, nodes: u64::MAX, soft: None, hard: None }
    }
}

/// State shared by all threads of one search.
pub struct Shared {
    pub table: Table,
    pub stop: AtomicBool,
    pub nodes: AtomicU64,
}

impl Shared {
    pub fn new(megabytes: usize) -> Shared {
        Shared { table: Table::new(megabytes), stop: AtomicBool::new(false), nodes: AtomicU64::new(0) }
    }
}

#[derive(Clone, Copy)]
struct Frame {
    eval: i32,
    landing: Option<Landing>,
    excluded: Move,
}

/// One search thread with its own learned statistics.
pub struct Worker<'a> {
    shared: &'a Shared,
    history: &'a mut History,
    evaluator: Evaluator,
    frames: [Frame; MAX_PLY + 8],
    keys: Vec<u64>,
    nodes: u64,
    flushed: u64,
    root_effort: Vec<u64>,
    pv: Vec<Vec<Move>>,
    limits: Limits,
    start: Instant,
    main: bool,
    stopped: bool,
    root_depth: i32,
    /// Null moves are off below this ply while one is being verified.
    null_from: usize,
    reductions: [[i32; 64]; 64],
}

pub struct Outcome {
    pub best: Move,
    pub score: i32,
    pub depth: i32,
}

impl<'a> Worker<'a> {
    /// `keys` holds hashes of earlier game positions, oldest first.
    pub fn new(
        shared: &'a Shared,
        history: &'a mut History,
        keys: Vec<u64>,
        limits: Limits,
        start: Instant,
        main: bool,
    ) -> Self {
        let reductions = std::array::from_fn(|d| {
            std::array::from_fn(|m| {
                if d == 0 || m == 0 { 0 } else { (1024.0 * (0.9 + (d as f64).ln() * (m as f64).ln() / 1.95)) as i32 }
            })
        });
        Worker {
            shared,
            history,
            evaluator: Evaluator::new(MAX_PLY + 8),
            frames: [Frame { eval: NO_EVAL, landing: None, excluded: Move::NONE }; MAX_PLY + 8],
            keys,
            nodes: 0,
            flushed: 0,
            root_effort: vec![0; 4096],
            pv: vec![Vec::new(); MAX_PLY + 8],
            limits,
            start,
            main,
            stopped: false,
            root_depth: 0,
            null_from: 0,
            reductions,
        }
    }

    pub fn run(&mut self, board: &Board, report: bool) -> Outcome {
        self.evaluator.reset(board);
        let moves = legal_moves(board);
        let mut outcome = Outcome { best: moves.first().copied().unwrap_or(Move::NONE), score: 0, depth: 0 };
        if moves.is_empty() {
            return outcome;
        }
        let mut stability = 0;
        for depth in 1..=self.limits.depth.min(MAX_PLY as i32 / 2) {
            self.root_depth = depth;
            let score = self.aspirate(board, depth, outcome.score);
            // An unfinished iteration is still ubutterloop if it already found a line.
            if self.stopped && self.pv[0].is_empty() {
                break;
            }
            if self.stopped && depth > 1 {
                break;
            }
            let best = self.pv[0].first().copied().unwrap_or(outcome.best);
            stability = if best == outcome.best { stability + 1 } else { 0 };
            let drop = (outcome.score - score).clamp(0, 100);
            outcome = Outcome { best, score, depth };
            if report && self.main {
                self.report(&outcome);
            }
            if self.main && self.out_of_soft_time(best, stability, drop, moves.len()) {
                break;
            }
        }
        self.flush();
        if self.main {
            self.shared.stop.store(true, Relaxed);
        }
        outcome
    }

    fn out_of_soft_time(&self, best: Move, stability: i32, drop: i32, replies: usize) -> bool {
        let Some(soft) = self.limits.soft else { return false };
        if replies == 1 {
            return true;
        }
        let effort = self.root_effort[best.0 as usize & 4095] as f64 / self.nodes.max(1) as f64;
        let scale = (2.2 - 1.6 * effort) * (1.25 - 0.05 * stability.min(9) as f64) * (1.0 + drop as f64 / 100.0);
        self.start.elapsed().as_secs_f64() >= soft.as_secs_f64() * scale.clamp(0.3, 2.5)
    }

    fn aspirate(&mut self, board: &Board, depth: i32, previous: i32) -> i32 {
        let mut window = 14;
        let (mut alpha, mut beta) = if depth < 5 {
            (-INFINITE, INFINITE)
        } else {
            ((previous - window).max(-INFINITE), (previous + window).min(INFINITE))
        };
        let mut reduced = 0;
        loop {
            let score = self.search::<true>(board, alpha, beta, (depth - reduced).max(1), 0, false);
            if self.stopped {
                return score;
            }
            if score <= alpha {
                beta = (alpha + beta) / 2;
                alpha = (score - window).max(-INFINITE);
                reduced = 0;
            } else if score >= beta {
                beta = (score + window).min(INFINITE);
                reduced = (reduced + 1).min(3);
            } else {
                return score;
            }
            window += window / 2;
            if window > 600 {
                (alpha, beta) = (-INFINITE, INFINITE);
            }
        }
    }

    fn flush(&mut self) {
        self.shared.nodes.fetch_add(self.nodes - self.flushed, Relaxed);
        self.flushed = self.nodes;
    }

    fn check_limits(&mut self) {
        if self.main && self.nodes >= self.limits.nodes {
            self.stopped = true;
        }
        if self.nodes & 1023 == 0 {
            self.flush();
            let late = self.main && self.limits.hard.is_some_and(|hard| self.start.elapsed() >= hard);
            self.stopped |= late || self.shared.stop.load(Relaxed);
        }
    }

    fn report(&mut self, outcome: &Outcome) {
        self.flush();
        let elapsed = self.start.elapsed();
        let nodes = self.shared.nodes.load(Relaxed);
        let score = if outcome.score.abs() > MATE_BOUND {
            let moves = (MATE - outcome.score.abs() + 1) / 2;
            format!("mate {}", if outcome.score > 0 { moves } else { -moves })
        } else {
            format!("cp {}", outcome.score)
        };
        let line: Vec<String> = self.pv[0].iter().map(Move::to_string).collect();
        println!(
            "info depth {} score {score} nodes {nodes} nps {} hashfull {} time {} pv {}",
            outcome.depth,
            (nodes as f64 / elapsed.as_secs_f64().max(1e-6)) as u64,
            self.shared.table.fullness(),
            elapsed.as_millis(),
            line.join(" ")
        );
    }

    fn is_draw(&self, board: &Board) -> bool {
        if board.insufficient_material() {
            return true;
        }
        if board.halfmove >= 100 {
            return !board.in_check() || !legal_moves(board).is_empty();
        }
        // `keys` ends with the parent; positions with the same side to move are two apart.
        self.keys.iter().rev().take(board.halfmove as usize).skip(1).step_by(2).any(|&k| k == board.hash)
    }

    fn previous(&self, ply: usize) -> [Option<Landing>; 2] {
        let at = |back: usize| ply.checked_sub(back).and_then(|p| self.frames[p].landing);
        [at(1), at(2)]
    }

    fn enter(&mut self, board: &Board, next: &Board, ply: usize, landing: Option<Landing>) {
        self.shared.table.prefetch(next.hash);
        self.nodes += 1;
        self.frames[ply].landing = landing;
        self.keys.push(board.hash);
        self.evaluator.push(board, next);
    }

    fn leave(&mut self) {
        self.evaluator.pop();
        self.keys.pop();
    }

    fn corrected(&self, board: &Board, raw: i32) -> i32 {
        (raw + self.history.correction(board)).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    fn search<const PV: bool>(
        &mut self,
        board: &Board,
        mut alpha: i32,
        mut beta: i32,
        mut depth: i32,
        ply: usize,
        cut_node: bool,
    ) -> i32 {
        if PV {
            self.pv[ply].clear();
        }
        if depth <= 0 {
            return self.quiesce::<PV>(board, alpha, beta, ply);
        }
        self.check_limits();
        if self.stopped {
            return 0;
        }
        let root = ply == 0;
        let in_check = board.in_check();
        if !root {
            if self.is_draw(board) {
                return 0;
            }
            if ply >= MAX_PLY {
                return if in_check { 0 } else { self.evaluator.evaluate(board) };
            }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let excluded = self.frames[ply].excluded;
        let singular_search = excluded != Move::NONE;
        let entry = if singular_search { None } else { self.shared.table.probe(board.hash) };
        let tt_move = entry.map_or(Move::NONE, |e| e.best);
        let tt_score = entry.map_or(0, |e| from_table(e.score, ply));
        let tt_pv = PV || entry.is_some_and(|e| e.pv);
        if let Some(e) = entry {
            if !PV && e.depth >= depth && board.halfmove < 90 && cuts(e.bound, tt_score, alpha, beta) {
                return tt_score;
            }
        }

        let raw_eval = match entry {
            _ if in_check => NO_EVAL,
            Some(e) if e.eval != NO_EVAL => e.eval,
            _ => self.evaluator.evaluate(board),
        };
        let static_eval = if in_check { NO_EVAL } else { self.corrected(board, raw_eval) };
        self.frames[ply].eval = static_eval;
        let mut eval = static_eval;
        if let Some(e) = entry {
            let sharper = match e.bound {
                Bound::Exact => true,
                Bound::Lower => tt_score > eval,
                Bound::Upper => tt_score < eval,
                Bound::None => false,
            };
            if !in_check && sharper {
                eval = tt_score;
            }
        }
        let improving = !in_check && ply >= 2 && static_eval > self.frames[ply - 2].eval;

        if !PV && !in_check && !singular_search {
            if depth <= 8 && eval - 80 * (depth - improving as i32) >= beta && eval < MATE_BOUND {
                return (eval + beta) / 2;
            }
            if depth <= 3 && eval + 280 * depth < alpha {
                let score = self.quiesce::<false>(board, alpha, alpha + 1, ply);
                if score <= alpha {
                    return score;
                }
            }
            let after_null = ply > 0 && self.frames[ply - 1].landing.is_none();
            if depth >= 3 && ply >= self.null_from && eval >= beta && static_eval + 20 * depth >= beta + 100 && !after_null
                && board.has_pieces() && beta > -MATE_BOUND
            {
                let reduction = 4 + depth / 3 + ((eval - beta) / 200).min(3);
                let next = board.make_null();
                self.enter(board, &next, ply, None);
                let score = -self.search::<false>(&next, -beta, -beta + 1, depth - reduction, ply + 1, !cut_node);
                self.leave();
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    let score = if score > MATE_BOUND { beta } else { score };
                    if depth < NULL_VERIFY_DEPTH || self.null_from > 0 {
                        return score;
                    }
                    // In zugzwang passing would be best, so confirm with real moves.
                    self.null_from = ply + 1 + 3 * (depth - reduction).max(0) as usize / 4;
                    let verified = self.search::<false>(board, beta - 1, beta, depth - reduction, ply, false);
                    self.null_from = 0;
                    if self.stopped {
                        return 0;
                    }
                    if verified >= beta {
                        return score;
                    }
                }
            }
        }
        // Without a table move ordering is poor, so spend less here and return later.
        if depth >= 4 && tt_move == Move::NONE && !singular_search && (PV || cut_node) {
            depth -= 1;
        }

        let moves = legal_moves(board);
        if moves.is_empty() {
            return if singular_search { alpha } else if in_check { ply as i32 - MATE } else { 0 };
        }
        let previous = (self.previous(ply), board.threats());
        let mut scores = self.score_moves(board, &moves, tt_move, previous);
        let mut order = Picker::new(&moves);
        let original_alpha = alpha;
        let mut best_score = -INFINITE;
        let mut best_move = Move::NONE;
        let mut searched = 0;
        let mut tried_quiets = MoveList::new();
        let mut tried_captures = MoveList::new();
        let mut skip_quiets = false;

        while let Some(m) = order.next(&mut scores) {
            if m == excluded {
                continue;
            }
            let quiet = m.is_quiet();
            if quiet && skip_quiets {
                continue;
            }
            let learned =
                if quiet { self.history.quiet(board, m, previous) } else { self.history.capture(board, m) };
            let base = self.reductions[depth.min(63) as usize][(searched as usize).min(63)];

            if !root && best_score > -MATE_BOUND && board.has_pieces() {
                let lmr_depth = (depth - base / 1024 + learned / 10000).max(0);
                if quiet {
                    if !PV && searched >= (3 + depth * depth) / (2 - improving as i32) {
                        skip_quiets = true;
                        continue;
                    }
                    if !in_check && lmr_depth <= 7 && static_eval + 110 + 95 * lmr_depth <= alpha {
                        skip_quiets = true;
                        continue;
                    }
                    if lmr_depth <= 4 && learned < -3500 * depth {
                        continue;
                    }
                    if lmr_depth <= 8 && !see_at_least(board, m, -25 * lmr_depth * lmr_depth) {
                        continue;
                    }
                } else if depth <= 7 && !see_at_least(board, m, -100 * depth) {
                    continue;
                }
            }

            let mut extension = 0;
            if let Some(e) = entry {
                if !root && m == tt_move && depth >= 7 && e.depth >= depth - 3 && ply < 2 * self.root_depth as usize
                    && matches!(e.bound, Bound::Lower | Bound::Exact) && tt_score.abs() < MATE_BOUND
                {
                    let target = tt_score - depth * 2;
                    self.frames[ply].excluded = m;
                    let score = self.search::<false>(board, target - 1, target, (depth - 1) / 2, ply, cut_node);
                    self.frames[ply].excluded = Move::NONE;
                    if self.stopped {
                        return 0;
                    }
                    if score < target {
                        extension = 1 + (!PV && score < target - 20) as i32;
                    } else if target >= beta {
                        return target; // several moves beat beta
                    } else if tt_score >= beta {
                        extension = -2;
                    } else if cut_node {
                        extension = -1;
                    }
                }
            }

            let nodes_before = self.nodes;
            let next = board.make(m);
            self.enter(board, &next, ply, Some(landing(board, m)));
            searched += 1;
            let new_depth = depth - 1 + extension;
            let mut score = -INFINITE;
            if depth >= 2 && searched > 1 + root as i32 {
                let mut r = base;
                r += cut_node as i32 * 1500;
                r -= tt_pv as i32 * 1024;
                r -= next.in_check() as i32 * 900;
                r += !improving as i32 * 500;
                r += (tt_move.is_capture() && quiet) as i32 * 700;
                r -= learned * 1024 / if quiet { 9000 } else { 7000 };
                if !quiet {
                    r -= 700;
                }
                let reduced = (new_depth - r / 1024).clamp(1.min(new_depth), new_depth);
                score = -self.search::<false>(&next, -alpha - 1, -alpha, reduced, ply + 1, true);
                if score > alpha && reduced < new_depth {
                    score = -self.search::<false>(&next, -alpha - 1, -alpha, new_depth, ply + 1, !cut_node);
                }
            } else if !PV || searched > 1 {
                score = -self.search::<false>(&next, -alpha - 1, -alpha, new_depth, ply + 1, !cut_node);
            }
            if PV && (searched == 1 || score > alpha) {
                score = -self.search::<true>(&next, -beta, -alpha, new_depth, ply + 1, false);
            }
            self.leave();
            if self.stopped {
                return 0;
            }
            if root {
                self.root_effort[m.0 as usize & 4095] += self.nodes - nodes_before;
            }

            if score > best_score {
                best_score = score;
                if score > alpha {
                    best_move = m;
                    alpha = score;
                    if PV {
                        self.extend_pv(ply, m);
                    }
                    if score >= beta {
                        break;
                    }
                }
            }
            if quiet { tried_quiets.push(m) } else { tried_captures.push(m) }
        }

        if searched == 0 {
            // Only possible when the sole legal move is excluded.
            return alpha;
        }
        if best_score >= beta {
            self.learn(board, best_move, depth, previous, &tried_quiets, &tried_captures);
        }
        if !singular_search {
            let bound = if best_score >= beta {
                Bound::Lower
            } else if best_score > original_alpha {
                Bound::Exact
            } else {
                Bound::Upper
            };
            self.shared.table.store(
                board.hash, best_move, to_table(best_score, ply), raw_eval, depth, bound, tt_pv,
            );
            let informative = match bound {
                Bound::Lower => best_score > static_eval,
                Bound::Upper => best_score < static_eval,
                _ => true,
            };
            if !in_check && !best_move.is_capture() && informative && best_score.abs() < MATE_BOUND {
                self.history.learn_correction(board, depth, best_score - static_eval);
            }
        }
        best_score
    }

    fn extend_pv(&mut self, ply: usize, m: Move) {
        let (head, tail) = self.pv.split_at_mut(ply + 1);
        head[ply].clear();
        head[ply].push(m);
        head[ply].extend_from_slice(&tail[0]);
    }

    fn learn(
        &mut self,
        board: &Board,
        best: Move,
        depth: i32,
        previous: Context,
        quiets: &[Move],
        captures: &[Move],
    ) {
        let bonus = (170 * depth - 50).min(1800);
        if best.is_quiet() {
            self.history.reward_quiet(board, best, previous, bonus);
            for &m in quiets {
                self.history.reward_quiet(board, m, previous, -bonus);
            }
        } else {
            self.history.reward_capture(board, best, bonus);
        }
        for &m in captures {
            self.history.reward_capture(board, m, -bonus);
        }
    }

    fn score_moves(
        &self,
        board: &Board,
        moves: &[Move],
        tt_move: Move,
        previous: Context,
    ) -> [i32; MAX_MOVES] {
        const GOOD_CAPTURE: i32 = 1 << 24;
        let mut scores = [0; MAX_MOVES];
        for (score, &m) in scores.iter_mut().zip(moves) {
            *score = if m == tt_move {
                i32::MAX
            } else if m.is_quiet() {
                self.history.quiet(board, m, previous)
            } else {
                let victim = board.captured(m).map_or(0, |kind| VALUES[kind]);
                let promotion = if m.is_promotion() { VALUES[m.promoted()] } else { 0 };
                let value = 16 * (victim + promotion) + self.history.capture(board, m) / 2;
                if see_at_least(board, m, -20) { GOOD_CAPTURE + value } else { value - GOOD_CAPTURE }
            };
        }
        scores
    }

    /// Resolves captures so the static evaluation is only used in calm positions.
    fn quiesce<const PV: bool>(&mut self, board: &Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.check_limits();
        if self.stopped {
            return 0;
        }
        if PV {
            self.pv[ply].clear();
        }
        if self.is_draw(board) {
            return 0;
        }
        let in_check = board.in_check();
        if ply >= MAX_PLY {
            return if in_check { 0 } else { self.evaluator.evaluate(board) };
        }
        let entry = self.shared.table.probe(board.hash);
        if let Some(e) = entry {
            let score = from_table(e.score, ply);
            if !PV && cuts(e.bound, score, alpha, beta) {
                return score;
            }
        }
        let mut raw_eval = NO_EVAL;
        let mut best_score = ply as i32 - MATE;
        let mut futility = -INFINITE;
        if !in_check {
            raw_eval = match entry {
                Some(e) if e.eval != NO_EVAL => e.eval,
                _ => self.evaluator.evaluate(board),
            };
            best_score = self.corrected(board, raw_eval);
            if best_score >= beta {
                return best_score;
            }
            alpha = alpha.max(best_score);
            futility = best_score + 150;
        }

        let moves = if in_check { legal_moves(board) } else { noisy_moves(board) };
        let previous = (self.previous(ply), if in_check { board.threats() } else { 0 });
        let mut scores = self.score_moves(board, &moves, entry.map_or(Move::NONE, |e| e.best), previous);
        let mut order = Picker::new(&moves);
        let mut best_move = Move::NONE;
        while let Some(m) = order.next(&mut scores) {
            if best_score > -MATE_BOUND {
                if in_check && m.is_quiet() {
                    continue;
                }
                if !in_check && futility <= alpha && !see_at_least(board, m, 1) {
                    best_score = best_score.max(futility);
                    continue;
                }
                if !see_at_least(board, m, -20) {
                    continue;
                }
            }
            let next = board.make(m);
            self.enter(board, &next, ply, Some(landing(board, m)));
            let score = -self.quiesce::<PV>(&next, -beta, -alpha, ply + 1);
            self.leave();
            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    best_move = m;
                    if PV {
                        self.extend_pv(ply, m);
                    }
                    if score >= beta {
                        break;
                    }
                }
            }
        }
        let bound = if best_score >= beta { Bound::Lower } else { Bound::Upper };
        let pv = entry.is_some_and(|e| e.pv);
        self.shared.table.store(board.hash, best_move, to_table(best_score, ply), raw_eval, 0, bound, pv);
        best_score
    }
}

/// Yields moves best first, sorting only as far as needed.
struct Picker {
    moves: [Move; MAX_MOVES],
    len: usize,
    next: usize,
}

impl Picker {
    fn new(list: &[Move]) -> Picker {
        let mut moves = [Move::NONE; MAX_MOVES];
        moves[..list.len()].copy_from_slice(list);
        Picker { moves, len: list.len(), next: 0 }
    }

    fn next(&mut self, scores: &mut [i32; MAX_MOVES]) -> Option<Move> {
        let best = (self.next..self.len).max_by_key(|&i| scores[i])?;
        self.moves.swap(self.next, best);
        scores.swap(self.next, best);
        self.next += 1;
        Some(self.moves[self.next - 1])
    }
}

fn cuts(bound: Bound, score: i32, alpha: i32, beta: i32) -> bool {
    match bound {
        Bound::Exact => true,
        Bound::Lower => score >= beta,
        Bound::Upper => score <= alpha,
        Bound::None => false,
    }
}

/// Mate scores are stored relative to the position rather than the root.
fn to_table(score: i32, ply: usize) -> i32 {
    match score {
        s if s > MATE_BOUND => s + ply as i32,
        s if s < -MATE_BOUND => s - ply as i32,
        s => s,
    }
}

fn from_table(score: i32, ply: usize) -> i32 {
    match score {
        s if s > MATE_BOUND => s - ply as i32,
        s if s < -MATE_BOUND => s + ply as i32,
        s => s,
    }
}
