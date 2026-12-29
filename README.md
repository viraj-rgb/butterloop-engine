<h1 align="center">Butterloop</h1>

<p align="center"><b>A strong chess engine in under 1 MB, neural network included.</b><br>
Written from scratch in Rust by <a href="https://github.com/viraj-rgb">Viraj Gawande</a>. No dependencies.</p>

<p align="center">
<a href="https://github.com/viraj-rgb/butterloop-engine/actions/workflows/ci.yml"><img src="https://github.com/viraj-rgb/butterloop-engine/actions/workflows/ci.yml/badge.svg" alt="Tests"></a>
<a href="https://github.com/viraj-rgb/butterloop-engine/releases/latest"><img src="https://img.shields.io/github/v/release/viraj-rgb/butterloop-engine" alt="Latest release"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-blue" alt="MIT licence"></a>
</p>

| | Butterloop | Stockfish 19 |
|---|---:|---:|
| Program size, Windows | **0.88 MB** | 103 MB |
| Peak memory, 16 MB hash | **43 MB** | 325 MB |
| Rating | about 3,400 (our estimate) | 3628 (CCRL 40/15) |

Stockfish is much stronger, and Butterloop does not pretend otherwise. The goal is to get as close as possible
while staying tiny.

## Download

Get the program for Windows or Linux from the [latest release](https://github.com/viraj-rgb/butterloop-engine/releases/latest).
The Windows program is 0.88 MB and the Linux one 1.06 MB. Both need a 64-bit processor with AVX2, which covers most PCs made since 2013.

Butterloop is an engine, so it has no board of its own. Add it to a chess program that supports UCI, such as
[En Croissant](https://encroissant.org), [Cute Chess](https://github.com/cutechess/cutechess) or Arena, and play.

| Option | Default | Meaning |
|---|---:|---|
| `Hash` | 16 | Memory for remembered positions, in MB |
| `Threads` | 1 | Processor threads to use |
| `MoveOverhead` | 10 | Milliseconds kept in reserve for each move |

## Strength

400 games against each opponent, 8 seconds plus 0.08 per move, one thread:

| Opponent | CCRL 40/15 | Won | Drawn | Lost | Score |
|---|---:|---:|---:|---:|---:|
| Stash 37 | 3372 | 320 | 73 | 7 | **89.1%** |
| Stockfish 19, full strength | 3628 | 1 | 133 | 266 | **16.9%** |

**The rating is unofficial.** These results suggest 3350 to 3520, from fast games on one laptop. No rating list has
tested Butterloop yet. If you run one, results are very welcome.

More than 121,000 test games went into this version. The [development report](docs/development-report.pdf) has every
result with its margin of error, including the experiments that failed.

## How it works

- **Board:** bitboards, magic sliders, fully legal move generation.
- **Search:** principal variation search with a shared hash table, null move, late move reductions, singular
  extensions, correction history, threat-aware move history and multi-threading.
- **Evaluation:** a neural network, (768 mirrored → 768)×2 → 1×8, updated move by move. Input weights take 8 bits
  each, which keeps the network to 616 KB.

The whole engine is about 2,500 lines, one idea per file:

| File | Contents |
|---|---|
| [`search.rs`](src/search.rs) | How it looks ahead |
| [`nnue.rs`](src/nnue.rs) | How it judges a position |
| [`history.rs`](src/history.rs) | What it learns during a game |
| [`board.rs`](src/board.rs), [`movegen.rs`](src/movegen.rs), [`attacks.rs`](src/attacks.rs) | Rules of chess |
| [`tt.rs`](src/tt.rs), [`see.rs`](src/see.rs) | Hash table, capture exchanges |
| [`uci.rs`](src/uci.rs) | Talking to chess programs |

## Build it yourself

With [Rust](https://rustup.rs) 1.85 or newer:

```bash
git clone https://github.com/viraj-rgb/butterloop-engine
cd butterloop-engine
cargo build --release          # target/release/butterloop
cargo test                     # move counts, network, mates, time limits
cargo run --release -- bench   # speed test; always 537751 nodes in this version
```

To train a network you need an NVIDIA GPU with CUDA and training data in binpack format. Copy
`checkpoints/<name>-<superbatches>/quantised.bin` to `nets/butterloop.nnue` afterwards and rebuild.

```bash
bash scripts/train.sh my-net 200 data/*.binpack
BOOK=openings.epd bash scripts/match.sh 2000 8 tc=3+0.03 new=./new old=./old
```

## Contributing

Ideas, bug reports and games it played badly are all welcome in [issues](https://github.com/viraj-rgb/butterloop-engine/issues).
Changes to how it plays need a match against the current version. Please include the games, score and margin of error.

## Credits

- **Training data:** public [Leela Chess Zero](https://lczero.org) self-play positions, prepared by
  [linrock](https://huggingface.co/linrock) (T77 and T79). Experiments also used
  [adamtwiss's T91 set](https://huggingface.co/datasets/adamtwiss/t91-binpacks-filtered) (ODbL).
- **Trainer:** [bullet](https://github.com/jw1912/bullet) by jw1912.
- **Testing:** [fastchess](https://github.com/Disservin/fastchess), Stash and Stockfish as opponents.
- **Ideas:** the [Chess Programming Wiki](https://www.chessprogramming.org) and the open engine community.

Butterloop contains no code or networks from other engines. The code was written with the help of an AI assistant
(Claude), directed by Viraj Gawande.

## Licence

[MIT](LICENSE) © 2026 Viraj Gawande
