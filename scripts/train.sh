#!/bin/bash
# Trains the network used by the engine. Needs an NVIDIA GPU with CUDA.
# usage: train.sh <net id> <superbatches> <file.binpack>...
set -euo pipefail
[ $# -ge 3 ] || { sed -n 2,3p "$0"; exit 2; }
export BUTTERLOOP_MINI=1 BUTTERLOOP_HIDDEN=768
cd "$(dirname "$0")/.."
cargo run --release --manifest-path trainer/Cargo.toml -- "$@"
