#!/bin/bash
# Plays two engines against each other with fastchess (https://github.com/Disservin/fastchess).
# usage: match.sh <games> <concurrency> <limit, e.g. "tc=3+0.03" or "nodes=20000"> <name=program> <name=program>
# Set FASTCHESS to the fastchess program and BOOK to an EPD file of openings.
set -euo pipefail
[ $# -eq 5 ] || { sed -n 2,4p "$0"; exit 2; }
: "${BOOK:?set BOOK to an EPD file of openings}"
games=$1; jobs=$2; limit=$3
[[ $limit == tc=* ]] || limit="$limit tc=inf"
"${FASTCHESS:-fastchess}" -engine "name=${4%%=*}" "cmd=${4#*=}" -engine "name=${5%%=*}" "cmd=${5#*=}" \
  -each $limit timemargin=100 option.Hash=16 \
  -openings "file=$BOOK" format=epd order=random \
  -rounds $((games / 2)) -repeat -concurrency "$jobs" -recover \
  -draw movenumber=40 movecount=8 score=10 -resign movecount=3 score=600 \
  -pgnout file=match.pgn
