#!/bin/bash
set -euo pipefail

BUILD_DIR=${BUILD_DIR:-Build}
DATA_DIR=${DATA_DIR:-Data}
RESULTS_DIR=${RESULTS_DIR:-Results/tests}

mkdir -p "$RESULTS_DIR"

normalize_output() {
  local f="$1"
  # Prima riga con info LRS
  header=$(grep -E "LRS|Longest Repeated Substring" "$f" | head -n1 \
    | sed -E '
      s/\r//g;
      s/.*posizione=([0-9]+), *lunghezza=([0-9]+).*/LRS: pos=\1 len=\2/;
      s/.*pos=([0-9]+)[ ,]+len=([0-9]+).*/LRS: pos=\1 len=\2/;
      s/.*len=([0-9]+)[ ,]+pos=([0-9]+).*/LRS: pos=\2 len=\1/;
    ')
  # Prima riga con la substring (seq/mpi "Substring:", cuda "LRS_text")
  sub=$(grep -E "Substring|LRS_text" "$f" | head -n1 \
    | sed -E 's/\r//g; s/.*(Substring:|LRS_text[^=]*=) *//; s/^"+|"+$//g')
  printf "%s\n%s\n" "$header" "$sub"
}


normalize_len() {
  local f="$1"
  grep -E "LRS|Longest Repeated Substring" "$f" | head -n1 \
    | sed -E '
      s/\r//g;
      s/.*lunghezza=([0-9]+).*/LEN:\1/;
      s/.*len=([0-9]+).*/LEN:\1/;
    '
}

echo "== TEST 1: 1MB =="
BIG="$DATA_DIR/1MB.txt"
if [[ ! -f "$BIG" ]]; then
  echo "File $BIG mancante. Esegui: make data"
  exit 1
fi

"$BUILD_DIR/sa_seq_O2"  "$BIG" > "$RESULTS_DIR/seq_big.out"
mpirun -np 2 "$BUILD_DIR/sa_mpi_O2" "$BIG" > "$RESULTS_DIR/mpi_big.out"
"$BUILD_DIR/sa_cuda_O2" "$BIG" > "$RESULTS_DIR/cuda_big.out"

normalize_len "$RESULTS_DIR/seq_big.out"   > "$RESULTS_DIR/seq_big.len"
normalize_len "$RESULTS_DIR/mpi_big.out"   > "$RESULTS_DIR/mpi_big.len"
normalize_len "$RESULTS_DIR/cuda_big.out"  > "$RESULTS_DIR/cuda_big.len"

diff -q "$RESULTS_DIR/seq_big.len" "$RESULTS_DIR/mpi_big.len"  || { echo "MPI (1MB) diverso da Seq!";  exit 1; }
diff -q "$RESULTS_DIR/seq_big.len" "$RESULTS_DIR/cuda_big.len" || { echo "CUDA (1MB) diverso da Seq!"; exit 1; }

echo "== Tutti i test superati ✅ =="
