#!/usr/bin/env bash
# Final calibrated boundary sweep for the direct-path cross-spectral operator.
# Conditions are labelled by measured T30, not by the nominal Sabine/ISM input.
set -euo pipefail
PRESET="${1:-smoke}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXE="$ROOT/doa_estimator"
SRC="$ROOT/src/doa_estimator.cpp"
RESULTS="$ROOT/results/final_t30_boundary_sweep"
case "$PRESET" in
  smoke) TRAIN=24; VAL=16; TEST=24; EPOCHS=1; REPEATS=1; CHANNELS=4; GRID=90;;
  pilot) TRAIN=600; VAL=400; TEST=800; EPOCHS=10; REPEATS=3; CHANNELS=16; GRID=360;;
  paper) TRAIN=3000; VAL=2000; TEST=4000; EPOCHS=15; REPEATS=10; CHANNELS=16; GRID=360;;
  *) echo "Usage: $0 [smoke|pilot|paper]" >&2; exit 2;;
esac

if [[ ! -x "$EXE" || "$SRC" -nt "$EXE" ]]; then
  g++ -O2 -std=c++17 -o "$EXE" "$SRC"
fi
rm -rf "$RESULTS"
mkdir -p "$RESULTS/diagnostics"
MANIFEST="$RESULTS/boundary_manifest.csv"

# tag:target measured T30:nominal RT60 input:image-source order
# These values were calibrated for room 6x5x3 m, source distance 1.2 m.
SPECS=(
  "t30_0.000:0.000:0.000:0"
  "t30_0.100:0.100:0.150:3"
  "t30_0.150:0.150:0.180:5"
  "t30_0.175:0.175:0.200:4"
  "t30_0.200:0.200:0.220:4"
  "t30_0.225:0.225:0.240:4"
  "t30_0.300:0.300:0.300:5"
)
THRESHOLDS="0.30,0.40,0.50,0.60"

for SPEC in "${SPECS[@]}"; do
  IFS=: read -r TAG TARGET NOMINAL ORDER <<< "$SPEC"
  RIR=()
  if [[ "$TARGET" == "0.000" ]]; then
    python3 "$ROOT/scripts/check_t30_gate.py" \
      --manifest "$MANIFEST" --tag "$TAG" --target 0 --nominal 0 --order 0 --anechoic
  else
    DIAG="$RESULTS/diagnostics/${TAG}.csv"
    "$EXE" --rir_diagnostic_csv "$DIAG" \
      --use_rir --rir_rt60 "$NOMINAL" --rir_order "$ORDER" \
      --src_dist 1.2 --room_lx 6 --room_ly 5 --room_lz 3 >/dev/null 2>&1
    python3 "$ROOT/scripts/check_t30_gate.py" \
      --manifest "$MANIFEST" --tag "$TAG" --target "$TARGET" \
      --nominal "$NOMINAL" --order "$ORDER" --diag "$DIAG" --tolerance 0.08
    RIR=(--use_rir --rir_rt60 "$NOMINAL" --rir_order "$ORDER")
  fi

  OUT="$RESULTS/$TAG/direct"
  mkdir -p "$OUT"
  echo "=== Final calibrated boundary: $TAG (nominal RT60=$NOMINAL, order=$ORDER) ==="
  (
    cd "$OUT"
    "$EXE" --article_cnn_fair "${RIR[@]}" \
      --src_dist 1.2 --room_lx 6 --room_ly 5 --room_lz 3 \
      --signal_mode harmonic \
      --train "$TRAIN" --val "$VAL" --test "$TEST" \
      --epochs "$EPOCHS" --repeats "$REPEATS" \
      --nsrc_exact 3 --snr 10 --seed 12345 \
      --cnn_grid "$GRID" --cnn_channels "$CHANNELS" --cnn_sigma 3 \
      --min_sep_deg 10 --threshold_list "$THRESHOLDS" \
      --cs_rerank --cs_bins 24 --cs_candidates 8 --cs_ridge 1e-5 \
      --fair_prefix result >run_stdout.txt 2>run_stderr.txt
  )
done

python3 "$ROOT/scripts/summarize_final_operator_sweep.py" "$RESULTS" \
  --kind t30 --expected-repeats "$REPEATS"
echo "Final calibrated T30 boundary sweep complete: $RESULTS"
