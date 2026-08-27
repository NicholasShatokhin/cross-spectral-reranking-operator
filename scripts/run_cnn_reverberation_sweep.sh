#!/usr/bin/env bash
# Auxiliary CNN/consistency reverberation comparison reported in Tables 3-4.
# Uses the current full-tail RIR implementation and explicit calibrated image orders.
set -euo pipefail
PRESET="${1:-smoke}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXE="$ROOT/doa_estimator"
SRC="$ROOT/src/doa_estimator.cpp"
RESULTS="$ROOT/results/cnn_reverberation_companion/reproduced"
case "$PRESET" in
  smoke) TRAIN=24; VAL=16; TEST=24; EPOCHS=1; REPEATS=1; CHANNELS=4 ;;
  paper) TRAIN=3000; VAL=2000; TEST=4000; EPOCHS=15; REPEATS=10; CHANNELS=16 ;;
  *) echo "Usage: $0 [smoke|paper]" >&2; exit 2 ;;
esac
if [[ ! -x "$EXE" || "$SRC" -nt "$EXE" ]]; then
  g++ -O2 -std=c++17 -o "$EXE" "$SRC"
fi
rm -rf "$RESULTS"
mkdir -p "$RESULTS/diagnostics"
THRESHOLDS="0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70"
# tag:nominal RT60:image-source order. Orders reproduce mean measured T30
# values near 0.294, 0.439, and 0.608 s in the 6x5x3 m, 2.0 m-radius setup.
SPECS=(
  "anechoic:0:0"
  "rt60_0.30:0.30:5"
  "rt60_0.45:0.45:7"
  "rt60_0.60:0.60:10"
)
for SPEC in "${SPECS[@]}"; do
  IFS=: read -r TAG RT60 ORDER <<< "$SPEC"
  RIR=()
  if [[ "$RT60" != "0" ]]; then
    DIAG="$RESULTS/diagnostics/${TAG}.csv"
    "$EXE" --rir_diagnostic_csv "$DIAG" \
      --use_rir --rir_rt60 "$RT60" --rir_order "$ORDER" --rir_az_bins 720 \
      --src_dist 2.0 --room_lx 6 --room_ly 5 --room_lz 3 >/dev/null 2>&1
    RIR=(--use_rir --rir_rt60 "$RT60" --rir_order "$ORDER" --rir_az_bins 720)
  fi
  for VARIANT in plain geometry; do
    EXTRA=()
    [[ "$VARIANT" == geometry ]] && EXTRA=(--cnn_phys --w_phys 0.15)
    OUT="$RESULTS/$TAG/$VARIANT"
    mkdir -p "$OUT"
    echo "=== CNN companion: $TAG / $VARIANT ==="
    (
      cd "$OUT"
      "$EXE" --article_cnn_fair "${RIR[@]}" "${EXTRA[@]}" \
        --src_dist 2.0 --room_lx 6 --room_ly 5 --room_lz 3 \
        --signal_mode tonal \
        --train "$TRAIN" --val "$VAL" --test "$TEST" \
        --epochs "$EPOCHS" --repeats "$REPEATS" \
        --nsrc_exact 3 --snr 10 --seed 12345 \
        --cnn_grid 180 --cnn_channels "$CHANNELS" --cnn_sigma 3 \
        --min_sep_deg 10 --threshold_list "$THRESHOLDS" \
        --fair_prefix result >run_stdout.txt 2>run_stderr.txt
    )
  done
done
python3 "$ROOT/scripts/summarize_cnn_reverberation_sweep.py" "$RESULTS" --expected-repeats "$REPEATS"
echo "CNN reverberation companion sweep complete: $RESULTS"
