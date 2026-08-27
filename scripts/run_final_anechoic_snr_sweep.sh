#!/usr/bin/env bash
# Final paper-defined anechoic SNR sweep.
# Runs only the direct cross-spectral operator and the baselines emitted by the
# same fair-protocol invocation. Exploratory robust/coherence variants are not
# part of the final experiment.
set -euo pipefail
PRESET="${1:-smoke}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXE="$ROOT/doa_estimator"
SRC="$ROOT/src/doa_estimator.cpp"
RESULTS="$ROOT/results/final_anechoic_snr_sweep"
case "$PRESET" in
  smoke) TRAIN=24; VAL=16; TEST=24; EPOCHS=1; REPEATS=1; CHANNELS=4; SNRS=(-5 10);;
  pilot) TRAIN=600; VAL=400; TEST=800; EPOCHS=10; REPEATS=3; CHANNELS=16; SNRS=(-10 -5 0 5 10 20);;
  paper) TRAIN=3000; VAL=2000; TEST=4000; EPOCHS=15; REPEATS=10; CHANNELS=16; SNRS=(-10 -5 0 5 10 20 30);;
  *) echo "Usage: $0 [smoke|pilot|paper]" >&2; exit 2;;
esac

if [[ ! -x "$EXE" || "$SRC" -nt "$EXE" ]]; then
  g++ -O2 -std=c++17 -o "$EXE" "$SRC"
fi
rm -rf "$RESULTS"
mkdir -p "$RESULTS"

THRESHOLDS="0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70"
printf 'preset,train,val,test,epochs,repeats,cnn_grid,cnn_channels,signal_mode,nsrc_exact,snr_values\n' > "$RESULTS/protocol_manifest.csv"
printf '%s,%s,%s,%s,%s,%s,180,%s,harmonic,3,"%s"\n' \
  "$PRESET" "$TRAIN" "$VAL" "$TEST" "$EPOCHS" "$REPEATS" "$CHANNELS" "${SNRS[*]}" \
  >> "$RESULTS/protocol_manifest.csv"

for SNR in "${SNRS[@]}"; do
  OUT="$RESULTS/snr_${SNR}/direct"
  mkdir -p "$OUT"
  echo "=== Final anechoic SNR=${SNR} dB ==="
  (
    cd "$OUT"
    "$EXE" --article_cnn_fair \
      --train "$TRAIN" --val "$VAL" --test "$TEST" \
      --epochs "$EPOCHS" --repeats "$REPEATS" \
      --nsrc_exact 3 --snr "$SNR" --seed 12345 \
      --cnn_grid 180 --cnn_channels "$CHANNELS" --cnn_sigma 3 \
      --min_sep_deg 10 --threshold_list "$THRESHOLDS" \
      --signal_mode harmonic \
      --cs_rerank --cs_bins 24 --cs_candidates 8 --cs_ridge 1e-5 \
      --fair_prefix result >run_stdout.txt 2>run_stderr.txt
  )
done

python3 "$ROOT/scripts/summarize_final_operator_sweep.py" "$RESULTS" \
  --kind snr --expected-repeats "$REPEATS"
echo "Final anechoic SNR sweep complete: $RESULTS"
