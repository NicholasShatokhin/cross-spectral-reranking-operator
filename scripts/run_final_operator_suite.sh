#!/usr/bin/env bash
set -euo pipefail
PRESET="${1:-smoke}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"$ROOT/scripts/run_final_anechoic_snr_sweep.sh" "$PRESET"
"$ROOT/scripts/run_final_rt60_boundary_sweep.sh" "$PRESET"
echo "Both final operator experiments completed."
