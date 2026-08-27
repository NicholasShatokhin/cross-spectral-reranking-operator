# Cross-Spectral Reranking for Multi-Source DOA

This repository accompanies the paper **“Cross-Spectral Reranking and Compact CNN Refinement for Multi-Source DOA.”**

Public repository: https://github.com/NicholasShatokhin/cross-spectral-reranking-operator

It contains the C++ implementation, complete raw results for the two cross-spectral-operator sweeps, calibrated T30 diagnostics, regenerable statistical summaries, an auxiliary CNN reverberation reproduction protocol, and synchronized manuscript sources.

## Experiments represented here

### 1. Anechoic operator SNR sweep
SNR = -10, -5, 0, 5, 10, 20, and 30 dB. Complete ten-repeat raw outputs are under `results/final_anechoic_snr_sweep/`.

### 2. Calibrated operator T30-boundary sweep
Measured T30 = 0, 0.1015, 0.1463, 0.1741, 0.2004, 0.2234, and 0.2964 s. Complete ten-repeat raw outputs, calibration manifest, and RIR diagnostics are under `results/final_t30_boundary_sweep/`.

### 3. Auxiliary CNN reverberation comparison
The separate 180-bin tonal-source comparison used in manuscript Tables 3-4 is documented under `results/cnn_reverberation_companion/`. The current code reproduces its RIR calibration and the supplied scripts reproduce the full experiment. The original repeat-wise CSVs for this auxiliary sweep were not present in the uploaded reproducibility snapshot; therefore its synchronized paper summary tables are explicitly labelled as summary data rather than raw data.

All paper protocols use exactly three simultaneous sources, disjoint train/validation/test seeds, validation-only peak-threshold selection, and paired repetitions. The operator paper runs use 3000/2000/4000 train/validation/test examples, 15 CNN epochs where applicable, and ten repetitions.

## Requirements

- C++17 compiler (`g++` or compatible)
- Python 3.10+
- Python packages in `requirements.txt`

```bash
python3 -m pip install -r requirements.txt
```

## Build and operator regression test

Linux / Git Bash:

```bash
g++ -O2 -std=c++17 -o doa_estimator src/doa_estimator.cpp
python3 scripts/test_cross_spectral_operator.py --exe ./doa_estimator
```

Windows PowerShell:

```powershell
g++ -O2 -std=c++17 -o doa_estimator.exe .\src\doa_estimator.cpp
python .\scripts\test_cross_spectral_operator.py --exe .\doa_estimator.exe
```

The regression must end with `cross-spectral operator regression test passed`. In the checked snapshot the oracle residual is about `8.76e-4`, the initial SRP-candidate residual about `3.28e-3`, and reranked F1 is `1.000`.

## Reproduce the two operator suites

Smoke test:

```bash
bash scripts/run_final_operator_suite.sh smoke
```

Full paper runs:

```bash
bash scripts/run_final_operator_suite.sh paper
```

PowerShell equivalents:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_final_operator_suite.ps1 -Preset smoke
powershell -ExecutionPolicy Bypass -File .\scripts\run_final_operator_suite.ps1 -Preset paper
```

The suites can also be run separately with `run_final_anechoic_snr_sweep.*` and `run_final_rt60_boundary_sweep.*`.

## Validate included operator results

```bash
python3 scripts/summarize_final_operator_sweep.py \
  results/final_anechoic_snr_sweep --kind snr --expected-repeats 10

python3 scripts/summarize_final_operator_sweep.py \
  results/final_t30_boundary_sweep --kind t30 --expected-repeats 10
```

Each operator results directory contains:

- `final_canonical_rows.csv` - validated repeat-wise rows;
- `final_summary.csv` - means and t-based confidence intervals;
- `final_paired_differences.csv` - paired repeat-wise method comparisons;
- `final_report.md` - generated human-readable summary;
- raw per-condition `result_test_results.csv`, validation threshold sweeps, seed manifests, and run logs.

The T30 suite additionally contains `boundary_manifest.csv` and calibrated RIR diagnostics under `diagnostics/`.

## Reproduce the auxiliary CNN reverberation comparison

```bash
bash scripts/run_cnn_reverberation_sweep.sh smoke
# Full paper-size run:
bash scripts/run_cnn_reverberation_sweep.sh paper
```

PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_cnn_reverberation_sweep.ps1 -Preset smoke
powershell -ExecutionPolicy Bypass -File .\scripts\run_cnn_reverberation_sweep.ps1 -Preset paper
```

The script uses a 6x5x3 m room, 2.0 m source radius, tonal sources at 10 dB, a 180-bin angular grid, and calibrated image orders 5/7/10 for nominal 0.30/0.45/0.60 s reverberation conditions.

## Repository structure

```text
src/       C++ implementation and simulator
scripts/   final-run, validation, and auxiliary reproduction scripts
results/   complete operator outputs + auxiliary CNN companion material
paper/     synchronized LaTeX, PDF, DOCX, bibliography, template, and figures
```

## Interpretation boundary

The reported crossover near measured T30 = 0.17 s is specific to the evaluated array, room family, source model, source count, SNR, and angular grids. The SNR and T30 operator suites use different angular grids and support paired conclusions within each suite; their absolute scores should not be merged into a single two-dimensional response surface.

## License

MIT License

Copyright (c) 2026 Mykola Shatokhin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.