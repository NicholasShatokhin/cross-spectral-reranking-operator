# Auxiliary CNN reverberation comparison (Tables 3-4)

This directory covers the separate 180-bin, 10 dB, tonal-source CNN/consistency comparison reported in manuscript Tables 3-4. It is distinct from the two final cross-spectral-operator sweeps.

- `paper_table3_anechoic.csv` and `paper_table4_reverberation_f1.csv` are the paper-level summary values synchronized with the manuscript.
- `diagnostics/` were regenerated with the current C++ implementation and confirm the stated full-tail calibration: mean measured T30 is approximately 0.294, 0.439, and 0.608 s for nominal 0.30/0.45/0.60 s using image orders 5/7/10; the first-frame energy fractions are approximately 57.7%, 36.9%, and 24.9%.
- `scripts/run_cnn_reverberation_sweep.sh` and `.ps1` reproduce the complete comparison and write repeat-wise outputs under `reproduced/`.
- `scripts/summarize_cnn_reverberation_sweep.py` validates repeat completeness and regenerates summary/pairwise tables.

The uploaded reproducibility snapshot did not contain the original repeat-wise CSVs for this auxiliary comparison, so the repository does not label these two paper-summary CSVs as raw data. The two operator sweeps under `results/final_*` do include their complete raw ten-repeat outputs.
