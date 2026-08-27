#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import tempfile


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, required=True)
    args = ap.parse_args()
    exe = args.exe.resolve()
    if not exe.exists():
        raise SystemExit(f"executable not found: {exe}")

    with tempfile.TemporaryDirectory(prefix="cs_operator_test_") as td:
        prefix = Path(td) / "result"
        cmd = [
            str(exe), "--article_cnn_fair", "--cnn_cross_spectral", "--w_cs", "0",
            "--cs_bins", "24", "--cs_rerank", "--cs_candidates", "8",
            "--train", "8", "--val", "8", "--test", "24", "--epochs", "1",
            "--repeats", "1", "--nsrc_exact", "1", "--cnn_grid", "180",
            "--cnn_channels", "4", "--cnn_ksize", "5", "--threshold_list", "0.3",
            "--fair_prefix", str(prefix), "--seed", "321", "--signal_mode", "harmonic",
            "--snr", "30", "--min_sep_deg", "10",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr)
            raise SystemExit(f"operator smoke command failed with code {proc.returncode}")

        diag = read_rows(Path(str(prefix) + "_cross_spectral_diagnostics.csv"))
        tests = read_rows(Path(str(prefix) + "_test_results.csv"))
        srp_diag = next(r for r in diag if r["method"] == "srp_phat_fair")
        oracle = float(srp_diag["oracle_operator_residual"])
        srp_res = float(srp_diag["mean_operator_residual"])
        rerank = next(r for r in tests if r["method"] == "srp_cross_spectral_rerank")
        rerank_f1 = float(rerank["f1_5"])

        if not oracle < 0.02:
            raise SystemExit(f"oracle residual too large: {oracle}; phase/sign or NNLS is broken")
        if not srp_res < 0.08:
            raise SystemExit(f"accurate SRP direction has excessive residual: {srp_res}")
        if not rerank_f1 >= 0.80:
            raise SystemExit(f"single-source operator reranking failed: F1={rerank_f1}")

        print("cross-spectral operator regression test passed")
        print(f"oracle residual={oracle:.6g}, SRP residual={srp_res:.6g}, rerank F1={rerank_f1:.3f}")


if __name__ == "__main__":
    main()
