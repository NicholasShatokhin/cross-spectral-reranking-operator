#!/usr/bin/env python3
"""Strict summarizer for the two final operator experiments.

Unlike the exploratory summarizers, this script accepts only the six methods
fixed for the reported paper run and fails on incomplete conditions.
"""
from __future__ import annotations
import argparse
import math
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

METHODS = [
    "srp_phat_fair",
    "cnn_srp_plain",
    "consistency_only",
    "srp_x_consistency",
    "srp_cross_spectral_rerank",
    "cnn_srp_plain_cross_spectral_rerank",
]
LABELS = {
    "srp_phat_fair": "SRP-PHAT",
    "cnn_srp_plain": "CNN-plain",
    "consistency_only": "consistency-only",
    "srp_x_consistency": "SRP×consistency",
    "srp_cross_spectral_rerank": "SRP + cross-spectral operator",
    "cnn_srp_plain_cross_spectral_rerank": "CNN + cross-spectral operator",
}
METRICS = [
    "precision_5", "recall_5", "f1_5", "matched_mae_deg",
    "pmae5_deg", "source_count_mae", "mean_predictions",
    "frontend_ms_per_sample", "post_ms_per_sample", "total_ms_per_sample",
]
PAIR_MAP = [
    ("srp_cross_spectral_rerank", "srp_phat_fair", "operator gain over SRP"),
    ("cnn_srp_plain_cross_spectral_rerank", "cnn_srp_plain", "operator gain over CNN"),
    ("consistency_only", "srp_phat_fair", "consistency gain over SRP"),
    ("srp_x_consistency", "srp_phat_fair", "SRP×consistency gain over SRP"),
    ("srp_cross_spectral_rerank", "consistency_only", "operator vs consistency"),
]

def ci95(values):
    a = pd.to_numeric(values, errors="coerce").dropna().to_numpy(float)
    if len(a) == 0:
        return math.nan, math.nan, math.nan, 0
    mean = float(a.mean())
    if len(a) == 1:
        return mean, math.nan, math.nan, 1
    se = float(a.std(ddof=1) / np.sqrt(len(a)))
    q = float(student_t.ppf(0.975, len(a)-1))
    return mean, mean-q*se, mean+q*se, len(a)

def condition_tag(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    # Expected structure ROOT/<condition>/direct/result_test_results.csv.
    if len(rel.parts) < 3:
        raise SystemExit(f"Unexpected result path: {rel}")
    return rel.parts[0]

def load(root: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(root.rglob("result_test_results.csv")):
        d = pd.read_csv(p)
        if "split" in d.columns:
            d = d[d["split"].astype(str) == "test"].copy()
        if d.empty:
            continue
        d["condition_tag"] = condition_tag(p, root)
        d["source_file"] = str(p.relative_to(root)).replace("\\", "/")
        frames.append(d)
    if not frames:
        raise SystemExit(f"No non-empty result_test_results.csv files below {root}")
    d = pd.concat(frames, ignore_index=True)
    d = d[d["method"].astype(str).isin(METHODS)].copy()
    if d.empty:
        raise SystemExit("No paper-run methods found")
    d["method_label"] = d["method"].map(LABELS)
    return d

def attach_condition(df: pd.DataFrame, kind: str, root: Path) -> tuple[pd.DataFrame, str]:
    if kind == "snr":
        if "snr_db" not in df.columns:
            raise SystemExit("SNR result rows lack snr_db")
        df["condition_value"] = pd.to_numeric(df["snr_db"], errors="raise")
        return df, "snr_db"
    manifest = root / "boundary_manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"Missing boundary calibration manifest: {manifest}")
    m = pd.read_csv(manifest)
    req = {"condition_tag", "target_t30_s", "measured_t30_s", "nominal_rt60_s", "rir_order"}
    missing = req - set(m.columns)
    if missing:
        raise SystemExit(f"Boundary manifest missing columns: {sorted(missing)}")
    if m["condition_tag"].duplicated().any():
        raise SystemExit("Boundary manifest contains duplicate condition_tag values")
    df = df.merge(m, on="condition_tag", how="left", validate="many_to_one")
    if df["measured_t30_s"].isna().any():
        bad = sorted(df.loc[df["measured_t30_s"].isna(), "condition_tag"].unique())
        raise SystemExit(f"No calibration row for conditions: {bad}")
    df["condition_value"] = pd.to_numeric(df["measured_t30_s"], errors="raise")
    return df, "measured_t30_s"

def validate(df: pd.DataFrame, expected_repeats: int) -> pd.DataFrame:
    # Defensive deduplication is followed by a strict completeness test.
    df = df.sort_values(["condition_value", "method", "repeat", "source_file"])
    dup = df.duplicated(["condition_tag", "method", "repeat"], keep=False)
    if dup.any():
        rows = df.loc[dup, ["condition_tag", "method", "repeat", "source_file"]]
        raise SystemExit("Duplicate final rows detected:\n" + rows.to_string(index=False))
    observed_conditions = sorted(df["condition_tag"].unique())
    problems = []
    for tag in observed_conditions:
        g = df[df["condition_tag"] == tag]
        absent = [m for m in METHODS if m not in set(g["method"])]
        if absent:
            problems.append(f"{tag}: missing methods {absent}")
        for method in METHODS:
            reps = sorted(pd.to_numeric(g.loc[g["method"] == method, "repeat"], errors="coerce").dropna().astype(int).unique())
            if len(reps) != expected_repeats:
                problems.append(f"{tag}/{method}: expected {expected_repeats} repeats, found {len(reps)} ({reps})")
    if problems:
        raise SystemExit("Final-run completeness check failed:\n- " + "\n- ".join(problems))
    return df

def summarize(df: pd.DataFrame, condition_name: str) -> pd.DataFrame:
    rows = []
    group_cols = ["condition_tag", "condition_value", "method", "method_label"]
    for keys, g in df.groupby(group_cols, dropna=False):
        rec = dict(zip(group_cols, keys))
        rec["repeats"] = int(g["repeat"].nunique())
        if condition_name == "measured_t30_s":
            for c in ["target_t30_s", "measured_t30_s", "nominal_rt60_s", "rir_order", "relative_deviation"]:
                rec[c] = g[c].iloc[0]
        else:
            rec["snr_db"] = g["snr_db"].iloc[0]
        for metric in METRICS:
            if metric in g.columns:
                mean, lo, hi, n = ci95(g[metric])
                rec[f"{metric}_mean"] = mean
                rec[f"{metric}_ci95_low"] = lo
                rec[f"{metric}_ci95_high"] = hi
                rec[f"{metric}_n"] = n
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["condition_value", "method_label"])

def paired(df: pd.DataFrame, condition_name: str) -> pd.DataFrame:
    rows = []
    for (tag, value), g in df.groupby(["condition_tag", "condition_value"]):
        for target, reference, comparison in PAIR_MAP:
            t = g[g["method"] == target]
            r = g[g["method"] == reference]
            merged = t.merge(r, on="repeat", suffixes=("_target", "_reference"), validate="one_to_one")
            for metric in METRICS:
                a, b = f"{metric}_target", f"{metric}_reference"
                if a not in merged.columns or b not in merged.columns:
                    continue
                diff = pd.to_numeric(merged[a], errors="coerce") - pd.to_numeric(merged[b], errors="coerce")
                mean, lo, hi, n = ci95(diff)
                rows.append({
                    "condition_tag": tag,
                    condition_name: value,
                    "comparison": comparison,
                    "target": target,
                    "reference": reference,
                    "metric": metric,
                    "repeats": n,
                    "mean_difference": mean,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "significant": bool(n > 1 and math.isfinite(lo) and (lo > 0 or hi < 0)),
                })
    return pd.DataFrame(rows).sort_values([condition_name, "comparison", "metric"])

def make_report(summary: pd.DataFrame, pairs: pd.DataFrame, condition_name: str, expected_repeats: int) -> str:
    title = "Anechoic SNR sweep" if condition_name == "snr_db" else "Calibrated T30 boundary sweep"
    lines = [f"# {title}", "", f"Completeness gate: all paper-run methods have {expected_repeats} repeats per condition.", ""]
    cols = [condition_name, "method_label", "repeats", "f1_5_mean", "f1_5_ci95_low", "f1_5_ci95_high", "matched_mae_deg_mean", "pmae5_deg_mean"]
    if condition_name == "measured_t30_s":
        cols = ["target_t30_s", "measured_t30_s", "nominal_rt60_s", "rir_order"] + cols[1:]
    lines += [summary[[c for c in cols if c in summary.columns]].to_markdown(index=False), ""]
    q = pairs[(pairs["comparison"].isin(["operator gain over SRP", "operator gain over CNN"])) & (pairs["metric"].isin(["f1_5", "matched_mae_deg", "pmae5_deg"]))]
    lines += ["## Primary paired differences (target − reference)", "", q.to_markdown(index=False), ""]
    lines += ["For precision/recall/F1, positive differences are better. For MAE metrics, negative differences are better."]
    return "\n".join(lines)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--kind", choices=["snr", "t30"], required=True)
    ap.add_argument("--expected-repeats", type=int, required=True)
    args = ap.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    df = load(args.root)
    df, condition_name = attach_condition(df, args.kind, args.root)
    df = validate(df, args.expected_repeats)
    summary = summarize(df, condition_name)
    pairs = paired(df, condition_name)
    df.to_csv(args.root / "final_canonical_rows.csv", index=False)
    summary.to_csv(args.root / "final_summary.csv", index=False)
    pairs.to_csv(args.root / "final_paired_differences.csv", index=False)
    (args.root / "final_report.md").write_text(make_report(summary, pairs, condition_name, args.expected_repeats), encoding="utf-8")
    print(f"Final summaries written to {args.root}")
    print(f"rows={len(df)}, summary={len(summary)}, paired={len(pairs)}")

if __name__ == "__main__":
    main()
