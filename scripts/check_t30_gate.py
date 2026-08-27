#!/usr/bin/env python3
"""Validate realised T30 and append a calibrated condition to a manifest."""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
import pandas as pd

FIELDS = [
    "condition_tag", "target_t30_s", "measured_t30_s",
    "nominal_rt60_s", "rir_order", "relative_deviation", "diagnostic_file",
]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--target", type=float, required=True)
    ap.add_argument("--nominal", type=float, required=True)
    ap.add_argument("--order", type=int, required=True)
    ap.add_argument("--diag", type=Path)
    ap.add_argument("--tolerance", type=float, default=0.08)
    ap.add_argument("--anechoic", action="store_true")
    args = ap.parse_args()

    if args.anechoic:
        measured = 0.0
        deviation = 0.0
        diag_name = ""
    else:
        if args.diag is None or not args.diag.exists():
            raise SystemExit(f"Missing RIR diagnostic CSV: {args.diag}")
        d = pd.read_csv(args.diag)
        if "estimated_t30_s" not in d.columns:
            raise SystemExit(f"Diagnostic lacks estimated_t30_s: {args.diag}")
        vals = pd.to_numeric(d["estimated_t30_s"], errors="coerce").dropna()
        if vals.empty:
            raise SystemExit(
                f"T30 could not be estimated for {args.tag}. "
                "Use a longer/stronger calibrated RIR condition."
            )
        measured = float(vals.mean())
        deviation = abs(measured - args.target) / max(abs(args.target), 1e-12)
        try:
            diag_name = str(args.diag.resolve().relative_to(args.manifest.parent.resolve()))
        except Exception:
            diag_name = args.diag.name
        print(
            f"{args.tag}: target T30={args.target:.3f}s, "
            f"measured={measured:.6f}s, deviation={100.0*deviation:.2f}%"
        )
        if not math.isfinite(measured) or deviation > args.tolerance:
            raise SystemExit(
                f"T30 calibration gate failed for {args.tag}: "
                f"{measured:.6f}s vs {args.target:.6f}s "
                f"(tolerance {100.0*args.tolerance:.1f}%)"
            )

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    write_header = not args.manifest.exists() or args.manifest.stat().st_size == 0
    with args.manifest.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerow({
            "condition_tag": args.tag,
            "target_t30_s": f"{args.target:.9g}",
            "measured_t30_s": f"{measured:.12g}",
            "nominal_rt60_s": f"{args.nominal:.9g}",
            "rir_order": args.order,
            "relative_deviation": f"{deviation:.12g}",
            "diagnostic_file": diag_name,
        })

if __name__ == "__main__":
    main()
