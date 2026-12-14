"""Print how every variable the project uses is coded in your copy of the PUMF.

Shows, for each variable: its role, how valid skips are replaced, which reserved
codes become missing, and the raw value counts; then the cleaned sample size, label
distribution and group sizes. Compare with the data dictionary when changing specs.

    python scripts/check_codes.py --dataset cchs --csv data/pumf_cchs.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gts.data import load_survey, read_raw, reserved_codes  # noqa: E402
from gts.specs import SPECS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=sorted(SPECS), required=True)
ap.add_argument("--csv", required=True)
a = ap.parse_args()
spec = SPECS[a.dataset]()

raw = read_raw(a.csv, spec)
print(f"{a.csv}: {len(raw):,} rows, {raw.shape[1]} columns\n")
roles = ([(c, "label item") for c in spec.label_items] + [(c, "fixed") for c in spec.fixed_ordinal +
         spec.fixed_nominal + spec.fixed_numeric] + [(c, "gameable") for c in spec.gameable] +
         [(c, "group") for c in spec.group_vars()] + [(c, "row filter") for c in spec.filter_vars])
for c, role in roles:
    if c not in raw.columns:
        print(f"!! {c} ({role}) NOT FOUND"); continue
    s = pd.to_numeric(raw[c], errors="coerce")
    sk, lo, hi = reserved_codes(c, spec) or (None, None, None)
    vc = s.value_counts(dropna=False).sort_index()
    shown = vc if len(vc) <= 15 else pd.concat([vc.head(8), vc.tail(5)])
    skip_note = f"valid skip {sk:g} -> {spec.valid_skip[c]:g}; " if c in spec.valid_skip else ""
    print(f"{c:10s} {role:10s} width {spec.widths.get(c)}  {skip_note}reserved {lo:g}-{hi:g} -> missing  "
          f"distinct values: {len(vc)}")
    print("    " + ", ".join(f"{k:g}: {v:,}" if pd.notna(k) else f"blank: {v:,}" for k, v in shown.items()))

df = load_survey(a.csv, spec)
print(f"\nAfter cleaning and filtering: {len(df):,} applicants")
print("Label (need) distribution:", df.y.value_counts().sort_index().to_dict())
for g in [c for c in df.columns if c.startswith("group:")]:
    print(f"{g}: {df[g].value_counts().to_dict()}")
