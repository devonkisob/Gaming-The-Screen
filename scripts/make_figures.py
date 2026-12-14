"""Redraw every figure (and its summary CSV) from the saved experiment CSVs, without
rerunning any experiment.

    python scripts/make_figures.py --dataset cchs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gts import plots as P  # noqa: E402
from gts import experiments as E  # noqa: E402


def main() -> None:
    """Find each experiment's raw CSV in results/<dataset>/ and redraw its figures."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out) / a.dataset
    # raw CSV -> list of (figure function, summary CSV name)
    jobs = {"base_why_ml.csv": [(P.fig_base, "fig_why_ml.csv")],
            "e1_models.csv": [(P.fig_e1, "fig_e1_benefit_lost.csv"),
                              (P.fig_e1_penalty, "fig_e1_gaming_penalty.csv")],
            "e2_groups.csv": [(P.fig_e2, "fig_e2_group_slots.csv")],
            "e2a_groups.csv": [(P.fig_e2a_groups, "fig_e2a_group_slots.csv"),
                               (P.fig_e2a_who_pays, "fig_e2a_who_pays.csv")],
            "e2a_features.csv": [(P.fig_e2a_features, "fig_e2a_features.csv")],
            "e3_defences.csv": [(P.fig_e3, "fig_e3_defences.csv"),
                                (P.fig_e3_kappa, "fig_e3_kappa_misspecified.csv")]}
    for raw, figs in jobs.items():
        if (out / raw).exists():
            df = pd.read_csv(out / raw)
            for fn, name in figs:
                fn(df, out).to_csv(out / name, index=False)
            print(f"redrew figures from {out / raw}")
    if (out / "e3_defences.csv").exists():   # table only: defences vs no defence, paired
        E.paired_vs_none(pd.read_csv(out / "e3_defences.csv")).to_csv(out / "e3_paired_vs_none.csv", index=False)
    if (out / "e3b_consistency.csv").exists():   # tables only: D4 on every model
        e3b = pd.read_csv(out / "e3b_consistency.csv")
        E.paired_vs_none(e3b).to_csv(out / "e3b_paired_vs_none.csv", index=False)
        E.paired_between_models(e3b).to_csv(out / "e3b_paired_models.csv", index=False)


if __name__ == "__main__":
    main()
