"""Run the experiments and make the figures.

Examples
    # everything on the health survey, 5 seeds (the full run)
    python scripts/run.py --dataset cchs --csv data/pumf_cchs.csv --exp e0 e0b base e1 e2 e2a e3

    # a fast first pass: 2 seeds, default budget only
    python scripts/run.py --dataset cchs --csv data/pumf_cchs.csv --exp e1 --quick

    # label-sensitivity check (fair/poor self-rated health as the label)
    python scripts/run.py --dataset cchs-selfrated --csv data/pumf_cchs.csv --exp e0 e1

Results go to results/<dataset>/: one CSV per experiment (one row per seed and
setting), a summary CSV per figure, and the PNG figures.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gts import experiments as E  # noqa: E402
from gts import plots as P  # noqa: E402
from gts.data import load_survey  # noqa: E402
from gts.models import MODELS  # noqa: E402
from gts.specs import SPECS  # noqa: E402


def main() -> None:
    """Parse arguments, load and clean the survey, run the chosen experiments, save CSVs and figures."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(SPECS), required=True)
    ap.add_argument("--csv", required=True, help="path to the PUMF CSV file")
    ap.add_argument("--exp", nargs="+", default=["e0", "e1"], choices=["e0", "e0b", "base", "e1", "e2", "e2a", "e3", "e3b"],
                    help="base = why-ML comparison with a points checklist and random selection; "
                         "e2a = who games and who pays when gaming costs everyone the same; "
                         "e3b = no defence vs the D4 consistency check on every model")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--e3-models", nargs="+", default=None, choices=MODELS,
                    help="models for E3 (default: best and worst from E1 if available, else all)")
    ap.add_argument("--quick", action="store_true", help="2 seeds, 10%% budget only")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    spec = SPECS[a.dataset]()
    out = Path(a.out) / a.dataset.replace(":", "_")
    out.mkdir(parents=True, exist_ok=True)
    note = None
    seeds = list(range(2 if a.quick else a.seeds))
    fracs = (0.10,) if a.quick else E.FRACS

    t0 = time.time()
    df = load_survey(a.csv, spec)
    print(f"{spec.name}: {len(df):,} applicants after cleaning; mean need {df.y.mean():.3f}")

    if "e0" in a.exp:
        r = E.run_e0(df, spec, seeds[:2], models=a.models)
        r.to_csv(out / "e0_sanity.csv", index=False)
        spread = r.groupby(["seed", "model"]).benefit_lost.agg(lambda s: s.max() - s.min()).max()
        print(f"E0 sanity check: largest change in benefit lost with frozen answers = {spread:.2e} "
              f"({'PASS' if spread < 1e-12 else 'FAIL'})")
    if "e0b" in a.exp:
        r = E.run_e0b(df, spec, seed=0, models=a.models)
        r.to_csv(out / "e0b_greedy_vs_exact.csv", index=False)
        both = r.greedy_games & r.exact_games
        print("E0b greedy vs exhaustive search:\n" + r.assign(
            agree=r.greedy_games == r.exact_games,
            extra_steps=(r.greedy_steps - r.exact_steps).where(both)).groupby("model")[
            ["greedy_games", "exact_games", "agree", "extra_steps"]].mean().round(3).to_string())
    if "base" in a.exp:
        r = E.run_base(df, spec, seeds)
        r.to_csv(out / "base_why_ml.csv", index=False)
        P.fig_base(r, out, note=note).to_csv(out / "fig_why_ml.csv", index=False)
        print("Why ML (benefit lost, honest -> 30% gaming; ranking AUC):\n" + r.groupby(
            ["model", "rho"])[["benefit_lost", "auc_topk"]].mean().unstack("rho").round(3).to_string())
    e1 = None
    if "e1" in a.exp:
        e1 = E.run_e1(df, spec, seeds, models=a.models, fracs=fracs)
        e1.to_csv(out / "e1_models.csv", index=False)
        P.fig_e1(e1, out, note).to_csv(out / "fig_e1_benefit_lost.csv", index=False)
        P.fig_e1_penalty(e1, out, note=note).to_csv(out / "fig_e1_gaming_penalty.csv", index=False)
    if "e2" in a.exp:
        e2 = E.run_e2(df, spec, seeds, models=a.models)
        e2.to_csv(out / "e2_groups.csv", index=False)
        P.fig_e2(e2, out, note=note).to_csv(out / "fig_e2_group_slots.csv", index=False)
    if "e2a" in a.exp:
        groups, feats = E.run_e2a(df, spec, seeds, models=a.models)
        groups.to_csv(out / "e2a_groups.csv", index=False)
        feats.to_csv(out / "e2a_features.csv", index=False)
        P.fig_e2a_groups(groups, out, note=note).to_csv(out / "fig_e2a_group_slots.csv", index=False)
        P.fig_e2a_who_pays(groups, out, note=note).to_csv(out / "fig_e2a_who_pays.csv", index=False)
        P.fig_e2a_features(feats, out, note=note).to_csv(out / "fig_e2a_features.csv", index=False)
    if "e3" in a.exp:
        models = a.e3_models
        if models is None and e1 is None and (out / "e1_models.csv").exists():
            import pandas as pd
            e1 = pd.read_csv(out / "e1_models.csv")
        if models is None and e1 is not None:
            gp = P.fig_e1_penalty(e1, out, note=note)  # sorted by gaming penalty
            models = [gp.model.iloc[0], gp.model.iloc[-1]]
            print(f"E3 on least and most gameable models from E1: {models}")
        e3 = E.run_e3(df, spec, seeds, models=models or a.models)
        e3.to_csv(out / "e3_defences.csv", index=False)
        P.fig_e3(e3, out, note=note).to_csv(out / "fig_e3_defences.csv", index=False)
        P.fig_e3_kappa(e3, out, note=note).to_csv(out / "fig_e3_kappa_misspecified.csv", index=False)
        E.paired_vs_none(e3).to_csv(out / "e3_paired_vs_none.csv", index=False)
    if "e3b" in a.exp:
        e3b = E.run_e3(df, spec, seeds, models=a.models, defences=("none", "D4"), true_kappas=(E.KAPPA,))
        e3b.to_csv(out / "e3b_consistency.csv", index=False)
        E.paired_vs_none(e3b).to_csv(out / "e3b_paired_vs_none.csv", index=False)
        E.paired_between_models(e3b).to_csv(out / "e3b_paired_models.csv", index=False)
    print(f"done in {(time.time() - t0) / 60:.1f} min; results in {out}/")


if __name__ == "__main__":
    main()
