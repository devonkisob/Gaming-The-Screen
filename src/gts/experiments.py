"""Experiments E0-E3. Each returns a tidy results table (one row per seed and setting).

E0   sanity check: with every self-reported answer frozen, gaming must change nothing
E0b  check of the greedy gaming search against exhaustive search on a sample
E1   (H1) which models lose most benefit as the share of strategic applicants grows
E2   (H2) who loses when two income groups face different gaming costs
E2a  (H2) with equal gaming costs: which groups can game, who pays, which answers move
E3   (H3) do the defences recover the loss, and at what price, even with the wrong kappa
E3b  (H1, H3) no defence vs the D4 consistency check on every model (kappa = 0.25)
BASE why ML: do the models beat a points checklist and random selection, honest and gamed?
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_squared_error, r2_score, roc_auc_score

from .allocation import benefit_lost, group_outcomes, weighted_topk
from .data import Encoded, Preprocessor
from .gaming import (_level_index, allowed_steps, exhaustive_min_steps, greedy_best_response,
                     move_vectors)
from .models import BASELINE, MODELS, ScreenModel, top_label
from .specs import DatasetSpec

# Default parameter values (see docs/formulation.md, Table 1)
FRACS = (0.05, 0.10, 0.20)          # budget k: share of the weighted population funded
RHOS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)  # share of applicants who are strategic
KAPPA = 0.25                        # cost per step (slot value = 1) -> up to 3 steps
STEP_CAP = 2                        # max steps away from the true answer, per question
TEST_SIZE = 0.30


@dataclass
class Split:
    """One train/test split (70/30) with everything the experiments need for the test set."""
    seed: int
    tr: Encoded
    te: Encoded
    y_tr: np.ndarray
    y_te: np.ndarray
    w_te: np.ndarray
    groups_te: pd.DataFrame
    tiebreak: np.ndarray     # fixed random tie-breaker per test applicant
    u: np.ndarray            # applicant i is strategic when u_i < rho (nested across rho)
    dropped: list[str]
    consistency: tuple[list[str], list[str]] = ([], [])  # D4's linked answers (from the spec)


def make_split(df: pd.DataFrame, spec: DatasetSpec, seed: int) -> Split:
    """Random 70/30 split; the preprocessor is fitted on the training rows only, so no
    information from test applicants leaks into banding, medians or categories.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    n_te = int(round(TEST_SIZE * len(df)))
    te_idx, tr_idx = perm[:n_te], perm[n_te:]
    d_tr, d_te = df.iloc[tr_idx], df.iloc[te_idx]
    pre = Preprocessor(spec).fit(d_tr)
    gcols = [c for c in df.columns if c.startswith("group:")]
    return Split(seed=seed, tr=pre.transform(d_tr), te=pre.transform(d_te),
                 y_tr=d_tr["y"].to_numpy(float), y_te=d_te["y"].to_numpy(float),
                 w_te=d_te["w"].to_numpy(float),
                 groups_te=d_te[gcols].rename(columns=lambda c: c[6:]).reset_index(drop=True),
                 tiebreak=rng.random(n_te), u=rng.random(n_te), dropped=pre.dropped,
                 consistency=(spec.linked, spec.linked_zero_only))


def fit_model(sp: Split, kind: str, defence: str = "none", frac: float = 0.10,
              **kw) -> ScreenModel:
    """Train one screening model (with an optional defence) on the split's training rows."""
    m = ScreenModel(kind, sp.tr.columns, sp.tr.game_cols, sp.tr.game_levels,
                    defence=defence, frac=frac, seed=sp.seed, step_cap=STEP_CAP,
                    consistency=sp.consistency, **kw)
    return m.fit(sp.tr.X, sp.y_tr, sp.tr.game_mask)


def accuracy(m: ScreenModel, sp: Split, frac: float) -> dict:
    """Test-set accuracy on honest answers.

    Regression models (M1, M2, M4): RMSE and R^2 on need. Classifier (M3): AUC and F1 for
    "in the top k by true need". ``auc_topk`` is reported for every model (and the
    checklist), so all of them can be compared on one scale: how well the score ranks
    the people who should be funded above everyone else."""
    s = m.score(sp.te.X)
    z = top_label(sp.y_te, frac)
    out = {"auc_topk": roc_auc_score(z, s) if 0 < z.mean() < 1 else np.nan,
           "rmse": np.nan, "r2": np.nan, "auc": np.nan, "f1": np.nan}
    if m.kind == "M3":
        pred = (s >= np.quantile(s, 1 - z.mean())).astype(int)
        out.update(auc=out["auc_topk"], f1=f1_score(z, pred))
    elif m.kind in ("M1", "M2", "M4"):
        out.update(rmse=float(np.sqrt(mean_squared_error(sp.y_te, s))),
                   r2=float(r2_score(sp.y_te, s)))
    return out


def honest_and_gaming(m: ScreenModel, sp: Split, frac: float, kappa: np.ndarray,
                      game_mask: np.ndarray | None = None):
    """Score the honest test answers, fund the top ``frac`` (cutoff tau), find the best
    possible selection, and every unfunded applicant's best gaming response.
    Under D4 the program rejects every application that fails the consistency check
    (score -inf), honest ones included; gamers do not know about the check.
    Returns (honest scores, honest selection, best selection, gaming result)."""
    X, y, w, tb = sp.te.X, sp.y_te, sp.w_te, sp.tiebreak
    mask = sp.te.game_mask if game_mask is None else game_mask
    s0 = m.score(X)
    if m.check is not None:
        s0[m.check(X)] = -np.inf
    sel0, tau = weighted_topk(s0, w, frac, tb)
    opt, _ = weighted_topk(y, w, frac, tb)
    res = greedy_best_response(m.score, X, sp.te.game_cols, sp.te.game_levels, mask, tau,
                               kappa, ~sel0, step_cap=STEP_CAP)
    return s0, sel0, opt, res


def regame(m: ScreenModel, sp: Split, frac: float, s0: np.ndarray, res, rho: float):
    """Who games at share rho (strategic and able to reach tau), who of them the D4 check
    catches (rejected), and the re-ranked selection. Returns (gamer, caught, selection)."""
    gamer = (sp.u < rho) & res.success
    caught = np.zeros_like(gamer)
    s = s0.copy()
    if gamer.any():
        s[gamer] = m.score(res.X[gamer])
        if m.check is not None:
            caught[gamer] = m.check(res.X[gamer])
            s[caught] = -np.inf
    sel, _ = weighted_topk(s, sp.w_te, frac, sp.tiebreak)
    return gamer, caught, sel


def play(m: ScreenModel, sp: Split, frac: float, kappa: np.ndarray, rhos,
         game_mask: np.ndarray | None = None):
    """Honest scoring, everyone's best gaming response, then re-ranking at each rho.
    Yields (row, selected, best_selection) for each rho."""
    y, w = sp.y_te, sp.w_te
    s0, sel0, opt, res = honest_and_gaming(m, sp, frac, kappa, game_mask)
    flagged = np.isneginf(s0)                # honest applications rejected by the D4 check
    for rho in rhos:
        strategic = sp.u < rho
        gamer, caught, sel = regame(m, sp, frac, s0, res, rho)
        n_tried = int((strategic & ~sel0).sum())
        got_in = gamer & sel                 # gamed their way into a slot
        pushed_out = sel0 & ~sel             # honest applicants who lost their slot
        row = {"rho": rho, "benefit_lost": benefit_lost(y, w, sel, opt),
               "gamers": int(gamer.sum()),
               "gaming_success_rate": gamer.sum() / n_tried if n_tried else np.nan,
               "gamers_funded": int(got_in.sum()),
               "need_of_funded_gamers": float(np.average(y[got_in], weights=w[got_in])) if got_in.any() else np.nan,
               "need_of_displaced": float(np.average(y[pushed_out], weights=w[pushed_out])) if pushed_out.any() else np.nan,
               "mean_steps": float(res.steps[gamer].mean()) if gamer.any() else 0.0,
               "gamers_caught": int(caught.sum()),
               "honest_flagged": float(w[flagged].sum() / w.sum())}
        yield row, sel, opt


def _log(msg: str) -> None:
    """Timestamped progress message."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_e0(df, spec, seeds, models=MODELS, frac=0.10, rhos=(0.0, 0.3, 0.5)) -> pd.DataFrame:
    """E0 sanity check: gaming with every self-reported answer frozen must leave benefit
    lost unchanged at every rho (any change would mean a bug in the gaming code).
    """
    rows = []
    for seed in seeds:
        sp = make_split(df, spec, seed)
        frozen = np.zeros_like(sp.te.game_mask)
        for kind in models:
            m = fit_model(sp, kind, frac=frac)
            for row, _, _ in play(m, sp, frac, np.full(len(sp.y_te), KAPPA), rhos, frozen):
                rows.append({"seed": seed, "model": kind, **row})
        _log(f"E0 seed {seed} done")
    return pd.DataFrame(rows)


def run_e0b(df, spec, seed=0, models=MODELS, frac=0.10, kappa=KAPPA, n_sample=150) -> pd.DataFrame:
    """E0b: for a sample of unfunded applicants, compare the greedy gaming search with an
    exhaustive search over every allowed change (does greedy miss feasible gaming?).
    """
    sp = make_split(df, spec, seed)
    G = len(sp.te.game_cols)
    V = move_vectors(G, int(allowed_steps(kappa)), STEP_CAP)
    rng = np.random.default_rng(seed)
    rows = []
    for kind in models:
        m = fit_model(sp, kind, frac=frac)
        X, w = sp.te.X, sp.w_te
        s0 = m.score(X)
        sel0, tau = weighted_topk(s0, w, frac, sp.tiebreak)
        cand = rng.choice(np.where(~sel0)[0], size=min(n_sample, int((~sel0).sum())), replace=False)
        elig = np.zeros(len(s0), dtype=bool); elig[cand] = True
        res = greedy_best_response(m.score, X, sp.te.game_cols, sp.te.game_levels,
                                   sp.te.game_mask, tau, np.full(len(s0), kappa), elig, STEP_CAP)
        for i in cand:
            ex = exhaustive_min_steps(m.score, X[i], sp.te.game_cols, sp.te.game_levels,
                                      sp.te.game_mask[i], tau, V)
            rows.append({"model": kind, "applicant": int(i),
                         "greedy_games": bool(res.success[i]),
                         "greedy_steps": int(res.steps[i]) if res.success[i] else -1,
                         "exact_games": ex > 0, "exact_steps": ex})
        _log(f"E0b {kind} done ({len(V)} candidate changes per applicant)")
    return pd.DataFrame(rows)


def run_e1(df, spec, seeds, models=MODELS, fracs=FRACS, rhos=RHOS, kappa=KAPPA) -> pd.DataFrame:
    """E1 (H1): for each seed, budget and model, play honest scoring then gaming at each rho;
    records benefit lost, gaming statistics and test accuracy.
    """
    rows = []
    for seed in seeds:
        sp = make_split(df, spec, seed)
        for frac in fracs:
            for kind in models:
                m = fit_model(sp, kind, frac=frac)
                acc = accuracy(m, sp, frac)
                for row, _, _ in play(m, sp, frac, np.full(len(sp.y_te), kappa), rhos):
                    rows.append({"seed": seed, "frac": frac, "model": kind, "kappa": kappa,
                                 **row, **acc})
            _log(f"E1 seed {seed} k={frac:.0%} done")
    return pd.DataFrame(rows)


def run_e2(df, spec, seeds, models=MODELS, frac=0.10, rhos=(0.0, 0.3),
           kappa_cheap=0.25, kappa_costly=0.5) -> pd.DataFrame:
    """Two scenarios: the lower-income group finds gaming costlier, and the reverse."""
    rows = []
    gname = spec.e2_group
    for seed in seeds:
        sp = make_split(df, spec, seed)
        g = sp.groups_te[gname].to_numpy()
        for kind in models:
            m = fit_model(sp, kind, frac=frac)
            for scenario, costly in (("lower income: gaming costlier", "lower income"),
                                     ("higher income: gaming costlier", "higher income")):
                kappa = np.where(g == costly, kappa_costly, kappa_cheap)
                for row, sel, opt in play(m, sp, frac, kappa, rhos):
                    go = group_outcomes(sp.y_te, sp.w_te, sel, opt, g)
                    for _, r in go.iterrows():
                        rows.append({"seed": seed, "model": kind, "scenario": scenario,
                                     "rho": row["rho"], "benefit_lost": row["benefit_lost"],
                                     **r.to_dict()})
        _log(f"E2 seed {seed} done")
    return pd.DataFrame(rows)


def run_e2a(df, spec, seeds, models=MODELS, frac=0.10, rho=0.3,
            kappa=KAPPA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """E2a (H2, equal costs): when gaming costs everyone the same, which groups are able to
    game, who takes the gamed slots, who is pushed out, and which answers gamers change.

    Returns two tables, one row per seed and model and
    groups:   group (every grouping in the spec): population share, share of its unfunded
              members who can game, share of funded gamers, share of applicants pushed out,
              and its share of slots under the best, honest and gamed selections
    features: gameable answer: share of funded gamers who changed it, and the mean signed
              change in steps (+ = towards a higher answer code)
    """
    group_rows, feature_rows = [], []
    for seed in seeds:
        sp = make_split(df, spec, seed)
        y, w = sp.y_te, sp.w_te
        names = [sp.te.columns[c] for c in sp.te.game_cols]
        for kind in models:
            m = fit_model(sp, kind, frac=frac)
            s0, sel0, opt, res = honest_and_gaming(m, sp, frac, np.full(len(y), kappa))
            gamer, _, sel = regame(m, sp, frac, s0, res, rho)
            got_in = gamer & sel        # gamed their way into a slot
            pushed_out = sel0 & ~sel    # honest applicants who lost their slot
            share = lambda mask, of: w[mask & of].sum() / w[of].sum() if w[of].sum() > 0 else np.nan
            for gname in sp.groups_te.columns:
                g = sp.groups_te[gname].to_numpy()
                for level in pd.unique(g):
                    if "unknown" in str(level):
                        continue
                    gm = g == level
                    group_rows.append({
                        "seed": seed, "model": kind, "grouping": gname, "group": level,
                        "pop_share": share(gm, np.ones_like(gm)),
                        "can_game_rate": share(res.success, gm & ~sel0),
                        "share_of_funded_gamers": share(gm, got_in),
                        "share_of_pushed_out": share(gm, pushed_out),
                        "slot_share_best": share(gm, opt),
                        "slot_share_honest": share(gm, sel0),
                        "slot_share_gamed": share(gm, sel),
                    })
            if got_in.any():
                steps = (_level_index(res.X[got_in], sp.te.game_cols, sp.te.game_levels)
                         - _level_index(sp.te.X[got_in], sp.te.game_cols, sp.te.game_levels))
                wg = w[got_in]
                for j, name in enumerate(names):
                    ch = steps[:, j] != 0
                    feature_rows.append({
                        "seed": seed, "model": kind, "feature": name,
                        "funded_gamers": int(got_in.sum()),
                        "share_changing": wg[ch].sum() / wg.sum(),
                        "mean_signed_steps": float(np.average(steps[ch, j], weights=wg[ch])) if ch.any() else np.nan,
                    })
        _log(f"E2a seed {seed} done")
    groups = pd.DataFrame(group_rows)
    groups["slot_share_change"] = groups.slot_share_gamed - groups.slot_share_honest
    return groups, pd.DataFrame(feature_rows)


def run_e3(df, spec, seeds, models=MODELS, defences=("none", "D1", "D2", "D3", "D4"), frac=0.10,
           rhos=(0.0, 0.3), kappa_assumed=KAPPA, true_kappas=(0.125, 0.25, 0.5)) -> pd.DataFrame:
    """E3 (H3): each defence on each model; defences that need a gaming cost (D2) assume
    kappa_assumed, while applicants game with each true kappa, to test misspecification.
    """
    rows = []
    for seed in seeds:
        sp = make_split(df, spec, seed)
        for kind in models:
            for d in defences:
                m = fit_model(sp, kind, defence=d, frac=frac, d2_kappa=kappa_assumed)
                acc = accuracy(m, sp, frac)
                for tk in true_kappas:
                    for row, _, _ in play(m, sp, frac, np.full(len(sp.y_te), tk), rhos):
                        rows.append({"seed": seed, "model": kind, "defence": d,
                                     "kappa_assumed": kappa_assumed, "kappa_true": tk,
                                     **row, **acc})
            _log(f"E3 seed {seed} {kind} done")
    return pd.DataFrame(rows)


def run_base(df, spec, seeds, models=MODELS + (BASELINE,), frac=0.10, rhos=(0.0, 0.3),
             kappa=KAPPA) -> pd.DataFrame:
    """Why ML: benefit lost by each model, the no-ML points checklist, and random
    selection, with honest answers (rho = 0) and with 30% strategic applicants.
    Random selection cannot be gamed: the lottery ignores answers."""
    rows = []
    for seed in seeds:
        sp = make_split(df, spec, seed)
        for kind in models:
            m = fit_model(sp, kind, frac=frac)
            acc = accuracy(m, sp, frac)
            for row, _, _ in play(m, sp, frac, np.full(len(sp.y_te), kappa), rhos):
                rows.append({"seed": seed, "model": kind, **row, **acc})
        lottery = np.random.default_rng(10_000 + seed).random(len(sp.y_te))
        sel, _ = weighted_topk(lottery, sp.w_te, frac, sp.tiebreak)
        opt, _ = weighted_topk(sp.y_te, sp.w_te, frac, sp.tiebreak)
        for rho in rhos:
            rows.append({"seed": seed, "model": "random", "rho": rho,
                         "benefit_lost": benefit_lost(sp.y_te, sp.w_te, sel, opt)})
        _log(f"BASE seed {seed} done")
    return pd.DataFrame(rows)


def paired_between_models(e3: pd.DataFrame, rho: float = 0.3) -> pd.DataFrame:
    """E3b: gaming penalty of each model, and paired differences between every pair of models,
    per defence and true kappa (same seed, so split-to-split variation cancels).

    Rows with vs == "(own penalty)" give a model's own penalty; other rows give model minus vs
    (positive = the model loses more to gaming than vs)."""
    key = ["seed", "model", "defence", "kappa_true"]
    b0 = e3[e3.rho == 0].set_index(key).benefit_lost
    br = e3[np.isclose(e3.rho, rho)].set_index(key).benefit_lost
    d = (br - b0).rename("penalty").reset_index()
    parts = [summarize(d, ["defence", "kappa_true", "model"], "penalty").assign(vs="(own penalty)")]
    wide = d.pivot_table(index=["seed", "defence", "kappa_true"], columns="model", values="penalty")
    models = list(wide.columns)
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            diff = (wide[a] - wide[b]).rename("penalty").reset_index().assign(model=a)
            parts.append(summarize(diff, ["defence", "kappa_true", "model"], "penalty").assign(vs=b))
    out = pd.concat(parts, ignore_index=True)
    out["excludes_zero"] = (out.lo > 0) | (out.hi < 0)
    return out[["defence", "kappa_true", "model", "vs", "mean", "std", "count", "lo", "hi", "excludes_zero"]]


def paired_vs_none(e3: pd.DataFrame, rho: float = 0.3) -> pd.DataFrame:
    """E3: every defence compared with no defence on the same seed, model and true kappa
    (paired, so split-to-split variation cancels). One row per model, defence, true kappa
    and measure, with the mean over seeds, a 95% t-interval and whether it excludes 0:

    penalty_vs_none  defence's gaming penalty minus the undefended one (negative = recovers)
    price            defence's benefit lost with honest applicants minus the undefended one
    honest_flagged   share of honest test applicants the D4 check rejects (0 for D1-D3)
    caught_share     share of gamers the D4 check catches
    """
    key = ["seed", "model", "defence", "kappa_true"]
    b0 = e3[e3.rho == 0].set_index(key)
    br = e3[np.isclose(e3.rho, rho)].set_index(key)
    d = pd.DataFrame({"penalty": br.benefit_lost - b0.benefit_lost, "bl0": b0.benefit_lost,
                      "honest_flagged": b0.honest_flagged,
                      "caught_share": br.gamers_caught / br.gamers.where(br.gamers > 0)}).reset_index()
    none = d[d.defence == "none"].set_index(["seed", "model", "kappa_true"])[["penalty", "bl0"]]
    d = d.join(none, on=["seed", "model", "kappa_true"], rsuffix="_none")
    d["penalty_vs_none"] = d.penalty - d.penalty_none
    d["price"] = d.bl0 - d.bl0_none
    d = d[d.defence != "none"]
    out = pd.concat([summarize(d, ["model", "defence", "kappa_true"], v).assign(measure=v)
                     for v in ("penalty_vs_none", "price", "honest_flagged", "caught_share")])
    out["excludes_zero"] = (out.lo > 0) | (out.hi < 0)
    return out[["model", "defence", "kappa_true", "measure", "mean", "std", "count", "lo", "hi",
                "excludes_zero"]]


def summarize(df: pd.DataFrame, by: list[str], value: str) -> pd.DataFrame:
    """Mean and 95% confidence interval of ``value`` across seeds. With only a few seeds
    the t distribution (n - 1 degrees of freedom) is used, not the normal 1.96."""
    from scipy.stats import t
    g = df.groupby(by)[value]
    out = g.agg(["mean", "std", "count"]).reset_index()
    tq = t.ppf(0.975, np.maximum(out["count"] - 1, 1))
    half = tq * out["std"].fillna(0) / np.sqrt(out["count"])
    return out.assign(lo=out["mean"] - half, hi=out["mean"] + half)
