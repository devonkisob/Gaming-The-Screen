"""Figures for the slides. Every figure has a matching CSV table (the table view)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .experiments import summarize  # noqa: E402
from .models import DEFENCE_NAMES, MODEL_NAMES  # noqa: E402

# Validated categorical palette (fixed order, never cycled) and recessive inks
SERIES = {"M1": "#257de0", "M2": "#f47230", "M3": "#00b894", "M4": "#f2a600"}
GROUP_COLORS = ["#6a4ce2", "#ee7fac", "#008a17"]          # groups (not model colours)
DEFENCE_COLORS = {"none": "#8c8c8c", "D1": "#008a17", "D2": "#6a4ce2", "D3": "#ee7fac", "D4": "#257de0"}
MARKERS = {"M1": "o", "M2": "s", "M3": "^", "M4": "D"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SHORT_DEF = {"none": "None", "D1": "D1\ndrop", "D2": "D2\naugment", "D3": "D3\npenalize", "D4": "D4\ncheck"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": INK,
    "axes.titlesize": 10.5, "figure.dpi": 150, "savefig.bbox": "tight",
})


def _stamp(fig, note: str | None) -> None:
    """Optional watermark across the figure (unused in the final results)."""
    if note:
        fig.text(0.5, 0.5, note, ha="center", va="center", fontsize=26, color="#c8c8c8",
                 rotation=20, alpha=0.6, zorder=0)


def _title(fig, title: str, subtitle: str) -> None:
    """Title and subtitle in a band above the panels."""
    h = fig.get_figheight()
    top = 1 - 1.05 / h
    fig.subplots_adjust(top=top)
    fig.text(0.01, 1 - 0.18 / h, title, ha="left", va="top", fontsize=12.5, color=INK,
             fontweight="bold")
    fig.text(0.01, 1 - 0.45 / h, subtitle, ha="left", va="top", fontsize=9.5, color=INK2)


def _dodge(values: list[float], min_gap: float) -> list[float]:
    """Spread label positions so that no two are closer than min_gap."""
    order = np.argsort(values)
    pos = np.array(values, dtype=float)[order]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    out = np.empty_like(pos)
    out[order] = pos - (pos.mean() - np.array(values)[order].mean())
    return out.tolist()


def fig_e1(e1: pd.DataFrame, out: Path, note: str | None = None) -> pd.DataFrame:
    """Benefit lost vs share of strategic applicants, one panel per budget."""
    s = summarize(e1, ["frac", "model", "rho"], "benefit_lost")
    fracs = sorted(s.frac.unique())
    fig, axes = plt.subplots(1, len(fracs), figsize=(3.4 * len(fracs) + 1.2, 3.4), sharey=True,
                             squeeze=False)
    for ax, frac in zip(axes[0], fracs):
        d = s[s.frac == frac]
        ends = {}
        for m in sorted(d.model.unique()):
            r = d[d.model == m].sort_values("rho")
            ax.fill_between(r.rho, 100 * r.lo, 100 * r.hi, color=SERIES[m], alpha=0.10, lw=0)
            ax.plot(r.rho, 100 * r["mean"], color=SERIES[m], lw=2, marker=MARKERS[m], ms=5,
                    label=MODEL_NAMES[m])
            ends[m] = (r.rho.iloc[-1], 100 * r["mean"].iloc[-1])
        span = 100 * (s["hi"].max() - s["lo"].min())
        ys = _dodge([v[1] for v in ends.values()], 0.06 * span)
        for (m, (x, _)), yl in zip(ends.items(), ys):
            ax.annotate(m, (x, yl), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=INK)
        ax.set_title(f"Budget: top {frac:.0%} funded", loc="left")
        ax.set_xlabel("Share of applicants who game (ρ)")
        ax.set_xlim(left=0, right=d.rho.max() * 1.12)
    axes[0][0].set_ylabel("Benefit lost (% of best possible)")
    axes[0][-1].legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.08, 1))
    _title(fig, "E1: benefit lost as more applicants game",
           "Mean over seeds; band = 95% interval. Lower is better.")
    _stamp(fig, note)
    fig.savefig(out / "fig_e1_benefit_lost.png")
    plt.close(fig)
    return s


def fig_e1_penalty(e1: pd.DataFrame, out: Path, frac: float = 0.10, rho: float = 0.3,
                   note: str | None = None) -> pd.DataFrame:
    """Gaming penalty (benefit lost at rho minus at 0) per model, at the default budget."""
    base = e1[(e1.frac == frac) & (e1.rho == 0)][["seed", "model", "benefit_lost"]]
    at = e1[(e1.frac == frac) & (np.isclose(e1.rho, rho))][["seed", "model", "benefit_lost"]]
    gp = at.merge(base, on=["seed", "model"], suffixes=("", "_0"))
    gp["gaming_penalty"] = gp.benefit_lost - gp.benefit_lost_0
    s = summarize(gp, ["model"], "gaming_penalty").sort_values("mean")
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    y = np.arange(len(s))
    ax.barh(y, 100 * s["mean"], color=[SERIES[m] for m in s.model], height=0.6)
    ax.errorbar(100 * s["mean"], y, xerr=[100 * (s["mean"] - s.lo), 100 * (s.hi - s["mean"])],
                fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    ax.set_yticks(y, [f"{MODEL_NAMES[m]} ({m})" for m in s.model])
    for yi, v, hi in zip(y, s["mean"], s["hi"]):
        ax.annotate(f"{100 * v:+.1f} pp", (100 * max(hi, 0), yi), xytext=(6, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=8.5, color=INK)
    lo_x, hi_x = ax.get_xlim()
    ax.set_xlim(lo_x, hi_x + 0.25 * (hi_x - lo_x))
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel(f"Gaming penalty: extra benefit lost at ρ = {rho} (percentage points)")
    ax.grid(axis="y", visible=False)
    _title(fig, "H1: which models lose most to gaming",
           f"Budget top {frac:.0%}; bars = mean over seeds, whiskers = 95% interval")
    _stamp(fig, note)
    fig.savefig(out / "fig_e1_gaming_penalty.png")
    plt.close(fig)
    return s


def fig_e2(e2: pd.DataFrame, out: Path, rho: float = 0.3, note: str | None = None) -> pd.DataFrame:
    """Change in each group's share of funded slots caused by gaming, per scenario."""
    key = ["seed", "model", "scenario", "group"]
    a = e2[np.isclose(e2.rho, rho)][key + ["slot_share"]]
    b = e2[e2.rho == 0][key + ["slot_share"]]
    d = a.merge(b, on=key, suffixes=("", "_0"))
    d["slot_share_change"] = d.slot_share - d.slot_share_0
    d = d[~d.group.str.contains("unknown")]
    s = summarize(d, ["scenario", "model", "group"], "slot_share_change")
    scen = sorted(s.scenario.unique())
    groups = sorted(s.group.unique())
    models = sorted(s.model.unique())
    fig, axes = plt.subplots(1, len(scen), figsize=(5.2 * len(scen), 3.2), sharey=True, squeeze=False)
    width = 0.8 / len(groups)
    for ax, sc in zip(axes[0], scen):
        x = np.arange(len(models))
        for gi, g in enumerate(groups):
            r = s[(s.scenario == sc) & (s.group == g)].set_index("model").reindex(models)
            pos = x - 0.4 + width * (gi + 0.5)
            ax.bar(pos, 100 * r["mean"], width=width * 0.92, color=GROUP_COLORS[gi], label=g)
            ax.errorbar(pos, 100 * r["mean"], yerr=[100 * (r["mean"] - r.lo), 100 * (r.hi - r["mean"])],
                        fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, models)
        ax.set_title(sc, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Change in share of slots (pp)")
    axes[0][-1].legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    _title(fig, "H2: who gains and loses slots when applicants game",
           f"Change in each group's share of funded slots, ρ = {rho} vs no gaming; whiskers = 95% interval")
    _stamp(fig, note)
    fig.savefig(out / "fig_e2_group_slots.png")
    plt.close(fig)
    return s


# E2a: the group shown for each binary grouping (the other group's change is its mirror image)
FOCAL_GROUPS = ["lower income", "visible minority", "female", "immigrant or non-permanent resident",
                "Indigenous"]


def _focal(d: pd.DataFrame) -> list[str]:
    """Focal groups present in an E2a table, in display order."""
    return [g for g in FOCAL_GROUPS if g in set(d.group)]


def fig_e2a_groups(e2a: pd.DataFrame, out: Path, note: str | None = None) -> pd.DataFrame:
    """E2a: change in each group's share of funded slots when everyone faces the same gaming
    cost; one row per focal group, one dot per model."""
    s = summarize(e2a, ["grouping", "group", "model"], "slot_share_change")
    focal = _focal(s)
    models = sorted(s.model.unique())
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(focal) + 1.3))
    offs = np.linspace(-0.27, 0.27, len(models))
    for yi, g in enumerate(focal[::-1]):
        for off, mdl in zip(offs, models):
            r = s[(s.group == g) & (s.model == mdl)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.errorbar(100 * r["mean"], yi + off, xerr=[[100 * (r["mean"] - r.lo)], [100 * (r.hi - r["mean"])]],
                        fmt=MARKERS[mdl], color=SERIES[mdl], ms=5, elinewidth=1, capsize=2,
                        label=f"{MODEL_NAMES[mdl]} ({mdl})" if yi == 0 else None)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(focal)), [g[0].upper() + g[1:] for g in focal[::-1]])
    ax.set_xlabel("Change in the group's share of funded slots (pp)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    _title(fig, "E2a: who loses slots when gaming costs everyone the same",
           "30% of applicants strategic, κ = 0.25 for all; dot = mean over seeds, whiskers = 95% interval")
    _stamp(fig, note)
    fig.savefig(out / "fig_e2a_group_slots.png")
    plt.close(fig)
    return s


def fig_e2a_who_pays(e2a: pd.DataFrame, out: Path, note: str | None = None) -> pd.DataFrame:
    """E2a: for each focal group, its share of the funded gamers vs its share of the applicants
    pushed out, against its share of the population (averaged over the four models)."""
    metrics = ["pop_share", "can_game_rate", "share_of_funded_gamers", "share_of_pushed_out",
               "slot_share_best", "slot_share_honest", "slot_share_gamed", "slot_share_change"]
    per_seed = e2a.groupby(["seed", "grouping", "group"])[metrics].mean().reset_index()
    s = pd.concat([summarize(per_seed, ["grouping", "group"], mt).assign(metric=mt) for mt in metrics])
    focal = _focal(s)
    mean = s.pivot_table(index="group", columns="metric", values="mean")
    grouping_of = s.drop_duplicates("group").set_index("group").grouping
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(focal) + 1.4))
    h = 0.36
    for yi, g in enumerate(focal[::-1]):
        ax.barh(yi + h / 2, 100 * mean.loc[g, "share_of_funded_gamers"], height=h, color=GROUP_COLORS[0],
                label="Share of funded gamers" if yi == 0 else None)
        ax.barh(yi - h / 2, 100 * mean.loc[g, "share_of_pushed_out"], height=h, color=GROUP_COLORS[1],
                label="Share of applicants pushed out" if yi == 0 else None)
        ax.plot([100 * mean.loc[g, "pop_share"]] * 2, [yi - h, yi + h], color=INK, lw=2,
                label="Share of population" if yi == 0 else None)
    labels = []
    for g in focal[::-1]:
        others = [o for o in mean.index if grouping_of.get(o) == grouping_of[g] and o != g]
        rate = f"can game: {100 * mean.loc[g, 'can_game_rate']:.0f}%"
        if others:
            rate += f" vs {100 * mean.loc[others[0], 'can_game_rate']:.0f}%"
        labels.append(f"{g[0].upper() + g[1:]}\n{rate}")
    ax.set_yticks(range(len(focal)), labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percent")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    _title(fig, "E2a: who games, and who pays",
           "κ = 0.25 for all, 30% strategic; mean over seeds and the four models.\n"
           "'Can game' = share of the group's unfunded members able to reach the cutoff (vs the rest).")
    _stamp(fig, note)
    fig.savefig(out / "fig_e2a_who_pays.png")
    plt.close(fig)
    return s


def fig_e2a_features(feat: pd.DataFrame, out: Path, top: int = 8,
                     note: str | None = None) -> pd.DataFrame:
    """E2a: which self-reported answers funded gamers change, per model (top answers only)."""
    from .specs import GAMEABLE_LABELS
    s = summarize(feat, ["feature", "model"], "share_changing")
    sign = feat.groupby(["feature", "model"]).mean_signed_steps.mean().rename("mean_signed_steps")
    s = s.merge(sign.reset_index(), on=["feature", "model"])
    avg = s.groupby("feature")["mean"].mean().sort_values(ascending=False)
    order = avg[avg >= 0.01].index[:top].tolist()   # answers at least 1% of gamers change
    models = sorted(s.model.unique())
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(order) + 1.3))
    offs = np.linspace(-0.24, 0.24, len(models))
    for yi, f in enumerate(order[::-1]):
        for off, mdl in zip(offs, models):
            r = s[(s.feature == f) & (s.model == mdl)]
            if not r.empty:
                ax.scatter(100 * r["mean"].iloc[0], yi + off, marker=MARKERS[mdl], color=SERIES[mdl], s=26,
                           label=f"{MODEL_NAMES[mdl]} ({mdl})" if yi == 0 else None, zorder=3)
    ax.set_yticks(range(len(order)), [GAMEABLE_LABELS.get(f, f) for f in order[::-1]])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of funded gamers who changed this answer (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    _title(fig, "E2a: which answers gamers change",
           "Funded gamers at κ = 0.25, 30% strategic; mean over seeds. A gamer can change several answers.")
    _stamp(fig, note)
    fig.savefig(out / "fig_e2a_features.png")
    plt.close(fig)
    return s.assign(label=s.feature.map(GAMEABLE_LABELS))


def fig_e3(e3: pd.DataFrame, out: Path, rho: float = 0.3, note: str | None = None) -> pd.DataFrame:
    """Benefit lost without and with gaming, per defence (true kappa = assumed kappa)."""
    d = e3[np.isclose(e3.kappa_true, e3.kappa_assumed)]
    s = summarize(d, ["model", "defence", "rho"], "benefit_lost")
    models = sorted(s.model.unique())
    defs = [x for x in DEFENCE_NAMES if x in set(s.defence)]
    fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models), 3.6), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for i, df_ in enumerate(defs):
            r = s[(s.model == m) & (s.defence == df_)].set_index("rho")
            lo, hi = 100 * r.loc[0.0, "mean"], 100 * r.loc[rho, "mean"] if rho in r.index else np.nan
            ax.plot([i, i], [lo, hi], color=INK2, lw=1.2, zorder=1)
            ax.scatter([i], [hi], s=28, color=SERIES[m], zorder=2,
                       label=f"with gaming (ρ = {rho})" if i == 0 else None)
            ax.scatter([i], [lo], s=80, facecolor="none", edgecolor=SERIES[m], lw=1.6, zorder=3,
                       label="no gaming" if i == 0 else None)
        ax.set_xticks(range(len(defs)), [SHORT_DEF[x] for x in defs], fontsize=8.5)
        ax.set_title(f"{MODEL_NAMES[m]} ({m})", loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.5, len(defs) - 0.5)
    axes[0][0].set_ylabel("Benefit lost (% of best possible)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), frameon=False, fontsize=8.5, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, 0.0))
    _title(fig, "H3: what each defence recovers, and what it costs",
           "Ring = no gaming (shows the price of the defence); dot = with gaming; true κ = assumed κ")
    _stamp(fig, note)
    fig.savefig(out / "fig_e3_defences.png")
    plt.close(fig)
    return s


def fig_e3_kappa(e3: pd.DataFrame, out: Path, rho: float = 0.3, note: str | None = None) -> pd.DataFrame:
    """Gaming penalty as the true gaming cost departs from the assumed one."""
    key = ["seed", "model", "defence", "kappa_true"]
    a = e3[np.isclose(e3.rho, rho)][key + ["benefit_lost"]]
    b = e3[e3.rho == 0][key + ["benefit_lost"]]
    d = a.merge(b, on=key, suffixes=("", "_0"))
    d["gaming_penalty"] = d.benefit_lost - d.benefit_lost_0
    s = summarize(d, ["model", "defence", "kappa_true"], "gaming_penalty")
    models = sorted(s.model.unique())
    defs = [x for x in DEFENCE_NAMES if x in set(s.defence)]
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models) + 1.4, 3.1), sharey=True,
                             squeeze=False)
    for ax, m in zip(axes[0], models):
        for i, df_ in enumerate(defs):
            r = s[(s.model == m) & (s.defence == df_)].sort_values("kappa_true")
            ax.plot(r.kappa_true, 100 * r["mean"], color=DEFENCE_COLORS[df_],
                    lw=2, marker="o", ms=5, label=DEFENCE_NAMES[df_])
        ax.axvline(e3.kappa_assumed.iloc[0], color=INK2, lw=0.8, ls="--")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(s.kappa_true.unique()), [f"{k:g}" for k in sorted(s.kappa_true.unique())])
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"{MODEL_NAMES[m]} ({m})", loc="left")
        ax.set_xlabel("True cost per step κ")
    axes[0][0].set_ylabel("Gaming penalty (pp)")
    axes[0][-1].legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.02, 1))
    _title(fig, "H3: do defences hold when the assumed gaming cost is wrong?",
           f"Dashed line = κ assumed when training; ρ = {rho}")
    _stamp(fig, note)
    fig.savefig(out / "fig_e3_kappa_misspecified.png")
    plt.close(fig)
    return s


def fig_base(base: pd.DataFrame, out: Path, rho: float = 0.3, note: str | None = None) -> pd.DataFrame:
    """Why ML: benefit lost with honest answers (hollow) and with gaming (filled), for
    random selection, the no-ML points checklist and the four models (dumbbell chart).
    Colour is not needed here: rows name the method, fill marks honest vs gamed."""
    s = summarize(base, ["model", "rho"], "benefit_lost")
    order = ["random", "P0", "M1", "M2", "M3", "M4"]
    order = [m for m in order if m in set(s.model)]
    names = {**MODEL_NAMES, "random": "Random lottery (no ML)"}
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for yi, m in enumerate(order[::-1]):
        h = s[(s.model == m) & (s.rho == 0)].iloc[0]
        g = s[(s.model == m) & np.isclose(s.rho, rho)].iloc[0]
        ax.plot([100 * h["mean"], 100 * g["mean"]], [yi, yi], color=INK2, lw=1.5, zorder=1)
        ax.errorbar(100 * g["mean"], yi, xerr=[[100 * (g["mean"] - g.lo)], [100 * (g.hi - g["mean"])]],
                    fmt="none", ecolor=INK2, elinewidth=1, capsize=2, zorder=1)
        ax.scatter(100 * h["mean"], yi, s=42, facecolor="white", edgecolor=INK, lw=1.5, zorder=3,
                   label="Honest answers" if yi == 0 else None)
        ax.scatter(100 * g["mean"], yi, s=42, color=INK, zorder=3,
                   label=f"{rho:.0%} of applicants game" if yi == 0 else None)
        right = max(h["mean"], g.hi)
        ax.annotate(f"{100 * h['mean']:.0f}% → {100 * g['mean']:.0f}%" if m != "random"
                    else f"{100 * h['mean']:.0f}% (cannot be gamed)",
                    (100 * right, yi), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(order)), [f"{names[m]}" + (f" ({m})" if m.startswith("M") else "")
                                      for m in order[::-1]])
    lo_x, hi_x = ax.get_xlim()
    ax.set_xlim(0, hi_x + 0.22 * hi_x)
    ax.set_xlabel("Benefit lost (% of the need the best possible selection would serve)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    _title(fig, "Why ML: the models miss less need than simple rules",
           "Budget top 10%; mean over seeds, whiskers = 95% interval. Lower is better.")
    _stamp(fig, note)
    fig.savefig(out / "fig_why_ml.png")
    plt.close(fig)
    return s
