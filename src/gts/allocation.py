"""Budgeted selection and the decision metrics.

The program funds applicants in score order until the budget, a share ``frac``
of the (survey-weighted) population, is used. Survey weights make every result
describe the Canadian population rather than the sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def weighted_topk(score: np.ndarray, w: np.ndarray, frac: float,
                  tiebreak: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Select the highest scores until their total weight reaches ``frac`` of all weight.

    Returns the boolean selection and the cutoff score tau (score of the last
    person funded). Ties are broken by ``tiebreak`` (a fixed random number per
    applicant) so that results do not depend on row order.
    """
    n = len(score)
    tb = np.zeros(n) if tiebreak is None else tiebreak
    order = np.lexsort((tb, -score))
    cw = np.cumsum(w[order])
    n_sel = max(1, int(np.searchsorted(cw, frac * w.sum(), side="right")))
    sel = np.zeros(n, dtype=bool)
    sel[order[:n_sel]] = True
    return sel, float(score[order[n_sel - 1]])


def need_served(y: np.ndarray, w: np.ndarray, sel: np.ndarray) -> float:
    """Total survey-weighted need of the funded applicants."""
    return float(np.sum(w[sel] * y[sel]))


def benefit_lost(y: np.ndarray, w: np.ndarray, sel: np.ndarray, opt: np.ndarray) -> float:
    """Need served by the best possible selection minus need served by the model's
    selection, as a share of the best (0 = perfect, 1 = served no need)."""
    best = need_served(y, w, opt)
    return (best - need_served(y, w, sel)) / best if best > 0 else 0.0


def group_outcomes(y: np.ndarray, w: np.ndarray, sel: np.ndarray, opt: np.ndarray,
                   groups: np.ndarray) -> pd.DataFrame:
    """Per group: share of funded slots, share under the best selection, and the share
    of the group's deserving need that was missed (members in the best selection who
    were not funded, weighted by their need)."""
    rows = []
    for g in pd.unique(groups):
        m = groups == g
        deserving = need_served(y, w, opt & m)
        rows.append({
            "group": g,
            "slot_share": float(w[sel & m].sum() / w[sel].sum()),
            "slot_share_best": float(w[opt & m].sum() / w[opt].sum()),
            "missed_need_share": (float(np.sum((w * y)[opt & m & ~sel])) / deserving) if deserving > 0 else np.nan,
        })
    return pd.DataFrame(rows)
