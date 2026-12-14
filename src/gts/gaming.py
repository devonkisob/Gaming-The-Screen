"""Simulating applicants who game a screening model.

Assumptions (stated in docs/formulation.md):

* An applicant knows the scoring rule and the cutoff score tau from honest
  applications (published thresholds, word of mouth, past rounds). They do not
  need anyone else's score.
* Only self-reported answers can change, and only to a neighbouring category
  (or band) per step, at most ``step_cap`` steps away from the true answer.
* Each step costs kappa; a slot is worth 1. An applicant games only if some
  change gets them to tau with total cost below 1, i.e. at most
  ``allowed_steps(kappa)`` steps.
* Search is greedy: at each step the applicant makes the single change that
  raises their score most, and stops as soon as they reach tau. If they cannot
  reach tau within their allowed steps they do not game at all.
  ``exhaustive_min_steps`` checks on a sample how often greedy misses a cheaper
  change (experiment E0b).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable

import numpy as np

ScoreFn = Callable[[np.ndarray], np.ndarray]


def allowed_steps(kappa: np.ndarray | float) -> np.ndarray:
    """Largest number of steps whose total cost kappa * steps is still below 1."""
    k = np.asarray(kappa, dtype=float)
    return (np.ceil(1.0 / k - 1e-9) - 1).astype(int)


def _level_index(X: np.ndarray, game_cols: list[int], levels: list[np.ndarray]) -> np.ndarray:
    """Position of each applicant's current answer in each gameable feature's level list."""
    L = np.zeros((X.shape[0], len(game_cols)), dtype=int)
    for j, (c, lv) in enumerate(zip(game_cols, levels)):
        L[:, j] = np.clip(np.searchsorted(lv, X[:, c]), 0, len(lv) - 1)
    return L


@dataclass
class GamingResult:
    """Outcome of the gaming simulation for every applicant."""
    X: np.ndarray          # inputs after gaming (unchanged rows for non-gamers)
    success: np.ndarray    # True where the applicant can reach tau and would game
    steps: np.ndarray      # number of steps taken (0 for non-gamers)


def greedy_best_response(score_fn: ScoreFn, X: np.ndarray, game_cols: list[int],
                         levels: list[np.ndarray], game_mask: np.ndarray, tau: float,
                         kappa: np.ndarray, eligible: np.ndarray, step_cap: int = 2,
                         chunk: int = 2000) -> GamingResult:
    """Each eligible applicant's cheapest way (found greedily) to reach the cutoff tau.

    Vectorized over applicants in chunks: at every step, all 2G one-step moves (each
    gameable answer up or down one level) are scored at once and the best is applied.
    Applicants who cannot reach tau within their allowed steps keep their true answers.

    score_fn   the model's scoring function (rows of X -> scores)
    game_mask  n x G, True where an answer was given and so can be changed
    kappa      cost per step for each applicant (sets their allowed steps)
    eligible   who may game (in the experiments: applicants not funded honestly)
    """
    n, G = X.shape[0], len(game_cols)
    Xnew = X.copy()
    success = np.zeros(n, dtype=bool)
    steps_out = np.zeros(n, dtype=int)
    max_steps_all = np.minimum(allowed_steps(np.broadcast_to(kappa, (n,))), step_cap * G)
    idx_all = np.where(eligible & (max_steps_all > 0))[0]
    if G == 0 or len(idx_all) == 0:
        return GamingResult(Xnew, success, steps_out)
    nlev = np.array([len(lv) for lv in levels])
    moves = [(j, d) for j in range(G) for d in (-1, +1)]
    mj = np.array([m[0] for m in moves]); md = np.array([m[1] for m in moves])

    for start in range(0, len(idx_all), chunk):
        idx = idx_all[start:start + chunk]
        A = X[idx].copy()
        L = _level_index(A, game_cols, levels)
        moved = np.zeros_like(L)
        steps = np.zeros(len(idx), dtype=int)
        cur = score_fn(A)
        max_steps = max_steps_all[idx]
        reached = cur >= tau
        active = ~reached & (max_steps > 0)
        mask = game_mask[idx]
        while active.any():
            ai = np.where(active)[0]
            na = len(ai)
            # candidate level index for every (applicant, move)
            newL = L[ai][:, mj] + md[None, :]
            newmoved = moved[ai][:, mj] + md[None, :]
            valid = ((newL >= 0) & (newL < nlev[mj][None, :]) & mask[ai][:, mj]
                     & (np.abs(newmoved) <= step_cap))
            B = np.repeat(A[ai], len(moves), axis=0)
            rows = np.arange(na * len(moves))
            colpos = np.array(game_cols)[np.tile(mj, na)]
            newvals = np.empty(na * len(moves))
            flatL = np.clip(newL.ravel(), 0, None)
            for j in range(G):  # look up the value of each candidate level
                sel = np.tile(mj, na) == j
                newvals[sel] = levels[j][np.minimum(flatL[sel], nlev[j] - 1)]
            B[rows, colpos] = newvals
            s = score_fn(B).reshape(na, len(moves))
            s[~valid] = -np.inf
            best = s.argmax(axis=1)
            best_s = s[np.arange(na), best]
            improve = best_s > cur[ai] + 1e-12
            # apply the best move where it helps
            up = ai[improve]; bj = mj[best[improve]]; bd = md[best[improve]]
            L[up, bj] += bd
            moved[up, bj] += bd
            A[up, np.array(game_cols)[bj]] = [levels[j][l] for j, l in zip(bj, L[up, bj])]
            cur[up] = best_s[improve]
            steps[up] += 1
            reached[up] = cur[up] >= tau
            active[ai[~improve]] = False          # no change helps: give up
            active[up] = ~reached[up] & (steps[up] < max_steps[up])
        ok = reached & (steps > 0)
        Xnew[idx[ok]] = A[ok]
        success[idx[ok]] = True
        steps_out[idx[ok]] = steps[ok]
    return GamingResult(Xnew, success, steps_out)


def move_vectors(G: int, max_total: int, step_cap: int) -> np.ndarray:
    """All changes to G answers with at most ``max_total`` steps in total and at most
    ``step_cap`` steps on any one answer (excluding the zero change)."""
    vecs = []
    for total in range(1, max_total + 1):
        for feats in itertools.combinations_with_replacement(range(G), total):
            for signs in itertools.product((-1, 1), repeat=total):
                v = np.zeros(G, dtype=int)
                for f, sg in zip(feats, signs):
                    v[f] += sg
                if np.abs(v).sum() == total and np.abs(v).max() <= step_cap:
                    vecs.append(v)
    V = np.unique(np.array(vecs), axis=0)
    return V[np.argsort(np.abs(V).sum(axis=1), kind="stable")]


def exhaustive_min_steps(score_fn: ScoreFn, x: np.ndarray, game_cols: list[int],
                         levels: list[np.ndarray], mask_row: np.ndarray, tau: float,
                         V: np.ndarray) -> int:
    """Fewest steps (from the candidate list V) that lift one applicant to tau; -1 if none."""
    G = len(game_cols)
    L0 = _level_index(x[None, :], game_cols, levels)[0]
    newL = L0[None, :] + V
    nlev = np.array([len(lv) for lv in levels])
    valid = np.all((newL >= 0) & (newL < nlev[None, :]), axis=1)
    valid &= np.all((V == 0) | mask_row[None, :], axis=1)
    if not valid.any():
        return -1
    Vv, Lv = V[valid], newL[valid]
    B = np.repeat(x[None, :], len(Vv), axis=0)
    for j in range(G):
        B[:, game_cols[j]] = levels[j][Lv[:, j]]
    s = score_fn(B)
    hit = s >= tau
    return int(np.abs(Vv[hit]).sum(axis=1).min()) if hit.any() else -1
