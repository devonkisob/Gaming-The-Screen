"""Fast checks of the pieces everything else depends on.  Run: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gts.allocation import benefit_lost, weighted_topk  # noqa: E402
from gts.data import special_code_range  # noqa: E402
from gts.gaming import (allowed_steps, exhaustive_min_steps, greedy_best_response,  # noqa: E402
                        move_vectors)


def test_special_codes():
    assert special_code_range(1) == (6, 9)
    assert special_code_range(2) == (96, 99)


def test_allowed_steps():
    # a slot is worth 1; total cost must stay below 1
    assert allowed_steps(0.25) == 3
    assert allowed_steps(0.5) == 1
    assert allowed_steps(0.125) == 7
    assert allowed_steps(1 / 3) == 2


def test_weighted_topk_respects_budget():
    rng = np.random.default_rng(0)
    s, w = rng.random(1000), rng.gamma(2, 1, 1000)
    sel, tau = weighted_topk(s, w, 0.1)
    assert w[sel].sum() <= 0.1 * w.sum() + 1e-9
    assert s[sel].min() == tau and (s[~sel] <= tau).all()


def test_benefit_lost_is_zero_for_best_selection():
    y, w = np.arange(10.0), np.ones(10)
    opt, _ = weighted_topk(y, w, 0.3)
    assert benefit_lost(y, w, opt, opt) == 0.0
    worst, _ = weighted_topk(-y, w, 0.3)
    assert abs(benefit_lost(y, w, worst, opt) - 21 / 24) < 1e-12   # picks 0+1+2 instead of 7+8+9


def _toy():
    # 3 gameable answers with 5 levels each; score = sum of answers
    levels = [np.arange(5.0)] * 3
    X = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [4.0, 4.0, 4.0]])
    return X, levels, (lambda Z: Z.sum(axis=1))


def test_greedy_reaches_cutoff_within_budget():
    X, levels, f = _toy()
    mask = np.ones_like(X, dtype=bool)
    res = greedy_best_response(f, X, [0, 1, 2], levels, mask, tau=5.0,
                               kappa=np.full(3, 0.25), eligible=np.array([True, True, False]))
    # applicant 0 needs 5 steps (> 3 allowed): does not game; applicant 1 needs 2 steps
    assert not res.success[0] and res.success[1] and res.steps[1] == 2
    assert f(res.X[1:2])[0] >= 5.0
    assert (res.X[0] == X[0]).all()          # failed gamers answer honestly


def test_frozen_answers_cannot_game():
    X, levels, f = _toy()
    res = greedy_best_response(f, X, [0, 1, 2], levels, np.zeros_like(X, dtype=bool), tau=5.0,
                               kappa=np.full(3, 0.25), eligible=np.ones(3, dtype=bool))
    assert not res.success.any() and (res.X == X).all()


def test_greedy_matches_exhaustive_on_toy():
    X, levels, f = _toy()
    mask = np.ones_like(X, dtype=bool)
    V = move_vectors(3, 3, 2)
    assert exhaustive_min_steps(f, X[1], [0, 1, 2], levels, mask[1], 5.0, V) == 2
    assert exhaustive_min_steps(f, X[0], [0, 1, 2], levels, mask[0], 5.0, V) == -1


def test_consistency_check_flags_only_unseen_combinations():
    from gts.models import ConsistencyCheck
    cols = ["worked", "hours", "other"]
    # honest: worked (1) always has hours > 0; not worked (2) always has 0 hours
    X_tr = np.array([[1, 3, 0], [1, 1, 5], [2, 0, 2], [2, 0, 9]], dtype=float)
    chk = ConsistencyCheck(cols, ["worked", "hours"], zero_only=["hours"]).fit(X_tr)
    X = np.array([[1, 2, 7],    # worked, some hours (a new band, but non-zero): allowed
                  [2, 0, 1],    # not worked, 0 hours: allowed
                  [1, 0, 0]],   # worked, 0 hours: never seen -> flagged
                 dtype=float)
    assert chk(X).tolist() == [False, False, True]
