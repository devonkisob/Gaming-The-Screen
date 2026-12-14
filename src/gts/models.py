"""The four screening models (M1-M4) and three defences (D1-D3).

Every model exposes ``fit(X, y)`` and ``score(X)``: a higher score means the
program thinks the applicant needs help more. The program funds the top scores.

M1  linear regression on need (ridge, penalty chosen by cross-validation)
M2  gradient-boosted trees on need (LightGBM)
M3  logistic regression predicting "in the top k by true need"
M4  decision-weighted least squares: ridge regression whose sample weights grow
    with how much each applicant's error changes who gets selected
    (after Lawless & Zhou, 2022)

P0  no-ML reference: an equal-weight points checklist. Every answer is standardized
    and counts +1 or -1 depending on whether it rises or falls with need in the
    training data; the score is the sum. Only the directions come from data, which
    is generous to the checklist. Used only in the "why ML" experiment.

D1  drop the self-reported (gameable) features
D2  train on gamed copies: add each training applicant's best gaming response,
    labelled with their true need, and refit (repeated ``d2_rounds`` times)
D3  penalize the model more for relying on self-reported features
    (linear models: ridge penalty x gamma on those features;
     trees: their split gains scaled by 1/gamma)
D4  consistency check on the form: the model is trained as usual, but the program rejects
    any application whose linked answers (e.g. worked / weeks / hours / job type) form a
    combination that no honest training applicant gave. Gamers do not know about the check.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegressionCV, RidgeCV, Ridge
from sklearn.model_selection import GridSearchCV, KFold

from .allocation import weighted_topk
from .gaming import greedy_best_response

MODELS = ("M1", "M2", "M3", "M4")          # the four ML screening models
BASELINE = "P0"                             # the no-ML points checklist
MODEL_NAMES = {"M1": "Linear regression", "M2": "Boosted trees",
               "M3": "Selection classifier", "M4": "Decision-weighted LS",
               "P0": "Points checklist (no ML)"}
DEFENCES = ("none", "D1", "D2", "D3", "D4")
DEFENCE_NAMES = {"none": "No defence", "D1": "Drop self-reports",
                 "D2": "Train on gamed copies", "D3": "Penalize self-reports",
                 "D4": "Consistency check"}


class ConsistencyCheck:
    """D4: flag applications whose linked answers form a combination never seen among honest
    training applicants (e.g. 'worked in the year' with 0 weeks and 0 hours).

    columns    names of the encoded columns
    linked     answers that the questionnaire's skip logic ties together
    zero_only  linked answers compared only as 'lowest band' vs 'higher' (e.g. 0 hours vs
               some hours), so that rare but real values are not flagged
    """
    def __init__(self, columns: list[str], linked: list[str], zero_only: list[str] = ()):
        """Store which encoded columns form the combination."""
        self.cols = [columns.index(v) for v in linked if v in columns]
        self.zero = [v in zero_only for v in linked if v in columns]

    def _keys(self, X: np.ndarray) -> np.ndarray:
        """One row per applicant: the values (or zero/non-zero flags) of the linked answers."""
        K = X[:, self.cols].copy()
        for j, z in enumerate(self.zero):
            if z:
                K[:, j] = K[:, j] == self.lowest[j]
        return K

    def fit(self, X: np.ndarray) -> "ConsistencyCheck":
        """Learn the allowed combinations from honest training answers."""
        self.lowest = X[:, self.cols].min(axis=0) if self.cols else np.zeros(0)
        self.seen = set(map(tuple, self._keys(X)))
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """True where an application's combination was never seen (it would be rejected)."""
        if not self.cols:
            return np.zeros(len(X), dtype=bool)
        return np.array([tuple(k) not in self.seen for k in self._keys(X)], dtype=bool)


def top_label(y: np.ndarray, frac: float) -> np.ndarray:
    """1 if the applicant's true need puts them in the top ``frac``.

    Ties at the cutoff count as in. When the need is 0/1 and the budget is larger than
    the share of people in need (e.g. funding 20% when 11% are poor), every tie would be
    "in", so the label falls back to "in need" (y above the cutoff value)."""
    cut = np.quantile(y, 1 - frac)
    lab = y >= cut
    if lab.all():
        lab = y > cut
    return lab.astype(int)


class ScreenModel:
    """One screening model, optionally trained with a defence.

    kind     M1-M4, or P0 (the no-ML points checklist)
    defence  none, D1, D2 or D3 (see the module docstring)
    frac     budget share; M3's label and M4's weights depend on it
    gamma    D3 penalty multiplier on self-reported features
    d2_kappa, d2_rounds  D2's assumed gaming cost and number of augment-refit rounds
    consistency  D4's (linked answers, answers compared as zero / non-zero only)
    check        after fit: the D4 consistency check, or None for every other defence
    """
    def __init__(self, kind: str, columns: list[str], game_cols: list[int],
                 game_levels: list[np.ndarray], defence: str = "none", frac: float = 0.10,
                 seed: int = 0, gamma: float = 10.0, d2_kappa: float = 0.25,
                 d2_rounds: int = 2, step_cap: int = 2, m4_strength: float = 2.0,
                 n_jobs: int = 2, consistency: tuple[list[str], list[str]] = ([], [])):
        """Store settings and mark which encoded columns come from self-reported answers."""
        assert kind in MODELS + (BASELINE,) and defence in DEFENCES
        assert kind != BASELINE or defence == "none", "the checklist is only run undefended"
        self.kind, self.defence, self.frac, self.seed = kind, defence, frac, seed
        self.gamma, self.d2_kappa, self.d2_rounds = gamma, d2_kappa, d2_rounds
        self.step_cap, self.m4_strength, self.n_jobs = step_cap, m4_strength, n_jobs
        self.columns, self.game_cols, self.game_levels = columns, game_cols, game_levels
        game_names = {columns[c] for c in game_cols}
        self.is_game = np.array([c in game_names or c.split("__na")[0] in game_names
                                 for c in columns])
        self.use = ~self.is_game if defence == "D1" else np.ones(len(columns), dtype=bool)
        self.consistency, self.check = consistency, None

    # ----- internals ---------------------------------------------------------
    def _linear_inputs(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Standardize the used columns (statistics from training rows). Under D3, shrink
        self-reported columns by 1/sqrt(gamma): with a ridge penalty this is the same as
        multiplying the penalty on their weights by gamma.
        """
        Z = X[:, self.use]
        if fit:
            self.mu, self.sd = Z.mean(axis=0), Z.std(axis=0)
            self.sd[self.sd == 0] = 1.0
        Z = (Z - self.mu) / self.sd
        if self.defence == "D3":  # ridge on scaled column = penalty x gamma on its weight
            Z = Z * np.where(self.is_game[self.use], 1.0 / np.sqrt(self.gamma), 1.0)
        return Z

    def _top_label(self, y: np.ndarray) -> np.ndarray:
        """M3's training label: in the top k by true need."""
        return top_label(y, self.frac)

    def _decision_weights(self, y: np.ndarray, s: np.ndarray) -> np.ndarray:
        """M4 sample weights: 1 + strength * (normalized regret), where an applicant's regret is
        how far their need is from the selection cutoff if the current model puts them on
        the wrong side of it (wrongly funded or wrongly left out), else 0.
        """
        n = len(y)
        rng = np.random.default_rng(self.seed)
        w1 = np.ones(n)
        opt, _ = weighted_topk(y, w1, self.frac, rng.random(n))
        sel, _ = weighted_topk(s, w1, self.frac, rng.random(n))
        y_cut = y[opt].min()
        regret = np.where(sel != opt, np.abs(y - y_cut), 0.0)
        if (regret > 0).any():
            regret = regret / regret[regret > 0].mean()
        return 1.0 + self.m4_strength * regret

    def _fit_once(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit the model once on (X, y); hyperparameters chosen by cross-validation."""
        k = self.kind
        if k == BASELINE:
            Z = self._linear_inputs(X, fit=True)
            yc = y - y.mean()
            cov = (Z * yc[:, None]).mean(axis=0)   # Z is standardized, so sign(cov) = sign(corr)
            self.points = np.sign(cov)             # +1, -1, or 0 for a constant column
        elif k in ("M1", "M4"):
            Z = self._linear_inputs(X, fit=True)
            self.est = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(Z, y)
            if k == "M4":
                alpha = self.est.alpha_
                for _ in range(2):  # reweight by decision regret, refit
                    sw = self._decision_weights(y, self.est.predict(Z))
                    self.est = Ridge(alpha=alpha).fit(Z, y, sample_weight=sw)
        elif k == "M3":
            Z = self._linear_inputs(X, fit=True)
            with warnings.catch_warnings():  # scikit-learn version-transition notices
                warnings.simplefilter("ignore", FutureWarning)
                self.est = LogisticRegressionCV(Cs=8, cv=3, scoring="roc_auc", max_iter=3000,
                                                n_jobs=self.n_jobs).fit(Z, self._top_label(y))
        elif k == "M2":
            import lightgbm as lgb
            contri = np.where(self.is_game[self.use], 1.0 / self.gamma, 1.0) \
                if self.defence == "D3" else None
            base = dict(n_estimators=300, learning_rate=0.05, min_child_samples=50,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                        random_state=self.seed, verbose=-1, n_jobs=self.n_jobs)
            if contri is not None:
                base["feature_contri"] = contri.tolist()
            if not hasattr(self, "m2_params"):  # tune once, reuse for D2 refits
                gs = GridSearchCV(lgb.LGBMRegressor(**base),
                                  {"num_leaves": [15, 31], "n_estimators": [200, 400]},
                                  cv=KFold(3, shuffle=True, random_state=self.seed),
                                  scoring="neg_mean_squared_error")
                gs.fit(X[:, self.use], y)
                self.m2_params = gs.best_params_
            self.est = lgb.LGBMRegressor(**{**base, **self.m2_params}).fit(X[:, self.use], y)

    # ----- public API --------------------------------------------------------
    def score(self, X: np.ndarray) -> np.ndarray:
        """Priority score for each row of X (higher = more likely to be funded)."""
        if self.kind == BASELINE:
            return self._linear_inputs(X) @ self.points
        if self.kind in ("M1", "M4"):
            return self.est.predict(self._linear_inputs(X))
        if self.kind == "M3":
            return self.est.predict_proba(self._linear_inputs(X))[:, 1]
        return self.est.predict(X[:, self.use])

    def fit(self, X: np.ndarray, y: np.ndarray, game_mask: np.ndarray) -> "ScreenModel":
        """Train the model. Under D4, also learn the allowed answer combinations from the
        (honest) training rows. Under D2, repeat: simulate the training applicants' gaming against
        the current model, add the gamed copies with their true need as label, and refit.
        """
        self._fit_once(X, y)
        if self.defence == "D4":
            self.check = ConsistencyCheck(self.columns, *self.consistency).fit(X)
        if self.defence == "D2":
            Xa, ya = X, y
            for r in range(self.d2_rounds):
                s = self.score(X)
                n = len(y)
                sel, tau = weighted_topk(s, np.ones(n), self.frac,
                                         np.random.default_rng(self.seed + r).random(n))
                res = greedy_best_response(self.score, X, self.game_cols, self.game_levels,
                                           game_mask, tau, np.full(n, self.d2_kappa), ~sel,
                                           step_cap=self.step_cap)
                self.d2_added = int(res.success.sum())
                Xa = np.vstack([X, res.X[res.success]])
                ya = np.concatenate([y, y[res.success]])
                self._fit_once(Xa, ya)
        return self
