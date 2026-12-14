"""Loading, cleaning and encoding the PUMF survey files.

Statistics Canada PUMFs reserve the top four codes of every field for
non-responses: for a one-character field, 6 = valid skip, 7 = don't know,
8 = refusal, 9 = not stated; for a two-character field 96-99; and so on.
``clean_special`` turns those into missing values using each variable's width
from the data dictionary.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pathlib import Path

from .specs import DatasetSpec, load_positions


def special_code_range(width: int) -> tuple[int, int]:
    """Reserved non-response codes for a field of the given width (e.g. 1 -> 6..9)."""
    return 10 ** width - 4, 10 ** width - 1


def reserved_codes(var: str, spec: DatasetSpec) -> tuple[float, float, float] | None:
    """(valid-skip code, lowest reserved code, highest reserved code) for a variable."""
    if var in spec.special_codes:
        return spec.special_codes[var]
    w = spec.widths.get(var)
    if w is None:
        return None
    lo, hi = special_code_range(w)
    return lo, lo, hi


def clean_special(df: pd.DataFrame, spec: DatasetSpec, skip: tuple[str, ...] = ()) -> pd.DataFrame:
    """Replace valid skips with their meaning where the spec gives one, turn every other
    reserved code (don't know, refusal, not stated) into missing, then apply recodes."""
    out = df.copy()
    for c in out.columns:
        s = pd.to_numeric(out[c], errors="coerce")
        codes = reserved_codes(c, spec)
        if codes is not None and c not in skip:
            skip_code, lo, hi = codes
            is_skip = np.isclose(s, skip_code)
            reserved = (s >= lo - 1e-9) & (s <= hi + 1e-9)
            s = s.mask(reserved)
            if c in spec.valid_skip:
                s = s.mask(is_skip, spec.valid_skip[c])
        if c in spec.recode:
            s = s.map(spec.recode[c]).where(s.notna())
        out[c] = s
    return out


def read_raw(path: str, spec: DatasetSpec) -> pd.DataFrame:
    """Read a PUMF file: CSV, Stata (.dta), SAS (.sas7bdat) or the fixed-width text file
    (.txt/.dat, read with the character positions from the data dictionary)."""
    suffix = Path(path).suffix.lower()
    if suffix in (".txt", ".dat"):
        pos = load_positions(spec.dictionary)
        cols = [c for c in spec.all_vars() if c in pos]
        raw = pd.read_fwf(path, colspecs=[(pos[c][0] - 1, pos[c][1]) for c in cols],
                          names=cols, header=None, dtype=str)
    elif suffix == ".dta":
        raw = pd.read_stata(path, convert_categoricals=False)
    elif suffix == ".sas7bdat":
        raw = pd.read_sas(path)
    else:
        raw = pd.read_csv(path, low_memory=False)
    raw.columns = [str(c).strip().upper() for c in raw.columns]
    return raw


def load_survey(csv_path: str, spec: DatasetSpec) -> pd.DataFrame:
    """Read the PUMF file, keep the variables the spec uses, clean codes, filter rows,
    and attach the label (column ``y``), weight (``w``) and group labels (``group:<name>``)."""
    raw = read_raw(csv_path, spec)
    missing = [c for c in spec.all_vars() if c not in raw.columns]
    if missing:
        raise KeyError(f"{spec.name}: columns not found in {csv_path}: {missing}")
    df = clean_special(raw[spec.all_vars()], spec, skip=(spec.weight,))
    if spec.row_filter is not None:
        df = df[spec.row_filter(df).fillna(False).to_numpy()]
    df = df.assign(y=spec.label(df), w=df[spec.weight].astype(float))
    df = df[df["y"].notna() & (df["w"] > 0)].copy()
    for gname, gfun in spec.groups.items():
        df[f"group:{gname}"] = gfun(df).to_numpy()
    return df.reset_index(drop=True)


@dataclass
class Encoded:
    """Model-ready inputs for one set of applicants (training or test rows)."""
    X: np.ndarray               # model inputs, one row per applicant
    columns: list[str]          # names of the columns of X
    game_cols: list[int]        # positions in X of the gameable features
    game_levels: list[np.ndarray]  # ordered levels each gameable feature can take
    game_mask: np.ndarray       # n x G: True where the answer was given (so it can be changed)


class Preprocessor:
    """Fit on the training rows only, then encode any rows the same way.

    * Features missing in more than ``max_missing`` of training rows are dropped.
    * Continuous answers are cut into bands: the spec's explicit bands (e.g. hours
      worked 0, 1-14, 15-29, 30-39, 40-49, 50+), otherwise ``n_bands`` quantile bands
      for any ordered feature with more than ``max_levels`` distinct values.
      One gaming step = one band.
    * Missing ordered values are filled with the training median, with a
      ``<var>__na`` indicator; a filled-in answer cannot be gamed.
    * Unordered features are one-hot encoded.
    """

    def __init__(self, spec: DatasetSpec, max_levels: int = 12, n_bands: int = 6,
                 max_missing: float = 0.6):
        """max_levels: band any ordered answer with more distinct values than this;
        n_bands: number of quantile bands then; max_missing: drop features missing more often.
        """
        self.spec, self.max_levels, self.n_bands, self.max_missing = spec, max_levels, n_bands, max_missing

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        """Learn, from training rows only: kept features, band edges, fill values,
        gameable levels and one-hot categories.
        """
        s = self.spec
        keep = lambda cols: [c for c in cols if df[c].isna().mean() <= self.max_missing]
        self.dropped = [c for c in s.fixed_ordinal + s.fixed_nominal + s.fixed_numeric + s.gameable
                        if df[c].isna().mean() > self.max_missing]
        self.ordinal = keep(s.fixed_ordinal)
        self.numeric = keep(s.fixed_numeric)
        self.nominal = keep(s.fixed_nominal)
        self.gameable = keep(s.gameable)
        self.edges: dict[str, np.ndarray] = {}
        banded = {}
        for c in self.ordinal + self.gameable:
            v = df[c].dropna()
            if c in s.bands:
                self.edges[c] = np.asarray(s.bands[c], dtype=float)
                banded[c] = np.searchsorted(self.edges[c], v, side="right").astype(float)
            elif v.nunique() > self.max_levels:
                q = np.unique(np.quantile(v, np.linspace(0, 1, self.n_bands + 1)[1:-1]))
                self.edges[c] = q
                banded[c] = np.searchsorted(q, v, side="right").astype(float)
            else:
                banded[c] = v.to_numpy(dtype=float)
        self.medians = {c: float(np.median(banded[c])) if len(banded[c]) else 0.0
                        for c in self.ordinal + self.gameable}
        self.levels = {c: np.unique(banded[c]) for c in self.gameable}
        self.num_fill = {c: (0.0 if c in s.zero_if_missing else float(df[c].median()))
                         for c in self.numeric}
        self.categories = {c: sorted(df[c].dropna().unique().tolist()) for c in self.nominal}
        self.na_flag = [c for c in self.ordinal + self.gameable + self.numeric if df[c].isna().any()]
        return self

    def _band(self, c: str, v: pd.Series) -> np.ndarray:
        """Map raw values of variable c to band numbers (unchanged if c is not banded)."""
        x = v.to_numpy(dtype=float, copy=True)
        if c in self.edges:
            out = np.searchsorted(self.edges[c], np.nan_to_num(x), side="right").astype(float)
            out[np.isnan(x)] = np.nan
            return out
        return x

    def transform(self, df: pd.DataFrame) -> Encoded:
        """Encode rows with the fitted rules. Columns: ordered and gameable answers (as band
        numbers), continuous inputs, missing-value indicators, then one-hot nominal answers.
        """
        blocks, names = [], []
        for c in self.ordinal + self.gameable:
            x = self._band(c, df[c])
            if c in self.gameable:  # snap unseen test values onto a training level
                lv = self.levels[c]
                ok = ~np.isnan(x)
                idx = np.clip(np.searchsorted(lv, x[ok]), 0, len(lv) - 1)
                x[ok] = lv[idx]
            blocks.append(np.where(np.isnan(x), self.medians[c], x)); names.append(c)
        for c in self.numeric:
            x = df[c].to_numpy(dtype=float, copy=True)
            blocks.append(np.where(np.isnan(x), self.num_fill[c], x)); names.append(c)
        for c in self.na_flag:
            blocks.append(df[c].isna().to_numpy(dtype=float)); names.append(f"{c}__na")
        for c in self.nominal:
            v = df[c].to_numpy()
            for cat in self.categories[c]:
                blocks.append((v == cat).astype(float)); names.append(f"{c}={cat:g}")
        X = np.column_stack(blocks) if blocks else np.zeros((len(df), 0))
        game_cols = [names.index(c) for c in self.gameable]
        mask = np.column_stack([df[c].notna().to_numpy() for c in self.gameable]) if self.gameable \
            else np.zeros((len(df), 0), dtype=bool)
        return Encoded(X=X, columns=names, game_cols=game_cols,
                       game_levels=[self.levels[c] for c in self.gameable], game_mask=mask)
