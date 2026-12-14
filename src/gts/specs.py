"""Dataset specifications: which survey variables play which role.

Every variable used by the project is listed here exactly once, with its role:

* label        -- the true need y the program cannot see at intake (never an input)
* fixed        -- inputs an applicant cannot change (verifiable from records)
* gameable     -- self-reported inputs an applicant could shade to look needier
* groups       -- used only to measure who wins and loses, never as inputs
* weight       -- Statistics Canada survey weight, used in every allocation metric

Variable names, field widths, codes and universes come from the PUMF data
dictionaries (CCHS 2022 and CIS 2022) and were checked against the real files with
``scripts/check_codes.py``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

_DICT_DIR = Path(__file__).parent / "dictionaries"


def load_widths(filename: str) -> dict[str, int]:
    """Field width (number of characters) of every variable, from the dictionary."""
    raw = json.loads((_DICT_DIR / filename).read_text())
    return {name: int(pos_width[1]) for name, pos_width in raw.items()}


def load_positions(filename: str) -> dict[str, tuple[int, int]]:
    """Start and end character (1-based, inclusive) of every variable in the fixed-width file."""
    raw = json.loads((_DICT_DIR / filename).read_text())
    return {name: tuple(int(x) for x in pw[0].split("-")) for name, pw in raw.items()}


@dataclass
class DatasetSpec:
    """Everything dataset-specific: which variables are the label, fixed inputs, gameable
    answers, groups and weight, plus the cleaning rules taken from the data dictionary.
    """
    name: str
    weight: str
    label: Callable[[pd.DataFrame], pd.Series]      # cleaned frame -> need y (NaN = drop row)
    label_items: list[str]                          # raw variables the label is built from
    fixed_ordinal: list[str]                        # ordered codes, used as numbers
    fixed_nominal: list[str]                        # unordered codes, one-hot encoded
    gameable: list[str]                             # self-reported, ordered codes
    groups: dict[str, Callable[[pd.DataFrame], pd.Series]]
    e2_group: str                                   # grouping used in experiment E2
    widths: dict[str, int]
    dictionary: str = ""                            # dictionary file (for fixed-width input)
    fixed_numeric: list[str] = field(default_factory=list)  # continuous inputs
    zero_if_missing: list[str] = field(default_factory=list)  # NaN means "none", e.g. rent for owners
    row_filter: Callable[[pd.DataFrame], pd.Series] | None = None
    filter_vars: list[str] = field(default_factory=list)
    # Explicit bands for continuous answers: one gaming step = one band.
    # Edges are lower bounds of bands 1, 2, ...; values below the first edge are band 0.
    bands: dict[str, list[float]] = field(default_factory=dict)
    # "Valid skip" means the question was not asked because it did not apply. Where the
    # dictionary's universe makes the meaning clear, replace the skip with that answer
    # (e.g. hours worked for someone who did not work = 0). Otherwise it stays missing.
    valid_skip: dict[str, float] = field(default_factory=dict)
    # Non-standard reserved codes, as (valid-skip code, lowest reserved, highest reserved)
    special_codes: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    # Re-order unordered answer codes so that one step means a neighbouring answer
    recode: dict[str, dict[float, float]] = field(default_factory=dict)
    # D4 consistency check: gameable answers tied together by the questionnaire's skip logic,
    # and those compared only as lowest band (none) vs higher
    linked: list[str] = field(default_factory=list)
    linked_zero_only: list[str] = field(default_factory=list)

    def all_vars(self) -> list[str]:
        """Every raw variable the pipeline reads (no duplicates, order kept)."""
        cols = (self.label_items + self.fixed_ordinal + self.fixed_nominal + self.fixed_numeric
                + self.gameable + self.filter_vars + [self.weight] + self.group_vars())
        return list(dict.fromkeys(cols))

    def group_vars(self) -> list[str]:
        """Raw variables needed to build the evaluation groups."""
        return list(dict.fromkeys(GROUP_SOURCE_VARS.get(self.name.split(":")[0], [])))


# ---------------------------------------------------------------------------
# CCHS 2022 -- main dataset: allocating care-coordination slots
# ---------------------------------------------------------------------------
CCHS_CONDITIONS = ["CCC_05",     # diabetes
                   "CCC_80",     # high blood pressure
                   "CCC_90",     # high blood cholesterol
                   "CCC_135",    # mood disorder
                   "CCCDGSKL",   # musculoskeletal condition
                   "CCCDGCAR"]   # heart disease or stroke
CCHS_YES = 1  # checked against the data dictionary: 1 = yes, 2 = no


def _cchs_condition_count(df: pd.DataFrame) -> pd.Series:
    """Need = how many of the six conditions the respondent reports (0-6);
    missing if any of the six is missing.
    """
    items = df[CCHS_CONDITIONS]
    y = (items == CCHS_YES).sum(axis=1).astype(float)
    return y.where(items.notna().all(axis=1))


def _cchs_fair_poor_health(df: pd.DataFrame) -> pd.Series:
    """Alternative label: 1 if perceived health is fair or poor."""
    # data dictionary: GEN_01 perceived health 1 = excellent ... 4 = fair, 5 = poor
    g = df["GEN_01"]
    return (g >= 4).astype(float).where(g.notna())


def _income_split(var: str, low_codes_max: int) -> Callable[[pd.DataFrame], pd.Series]:
    """Group function: 'lower income' if var <= low_codes_max, else 'higher income'."""
    def f(df: pd.DataFrame) -> pd.Series:
        v = df[var]
        out = pd.Series(np.where(v <= low_codes_max, "lower income", "higher income"),
                        index=df.index, dtype=object)
        return out.where(v.notna(), "income unknown")
    return f


def _coded(var: str, labels: dict[int, str]) -> Callable[[pd.DataFrame], pd.Series]:
    """Group function: map codes of var to group names."""
    def f(df: pd.DataFrame) -> pd.Series:
        return df[var].map(labels).fillna(f"{var} unknown").astype(object)
    return f


# Self-reported answers asked of (nearly) every adult in the provinces in CCHS 2022.
# Left out because 2022 asked them of under 3% of respondents (optional content):
# PAADVACV (physical activity), SBE_005 (screen time), SLPG005 and SLP_010-020 (sleep),
# EAHDVFVG (fruit and vegetables). GEN_15 (work stress) is left out because it is asked
# only of people who work.
CCHS_GAMEABLE = [
    "GEN_01", "GEN_05", "GEN_10",                 # perceived health, mental health, life stress
    "LSMDVSWL",                                   # life satisfaction
    "HWTDGISW", "WTP_50",                         # self-reported BMI class, weight perception
    "WDMDGDIF",                                   # difficulty across functional domains
    "OHM_05", "OHM_15",                           # oral health, mouth pain
    "SMKDVSTY", "ALCDVTTM", "CAN_05C",            # smoking, drinking, cannabis
    "PCN_05", "PCNDGCRA",                         # prescriptions, cost-related non-adherence
    "FSCDVHF2",                                   # household food security
]


def cchs_spec(label: str = "conditions") -> DatasetSpec:
    """label = 'conditions' (main) or 'selfrated' (label-sensitivity check)."""
    gameable = list(CCHS_GAMEABLE)
    if label == "conditions":
        label_fn, items = _cchs_condition_count, CCHS_CONDITIONS
    elif label == "selfrated":
        label_fn, items = _cchs_fair_poor_health, ["GEN_01"]
        gameable.remove("GEN_01")  # the label can never be an input
    else:
        raise ValueError(label)
    return DatasetSpec(
        name=f"cchs:{label}",
        weight="WTS_M",
        label=label_fn,
        label_items=items,
        fixed_ordinal=["DHHGAGE", "DHHDGHSZ", "EDDVH3", "INCDGRCA"],
        fixed_numeric=["LBFDGHPW"],
        fixed_nominal=["GEOGPRV", "DHH_SEX", "MAC_05", "LBFDVPFT", "LBFDGWSS",
                       "RHC_05", "INL_05", "INP_05"],
        gameable=gameable,
        groups={
            # data dictionary: INCDGRCA = national household-income quintile, 1 = lowest
            "income": _income_split("INCDGRCA", 2),
            "visible minority": _coded("SDCDVFLA", {1: "visible minority", 2: "not a visible minority"}),
            "Indigenous identity": _coded("SDCDVABT", {1: "Indigenous", 2: "not Indigenous"}),
            "immigrant": _coded("SDCDGIMM", {1: "non-immigrant", 2: "immigrant or non-permanent resident"}),
            "sex": _coded("DHH_SEX", {1: "male", 2: "female"}),
        },
        e2_group="income",
        widths=load_widths("cchs_2022_widths.json"),
        dictionary="cchs_2022_widths.json",
        # Adults (DHHGAGE 1 = 12-17) in the provinces (GEOGPRV 60 = territories, where income,
        # oral health, prescriptions and several other modules were not collected)
        row_filter=lambda df: (df["DHHGAGE"] >= 2) & (df["GEOGPRV"] < 60),
        filter_vars=["DHHGAGE", "GEOGPRV"],
        valid_skip={
            "CCCDGCAR": 2,   # heart disease / stroke asked only from age 35: under 35 counted as "no"
            "LBFDGHPW": 0,   # hours worked asked only of workers aged 18-64: others work 0 hours
            "PCNDGCRA": 2,   # cost-related non-adherence skipped for people with no prescription: "no"
        },
        # Weight perception is coded 1 = overweight, 2 = underweight, 3 = about right; put it in
        # order (underweight < about right < overweight) so one step is a neighbouring answer
        recode={"WTP_50": {2: 1, 3: 2, 1: 3}},
        # Skipping medication because of cost is asked only of people with a prescription
        linked=["PCN_05", "PCNDGCRA"],
    )


# ---------------------------------------------------------------------------
# CIS 2022 -- second dataset: a proxy means test for income support
# One row per economic family: the family's major income earner.
# ---------------------------------------------------------------------------
def _cis_below_mbm(df: pd.DataFrame) -> pd.Series:
    """Need = 1 if the family is below the Market Basket Measure poverty line, else 0."""
    # data dictionary: MBSCF18 flag 1 = disposable income below the MBM threshold, 2 = not below
    f = df["MBSCF18"]
    return (f == 1).astype(float).where(f.notna())


def _cis_income_quintile_split(df: pd.DataFrame) -> pd.Series:
    """Bottom two weighted quintiles of family after-tax income vs the rest (evaluation only)."""
    inc, w = df["EFATINC"], df["FWEIGHT"]
    ok = inc.notna()
    order = inc[ok].sort_values().index
    cw = w.loc[order].cumsum() / w.loc[order].sum()
    low = pd.Series(False, index=df.index)
    low.loc[order[cw.to_numpy() <= 0.4]] = True
    out = pd.Series(np.where(low, "lower income", "higher income"), index=df.index, dtype=object)
    return out.where(ok, "income unknown")


def cis_spec() -> DatasetSpec:
    """CIS 2022: one record per economic family (its major income earner); need = below MBM."""
    return DatasetSpec(
        name="cis:below_mbm",
        weight="FWEIGHT",
        label=_cis_below_mbm,
        label_items=["MBSCF18"],
        fixed_ordinal=["AGEGP", "USZGAP", "HLEV2G", "YRIMMG", "EFAGOFMP", "EFAGYFMP", "SUIT", "MORTG"],
        fixed_nominal=["PROV", "SEX", "MARSTP", "IMMST", "EFTYP", "DWLTYP", "DWTENR", "CMPHI"],
        fixed_numeric=["RENTM", "MORTGM", "CONDMP"],
        zero_if_missing=["RENTM", "MORTGM", "CONDMP"],
        gameable=["EFSIZE",                       # family size
                  "WKSEM", "WKSUEM",              # weeks employed, unemployed
                  "USHRWK",                       # usual hours worked per week
                  "FWORKED", "FPDWK", "FSEMP",    # worked, paid employee, self-employed
                  "STUDTFP",                      # student status
                  "REPA",                         # dwelling condition
                  "FSCHHLDM"],                    # household food security
        groups={
            "income": _cis_income_quintile_split,
            "visible minority": _coded("VISMINFL", {1: "visible minority", 2: "not a visible minority"}),
            "sex": _coded("SEX", {1: "male", 2: "female"}),
        },
        e2_group="income",
        widths=load_widths("cis_2022_widths.json"),
        dictionary="cis_2022_widths.json",
        # One record per economic family: its major income earner (EFMJIE = 1), as the
        # CIS PUMF readme recommends when the economic family is the unit of analysis
        row_filter=lambda df: df["EFMJIE"] == 1,
        filter_vars=["EFMJIE"],
        bands={
            "USHRWK": [1, 15, 30, 40, 50],      # 0 h, 1-14, 15-29, 30-39, 40-49, 50+ hours a week
            "WKSEM": [1, 13, 26, 39, 52],       # 0, 1-12, 13-25, 26-38, 39-51, all 52 weeks
            "WKSUEM": [1, 5, 13, 26, 39],       # 0, 1-4, 5-12, 13-25, 26-38, 39+ weeks
        },
        # USHRWK has one decimal: 999.6 = valid skip (did not work); FWEIGHT is never cleaned
        special_codes={"USHRWK": (999.6, 999.6, 999.9)},
        valid_skip={
            "USHRWK": 0, "WKSEM": 0, "WKSUEM": 0,   # did not work / not in universe: 0 hours, 0 weeks
            "FPDWK": 2, "FSEMP": 2,                 # did not work: not a paid employee, not self-employed
            "STUDTFP": 2,                           # asked only of ages 15-49: others not students
            "MORTG": 2,                             # renters: no mortgage
            "RENTM": 0, "MORTGM": 0, "CONDMP": 0,   # no rent / mortgage / condo fee paid
        },
        # Weeks, hours and job type are asked only of people who worked in the year
        linked=["FWORKED", "FPDWK", "FSEMP", "WKSEM", "USHRWK"],
        linked_zero_only=["WKSEM", "USHRWK"],
    )


# Short names of the gameable answers, for figures (variable names are unique across surveys)
GAMEABLE_LABELS = {
    # CCHS
    "GEN_01": "Perceived health", "GEN_05": "Perceived mental health", "GEN_10": "Life stress",
    "LSMDVSWL": "Life satisfaction", "HWTDGISW": "BMI class (self-reported)",
    "WTP_50": "Weight perception", "WDMDGDIF": "Functional difficulty", "OHM_05": "Oral health",
    "OHM_15": "Mouth pain", "SMKDVSTY": "Smoking", "ALCDVTTM": "Drinking", "CAN_05C": "Cannabis use",
    "PCN_05": "Takes prescription medication", "PCNDGCRA": "Skipped medication due to cost",
    "FSCDVHF2": "Household food security",
    # CIS
    "EFSIZE": "Family size", "WKSEM": "Weeks employed", "WKSUEM": "Weeks unemployed",
    "USHRWK": "Hours worked per week", "FWORKED": "Worked in the year", "FPDWK": "Paid employee",
    "FSEMP": "Self-employed", "STUDTFP": "Student status", "REPA": "Dwelling needs repairs",
    "FSCHHLDM": "Household food security",
}

GROUP_SOURCE_VARS = {
    "cchs": ["INCDGRCA", "SDCDVFLA", "SDCDVABT", "SDCDGIMM", "DHH_SEX"],
    "cis": ["EFATINC", "VISMINFL", "SEX"],
}

SPECS = {
    "cchs": lambda: cchs_spec("conditions"),
    "cchs-selfrated": lambda: cchs_spec("selfrated"),
    "cis": cis_spec,
}
