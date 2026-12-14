# Gaming the Screen

How strategic applicants distort needs-based screening models. MSE 446 course project, Devon Kisob.

A program has a fixed budget and funds the 10% of applicants a model predicts to be most in need. Some applicants misreport their self-reported answers by a few categories to get over the cutoff. Using two Statistics Canada surveys, this project measures:

- **H1:** which way of training the screening model loses the most need to gaming;
- **H2:** who is able to game and who loses slots, first when gaming costs everyone the same (E2a), then when it is cheaper for one income group (E2);
- **H3:** how much four simple defences recover, and what they cost when nobody games.

The full problem formulation, every parameter value and the reasons behind them are in [docs/formulation.md](docs/formulation.md).

## Quick start

```bash
pip install -r requirements.txt
brew install libomp          # macOS only: LightGBM needs the OpenMP runtime
# put the two survey files in data/ (see "Data" below)
bash scripts/reproduce.sh    # tests, then every experiment on all three datasets
```

`reproduce.sh` runs the unit tests and then the experiments. It writes every result table and figure to `results/`, overwriting the copies that ship with the project. A full run takes about 55 minutes on an Apple Silicon MacBook Pro. Models use 2 CPU cores.

## Requirements

Python 3.11. Packages are listed in `requirements.txt`. The results in `results/` were produced with:

| Package | Version |
|---|---|
| numpy | 2.2.5 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| lightgbm | 4.7.0 |
| scipy | 1.15.2 |
| matplotlib | 3.10.1 |
| pytest | 9.0.2 |

**macOS:** LightGBM's macOS wheel loads the OpenMP library from the system. Without it, the first boosted-tree fit fails with `Library not loaded: @rpath/libomp.dylib`. Install it with `brew install libomp`.

## Data

Both files are Statistics Canada public use microdata files (PUMFs), released under the Statistics Canada Open Licence. They are not redistributed with this code and can be accessed at the following links: [CCHS](https://www23.statcan.gc.ca/imdb/p2SV.pl?Function=getSurvey&SDDS=3226), [CIS](https://www23.statcan.gc.ca/imdb/p2SV.pl?Function=getSurvey&SDDS=5200)

| Survey | Catalogue no. | Save as |
|---|---|---|
| Canadian Community Health Survey (CCHS), 2022 PUMF | 82M0013X | `data/pumf_cchs.csv` |
| Canadian Income Survey (CIS), 2022 PUMF | 72M0003X | `data/CIS2022_PUMF.csv` |

The loader also reads the Stata (`.dta`), SAS (`.sas7bdat`) and fixed-width text (`.txt`, `.dat`) versions of the files. Pass the path with `--csv`. Fixed-width files are read using the character positions in `src/gts/dictionaries/`.

To see how every variable is coded in your copy of a file, and the sample sizes after cleaning, run:

```bash
python scripts/check_codes.py --dataset cchs --csv data/pumf_cchs.csv
```

After cleaning there should be 58,036 CCHS adults, 43,428 CIS families, and 61,424 CCHS adults for the self-rated-health label.

## Running parts of the project

```bash
# one dataset, chosen experiments (5 seeds by default)
python scripts/run.py --dataset cis --csv data/CIS2022_PUMF.csv --exp e1 e2

# quick first pass: 2 seeds, 10% budget only
python scripts/run.py --dataset cchs --csv data/pumf_cchs.csv --exp e1 --quick

# redraw figures from saved result tables without rerunning anything
python scripts/make_figures.py --dataset cchs

# unit tests only (under a second)
python -m pytest -q tests
```

The datasets are `cchs` (need = number of chronic conditions), `cis` (need = below the poverty line) and `cchs-selfrated` (need = fair or poor self-rated health, a check of whether results depend on the label). The experiments are:

| Flag | Purpose | Function |
|---|---|---|
| `e0` | Sanity check: with every answer frozen, gaming must change nothing | `run_e0` |
| `e0b` | Does the greedy gaming search find what an exhaustive search finds? | `run_e0b` |
| `base` | Why ML: models vs a points checklist and a random lottery | `run_base` |
| `e1` | **H1:** gaming penalty of each model, over ρ = 0–0.5 and budgets 5/10/20% | `run_e1` |
| `e2a` | **H2:** with equal gaming costs, which groups can game, who takes the gamed slots, who is pushed out, and which answers gamers change | `run_e2a` |
| `e2` | **H2:** slot shares when one income group finds gaming costlier | `run_e2` |
| `e3` | **H3:** defences D1–D4 on the least and most gameable models from E1, at three true gaming costs; paired tests against no defence | `run_e3` |
| `e3b` | **H1, H3:** no defence vs the D4 consistency check on all four models (κ = 0.25); paired tests between models | `run_e3`, `paired_between_models` |

Run `e1` before `e3`: E3 picks its two models from the E1 results (it can also read a saved `e1_models.csv`). To choose them yourself, use `--e3-models M1 M2`; for D4's effect on all four models, use `--e3-models M1 M2 M3 M4` (about twice as long).

## Results

Each dataset has its own folder: `results/cchs/`, `results/cis/` and `results/cchs-selfrated/`. Each folder holds:

- one raw CSV per experiment, with one row per seed and setting (`e1_models.csv`, `e3_defences.csv`, ...);
- one summary CSV per figure, with the mean, standard deviation and 95% t-interval over 5 seeds (`fig_*.csv`);
- the figures (`fig_*.png`).

Where each slide's numbers come from:

| Slide | File |
|---|---|
| Checks (E0, E0b, test accuracy) | `e0_sanity.csv`, `e0b_greedy_vs_exact.csv`, `base_why_ml.csv` |
| Why ML | `fig_why_ml.csv` |
| H1 | `fig_e1_gaming_penalty.csv` (ρ = 0.3, 10% budget); full sweep in `fig_e1_benefit_lost.csv` |
| H2, equal costs (E2a) | `fig_e2a_who_pays.csv`, `fig_e2a_group_slots.csv`, `fig_e2a_features.csv`; raw tables `e2a_groups.csv`, `e2a_features.csv` |
| H2, unequal costs (E2) | `fig_e2_group_slots.csv`; slot shares in `e2_groups.csv` |
| H3 | `fig_e3_defences.csv`, `fig_e3_kappa_misspecified.csv`; paired tests and D4's flag rates in `e3_paired_vs_none.csv` |
| D4 on all four models (income survey) | `e3b_paired_models.csv` (penalties and model-vs-model tests), `e3b_paired_vs_none.csv` |

Results are deterministic: every random choice (train/test split, tie-breaking, who is strategic, tree fitting) is seeded.

## Code layout

```
scripts/
  reproduce.sh        run everything
  run.py              command line entry point: load, run experiments, save CSVs and figures
  make_figures.py     redraw figures from saved CSVs
  check_codes.py      print how each variable is coded in your copy of the data
src/gts/
  specs.py            which survey variables are the label, fixed inputs, gameable answers,
                      groups and weight; cleaning rules from the data dictionaries
  data.py             read the files, clean reserved codes, filter rows; Preprocessor bands,
                      fills and encodes using the training rows only
  models.py           P0 checklist, M1-M4 screening models, D1-D4 defences
  gaming.py           greedy best response of each applicant; exhaustive check for E0b
  allocation.py       survey-weighted top-k selection, benefit lost, group outcomes
  experiments.py      E0, E0b, BASE, E1, E2, E2a, E3, E3b; play() is one model on one split
  plots.py            figures and their summary tables
  dictionaries/       field widths and positions from the PUMF data dictionaries
tests/test_core.py    unit tests: reserved codes, step budget, top-k, benefit lost, gaming
docs/formulation.md   problem formulation, parameters, metrics, experiment design
```

The core of every experiment is `experiments.play()`:

1. Score the honest answers and fund the top 10% by survey weight. The score of the last applicant funded is the cutoff τ.
2. Find each unfunded applicant's cheapest change that reaches τ (`gaming.greedy_best_response`).
3. For each share ρ of strategic applicants, rescore the gamers, re-rank everyone, and measure benefit lost against the best possible selection.
