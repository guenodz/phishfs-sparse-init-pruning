# Filter-guided sparse initialization and best-solution pruning for wrapper feature selection in phishing detection

Code and results for the paper

> M. Guendouz, *Optimizer-Independent Sparse Initialization and Best-Solution Pruning for Compact,
> Stable Metaheuristic Feature Selection in Phishing Detection* (submitted to Swarm and Evolutionary Computation).

The repository contains the experiment pipeline (`experiments/src/phishfs`), the configuration of
the study (`experiments/configs/confirm.yaml`), the per-run records of all 900 runs
(`experiments/results_confirm/raw`) and the scripts that turn the records into every table and
figure of the paper. The datasets are not redistributed; the pipeline downloads them from their
original sources and checks their SHA-256 hashes.

## What the study does

Two add-ons for any binary metaheuristic used as a wrapper feature selector:

- **E2, MI-guided sparse initialization** (called **SI** in the paper): each agent starts with about 25% of the features
  (`rho = 0.25`), drawn with inclusion probabilities that decrease with the feature's
  mutual-information rank.
- **E3, budget-capped best-solution pruning** (called **PR** in the paper): the best solution is pruned feature by feature
  (lowest mutual information first); every pruning evaluation is charged to the same budget as
  the search, capped at 10% of it (`s = 0.10`).

The paper names the two add-ons SI and PR; the code, configurations, run records and the
figures in this release use E2 and E3, and "E2+E3" corresponds to the paper's "SI+PR".

Six optimizers (GA, PSO, GWO, DBO, SO, WO), each run plain and with E2+E3, plus three references
(MI filter, L1-regularized logistic regression, all features), on six phishing datasets, with ten
paired runs per method and dataset (run indices 101-110). The wrapper fitness is
`0.99 * error + 0.01 * |S| / D` evaluated by LightGBM, with a budget of 2,000 evaluations and 20
agents. Selected subsets are evaluated on a held-out test set with XGBoost (primary), random forest
and logistic regression.

## Layout

```
data/README.md                   source URL, SHA-256, cleaning and class balance of each dataset
experiments/
  pyproject.toml, uv.lock        Python 3.11 project; uv.lock pins every dependency
  src/phishfs/                   pipeline: data loading, optimizers (fs/), E2/E3 (fs/enhance.py),
                                 classifiers (models/), statistics and tables (analysis/)
  tests/                         unit tests (pytest)
  configs/confirm.yaml           the configuration of the study reported in the paper
  configs/feature_cost.csv       extraction-cost tier (url / page / external) of every feature
  configs/*.yaml                 other configurations of the pipeline (smoke test, optimizer
                                 sanity check, earlier designs); needed by the unit tests
  scripts/                       post-hoc analyses, the paper's figures and the supplementary tables
  results_confirm/
    raw/main/<dataset>/<method>/a0.99/run_<i>.json   one record per run (see below)
    tables/, figures/            outputs of the main analysis
    post_hoc/                    equivalence tests and subset-size analysis
    features/                    cost tiers, selection frequency, SHAP
    supplementary.tex            the paper's Supplementary Material (sections S1-S7)
    env/                         Python, platform and package versions of the run
    run.log                      progress log with wall-clock times
```

Each run record holds the dataset, method, run index and seeds, the selected feature mask and
feature names, the final fitness and number of evaluations, the best-so-far fitness history,
the feature-selection time and the test metrics of the three classifiers. The `git_hash` field
refers to the development repository the study was run from; the code in this repository is
identical to that state for everything the runs use (`src/`, `configs/confirm.yaml`,
`pyproject.toml`, `uv.lock`).

## 1. Install

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
cd experiments
uv sync --locked
uv run --locked pytest           # unit tests (about 2 minutes)
```

## 2. Rebuild the tables and figures from the released records

No datasets and no new runs are needed for this step, except where noted.

```bash
cd experiments
uv run --locked python -m phishfs.analysis --results results_confirm --config configs/confirm.yaml
uv run --locked python scripts/post_hoc.py
uv run --locked python scripts/convergence_panels.py
uv run --locked python scripts/feature_analysis.py     # SHAP part needs the datasets (step 3)
uv run --locked python scripts/supplementary.py
uv run --locked python scripts/graphical_abstract.py
```

The main analysis skips SHAP and the PhiUSIIL saturation analysis, with a note, when the datasets
are not on disk.

| Paper item | Source |
|---|---|
| Table: datasets | `python -m phishfs.data.describe` (writes `data/README.md`) |
| Tables: summary per optimizer, plain vs enhanced | `results_confirm/tables/paired_enhancement.{json,tex}` |
| Figure: feature reduction | `results_confirm/figures/feature_reduction.pdf` |
| Table: MCC equivalence (TOST) | `results_confirm/post_hoc/equivalence.{csv,tex}` (`scripts/post_hoc.py`) |
| Figure: convergence | `results_confirm/figures/convergence_panels.pdf` (`scripts/convergence_panels.py`) |
| Figure: subset size vs reduction | `results_confirm/post_hoc/reduction_vs_size.pdf` (`scripts/post_hoc.py`) |
| Table: references vs enhanced optimizers | `results_confirm/tables/main_mcc_xgb.tex`, `n_features.tex` |
| Table: stability and cost | `results_confirm/tables/stability.tex`, `cost.tex` |
| Table: cost tiers; table: agreement | `results_confirm/features/cost_tiers.tex`, `agreement.tex` (`scripts/feature_analysis.py`) |
| Figures: selection frequency, SHAP | `results_confirm/features/selection_frequency.pdf`, `shap_enhanced_so.pdf` (`scripts/feature_analysis.py`) |
| Figure: PhiUSIIL saturation | `results_confirm/figures/saturation.pdf` (main analysis, needs the dataset) |
| Supplementary Material, sections S1-S7 | `results_confirm/supplementary.tex` (`scripts/supplementary.py`) |
| Graphical abstract | `results_confirm/figures/graphical_abstract.{pdf,png}` (`scripts/graphical_abstract.py`) |
| Feature cost tiers | `configs/feature_cost.csv` (`scripts/feature_cost_labels.py`) |

## 3. Re-run the experiments

The datasets are downloaded on first use into `data/raw/` (SHA-256 verified) and cleaned into
`data/cache/`; both are ignored by git. To fetch and describe them explicitly:

```bash
cd experiments
uv run --locked python -m phishfs.data.describe
```

To repeat the whole study (900 runs) into a new results folder, copy `configs/confirm.yaml`,
change `results_dir` (for example to `results_rerun`), and run

```bash
uv run --locked python -m phishfs.run --config configs/confirm_rerun.yaml --block main --workers 10
uv run --locked python -m phishfs.analysis --results results_rerun --config configs/confirm_rerun.yaml
```

The runner refuses to start from a git working tree with uncommitted changes and refuses to add
to a results folder whose records come from a different configuration or code version;
`--allow-dirty` overrides both checks. Finished runs are skipped, so an interrupted launch can be
resumed with the same command.

On an Apple M1 Max (10 cores, 64 GB RAM, macOS, Python 3.11) with 10 single-threaded workers the
900 runs took about 3.1 hours (`results_confirm/run.log`). The data split is seeded by the dataset
and run index (so paired methods share it) and the optimizer by the dataset, method and run index,
so a re-run on the same platform should reproduce the runs; small differences in the classifier
metrics, and in the subsets themselves, are possible on other platforms and library builds.

A smoke test on two small datasets with a budget of 100 evaluations takes about a minute:

```bash
uv run --locked python -m phishfs.run --config configs/smoke.yaml --block all --allow-dirty
```

## Datasets

| Name in code | Paper name | Source |
|---|---|---|
| `phiusiil`, `phiusiil_nosim` | PhiUSIIL (with and without URLSimilarityIndex) | UCI Machine Learning Repository, id 967 |
| `uci_phish` | UCI-Phish | UCI Machine Learning Repository, id 327 |
| `tan2018` | Tan-2018 | Mendeley Data, https://data.mendeley.com/datasets/h3cgnj8hft |
| `hannousse2021` | Hannousse-2021 | Mendeley Data, https://data.mendeley.com/datasets/c2gw7fy2j4 |
| `vrbancic2020` | Vrbančič-2020 | Mendeley Data, https://data.mendeley.com/datasets/72ptz43s9v |

Please cite the original dataset papers (listed in the paper) when you use the datasets.

## Licence and citation

The code is released under the MIT licence (`LICENSE`). The results in
`experiments/results_confirm` are released under CC BY 4.0 (`experiments/results_confirm/LICENSE`).
If you use this repository, please cite the paper; `CITATION.cff` gives the citation of the
archived release.

The experiment code was written with the assistance of an AI tool (Claude, Anthropic); the author
reviewed and tested it and is responsible for it.

## Changes

- **1.0.1** (2026-12-06): the paper's appendices became a separate Supplementary Material
  (`scripts/supplementary.py` and `results_confirm/supplementary.tex` replace `appendix.py` and
  `appendix.tex`); the PhiUSIIL saturation figure shows the 20 best features; added the
  graphical-abstract script; figures refreshed to the versions in the paper. No change to the
  pipeline, the runs or any reported number.
- **1.0.0** (2026-12-04): first release.
