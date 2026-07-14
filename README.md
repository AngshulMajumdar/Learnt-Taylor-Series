# Order-Parameterized Taylor Series for Function Approximation

Code accompanying the paper *"Order-Parameterized Taylor Series for Function
Approximation: Learning Polynomial Classifiers."* Reproduces every
experiment in the paper: the eleven-dataset classification study (Tables
I-IV, Figure 1) and the synthetic representation/identifiability recovery
experiment (Table V, Figure 2).

## What's here

Three parameterizations of a single order-$K$ polynomial family, studied in
the paper as symmetric-tensor-theoretic objects and evaluated here as
classifiers:

- **Global** (`src/models/global_polynomial.py`) — a single dense expansion
  over all input coordinates, fit as multinomial logistic regression on a
  graded orthogonal-polynomial feature map (monomial / Chebyshev / Legendre).
- **Compositional** (`src/models/compositional.py`) — a depth-2 network of
  low-order ridge expansions, the practical relaxation of the
  bounded-symmetric-rank class analyzed in the paper's Theorem 4. Trained
  with hand-implemented, gradient-checked backprop.
- **Local** (`src/models/local_piecewise.py`) — a soft partition-of-unity
  mixture of low-degree local polynomials over KMeans regions.

Plus seven baselines (`src/baselines.py`): logistic regression, RBF-SVM,
MLP, Gaussian process classification, random forest, histogram gradient
boosting (an XGBoost-family substitute — see the note in `src/baselines.py`),
and an MC-Dropout Bayesian neural network
(`src/models/mc_dropout_bnn.py`).

## Setup

```bash
pip install -r requirements.txt
python tests_gradients.py   # verify the hand-implemented backprop is correct
```

The gradient check should print two errors on the order of `1e-10` — if
either is much larger than that, something in your environment (numpy
version, etc.) has changed the numerics and the experiment results should
not be trusted until it's resolved.

## Reproducing the paper

**1. Get the data.** Four datasets need no download (`scikit-learn`
built-ins). The other seven are UCI datasets — see `data/README.md` for
exact download links and the expected file layout.

**2. Run the main results** (all eleven datasets, three parameterizations
with order/basis sweeps, seven baselines):

```bash
python experiments/run_main_results.py            # full run (~30-60 min)
python experiments/run_main_results.py --quick     # sklearn datasets only, orders 1-2 (~2 min sanity check)
```

Writes `results/main_results.csv`, one row per (dataset, variant, basis,
order) configuration with accuracy / log-loss / ECE / parameter count.

**3. Run the synthetic recovery experiment** (Table V, Figure 2):

```bash
python experiments/run_synthetic_recovery.py
```

Writes `results/synthetic_recovery.csv`. This reproduces the paper's exact
numbers: relative RMSE of 55.13% / 19.00% / 0.00% / 0.00% / 0.07% at widths
1-5, with exact direction recovery (cosine similarity 1.0000) at the true
rank.

**4. Regenerate the figures:**

```bash
python experiments/make_figures.py
```

Writes `experiments/figures/order_ablation.pdf` and
`experiments/figures/synthetic_recovery.pdf`.

## Repository structure

```
src/
├── data/
│   ├── sklearn_datasets.py   # Iris, Wine, Breast Cancer, Digits (no download)
│   ├── uci_datasets.py       # the other seven (see data/README.md)
│   └── preprocessing.py      # train/test split, polynomial feature map, metrics
├── models/
│   ├── global_polynomial.py
│   ├── compositional.py
│   ├── local_piecewise.py
│   └── mc_dropout_bnn.py
└── baselines.py
experiments/
├── run_main_results.py
├── run_synthetic_recovery.py
├── make_figures.py
└── figures/                  # output directory
data/
├── README.md                 # download instructions
└── raw/                      # put downloaded UCI data here
tests_gradients.py            # finite-difference checks for the two hand-backprop models
requirements.txt
```

## Notes on reproducibility

- All random seeds are fixed (`RNG = 42` throughout); results should match
  the paper's tables and figures exactly given the same package versions
  (`requirements.txt`).
- `HistGradientBoostingClassifier` is used as an XGBoost-family substitute
  since the `xgboost` package requires network access to install and was
  unavailable in the original evaluation environment. If you have `xgboost`
  installed, it's a drop-in swap in `src/baselines.py`.
- The Gaussian process baseline's training set is capped at 250 points for
  tractability on the larger datasets ($O(n^3)$ scaling) — see
  `src/baselines.py`.
- The compositional and local model fits involve non-convex optimization
  (Theorem 11(ii) in the paper); exact numbers may vary slightly by
  seed/hardware even with fixed seeds, particularly near the generic-rank
  boundary in the synthetic experiment.
