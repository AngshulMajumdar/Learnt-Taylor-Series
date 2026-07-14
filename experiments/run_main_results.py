"""
Main results: reproduces Tables I-IV, Figure 1, and the accompanying text of
the paper's Experimental Results section. Runs:
  - global parameterization, orders 1-4, bases {monomial, chebyshev, legendre}
  - compositional parameterization, orders 1-4
  - local parameterization, local degree 0-4, M=8 regions
  - all seven baselines
across all eleven datasets. Writes results/main_results.csv.

Usage:
    python experiments/run_main_results.py [--quick]

    --quick restricts to the four sklearn-builtin datasets (no download
    required) and orders 1-2, useful for a fast sanity check of the pipeline.
"""
import sys, os, argparse, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
warnings.filterwarnings("ignore")

import pandas as pd
from src.data.sklearn_datasets import get_sklearn_datasets
from src.data.uci_datasets import get_uci_datasets
from src.data.preprocessing import prep_split
from src.models.global_polynomial import fit_predict_global
from src.models.compositional import fit_predict_compositional
from src.models.local_piecewise import fit_predict_local
from src.baselines import run_all_baselines

# Adaptive degree caps: keep the global feature count C(d+K,K) tractable.
# (See the paper, Theorem 1 / Corollary on the admissibility frontier --
# three cells are combinatorially inadmissible outright and are skipped.)
MAX_DEGREE = {
    'iris': 4, 'wine': 4, 'breast_cancer': 3, 'digits_pca10': 4,
    'adult': 4, 'bank_marketing': 4, 'skin_segmentation': 6, 'sgemm_gpu': 4,
    'census_income_kdd': 3, 'appliances_energy': 2, 'video_transcoding': 3,
}


def run_dataset(name, X, y, rows, orders=(1, 2, 3, 4)):
    Xtr, Xte, ytr, yte = prep_split(X, y)
    n_classes = len(set(y))
    kmax = min(max(orders), MAX_DEGREE.get(name, 3))

    print(f"=== {name} (n={X.shape[0]}, d={X.shape[1]}, C={n_classes}) ===")

    # --- Global, 3 bases, order sweep ---
    for kind in ['monomial', 'chebyshev', 'legendre']:
        for K in [o for o in orders if o <= kmax]:
            try:
                m = fit_predict_global(Xtr, ytr, Xte, yte, K, kind=kind)
            except ValueError as e:
                print(f"  skip global {kind} K={K}: {e}")
                continue
            rows.append(dict(dataset=name, variant='global', basis=kind, order=K, **m))
            print(f"  global/{kind:9s} K={K}  acc={m['accuracy']:.3f}  "
                  f"ll={m['logloss']:.3f}  ece={m['ece']:.3f}")

    # --- Compositional, order sweep ---
    for k in [o for o in orders if o <= 4]:
        m = fit_predict_compositional(Xtr, ytr, Xte, yte, order=k, hidden=12, epochs=350)
        rows.append(dict(dataset=name, variant='compositional', basis='chebyshev', order=k, **m))
        print(f"  compositional  k={k}  acc={m['accuracy']:.3f}  "
              f"ll={m['logloss']:.3f}  ece={m['ece']:.3f}")

    # --- Local, degree sweep, M=8 ---
    for lo in [o for o in [0, 1, 2, 3, 4] if o <= max(orders)]:
        m = fit_predict_local(Xtr, ytr, Xte, yte, local_order=lo, M=8)
        rows.append(dict(dataset=name, variant='local', basis='rbf_gate', order=lo, **m))
        print(f"  local          order={lo}  acc={m['accuracy']:.3f}  "
              f"ll={m['logloss']:.3f}  ece={m['ece']:.3f}")

    # --- Baselines ---
    bl = run_all_baselines(Xtr, ytr, Xte, yte)
    for bname, m in bl.items():
        rows.append(dict(dataset=name, variant='baseline', basis=bname, order=None, **m))
        print(f"  baseline/{bname:18s} acc={m['accuracy']:.3f}  "
              f"ll={m['logloss']:.3f}  ece={m['ece']:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true',
                         help='sklearn datasets only, orders 1-2 (fast sanity check)')
    args = parser.parse_args()

    datasets = get_sklearn_datasets()
    orders = (1, 2)
    if not args.quick:
        datasets.update(get_uci_datasets())
        orders = (1, 2, 3, 4)

    rows = []
    for name, (X, y) in datasets.items():
        run_dataset(name, X, y, rows, orders=orders)

    os.makedirs('results', exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv('results/main_results.csv', index=False)
    print(f"\nSaved results/main_results.csv ({df.shape[0]} rows)")


if __name__ == '__main__':
    main()
