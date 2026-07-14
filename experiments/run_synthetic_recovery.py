"""
Synthetic validation of the representation and identifiability theorems
(Section IV-B / Table V / Figure 2 of the paper): generates a degree-3 form
in d=4 variables as a Waring sum of r_true=3 orthonormal ridge directions,
fits the global model (exact recovery expected at any rank) and the
compositional/Waring model at widths r'=1..5, and checks that the error
collapses to zero exactly at r'=r_true with exact direction recovery
(Theorem 9, generic identifiability in the subgeneric regime).

Usage: python experiments/run_synthetic_recovery.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from scipy.optimize import linear_sum_assignment
from itertools import combinations_with_replacement


def design(X, K):
    """Monomial design matrix, total degree <= K (used for the exact global fit)."""
    n, d = X.shape
    cols = []
    for total in range(K + 1):
        for combo in combinations_with_replacement(range(d), total):
            c = np.ones(n)
            for k in combo:
                c *= X[:, k]
            cols.append(c)
    return np.array(cols).T


def fit_waring_once(Xtr, ytr, r_fit, m, d, seed, epochs=3000, lr=0.05):
    """Single random-restart gradient-descent fit of a width-r_fit Waring sum."""
    rr = np.random.default_rng(seed)
    A = rr.normal(size=(r_fit, d)) * 0.3
    c = rr.normal(size=r_fit) * 0.3
    n = len(ytr)
    for t in range(epochs):
        proj = Xtr @ A.T
        pred = (proj ** m) @ c
        resid = pred - ytr
        gc = 2 * np.mean(resid[:, None] * (proj ** m), axis=0)
        w = resid[:, None] * c[None, :] * m * (proj ** (m - 1))
        gA = 2 * (w.T @ Xtr) / n
        A -= lr * gA
        c -= lr * gc
    proj = Xtr @ A.T
    train_loss = np.mean(((proj ** m) @ c - ytr) ** 2)
    return A, c, train_loss


def fit_waring_best(Xtr, ytr, r_fit, m, d, n_restarts=6, epochs=3000):
    """Waring/compositional fitting is non-convex (Theorem 11(ii)); take the
    best of several random restarts, standard practice for this class of
    problem."""
    best = None
    for s in range(n_restarts):
        A, c, loss = fit_waring_once(Xtr, ytr, r_fit, m, d, seed=200 + s, epochs=epochs)
        if best is None or loss < best[2]:
            best = (A, c, loss)
    return best[0], best[1]


def main():
    rng = np.random.default_rng(42)
    d, m, r_true = 4, 3, 3  # generic rank at (d=4,m=3) is ceil(C(6,3)/4) = 5; r_true=3 is subgeneric

    # orthonormal ground-truth ridge directions (well-conditioned, standard clean case)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    A_true = Q[:r_true, :]
    c_true = rng.uniform(0.8, 1.8, size=r_true) * rng.choice([-1, 1], size=r_true)

    def eval_target(X):
        return sum(c_true[j] * (X @ A_true[j]) ** m for j in range(r_true))

    n = 3000
    Xtr = rng.uniform(-1, 1, size=(n, d)); ytr = eval_target(Xtr)
    Xte = rng.uniform(-1, 1, size=(800, d)); yte = eval_target(Xte)
    tgt_std = yte.std()

    print(f"Ground truth: degree-{m} form, d={d}, r_true={r_true} "
          f"(generic rank = {int(np.ceil((6 * 5 * 4 / 6) / d))})")
    print(f"Target std: {tgt_std:.4f}\n")

    # --- Global: exact fit at K=m, should recover exactly regardless of rank ---
    Phi_tr = design(Xtr, m); Phi_te = design(Xte, m)
    beta, *_ = np.linalg.lstsq(Phi_tr, ytr, rcond=None)
    pred = Phi_te @ beta
    global_rmse = np.sqrt(np.mean((pred - yte) ** 2))
    print(f"GLOBAL (K={m}), any width: relative test RMSE = {global_rmse / tgt_std * 100:.2f}%\n")

    # --- Compositional: width sweep ---
    print("COMPOSITIONAL (Waring) width sweep:")
    results = {}
    for r_fit in [1, 2, 3, 4, 5]:
        A_fit, c_fit, = fit_waring_best(Xtr, ytr, r_fit, m, d, n_restarts=6, epochs=3000)[:2]
        proj = Xte @ A_fit.T
        pred = (proj ** m) @ c_fit
        rmse = np.sqrt(np.mean((pred - yte) ** 2))
        rel = rmse / tgt_std * 100
        results[r_fit] = rel
        print(f"  width r'={r_fit}: relative test RMSE = {rel:.2f}%")
        if r_fit == r_true:
            A_fit_n = A_fit / np.linalg.norm(A_fit, axis=1, keepdims=True)
            cos = np.abs(A_fit_n @ A_true.T)
            row, col = linear_sum_assignment(-cos)
            matched = cos[row, col]
            print(f"    -> direction recovery at r'=r_true={r_true}: "
                  f"matched |cos| = {matched.round(4)}, mean={matched.mean():.4f}")

    os.makedirs('results', exist_ok=True)
    import csv
    with open('results/synthetic_recovery.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['width', 'relative_rmse_pct'])
        for r_fit, rel in results.items():
            w.writerow([r_fit, rel])
    print("\nSaved results/synthetic_recovery.csv")


if __name__ == '__main__':
    main()
