"""
Shared preprocessing and evaluation utilities: train/test splitting with
[-1,1] scaling (required domain for Chebyshev/Legendre polynomials), the
graded orthogonal-polynomial feature map used by the global parameterization,
and classification metrics (accuracy, log-loss, expected calibration error).
"""
import numpy as np
from itertools import combinations_with_replacement
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, log_loss

RNG = 42


def prep_split(X, y, test_size=0.3):
    """Stratified split + scale features to [-1, 1]."""
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, random_state=RNG, stratify=y
    )
    scaler = MinMaxScaler(feature_range=(-1, 1))
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)
    Xte = np.clip(Xte, -1, 1)  # test points may fall slightly outside train range
    return Xtr, Xte, ytr, yte


# ---------------------------------------------------------------------------
# Orthogonal polynomial bases (per-coordinate), via stable recurrences
# ---------------------------------------------------------------------------
def poly_basis_matrix(x, K, kind='chebyshev'):
    """x: 1D array of values in [-1,1]. Returns (len(x), K+1) matrix of phi_0..phi_K(x)."""
    n = len(x)
    B = np.zeros((n, K + 1))
    B[:, 0] = 1.0
    if K >= 1:
        B[:, 1] = x
    if kind == 'chebyshev':
        for k in range(1, K):
            B[:, k + 1] = 2 * x * B[:, k] - B[:, k - 1]
    elif kind == 'legendre':
        for k in range(1, K):
            B[:, k + 1] = ((2 * k + 1) * x * B[:, k] - k * B[:, k - 1]) / (k + 1)
    elif kind == 'monomial':
        for k in range(1, K):
            B[:, k + 1] = x * B[:, k]
    else:
        raise ValueError(kind)
    return B


def multi_indices(d, K):
    """All multi-indices alpha in N^d with total degree |alpha| <= K."""
    idxs = [tuple([0] * d)]
    for total in range(1, K + 1):
        for combo in combinations_with_replacement(range(d), total):
            alpha = [0] * d
            for c in combo:
                alpha[c] += 1
            idxs.append(tuple(alpha))
    return sorted(set(idxs), key=lambda a: (sum(a), a))


def global_poly_features(X, K, kind='chebyshev', max_terms=12000):
    """Design matrix of products of per-coordinate orthogonal polynomials,
    restricted to total degree <= K (the p_K = C(d+K,K)-dimensional graded
    polynomial feature map used by the global parameterization).
    """
    n, d = X.shape
    alphas = multi_indices(d, K)
    if len(alphas) > max_terms:
        raise ValueError(f"Term count {len(alphas)} exceeds max_terms={max_terms} "
                          f"(d={d}, K={K}). Reduce K or pre-reduce dimensionality.")
    per_coord = [poly_basis_matrix(X[:, i], K, kind=kind) for i in range(d)]
    Phi = np.ones((n, len(alphas)))
    for j, alpha in enumerate(alphas):
        col = np.ones(n)
        for i, a_i in enumerate(alpha):
            if a_i > 0:
                col = col * per_coord[i][:, a_i]
        Phi[:, j] = col
    return Phi, alphas


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def expected_calibration_error(y_true, probs, n_bins=10):
    """Standard multiclass ECE using the confidence of the predicted class."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        acc_bin = correct[mask].mean()
        conf_bin = conf[mask].mean()
        ece += (mask.sum() / n) * abs(acc_bin - conf_bin)
    return ece


def eval_probs(y_true, probs, n_classes):
    """Accuracy, log-loss, ECE from predicted class probabilities."""
    pred = probs.argmax(axis=1)
    acc = accuracy_score(y_true, pred)
    ll = log_loss(y_true, probs, labels=list(range(n_classes)))
    ece = expected_calibration_error(y_true, probs)
    return dict(accuracy=acc, logloss=ll, ece=ece)


def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)
