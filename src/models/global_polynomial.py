"""
Global parameterization: order-K global orthogonal-polynomial classifier
(Theorem 1's G_K = P_K class). Realized as multinomial logistic regression
on the graded polynomial feature map, exploiting the fact that this class
is convex to fit (Theorem 11), so a closed-form solver suffices -- no custom
optimizer needed.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from src.data.preprocessing import global_poly_features, eval_probs


def fit_predict_global(Xtr, ytr, Xte, yte, K, kind='chebyshev', C=1.0):
    """Fit the order-K global polynomial classifier and evaluate on held-out data."""
    Phi_tr, _ = global_poly_features(Xtr, K, kind=kind)
    Phi_te, _ = global_poly_features(Xte, K, kind=kind)
    # drop the bias column (alpha=0); sklearn fits its own intercept
    clf = LogisticRegression(C=C, max_iter=3000, solver='lbfgs')
    clf.fit(Phi_tr[:, 1:], ytr)
    probs = clf.predict_proba(Phi_te[:, 1:])
    n_classes = len(set(ytr))
    metrics = eval_probs(yte, probs, n_classes)
    metrics['n_params'] = (Phi_tr.shape[1] - 1) * n_classes
    return metrics
