"""
Local parameterization: soft partition-of-unity mixture of low-degree local
polynomials (the practical, differentiable relaxation of Theorem 1's
partitioned class L_{K,M}; the theory's idealized hard-partition analysis
uses Theorem 13's kernel-weighted single-point estimator instead).

Region centroids are found via KMeans (fixed, cheap); the resulting design
matrix is linear in the local polynomial coefficients given fixed centroids
and bandwidth, so the whole model is fit by ordinary multinomial logistic
regression -- no custom optimizer needed, same trick as the global model.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from src.data.preprocessing import eval_probs


def local_features(X, centroids, tau, local_order=1):
    """Build (n, M * feat_per_region) design matrix.
    local_order: 0 = piecewise-constant, 1 = linear, 2 = quadratic,
    3 = cubic, 4 = quartic (2nd order and up use only diagonal
    (x_i - c_i)^k terms to keep parameter count sane).
    """
    n, d = X.shape
    M = centroids.shape[0]
    sq_dist = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    logits = -sq_dist / tau
    logits -= logits.max(axis=1, keepdims=True)
    B = np.exp(logits)
    B /= B.sum(axis=1, keepdims=True)  # (n, M) partition of unity

    diff = X[:, None, :] - centroids[None, :, :]  # (n, M, d)
    blocks = [np.ones((n, M, 1))]
    if local_order >= 1: blocks.append(diff)
    if local_order >= 2: blocks.append(diff ** 2)
    if local_order >= 3: blocks.append(diff ** 3)
    if local_order >= 4: blocks.append(diff ** 4)
    local_feat = np.concatenate(blocks, axis=2)
    gated = B[:, :, None] * local_feat
    return gated.reshape(n, -1)


def fit_predict_local(Xtr, ytr, Xte, yte, local_order, M=8, C=1.0, seed=0):
    n_classes = len(set(ytr))
    km = KMeans(n_clusters=M, n_init=5, random_state=seed).fit(Xtr)
    centroids = km.cluster_centers_
    d2 = ((Xtr[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    tau = np.median(d2.min(axis=1)) * 2 + 1e-3

    Ftr = local_features(Xtr, centroids, tau, local_order)
    Fte = local_features(Xte, centroids, tau, local_order)
    clf = LogisticRegression(C=C, max_iter=3000, solver='lbfgs')
    clf.fit(Ftr, ytr)
    probs = clf.predict_proba(Fte)
    metrics = eval_probs(yte, probs, n_classes)
    metrics['n_params'] = Ftr.shape[1] * n_classes
    return metrics
