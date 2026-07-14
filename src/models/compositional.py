"""
Compositional parameterization: depth-2 width-r "ridge" polynomial network,
g(x) = sum_j psi_j(<a_j, x>-style ridge combination). This is the practical,
differentiable relaxation of Theorem 4's bounded-symmetric-rank class C_{K,r}
-- a tanh squash between layers keeps the domain valid for the second-layer
Chebyshev expansion, which is a training-time relaxation, not part of the
idealized algebraic object analyzed in the theory.

Trained with full-batch Adam via analytic backprop through the two
Chebyshev-recurrence layers (gradient-checked against finite differences,
see test_gradients.py).
"""
import numpy as np
from src.data.preprocessing import softmax, eval_probs


def cheb_and_deriv(x, K):
    """Return (n,K+1) Chebyshev values AND (n,K+1) derivatives, via stable recurrence."""
    n = len(x)
    T = np.zeros((n, K + 1)); T[:, 0] = 1.0
    if K >= 1: T[:, 1] = x
    for k in range(1, K):
        T[:, k + 1] = 2 * x * T[:, k] - T[:, k - 1]
    dT = np.zeros((n, K + 1))
    if K >= 1: dT[:, 1] = 1.0
    for k in range(1, K):
        dT[:, k + 1] = 2 * T[:, k] + 2 * x * dT[:, k] - dT[:, k - 1]
    return T, dT


class CompositionalPoly:
    """Classification version: C-way softmax output."""

    def __init__(self, d_in, n_hidden, n_classes, order=3, seed=0):
        self.d, self.m, self.C, self.k = d_in, n_hidden, n_classes, order
        r = np.random.default_rng(seed)
        scale1 = 1.0 / np.sqrt(d_in * (order + 1))
        scale2 = 1.0 / np.sqrt(n_hidden * (order + 1))
        self.theta1 = r.normal(0, scale1, size=(n_hidden, d_in, order + 1))
        self.theta2 = r.normal(0, scale2, size=(n_classes, n_hidden, order + 1))

    def forward(self, X, cache=False):
        n, d = X.shape
        k = self.k
        Phi_x = np.stack([cheb_and_deriv(X[:, i], k)[0] for i in range(d)], axis=1)
        h = np.einsum('jir,nir->nj', self.theta1, Phi_x)
        hs = np.tanh(h)
        Phi_h_list = [cheb_and_deriv(hs[:, j], k) for j in range(self.m)]
        Phi_h = np.stack([p[0] for p in Phi_h_list], axis=1)
        dPhi_h = np.stack([p[1] for p in Phi_h_list], axis=1)
        z = np.einsum('cjr,njr->nc', self.theta2, Phi_h)
        if cache:
            return z, dict(X=X, Phi_x=Phi_x, h=h, hs=hs, Phi_h=Phi_h, dPhi_h=dPhi_h)
        return z

    def loss_and_grad(self, X, Y_onehot, l2=1e-3):
        z, c = self.forward(X, cache=True)
        p = softmax(z)
        n = X.shape[0]
        loss = -np.sum(Y_onehot * np.log(p + 1e-12)) / n
        loss += l2 * (np.sum(self.theta1 ** 2) + np.sum(self.theta2 ** 2))

        dz = (p - Y_onehot) / n
        g_theta2 = np.einsum('nc,njr->cjr', dz, c['Phi_h']) + 2 * l2 * self.theta2
        # chain rule: dL/dhs_j = sum_c dz_c * sum_r theta2[c,j,r] * dPhi_h[n,j,r]
        dhs = np.einsum('nc,cjr,njr->nj', dz, self.theta2, c['dPhi_h'])
        dh = dhs * (1 - c['hs'] ** 2)  # tanh'
        g_theta1 = np.einsum('nj,nir->jir', dh, c['Phi_x']) + 2 * l2 * self.theta1
        return loss, g_theta1, g_theta2

    def predict_proba(self, X):
        z = self.forward(X)
        return softmax(z)

    def fit(self, X, y, n_classes, epochs=400, lr=0.05, l2=1e-3):
        Y = np.eye(n_classes)[y]
        m1 = np.zeros_like(self.theta1); v1 = np.zeros_like(self.theta1)
        m2 = np.zeros_like(self.theta2); v2 = np.zeros_like(self.theta2)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, epochs + 1):
            loss, g1, g2 = self.loss_and_grad(X, Y, l2=l2)
            m1 = b1 * m1 + (1 - b1) * g1; v1 = b2 * v1 + (1 - b2) * g1 ** 2
            m2 = b1 * m2 + (1 - b1) * g2; v2 = b2 * v2 + (1 - b2) * g2 ** 2
            m1h, v1h = m1 / (1 - b1 ** t), v1 / (1 - b2 ** t)
            m2h, v2h = m2 / (1 - b1 ** t), v2 / (1 - b2 ** t)
            self.theta1 -= lr * m1h / (np.sqrt(v1h) + eps)
            self.theta2 -= lr * m2h / (np.sqrt(v2h) + eps)
        return self


def fit_predict_compositional(Xtr, ytr, Xte, yte, order, hidden=12, epochs=400, seed=0):
    n_classes = len(set(ytr))
    model = CompositionalPoly(Xtr.shape[1], hidden, n_classes, order=order, seed=seed)
    model.fit(Xtr, ytr, n_classes, epochs=epochs, lr=0.05, l2=1e-3)
    probs = model.predict_proba(Xte)
    metrics = eval_probs(yte, probs, n_classes)
    metrics['n_params'] = model.theta1.size + model.theta2.size
    return metrics
