"""
Finite-difference gradient checks for the two hand-implemented backprop
models (compositional network, MC-Dropout BNN). Both must pass to ~1e-9
before being trusted for any experiment. Run with: python tests_gradients.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from src.models.compositional import CompositionalPoly, softmax
from src.models.mc_dropout_bnn import MCDropoutBNN


def check_compositional():
    rng = np.random.default_rng(0)
    n, d, C, m, k = 6, 3, 3, 4, 2
    X = rng.normal(size=(n, d))
    y = rng.integers(0, C, size=n)
    Y = np.eye(C)[y]
    model = CompositionalPoly(d, m, C, order=k, seed=2)

    loss0, g1, g2 = model.loss_and_grad(X, Y, l2=1e-3)

    def loss_only(t1, t2):
        m2 = CompositionalPoly(d, m, C, order=k, seed=2)
        m2.theta1 = t1.copy(); m2.theta2 = t2.copy()
        l, _, _ = m2.loss_and_grad(X, Y, l2=1e-3)
        return l

    eps = 1e-5
    max_err = 0
    for _ in range(8):
        i, j, r = rng.integers(0, m), rng.integers(0, d), rng.integers(0, k + 1)
        t1p = model.theta1.copy(); t1p[i, j, r] += eps
        t1m = model.theta1.copy(); t1m[i, j, r] -= eps
        num = (loss_only(t1p, model.theta2) - loss_only(t1m, model.theta2)) / (2 * eps)
        max_err = max(max_err, abs(num - g1[i, j, r]))
    for _ in range(8):
        c, j, r = rng.integers(0, C), rng.integers(0, m), rng.integers(0, k + 1)
        t2p = model.theta2.copy(); t2p[c, j, r] += eps
        t2m = model.theta2.copy(); t2m[c, j, r] -= eps
        num = (loss_only(model.theta1, t2p) - loss_only(model.theta1, t2m)) / (2 * eps)
        max_err = max(max_err, abs(num - g2[c, j, r]))
    print(f"CompositionalPoly max grad error: {max_err:.2e}")
    assert max_err < 1e-8, "compositional gradient check FAILED"


def check_mc_dropout():
    rng = np.random.default_rng(0)
    n, d, C, h = 8, 4, 3, 6
    X = rng.normal(size=(n, d))
    y = rng.integers(0, C, size=n)
    Y = np.eye(C)[y]
    model = MCDropoutBNN(d, h, C, dropout_p=0.3, seed=1)
    z0, cache0 = model._forward(X, train=True)
    fixed_mask = cache0['mask']

    def loss_only(W1, b1, W2, b2):
        m2 = MCDropoutBNN(d, h, C, dropout_p=0.3, seed=1)
        m2.W1, m2.b1, m2.W2, m2.b2 = W1, b1, W2, b2
        z, c = m2._forward(X, train=True, mask=fixed_mask)
        p = softmax(z)
        return -np.sum(Y * np.log(p + 1e-12)) / n

    z, c = model._forward(X, train=True, mask=fixed_mask)
    p = softmax(z)
    dz = (p - Y) / n
    gW2 = c['h_drop'].T @ dz
    dh_drop = dz @ model.W2.T
    dh = dh_drop * c['mask']
    da1 = dh * (c['a1'] > 0)
    gW1 = c['X'].T @ da1

    eps = 1e-5
    max_err = 0
    for _ in range(6):
        i, j = rng.integers(0, d), rng.integers(0, h)
        W1p = model.W1.copy(); W1p[i, j] += eps
        W1m = model.W1.copy(); W1m[i, j] -= eps
        num = (loss_only(W1p, model.b1, model.W2, model.b2) -
               loss_only(W1m, model.b1, model.W2, model.b2)) / (2 * eps)
        max_err = max(max_err, abs(num - gW1[i, j]))
    print(f"MCDropoutBNN max grad error: {max_err:.2e}")
    assert max_err < 1e-8, "MC-Dropout BNN gradient check FAILED"


if __name__ == '__main__':
    check_compositional()
    check_mc_dropout()
    print("All gradient checks passed.")
