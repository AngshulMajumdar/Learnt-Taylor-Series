"""
MC-Dropout Bayesian Neural Network (Gal & Ghahramani, 2016) -- the current
practical approach to Bayesian deep learning used as a baseline: dropout is
kept active at test time and multiple stochastic forward passes are averaged
to get a predictive distribution. From-scratch 2-layer ReLU MLP with dropout,
trained via manual backprop + Adam (gradient-checked, see test_gradients.py).
"""
import numpy as np
from src.data.preprocessing import softmax


class MCDropoutBNN:
    def __init__(self, d_in, n_hidden, n_classes, dropout_p=0.2, seed=0):
        self.d, self.h, self.C, self.p = d_in, n_hidden, n_classes, dropout_p
        r = np.random.default_rng(seed)
        self.W1 = r.normal(0, np.sqrt(2.0 / d_in), size=(d_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = r.normal(0, np.sqrt(2.0 / n_hidden), size=(n_hidden, n_classes))
        self.b2 = np.zeros(n_classes)
        self.rng = r

    def _forward(self, X, train=True, mask=None):
        a1 = X @ self.W1 + self.b1
        h = np.maximum(a1, 0.0)  # ReLU
        if train or mask is not None:
            if mask is None:
                mask = (self.rng.uniform(size=h.shape) > self.p).astype(float) / (1 - self.p)
            h_drop = h * mask
        else:
            h_drop = h
            mask = np.ones_like(h)
        z = h_drop @ self.W2 + self.b2
        return z, dict(X=X, a1=a1, h=h, mask=mask, h_drop=h_drop)

    def loss_and_grad(self, X, Y_onehot, l2=1e-4):
        z, c = self._forward(X, train=True)
        p = softmax(z)
        n = X.shape[0]
        loss = -np.sum(Y_onehot * np.log(p + 1e-12)) / n
        loss += l2 * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))

        dz = (p - Y_onehot) / n
        gW2 = c['h_drop'].T @ dz + 2 * l2 * self.W2
        gb2 = dz.sum(axis=0)
        dh_drop = dz @ self.W2.T
        dh = dh_drop * c['mask']
        da1 = dh * (c['a1'] > 0)
        gW1 = c['X'].T @ da1 + 2 * l2 * self.W1
        gb1 = da1.sum(axis=0)
        return loss, gW1, gb1, gW2, gb2

    def fit(self, X, y, n_classes, epochs=300, lr=0.01, l2=1e-4):
        Y = np.eye(n_classes)[y]
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_, b2_, eps = 0.9, 0.999, 1e-8
        for t in range(1, epochs + 1):
            loss, gW1, gb1, gW2, gb2 = self.loss_and_grad(X, Y, l2=l2)
            grads = [gW1, gb1, gW2, gb2]
            for i in range(4):
                m[i] = b1_ * m[i] + (1 - b1_) * grads[i]
                v[i] = b2_ * v[i] + (1 - b2_) * grads[i] ** 2
                mh = m[i] / (1 - b1_ ** t)
                vh = v[i] / (1 - b2_ ** t)
                params[i] -= lr * mh / (np.sqrt(vh) + eps)
            self.W1, self.b1, self.W2, self.b2 = params
        return self

    def predict_proba(self, X, n_samples=50):
        """MC-Dropout predictive distribution: average softmax over stochastic
        forward passes with dropout kept active."""
        probs = np.zeros((X.shape[0], self.C))
        for _ in range(n_samples):
            z, _ = self._forward(X, train=True)
            probs += softmax(z)
        return probs / n_samples
