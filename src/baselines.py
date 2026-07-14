"""
The seven baselines compared against the three polynomial parameterizations:
logistic regression, RBF-kernel SVM, MLP, Gaussian process classification,
random forest, histogram gradient boosting (XGBoost-style substitute -- see
note below), and the MC-Dropout Bayesian neural network.

Note on gradient boosting: the xgboost package requires network access to
install and was unavailable in the original evaluation environment;
sklearn's HistGradientBoostingClassifier is used as a same-family substitute
(histogram-based gradient-boosted trees) and is not claimed to reproduce
xgboost numerically. If xgboost is available in your environment, swap it in
directly -- the algorithmic family and expected results should be very close.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C_
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from src.data.preprocessing import eval_probs
from src.models.mc_dropout_bnn import MCDropoutBNN


def run_all_baselines(Xtr, ytr, Xte, yte, seed=0):
    """Fit and evaluate all seven baselines; returns dict of method -> metrics."""
    n_classes = len(set(ytr))
    results = {}

    # GP is O(n^3); cap its training set for tractability on larger datasets.
    gp_cap = 250
    if len(Xtr) > gp_cap:
        idx = np.random.default_rng(seed).choice(len(Xtr), gp_cap, replace=False)
        Xtr_gp, ytr_gp = Xtr[idx], ytr[idx]
    else:
        Xtr_gp, ytr_gp = Xtr, ytr

    models = {
        'logreg_linear': (LogisticRegression(max_iter=3000), Xtr, ytr),
        'svm_rbf': (SVC(kernel='rbf', probability=True, random_state=seed), Xtr, ytr),
        # early_stopping carves a validation split from an already-small
        # training set on the smaller datasets -- disabled in favor of
        # max_iter + mild L2 (alpha) regularization.
        'mlp_nn': (MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=5000,
                                  random_state=seed, early_stopping=False,
                                  alpha=1e-3), Xtr, ytr),
        'gp_bayesian': (GaussianProcessClassifier(
            kernel=C_(1.0) * RBF(length_scale=1.0), random_state=seed,
            n_restarts_optimizer=0, max_iter_predict=100
        ), Xtr_gp, ytr_gp),
        'random_forest': (RandomForestClassifier(n_estimators=300, random_state=seed,
                                                   n_jobs=-1), Xtr, ytr),
        'xgboost_style_gbm': (HistGradientBoostingClassifier(max_iter=300,
                                                               random_state=seed), Xtr, ytr),
    }

    for name, (clf, Xtr_m, ytr_m) in models.items():
        clf.fit(Xtr_m, ytr_m)
        probs = clf.predict_proba(Xte)
        results[name] = eval_probs(yte, probs, n_classes)

    bnn = MCDropoutBNN(Xtr.shape[1], n_hidden=32, n_classes=n_classes,
                        dropout_p=0.2, seed=seed)
    bnn.fit(Xtr, ytr, n_classes, epochs=400, lr=0.01, l2=1e-4)
    probs = bnn.predict_proba(Xte, n_samples=50)
    results['bnn_mc_dropout'] = eval_probs(yte, probs, n_classes)

    return results
