"""
Loaders for the four sklearn-builtin datasets used in the paper: Iris, Wine,
Breast Cancer Wisconsin (Diagnostic), and Optical Recognition of Handwritten
Digits (PCA-reduced to 10 components). None require any download.
"""
import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from sklearn.decomposition import PCA

RNG = 42


def get_sklearn_datasets():
    """Returns dict of name -> (X, y)."""
    ds = {}

    d = load_iris()
    ds['iris'] = (d.data, d.target)

    d = load_wine()
    ds['wine'] = (d.data, d.target)

    d = load_breast_cancer()
    ds['breast_cancer'] = (d.data, d.target)

    d = load_digits()
    X = PCA(n_components=10, random_state=RNG).fit_transform(d.data)
    ds['digits_pca10'] = (X, d.target)

    return ds


if __name__ == '__main__':
    for name, (X, y) in get_sklearn_datasets().items():
        print(f"{name:20s} n={X.shape[0]:6d} d={X.shape[1]:3d} classes={len(set(y))}")
