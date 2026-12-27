"""Vérifications numériques des formules de l'article.

Exécution:
    python -m tests.test_models
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.datasets import make_blobs

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from svm_news.models import LSSVM, LSTWSVM, TWSVM, _box_qp
from scipy.linalg import cho_factor, cho_solve
from sklearn.datasets import make_blobs
from svm_news.models import LSSVM, LSTWSVM, TWSVM, _box_qp


def binary_data(seed=0, m=60, n=5):
    X, y = make_blobs(n_samples=m, n_features=n, centers=2, cluster_std=2.5, random_state=seed)
    return X, np.where(y == 1, 1, -1)


def test_lssvm_dual_equals_primal():
    X, y = binary_data()
    c = 2.0
    mod = LSSVM(c=c).fit(X, y)
    Z = y[:, None] * X
    m = len(y)
    M = np.block([[np.zeros((1, 1)), y[None, :]], [y[:, None], Z @ Z.T + np.eye(m) / c]])
    sol = np.linalg.solve(M, np.concatenate([[0], np.ones(m)]))
    b, alpha = sol[0], sol[1:]
    w = Z.T @ alpha
    assert np.allclose(w, mod.W_[1], atol=1e-6) and np.isclose(b, mod.b_[1], atol=1e-6)
    assert np.allclose(alpha / c, 1 - y * (X @ w + b), atol=1e-6)


def test_lstwsvm_matches_equation_22():
    X, y = binary_data(1)
    c1 = 3.0
    mod = LSTWSVM(c1=c1, eps=0.0).fit(X, y)
    H = np.hstack([X[y == 1], np.ones(((y == 1).sum(), 1))])
    G = np.hstack([X[y == -1], np.ones(((y == -1).sum(), 1))])
    u = -np.linalg.inv(G.T @ G + H.T @ H / c1) @ G.T @ np.ones(len(G))
    assert np.allclose(np.r_[mod.W_[1], mod.b_[1]], u, atol=1e-8)


def test_twsvm_strong_duality():
    X, y = binary_data(2)
    c1 = 1.0
    H = np.hstack([X[y == 1], np.ones(((y == 1).sum(), 1))])
    G = np.hstack([X[y == -1], np.ones(((y == -1).sum(), 1))])
    cf = cho_factor(H.T @ H)
    alpha = _box_qp(lambda a: G @ cho_solve(cf, G.T @ a), len(G), c1, max_iter=5000, tol=1e-10)
    u = -cho_solve(cf, G.T @ alpha)
    primal = 0.5 * np.sum((H @ u) ** 2) + c1 * np.maximum(0, 1 + G @ u).sum()
    dual = alpha.sum() - 0.5 * alpha @ G @ cho_solve(cf, G.T @ alpha)
    assert alpha.min() >= 0 and alpha.max() <= c1 + 1e-12
    assert abs(primal - dual) / max(1, abs(primal)) < 1e-3, (primal, dual)


def test_accuracy_on_blobs():
    X, y = make_blobs(n_samples=400, n_features=6, centers=3, cluster_std=1.2, random_state=3)
    for mod in (LSSVM(c=10), LSTWSVM(c1=10), TWSVM(c1=10), LSSVM(c=10, kernel="rbf", gamma=0.1)):
        assert (mod.fit(X, y).predict(X) == y).mean() > 0.9, type(mod).__name__


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
