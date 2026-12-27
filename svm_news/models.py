"""Section 2 de l'article : LS-SVM, TWSVM, LS-TWSVM, tous ├®tendus par One-Against-All (section 4).

Convention : chaque mod├¿le apprend pour chaque classe k un plan u_k = [w_k ; b_k].
- LS-SVM : classe pr├®dite = argmax_k (w_k . x + b_k)                  (algorithme 1)
- TWSVM et LS-TWSVM : le plan k est proche de la classe k et loin des autres ;
  classe pr├®dite = argmin_k |w_k . x + b_k| / ||w_k||                (├®quation 8, algorithme 2)
Version ├á noyau : kernel="rbf" remplace x par K(x, C) (├®quations 9 ├á 14), C = ensemble d'entra├«nement.

L'article n'utilise aucune r├®gularisation eps : les inverses (H'H)^-1 et (G'G + H'H/c1)^-1
sont pris directement. Comme ces matrices sont singuli├¿res sur du TF-IDF, eps=0 (valeur par
d├®faut, conforme ├á l'article) bascule sur la pseudo-inverse de Moore-Penrose, qui co├»ncide
avec l'inverse quand la matrice est inversible ; eps>0 ajoute eps*I comme r├®gularisation
suppl├®mentaire, r├®glable dans l'interface."""
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics.pairwise import rbf_kernel


def _sparse(X):
    return X.tocsr() if sp.issparse(X) else np.asarray(X, dtype=float)


def _aug(Z):
    """Ajoute la colonne de 1 pour le biais : H = [A e1] et G = [B e2] dans l'article."""
    if sp.issparse(Z):
        return sp.hstack([Z, np.ones((Z.shape[0], 1))], format="csr")
    return np.hstack([Z, np.ones((Z.shape[0], 1))])


def _gram(Z):
    G = Z.T @ Z
    return G.toarray() if sp.issparse(G) else G


def _colsum(Z):
    return np.asarray(Z.sum(axis=0)).ravel()


def _invert(G, eps):
    """Ferme l'inverse de M = G'G + eps*I utilis├®e par TWSVM : Cholesky si la matrice
    est d├®finie positive, pseudo-inverse de Moore-Penrose sinon (eps=0 et matrice
    singuli├¿re, cas TF-IDF ; l'article prend (H'H)^-1 directement dans MATLAB,
    ce qui ├®choue sur les matrices singuli├¿res)."""
    M = _gram(G)
    if eps:
        M = M + eps * np.eye(M.shape[0])
    try:
        cf = cho_factor(M)
        return lambda B: cho_solve(cf, B)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(M)
        return lambda B: inv @ B


def _spd_solve(M, rhs):
    """Solution de M x = rhs pour M sym├®trique d├®finie positive ou singuli├¿re
    (pseudo-inverse dans le cas singulier, cf. _invert)."""
    try:
        return np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(M) @ rhs


def _box_qp(matvec, m, c, max_iter=500, tol=1e-6):
    """Maximise e'a - 1/2 a'Qa sous 0 <= a <= c (dual de TWSVM, ├®quation 4).
    QPP ├á bornes r├®solu par L-BFGS-B (SciPy), ├®quivalent du quadprog de MATLAB
    utilis├® dans l'article ; Q n'est jamais form├®e, seul le produit Q a est demand├®."""
    def fg(a):
        qa = matvec(a)
        return 0.5 * a @ qa - a.sum(), qa - 1.0

    res = minimize(fg, np.zeros(m), jac=True, method="L-BFGS-B",
                   bounds=[(0.0, c)] * m, options={"maxiter": max_iter, "gtol": tol})
    return res.x


class _OAA(BaseEstimator, ClassifierMixin):
    def _features_fit(self, X):
        X = _sparse(X)
        if self.kernel == "rbf":
            self.centers_ = X
            return rbf_kernel(X, X, gamma=self.gamma)
        return X

    def _features(self, X):
        X = _sparse(X)
        return rbf_kernel(X, self.centers_, gamma=self.gamma) if self.kernel == "rbf" else X

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        U = self._solve(_aug(self._features_fit(X)), y)
        self.W_, self.b_ = U[:, :-1], U[:, -1]
        self.norms_ = np.maximum(np.linalg.norm(self.W_, axis=1), 1e-12)
        return self

    def _raw(self, X):
        return np.asarray(self._features(X) @ self.W_.T) + self.b_


class LSSVM(_OAA):
    """├ëquations (16) ├á (18) : min 1/2||w||^2 + c/2 ||xi||^2  sous  y_i (w.x_i + b) = 1 - xi_i.
    R├®solu ici en forme primale : (X'X + I/c) w + X'e b = X'y  et  e'X w + m b = e'y,
    ├®quivalente au syst├¿me dual (18)."""

    def __init__(self, c=1.0, kernel="linear", gamma=1.0):
        self.c, self.kernel, self.gamma = c, kernel, gamma

    def _solve(self, Z, y):
        S, s_all = _gram(Z), _colsum(Z)
        reg = np.eye(S.shape[0]) / self.c
        reg[-1, -1] = 0.0
        R = np.column_stack([2 * _colsum(Z[y == k]) - s_all for k in self.classes_])
        return np.linalg.solve(S + reg, R).T

    def decision_function(self, X):
        """Scores f_k(x) = w_k . x + b_k (plus grand = mieux)."""
        return self._raw(X)

    def predict(self, X):
        return self.classes_[np.argmax(self._raw(X), axis=1)]


class _Twin(_OAA):
    def decision_function(self, X):
        """Distances d_k(x) = |w_k . x + b_k| / ||w_k|| (plus petit = mieux)."""
        return np.abs(self._raw(X)) / self.norms_

    def predict(self, X):
        return self.classes_[np.argmin(self.decision_function(X), axis=1)]


class LSTWSVM(_Twin):
    """├ëquations (19) ├á (22) : u = -(G'G + (1/c1) H'H)^-1 G'e2, avec H = [A e1] (classe k), G = [B e2] (reste).
    G'G et G'e2 se d├®duisent de la Gram globale : GtG = S - HtH.
    L'article ne d├®finit aucun eps ; par d├®faut (eps=0) l'inverse est pris par pseudo-inverse
    quand la matrice est singuli├¿re (cas TF-IDF : plus de mots que de documents)."""

    def __init__(self, c1=1.0, eps=0.0, kernel="linear", gamma=1.0):
        self.c1, self.eps, self.kernel, self.gamma = c1, eps, kernel, gamma

    def _solve(self, Z, y):
        S, s_all = _gram(Z), _colsum(Z)
        U = []
        for k in self.classes_:
            Zk = Z[y == k]
            HtH, sk = _gram(Zk), _colsum(Zk)
            M = (S - HtH) + HtH / self.c1 + self.eps * np.eye(S.shape[0])
            U.append(-_spd_solve(M, s_all - sk))
        return np.array(U)


class TWSVM(_Twin):
    """├ëquations (2), (4) et (6) : on r├®sout le dual  max e'a - 1/2 a' G (H'H)^-1 G' a, 0 <= a <= c1,
    puis u = -(H'H)^-1 G' a. Un seul des deux QPP est n├®cessaire par classe en One-Against-All
    (algorithme 2). L'article ne d├®finit aucun eps ; eps=0 (d├®faut) utilise la pseudo-inverse
    de Moore-Penrose quand H'H est singuli├¿re."""

    def __init__(self, c1=1.0, eps=0.0, max_iter=500, tol=1e-6, kernel="linear", gamma=1.0):
        self.c1, self.eps, self.max_iter, self.tol = c1, eps, max_iter, tol
        self.kernel, self.gamma = kernel, gamma

    def _solve(self, Z, y):
        U = []
        for k in self.classes_:
            mask = y == k
            H, G = Z[mask], Z[~mask]
            solve_H = _invert(H, self.eps)
            alpha = _box_qp(lambda a: G @ solve_H(G.T @ a), G.shape[0], self.c1, self.max_iter, self.tol)
            U.append(-solve_H(G.T @ alpha))
        return np.array(U)
