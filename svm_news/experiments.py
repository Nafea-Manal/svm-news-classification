"""Section 5 : validation crois├®e, m├®triques, temps, comparaison avec l'article."""
from __future__ import annotations
from time import perf_counter


import numpy as np
from .cache import load_cache, save_cache
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from .models import LSSVM, LSTWSVM, TWSVM
from .preprocessing import ArticleTfidf

ARTICLE_MODELS = ["LS-SVM", "TWSVM", "LS-TWSVM"]
BASELINES = ["LinearSVC", "R├®gression logistique", "Naive Bayes"]

# Valeurs publi├®es (Fig. 4, 5, Tableaux 4, 8 et 9)
ARTICLE = {
    "Reuters-21578": {
        "accuracy": {"LS-SVM": 0.8667, "TWSVM": 0.9672, "LS-TWSVM": 0.9821},
        "f1": {"LS-SVM": 0.7516, "TWSVM": 0.9653, "LS-TWSVM": 0.9843},
        "temps": {"LS-SVM": 46.89, "TWSVM": 3212.34, "LS-TWSVM": 22.30}},
    "20 Newsgroups": {
        "accuracy": {"LS-SVM": 0.8333, "TWSVM": 0.9010, "LS-TWSVM": 0.9296},
        "f1": {"LS-SVM": 0.7986, "TWSVM": 0.8824, "LS-TWSVM": 0.9191},
        "temps": {"LS-SVM": 20.92, "TWSVM": 1216.85, "LS-TWSVM": 12.36}},
}


def make_models(c_lssvm=1.0, c1_twsvm=1.0, c1_lstwsvm=1.0, eps=0.0, kernel="linear", gamma=1.0, names=None):
    kw = {"kernel": kernel, "gamma": gamma}
    all_models = {
        "LS-SVM": LSSVM(c=c_lssvm, **kw),
        "TWSVM": TWSVM(c1=c1_twsvm, eps=eps, **kw),
        "LS-TWSVM": LSTWSVM(c1=c1_lstwsvm, eps=eps, **kw),
        "LinearSVC": LinearSVC(C=1.0),
        "R├®gression logistique": LogisticRegression(C=10.0, max_iter=1000),
        "Naive Bayes": ComplementNB(),
    }
    return {n: m for n, m in all_models.items() if names is None or n in names}


def cross_validate(docs, y, models, n_splits=5, tfidf_params=None, seed=0, progress=None, use_cache=True):
    """docs : textes d├®j├á pr├®trait├®s (cha├«nes de racines). Le TF-IDF est ajust├® sur chaque pli d'entra├«nement.
    Retourne (r├®sum├®, plis, matrices de confusion cumul├®es, pr├®dictions)."""
    tfidf_params = tfidf_params or {}
    y = np.asarray(y)
    model_names = list(models.keys())
    payload = {
        "docs": list(docs), "y": y.tolist(), "model_names": model_names,
        "n_splits": int(n_splits), "tfidf_params": dict(tfidf_params),
        "seed": int(seed), "model_params": {n: m.get_params() for n, m in models.items()},
    }
    if use_cache:
        cached = load_cache("cv", payload)
        if cached is not None:
            if progress:
                progress(1.0)
            return cached
    classes = np.unique(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows, conf = [], {n: np.zeros((len(classes),) * 2, dtype=int) for n in models}
    preds = {n: np.empty(len(y), dtype=y.dtype) for n in models}
    for fold, (tr, te) in enumerate(skf.split(docs, y)):
        tf = ArticleTfidf(**tfidf_params)
        Xtr = tf.fit_transform([docs[i] for i in tr])
        Xte = tf.transform([docs[i] for i in te])
        for name, est in models.items():
            m = clone(est)
            t0 = perf_counter()
            m.fit(Xtr, y[tr])
            t1 = perf_counter()
            yp = m.predict(Xte)
            t2 = perf_counter()
            p, r, f, _ = precision_recall_fscore_support(y[te], yp, average="macro", zero_division=0)
            rows.append({"mod├¿le": name, "pli": fold + 1, "accuracy": accuracy_score(y[te], yp),
                         "pr├®cision": p, "rappel": r, "F1": f, "temps entra├«nement (s)": t1 - t0,
                         "temps test (s)": t2 - t1, "temps total (s)": t2 - t0})
            conf[name] += confusion_matrix(y[te], yp, labels=classes)
            preds[name][te] = yp
        if progress:
            progress((fold + 1) / n_splits)
    folds = pd.DataFrame(rows)
    cols = ["accuracy", "pr├®cision", "rappel", "F1", "temps total (s)"]
    g = folds.groupby("mod├¿le", sort=False)[cols]
    summary = g.mean().join(g.std().add_suffix(" (├®cart-type)"))
    result = (summary, folds, conf, preds)
    if use_cache:
        save_cache("cv", payload, result)
    return result


def per_class_report(y_true, y_pred, classes):
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    return pd.DataFrame({"pr├®cision": p, "rappel": r, "F1": f, "effectif": s}, index=classes)


def sweep_param(estimator, param, values, docs, y, tfidf_params=None, seed=0, use_cache=True):
    """Effet d'un hyperparam├¿tre (c, c1) sur un d├®coupage 80/20 : courbe accuracy, F1 et temps."""
    y = np.asarray(y)
    itr, ite = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
    tf = ArticleTfidf(**(tfidf_params or {}))
    Xtr = tf.fit_transform([docs[i] for i in itr])
    Xte = tf.transform([docs[i] for i in ite])
    rows = []
    for v in values:
        m = clone(estimator).set_params(**{param: v})
        t0 = perf_counter()
        m.fit(Xtr, y[itr])
        t1 = perf_counter()
        yp = m.predict(Xte)
        rows.append({param: v, "accuracy": accuracy_score(y[ite], yp),
                     "F1": precision_recall_fscore_support(y[ite], yp, average="macro", zero_division=0)[2],
                     "temps (s)": t1 - t0})
    result = pd.DataFrame(rows)
    if use_cache:
        save_cache("sweep", payload, result)
    return result
