"""Ce que l'article ne fait pas : nos extensions, ├á citer comme contribution personnelle.

1) GridSearchCV : l'article ne donne aucun hyperparam├¿tre (ni c, ni c1, ni eps) ni la fa├ºon dont
   il a ├®t├® choisi. On fait donc la recherche nous-m├¬mes, avec le TF-IDF ├Ç L'INT├ëRIEUR du pipeline :
   le vocabulaire et l'IDF sont recalcul├®s dans chaque pli, donc aucune information du test
   ne fuite vers l'apprentissage (c'est la methodological difference avec un r├®glage ├á la main).

2) LSI et noyau RBF : l'article cite le LSI (Mitra et al., r├®f├®rence [19]) et ├®crit les versions
   ├á noyau des ├®quations (9) ├á (14), mais n'├®value ni l'un ni l'autre. On mesure donc l'apport
   d'une r├®duction de dimension SVD (LSI) et d'un noyau RBF.

3) Significativit├® : l'article compare des accuracies brutes, sans intervalle de confiance ni test.
   On ajoute un intervalle de confiance bootstrap de l'accuracy et un test de McNemar appari├®
   entre deux mod├¿les, calcul├®s sur les pr├®dictions hors ├®chantillon (out-of-fold).
"""
from __future__ import annotations
from time import perf_counter


import numpy as np
from .cache import load_cache, save_cache
import pandas as pd
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from .experiments import make_models
from .preprocessing import ArticleTfidf


def subsample_docs(docs, y, max_per_class=0, seed=0):
    """├ëchantillonne au plus max_per_class documents par classe (0 = pas de limite)."""
    y = np.asarray(y)
    if not max_per_class:
        return list(docs), y
    rng = np.random.RandomState(seed)
    keep = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) > max_per_class:
            idx = rng.choice(idx, max_per_class, replace=False)
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))
    return [docs[i] for i in keep], y[keep]


def build_pipeline(model_name, tfidf_params=None, lsi_dim=0, model_kw=None):
    """TF-IDF -> (LSI) -> mod├¿le. Le TF-IDF est dans le pipeline pour que GridSearchCV
    l'ajuste sur chaque pli d'entra├«nement et jamais sur les donn├®es de test."""
    steps = [("tfidf", ArticleTfidf(**(tfidf_params or {})))]
    if lsi_dim:
        steps.append(("lsi", TruncatedSVD(n_components=lsi_dim, random_state=0)))
    steps.append(("clf", make_models(names=[model_name], **(model_kw or {}))[model_name]))
    return Pipeline(steps)


def grid_search(docs, y, model_name, param_grid, n_splits=3, tfidf_params=None, lsi_dim=0,
                model_kw=None, seed=0, max_per_class=0, n_jobs=1, use_cache=True):
    """Recherche exhaustive des hyperparam├¿tres par validation crois├®e imbriqu├®e.
    Retourne (tableau des combinaisons tri├®es, objet GridSearchCV)."""
    docs_sub, y_sub = subsample_docs(docs, y, max_per_class, seed)
    payload = {"docs": list(docs_sub), "y": np.asarray(y_sub).tolist(), "model_name": model_name,
               "param_grid": param_grid, "n_splits": int(n_splits), "tfidf_params": dict(tfidf_params or {}),
               "lsi_dim": int(lsi_dim), "model_kw": dict(model_kw or {}), "seed": int(seed), "n_jobs": int(n_jobs)}
    if use_cache:
        cached = load_cache("grid", payload)
        if cached is not None:
            return cached
    pipe = build_pipeline(model_name, tfidf_params, lsi_dim, model_kw)
    gs = GridSearchCV(pipe, param_grid, cv=StratifiedKFold(n_splits, shuffle=True, random_state=seed),
                      scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"}, refit="accuracy",
                      n_jobs=n_jobs, error_score="raise")
    gs.fit(docs_sub, y_sub)
    res = gs.cv_results_
    rows = []
    for params, acc, std, f1, rank, t in zip(res["params"], res["mean_test_accuracy"],
                                              res["std_test_accuracy"], res["mean_test_f1_macro"],
                                              res["rank_test_accuracy"], res["mean_fit_time"]):
        row = {"rang": int(rank), "accuracy (CV)": acc, "├®cart-type": std, "F1 macro (CV)": f1,
               "temps moyen (s)": t}
        row.update(params)
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("rang").reset_index(drop=True)
    result = (table, gs)
    if use_cache:
        save_cache("grid", payload, result)
    return result


def cross_validate_pipelines(docs, y, model_names, n_splits=3, tfidf_params=None, use_lsi=False,
                             lsi_dim=300, model_kw=None, seed=0, max_per_class=0, use_cache=True):
    """Comme cross_validate(), mais en passant par un pipeline TF-IDF (-> LSI) -> mod├¿le.
    Retourne (r├®sum├®, plis, matrices de confusion cumul├®es, pr├®dictions hors ├®chantillon)."""
    docs_sub, y_sub = subsample_docs(docs, y, max_per_class, seed)
    payload = {"docs": list(docs_sub), "y": np.asarray(y_sub).tolist(), "model_names": list(model_names),
               "n_splits": int(n_splits), "tfidf_params": dict(tfidf_params or {}), "use_lsi": bool(use_lsi),
               "lsi_dim": int(lsi_dim), "model_kw": dict(model_kw or {}), "seed": int(seed)}
    if use_cache:
        cached = load_cache("cv_pipeline", payload)
        if cached is not None:
            return cached
    classes = np.unique(y_sub)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows, conf, preds = [], {n: np.zeros((len(classes),) * 2, dtype=int) for n in model_names}, \
        {n: np.empty(len(y_sub), dtype=y_sub.dtype) for n in model_names}
    for fold, (tr, te) in enumerate(skf.split(docs_sub, y_sub)):
        for name in model_names:
            pipe = build_pipeline(name, tfidf_params, lsi_dim if use_lsi else 0, model_kw)
            t0 = perf_counter()
            pipe.fit([docs_sub[i] for i in tr], y_sub[tr])
            t1 = perf_counter()
            yp = pipe.predict([docs_sub[i] for i in te])
            t2 = perf_counter()
            p, r, f, _ = precision_recall_fscore_support(y_sub[te], yp, average="macro", zero_division=0)
            rows.append({"mod├¿le": name, "pli": fold + 1, "accuracy": accuracy_score(y_sub[te], yp),
                         "pr├®cision": p, "rappel": r, "F1": f, "temps total (s)": t2 - t0})
            conf[name] += confusion_matrix(y_sub[te], yp, labels=classes)
            preds[name][te] = yp
    folds = pd.DataFrame(rows)
    cols = ["accuracy", "pr├®cision", "rappel", "F1", "temps total (s)"]
    g = folds.groupby("mod├¿le", sort=False)[cols]
    summary = g.mean().join(g.std().add_suffix(" (├®cart-type)"))
    return summary, folds, conf, preds


def bootstrap_accuracy_ci(y_true, y_pred, n_boot=2000, seed=0, alpha=0.05):
    """Intervalle de confiance bootstrap de l'accuracy (tirages avec remise sur les documents).
    Retourne l'accuracy ponctuelle, l'IC ├á 95 % et l'├®cart-type bootstrap."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.RandomState(seed)
    n = len(y_true)
    correct = (y_true == y_pred).astype(float)
    acc = float(correct.mean())
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, n)
        boots[b] = correct[idx].mean()
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"accuracy": acc, "IC bas (95 %)": float(lo), "IC haut (95 %)": float(hi),
            "├®cart-type bootstrap": float(boots.std())}


def mcnemar_test(y_true, pred_a, pred_b):
    """Test de McNemar appari├® entre deux jeux de pr├®dictions sur les m├¬mes documents.
    H0 : les deux mod├¿les se trompent autant (difference de performance nulle)."""
    y_true = np.asarray(y_true)
    a = np.asarray(pred_a) == y_true
    b = np.asarray(pred_b) == y_true
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    if n10 + n01 == 0:
        return {"A correct / B faux": n10, "A faux / B correct": n01, "statistique": 0.0, "p-valeur": 1.0,
                "conclusion": "aucune diff├®rence"}
    stat = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    p = float(stats.chi2.sf(stat, 1))
    return {"A correct / B faux": n10, "A faux / B correct": n01, "statistique": float(stat),
            "p-valeur": p, "conclusion": "diff├®rence significative" if p < 0.05 else "diff├®rence non significative"}
