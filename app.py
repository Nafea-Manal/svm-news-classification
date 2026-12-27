"""Interface Streamlit : lancer avec  streamlit run app.py"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split

from svm_news import (
    ARTICLE, ARTICLE_MODELS, BASELINES, DATASETS,
    ArticleTfidf, LSSVM, LSTWSVM, TWSVM,
    bootstrap_accuracy_ci, cross_validate, cross_validate_pipelines,
    grid_search, load, make_models, mcnemar_test, per_class_report,
    preprocess, preprocess_corpus, preprocess_steps, sweep_param,
)
from svm_news.cache import load_cache, save_cache
from svm_news.extensions import subsample_docs

PALETTE = ["#1D9E75", "#D6336C", "#7F77DD", "#EF9F27"]
st.set_page_config(page_title="Classification de news par SVM", layout="wide")
st.title("Classification de news par SVM : LS-SVM, TWSVM et LS-TWSVM")
st.caption("Impl├®mentation de l'article de Saigal et Khanna (2020), SN Applied Sciences 2:458.")

with st.sidebar:
    st.header("Donn├®es")
    ds = st.selectbox("Jeu de donn├®es", list(DATASETS))
    all_cls, art_cls = DATASETS[ds]
    classes = st.multiselect("Classes (celles de l'article par d├®faut)", all_cls, default=art_cls)
    per_class = st.slider("Documents max par classe (0 = tous)", 0, 3000, 1000, 100)
    seed = int(st.number_input("Graine al├®atoire", 0, 9999, 0))
    st.header("TF-IDF")
    min_df = st.slider("MinDF : documents minimum par mot", 1, 20, 2)
    max_feat = st.select_slider("Taille maximale du vocabulaire", [500, 1000, 2000, 3000, 5000], value=2000)
    st.header("Mod├¿les")
    pows = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    c_ls = st.select_slider("c (LS-SVM)", pows, value=1.0)
    c1_tw = st.select_slider("cÔéü (TWSVM)", pows, value=1.0)
    c1_lt = st.select_slider("cÔéü (LS-TWSVM)", pows, value=1.0)
    eps = st.select_slider("R├®gularisation eps (0 = pseudo-inverse)", [0.0, 0.001, 0.01, 0.1, 0.5, 1.0, 10.0], value=0.0)
    kernel = st.radio("Noyau", ["linear", "rbf"], horizontal=True)
    gamma = st.select_slider("gamma (noyau RBF)", [0.1, 0.5, 1.0, 2.0, 5.0], value=1.0) if kernel == "rbf" else 1.0

if len(classes) < 2:
    st.warning("Choisissez au moins deux classes dans le menu de gauche.")
    st.stop()
tfidf_params = {"min_df": min_df, "max_features": max_feat}
key = (ds, tuple(classes), per_class, seed)


@st.cache_data(show_spinner="Chargement et pr├®traitement des documentsÔÇª")
def get_data(key):
    docs, y = load(key[0], list(key[1]), key[2], key[3])
    return docs, y, preprocess_corpus(docs)


@st.cache_resource(show_spinner="Calcul du TF-IDFÔÇª")
def fit_tfidf(_toks, key, min_df, max_features):
    return ArticleTfidf(min_df=min_df, max_features=max_features).fit(_toks)


try:
    docs, y, toks = get_data(key)
except Exception as err:
    st.error(f"Impossible de charger {ds} : {err}. Le premier lancement t├®l├®charge les donn├®es, il faut une connexion internet.")
    st.stop()
cls = np.unique(y)
tf_all = fit_tfidf(toks, key, min_df, max_feat)
models_cfg = dict(c_lssvm=c_ls, c1_twsvm=c1_tw, c1_lstwsvm=c1_lt, eps=eps, kernel=kernel, gamma=gamma)

t_data, t_prep, t_cv, t_2d, t_c, t_ext, t_live = st.tabs(
    ["Donn├®es", "Pr├®traitement et TF-IDF", "Exp├®riences", "Visualisation 2D", "Effet des hyperparam├¿tres",
     "Au-del├á de l'article", "Pr├®diction en direct"])

with t_data:
    a, b, c = st.columns(3)
    a.metric("Documents", len(docs))
    b.metric("Classes", len(cls))
    c.metric("Mots par document (moyenne)", int(np.mean([len(d.split()) for d in docs])))
    st.bar_chart(pd.Series({k: int((y == k).sum()) for k in cls}, name="documents"))
    st.caption("Des classes d├®s├®quilibr├®es p├®nalisent One-Against-All : chaque classifieur oppose une petite classe ├á toutes les autres.")
    k = st.selectbox("Voir un exemple de la classe", cls)
    st.text_area("Document", next(d for d, lab in zip(docs, y) if lab == k)[:1500], height=180, disabled=True)

with t_prep:
    st.subheader("Section 3 : de la phrase au vecteur")
    idx = int(st.number_input("Num├®ro du document", 0, len(docs) - 1, 0))
    text = st.text_area("Texte ├á analyser (modifiable)", docs[idx][:1500], key=f"txt{idx}", height=150)
    steps = preprocess_steps(text)
    c1_, c2_, c3_ = st.columns(3)
    for col, title, k in [(c1_, "1. Tokenisation", "tokens"), (c2_, "2. Stemming", "stems"), (c3_, "3. Sans stop words", "sans_stop")]:
        col.markdown(f"**{title}** ({len(steps[k])} mots)")
        col.write(" ┬À ".join(steps[k][:50]) + (" ÔÇª" if len(steps[k]) > 50 else ""))
    x = tf_all.transform([preprocess(text)])
    terms = pd.Series(x.toarray().ravel(), index=tf_all.vocabulary).sort_values(ascending=False)[:15]
    st.markdown("**Mots au plus fort poids TF-IDF dans ce texte** (├®quations 24 et 25)")
    if terms.iloc[0] == 0:
        st.info("Aucun mot de ce texte n'est dans le vocabulaire.")
    else:
        st.bar_chart(terms)
    v1, v2, v3 = st.columns(3)
    v1.metric("Taille du vocabulaire", len(tf_all.vocabulary))
    Xall = tf_all.transform(toks)
    v2.metric("Valeurs non nulles", f"{100 * Xall.nnz / np.prod(Xall.shape):.1f} %")
    v3.metric("Documents", Xall.shape[0])
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.scatter(tf_all.df_, tf_all.idf_, s=6, alpha=0.5, color=PALETTE[2])
    ax.set_xscale("log")
    ax.set_xlabel("DF : documents contenant le mot")
    ax.set_ylabel("IDF = ln(N / DF)")
    st.pyplot(fig)

with t_cv:
    st.subheader("Section 5 : validation crois├®e et comparaison")
    names = st.multiselect("Mod├¿les", ARTICLE_MODELS + BASELINES, default=ARTICLE_MODELS + ["LinearSVC"])
    n_folds = st.slider("Nombre de plis", 2, 10, 5)
    if st.button("Lancer la validation croisée", type="primary", disabled=not names):
        payload = {"ds": ds, "classes": tuple(cls), "per_class": per_class, "seed": seed,
                   "tfidf": tfidf_params, "names": names, "models_cfg": models_cfg, "n_folds": n_folds}
        cached = load_cache("cv_ui", payload)
        if cached is not None:
            st.session_state["cv"] = (cached, ds, tuple(cls))
            st.info("Résultats chargés depuis le cache (aucun ré-entraînement).")
        else:
            bar = st.progress(0.0, text="Entraînement en cours…")
            res = cross_validate(toks, y, make_models(names=names, **models_cfg), n_folds, tfidf_params, seed, bar.progress)
            save_cache("cv_ui", payload, res)
            st.session_state["cv"] = (res, ds, tuple(cls))
            bar.empty()
    if "cv" in st.session_state:
        (summary, folds, conf, preds), cv_ds, cv_cls = st.session_state["cv"]
        st.markdown(f"R├®sultats sur **{cv_ds}** ({len(cv_cls)} classes). Moyenne sur les plis, ├®cart-type entre parenth├¿ses.")
        st.dataframe(summary.style.format("{:.4f}"))
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
        m = summary.index.tolist()
        a1.bar(m, summary["accuracy"], yerr=summary["accuracy (├®cart-type)"], color=PALETTE[0])
        a1.set_ylim(max(0, summary["accuracy"].min() - 0.1), 1.0)
        a1.set_title("Accuracy")
        a2.bar(m, summary["temps total (s)"], color=PALETTE[1])
        a2.set_yscale("log")
        a2.set_title("Temps entra├«nement + test (s, ├®chelle log)")
        for a in (a1, a2):
            a.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        st.pyplot(fig)
        pick = st.selectbox("Matrice de confusion du mod├¿le", m)
        cm = pd.DataFrame(conf[pick], index=[f"vrai : {c}" for c in cv_cls], columns=[f"pr├®dit : {c}" for c in cv_cls])
        left, right = st.columns(2)
        left.dataframe(cm.style.background_gradient(cmap="Greens", axis=1))
        right.dataframe(per_class_report(y, preds[pick], np.array(cv_cls)).style.format(
            {"pr├®cision": "{:.3f}", "rappel": "{:.3f}", "F1": "{:.3f}", "effectif": "{:.0f}"}))
        st.caption("Lignes = vraies classes, colonnes = classes pr├®dites, cumul├®es sur tous les plis.")
        st.markdown("**Comparaison avec l'article**")
        art_cls = set(DATASETS[cv_ds][1])
        if cv_ds in ARTICLE and set(cv_cls) == art_cls:
            rows = []
            for n in ARTICLE_MODELS:
                if n in summary.index:
                    ref = ARTICLE[cv_ds]
                    rows.append({"mod├¿le": n, "accuracy (ici)": summary.loc[n, "accuracy"], "accuracy (article)": ref["accuracy"][n],
                                 "F1 (ici)": summary.loc[n, "F1"], "F1 (article)": ref["f1"][n],
                                 "temps (ici, s)": summary.loc[n, "temps total (s)"], "temps (article, s)": ref["temps"][n]})
            if rows:
                st.dataframe(pd.DataFrame(rows).set_index("mod├¿le").style.format("{:.4f}"))
            if {"TWSVM", "LS-TWSVM"} <= set(summary.index):
                st.write(f"Rapport de temps TWSVM / LS-TWSVM : {summary.loc['TWSVM', 'temps total (s)'] / summary.loc['LS-TWSVM', 'temps total (s)']:.1f}x ici, "
                         f"{ARTICLE[cv_ds]['temps']['TWSVM'] / ARTICLE[cv_ds]['temps']['LS-TWSVM']:.0f}x dans l'article.")
            st.caption("Les ├®carts viennent du d├®coupage, du pr├®traitement, des hyperparam├¿tres (non donn├®s dans l'article) "
                       "et du solveur QP utilis├® pour TWSVM (L-BFGS-B ici, quadprog dans l'article).")
        else:
            st.info("Pour comparer aux valeurs de l'article, choisissez ses 4 classes (par d├®faut) sur le m├¬me jeu de donn├®es.")
        st.download_button("T├®l├®charger les r├®sultats (CSV)", folds.to_csv(index=False).encode(), "resultats_plis.csv", "text/csv")

with t_2d:
    st.subheader("Fig. 1 de l'article, adapt├®e : un plan contre deux plans")
    st.markdown(
        """
**Comment lire ces figures ?** On projette les documents (vectoris├®s en TF-IDF) sur **2 axes** par **SVD**,
puis on **r├®-entra├«ne** chaque mod├¿le sur ces 2 coordonn├®es : la g├®om├®trie affich├®e est donc
*exactement* celle du mod├¿le, et non une approximation.

* **Points** = documents (une couleur / une forme par classe).
* **Fond color├®** = la classe que le mod├¿le attribue ├á chaque zone de l'espace.
* **Trait noir plein** = la **fronti├¿re de d├®cision** (l'ensemble des points o├╣ les deux classes sont ├á ├®galit├®).
* **Tirets color├®s** = le **plan appris pour chaque classe** (visible seulement avec le noyau lin├®aire).

| Mod├¿le | G├®om├®trie | R├¿gle de d├®cision (article) |
|---|---|---|
| **LS-SVM** | un plan par classe (One-Against-All, algorithme 1) | on garde la classe dont le **score** `w_k.x + b_k` est **le plus grand** (├®q. 28) |
| **TWSVM / LS-TWSVM** | un plan **proximal** par classe, **coll├® ├á sa classe** (┬º2.1) | on garde la classe dont le plan est **le plus proche** : `|w_k.x + b_k| / ||w_k||` (├®q. 8) |

La diff├®rence tient ├á la **r├¿gle** : le LS-SVM compare des scores, les jumeaux comparent des distances.
C'est la g├®om├®trie illustr├®e par la Fig. 1 de l'article (plans parall├¿les du SVM d'un c├┤t├®,
plans proximaux non parall├¿les des jumeaux de l'autre).
"""
    )
    p1, p2 = st.columns(2)
    ca = p1.selectbox("Premi├¿re classe", cls, index=0)
    cb = p2.selectbox("Deuxi├¿me classe", cls, index=min(1, len(cls) - 1))
    o1, o2 = st.columns([1, 1])
    npts = o1.slider("Documents projet├®s", 100, 3000, 800, 100)
    show_planes = o2.checkbox("Afficher les plans par classe", value=True)
    if ca == cb:
        st.info("Choisissez deux classes diff├®rentes pour tracer la figure.")
    elif st.button("Tracer", type="primary"):
        sel = np.where((y == ca) | (y == cb))[0][:npts]
        tf2 = ArticleTfidf(**tfidf_params).fit([toks[i] for i in sel])
        X2 = TruncatedSVD(2, random_state=seed).fit_transform(tf2.transform([toks[i] for i in sel]))
        st.session_state["plot2d"] = (ca, cb, X2, y[sel])
    if "plot2d" in st.session_state:
        ca, cb, X2, y2 = st.session_state["plot2d"]
        pair = np.array(sorted([ca, cb]))
        # s├®paration apprentissage / test : le pourcentage affich├® est honn├¬te
        itr, ite = train_test_split(np.arange(len(y2)), test_size=0.3, stratify=y2, random_state=seed)
        pad = 0.08 * (X2.max(0) - X2.min(0))
        lo, hi = X2.min(0) - pad, X2.max(0) + pad
        gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 200), np.linspace(lo[1], hi[1], 200))
        grid = np.c_[gx.ravel(), gy.ravel()]
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharex=True, sharey=True)
        acc_2d = {}
        for ax, name in zip(axes, ARTICLE_MODELS):
            est = make_models(names=[name], **models_cfg)[name].fit(X2[itr], y2[itr])
            pred = est.predict(grid)
            zi = np.searchsorted(pair, pred).reshape(gx.shape)
            ax.contourf(gx, gy, zi, levels=[-0.5, 0.5, 1.5], colors=PALETTE[:2], alpha=0.20)
            # fronti├¿re de d├®cision exacte : l├á o├╣ les deux classes sont ├á ├®galit├®
            dec = est.decision_function(grid)
            ax.contour(gx, gy, (dec[:, 0] - dec[:, 1]).reshape(gx.shape), levels=[0],
                       colors="black", linewidths=2.2)
            # plans appris pour chaque classe (noyau lin├®aire uniquement)
            if kernel == "linear" and show_planes:
                for j, _ in enumerate(pair):
                    w, b = est.W_[j], est.b_[j]
                    if abs(w[1]) > 1e-9:
                        xs = np.array([lo[0], hi[0]])
                        ax.plot(xs, -(w[0] * xs + b) / w[1], ls="--", lw=1.6,
                                color=PALETTE[j], alpha=0.95)
            for j, c in enumerate(pair):
                m = y2 == c
                ax.scatter(*X2[m].T, s=14, color=PALETTE[j], marker="o" if j == 0 else "^",
                           edgecolors="white", linewidths=0.4, alpha=0.9, label=f"{c} ({m.sum()})")
            acc = (est.predict(X2[ite]) == y2[ite]).mean()
            acc_2d[name] = acc
            ax.set_title(f"{name} ÔÇö {100 * acc:.1f} % sur le test", fontsize=12, fontweight="bold")
            ax.set_xlabel("Axe 1 (SVD)")
            ax.grid(alpha=0.25, lw=0.6)
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
        axes[0].set_ylabel("Axe 2 (SVD)")
        handles, labels = axes[0].get_legend_handles_labels()
        if kernel == "linear" and show_planes:
            extra = [Line2D([], [], ls="--", lw=1.6, color=PALETTE[j], label=f"plan de la classe {pair[j]}")
                     for j in range(2)]
            handles, labels = handles + extra, labels + [h.get_label() for h in extra]
        leg = axes[0].legend(handles, labels, loc="lower left", fontsize=8, title="points / plans")
        leg.get_title().set_fontsize(9)
        fig.suptitle("Un plan contre deux plans : LS-SVM (score max) vs TWSVM et LS-TWSVM (plan le plus proche)",
                     fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        st.pyplot(fig)
        regles = {"LS-SVM": "score max  f_k(x) = w_k.x + b_k",
                  "TWSVM": "distance min  |w_k.x + b_k| / ||w_k||",
                  "LS-TWSVM": "distance min  |w_k.x + b_k| / ||w_k||"}
        st.dataframe(pd.DataFrame(
            {"r├¿gle de d├®cision": [regles[n] for n in ARTICLE_MODELS],
             "accuracy sur le test 2D": [acc_2d[n] for n in ARTICLE_MODELS]},
            index=ARTICLE_MODELS).style.format({"accuracy sur le test 2D": "{:.4f}"}))
        st.caption(
            "Les mod├¿les sont r├®-entra├«n├®s sur les 2 coordonn├®es SVD (70 % apprentissage / 30 % test). "
            "Trait noir = fronti├¿re de d├®cision ; tirets = plan appris pour chaque classe (One-Against-All) ; "
            "points = documents. Avec le noyau RBF, les plans ne sont plus des droites et ne sont donc pas trac├®s."
        )

with t_c:
    st.subheader("Effet de cÔéü et de eps")
    mname = st.selectbox("Mod├¿le", ARTICLE_MODELS)
    param = st.selectbox("Param├¿tre", ["c" if mname == "LS-SVM" else "c1"] + ([] if mname == "LS-SVM" else ["eps"]))
    grid = [0.001, 0.01, 0.1, 0.5, 1.0, 10.0, 100.0, 1000.0]
    vals = st.multiselect("Valeurs ├á tester", grid, default=[0.01, 0.1, 1.0, 10.0, 100.0])
    if st.button("Balayer", disabled=not vals):
        payload = {"ds": ds, "classes": tuple(cls), "per_class": per_class, "seed": seed,
                   "tfidf": tfidf_params, "models_cfg": models_cfg, "mname": mname, "param": param, "vals": sorted(vals)}
        cached = load_cache("sweep_ui", payload)
        if cached is not None:
            st.session_state["sweep"] = cached
            st.info("Résultats chargés depuis le cache.")
        else:
            est = make_models(names=[mname], **models_cfg)[mname]
            out = sweep_param(est, param, sorted(vals), toks, y, tfidf_params, seed)
            st.session_state["sweep"] = (out, param, mname)
            save_cache("sweep_ui", payload, st.session_state["sweep"])
    if "sweep" in st.session_state:
        out, param, mname = st.session_state["sweep"]
        st.markdown(f"Mod├¿le **{mname}**, param├¿tre **{param}**.")
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4))
        a1.semilogx(out[param], out["accuracy"], "o-", color=PALETTE[0], label="accuracy")
        a1.semilogx(out[param], out["F1"], "s--", color=PALETTE[2], label="F1 macro")
        a1.set_xlabel(param)
        a1.legend()
        a2.loglog(out[param], out["temps (s)"], "o-", color=PALETTE[1])
        a2.set_xlabel(param)
        a2.set_title("Temps d'entra├«nement (s)")
        fig.tight_layout()
        st.pyplot(fig)
        st.dataframe(out.style.format("{:.4f}"))
        st.caption("D├®coupage unique 80 / 20. Cette courbe sert ├á choisir les valeurs, la comparaison finale se fait par validation crois├®e.")

with t_ext:
    st.subheader("Ce que l'article ne fait pas : nos extensions")
    st.markdown(
        """
L'article de Saigal et Khanna (2020) laisse **trois trous**. Les combler, c'est notre contribution
personnelle : on ne se contente plus de reproduire, on montre ce que l'article aurait pu faire.

| Trou dans l'article | Ce que nous faisons |
|---|---|
| **Aucun hyperparam├¿tre donn├®** (ni `c`, ni `c1`, ni `eps`) ni proc├®dure de choix | **GridSearchCV** : on fait la recherche nous-m├¬mes, avec le TF-IDF **dans** le pipeline (aucune fuite de donn├®es) |
| Le **LSI** est cit├® (Mitra et al., r├®f. [19]) et les **├®quations ├á noyau** (9)-(14) sont ├®crites, mais **rien n'est ├®valu├®** | On **mesure** l'apport du LSI (SVD) et du noyau RBF |
| Les accuracies sont compar├®es **brutes**, sans incertitude | **Intervalle de confiance bootstrap** + **test de McNemar** sur les pr├®dictions hors ├®chantillon |
"""
    )
    x1, x2, x3 = st.tabs(["1. Hyperparam├¿tres (GridSearchCV)", "2. LSI et noyau RBF", "3. Significativit├®"])

    with x1:
        st.markdown(
            "**Recherche exhaustive par validation crois├®e.** Chaque combinaison est ├®valu├®e sur plusieurs plis et "
            "le TF-IDF est **r├®ajust├® ├á l'int├®rieur de chaque pli** : "
            "le vocabulaire et l'IDF ne voient jamais les donn├®es de test (c'est ce qui manque ├á un r├®glage ├á la main)."
        )
        c_m, c_d, c_f = st.columns(3)
        m_ext = c_m.selectbox("Mod├¿le", ARTICLE_MODELS, key="ext_model")
        n_ext = c_d.slider("Documents par classe", 50, 1000, 300, 50, key="ext_docs")
        f_ext = c_f.slider("Plis", 2, 5, 3, key="ext_folds")
        pows_ext = [0.01, 0.1, 1.0, 10.0, 100.0]
        if m_ext == "LS-SVM":
            vals_ext = st.multiselect("Valeurs de c", pows_ext, default=[0.1, 1.0, 10.0, 100.0], key="ext_vals")
            eps_ext = []
        else:
            vals_ext = st.multiselect("Valeurs de c1", pows_ext, default=[0.1, 1.0, 10.0, 100.0], key="ext_vals")
            eps_ext = st.multiselect("Valeurs de eps", [0.001, 0.01, 0.1], default=[0.01, 0.1], key="ext_eps")
        use_mindf = st.checkbox("Inclure MinDF dans la grille (l'article ne dit pas lequel utiliser)", value=False, key="ext_mindf")
        grid_ext = {}
        if vals_ext:
            grid_ext["clf__c" if m_ext == "LS-SVM" else "clf__c1"] = vals_ext
        if eps_ext:
            grid_ext["clf__eps"] = eps_ext
        if use_mindf:
            grid_ext["tfidf__min_df"] = [2, 5]
        st.caption(f"Grille : {grid_ext or 'aucune'} ÔÇö {np.prod([len(v) for v in grid_ext.values()]) if grid_ext else 0} combinaisons "
                   f"x {f_ext} plis x {len(cls)} classes.")
        if st.button("Lancer la recherche", key="ext1_run", disabled=not grid_ext):
            with st.spinner("Recherche en coursÔÇª"):
                table, gs = grid_search(toks, y, m_ext, grid_ext, n_splits=f_ext, tfidf_params=tfidf_params,
                                        seed=seed, max_per_class=n_ext)
            st.session_state["ext1"] = (table, gs, m_ext)
        if "ext1" in st.session_state:
            table, gs, m_ext = st.session_state["ext1"]
            best = gs.best_params_
            st.success(f"Meilleure configuration : `{best}` ÔÇö accuracy en validation crois├®e = **{gs.best_score_:.4f}** "
                       f"(F1 macro = {gs.cv_results_['mean_test_f1_macro'][gs.cv_results_['rank_test_accuracy'].argmin()]:.4f}).")
            st.dataframe(table.style.format({"accuracy (CV)": "{:.4f}", "├®cart-type": "{:.4f}", "F1 macro (CV)": "{:.4f}",
                                            "temps moyen (s)": "{:.2f}"}))
            fig, ax = plt.subplots(figsize=(6, 3.4))
            pkey = "clf__c" if m_ext == "LS-SVM" else "clf__c1"
            if pkey in table:
                for eps_v, sub in table.groupby("clf__eps") if "clf__eps" in table else [(None, table)]:
                    sub = sub.sort_values(pkey)
                    ax.semilogx(sub[pkey], sub["accuracy (CV)"], "o-", label=f"eps = {eps_v}" if eps_v is not None else "accuracy")
                    ax.fill_between(sub[pkey], sub["accuracy (CV)"] - sub["├®cart-type"],
                                    sub["accuracy (CV)"] + sub["├®cart-type"], alpha=0.15, color=PALETTE[0])
                ax.set_xlabel(pkey.replace("clf__", ""))
                ax.set_ylabel("accuracy (validation crois├®e)")
                ax.set_title(f"{m_ext} ÔÇö {len(table)} combinaisons")
                ax.legend(fontsize=8)
                ax.grid(alpha=0.25, lw=0.6)
                fig.tight_layout()
                st.pyplot(fig)
            if ds in ARTICLE and set(cls) == set(DATASETS[ds][1]):
                st.markdown("**Rappel de l'article** (aucun hyperparam├¿tre n'y est indiqu├®) :")
                st.dataframe(pd.DataFrame([
                    {"mod├¿le": n, "accuracy (article)": ARTICLE[ds]["accuracy"][n], "F1 (article)": ARTICLE[ds]["f1"][n]}
                    for n in ARTICLE_MODELS]).set_index("mod├¿le").style.format("{:.4f}"))

    with x2:
        st.markdown(
            "L'article **cite** le LSI (Mitra et al.) et **├®crit** les versions ├á noyau des ├®quations (9) ├á (14), "
            "mais **n'├®value ni l'un ni l'autre**. On compare ici quatre configurations sur le m├¬me d├®coupage."
        )
        c_m2, c_k, c_g = st.columns(3)
        m2 = c_m2.selectbox("Mod├¿le", ARTICLE_MODELS, index=2, key="ext2_model")
        k_lsi = c_k.slider("Dimension du LSI (SVD)", 20, 500, 200, 20, key="ext2_k")
        g_rbf = c_g.select_slider("gamma (RBF)", [0.1, 0.5, 1.0, 2.0, 5.0], value=1.0, key="ext2_gamma")
        n2 = st.slider("Documents par classe", 50, 1000, 300, 50, key="ext2_docs")
        f2 = st.slider("Plis", 2, 5, 3, key="ext2_folds")
        eps_fast = 0.01 if m2 != "LS-SVM" else 0.0
        configs = {
            "TF-IDF seul (protocole de l'article)": dict(use_lsi=False, model_kw={"eps": eps_fast}),
            f"TF-IDF + LSI({k_lsi})": dict(use_lsi=True, lsi_dim=k_lsi, model_kw={"eps": eps_fast}),
            f"TF-IDF + RBF(gamma={g_rbf})": dict(use_lsi=False, model_kw={"eps": eps_fast, "kernel": "rbf", "gamma": g_rbf}),
            f"TF-IDF + LSI({k_lsi}) + RBF": dict(use_lsi=True, lsi_dim=k_lsi,
                                                 model_kw={"eps": eps_fast, "kernel": "rbf", "gamma": g_rbf}),
        }
        if st.button("Comparer les 4 configurations", key="ext2_run"):
            rows = []
            with st.spinner("Comparaison en coursÔÇª"):
                for label, cfg in configs.items():
                    s, f, c, p = cross_validate_pipelines(toks, y, [m2], n_splits=f2, tfidf_params=tfidf_params,
                                                            seed=seed, max_per_class=n2, **cfg)
                    rows.append({"configuration": label, "accuracy": s.loc[m2, "accuracy"], "F1": s.loc[m2, "F1"],
                                 "temps total (s)": s.loc[m2, "temps total (s)"]})
            st.session_state["ext2"] = (pd.DataFrame(rows), m2)
        if "ext2" in st.session_state:
            out2, m2 = st.session_state["ext2"]
            st.dataframe(out2.set_index("configuration").style.format({"accuracy": "{:.4f}", "F1": "{:.4f}", "temps total (s)": "{:.2f}"}))
            fig, ax = plt.subplots(figsize=(7, 3.4))
            ax.bar(range(len(out2)), out2["accuracy"], color=[PALETTE[0], PALETTE[2], PALETTE[3], PALETTE[1]], alpha=0.9)
            ax.set_xticks(range(len(out2)))
            ax.set_xticklabels([c.replace(" (", "\n(") for c in out2["configuration"]], fontsize=7.5)
            ax.set_ylim(max(0, out2["accuracy"].min() - 0.1), 1.0)
            ax.set_ylabel("accuracy (validation crois├®e)")
            ax.set_title(f"{m2} ÔÇö effet de la repr├®sentation et du noyau")
            ax.grid(axis="y", alpha=0.25, lw=0.6)
            fig.tight_layout()
            st.pyplot(fig)
            st.caption("Le LSI r├®duit la dimension (donc la vitesse) mais perd de l'information : c'est le compromis "
                       "classique et l'article ne le mesure jamais.")

    with x3:
        st.markdown(
            "L'article compare des accuracies **brutes**. On ajoute l'incertitude : intervalle de confiance "
            "**bootstrap** (2 000 tirages avec remise sur les documents) et test de **McNemar** appari├® "
            "entre deux mod├¿les, calcul├®s sur les pr├®dictions **hors ├®chantillon** (chaque document est pr├®dit "
            "par un mod├¿le qui ne l'a pas vu)."
        )
        names3 = st.multiselect("Mod├¿les compar├®s", ARTICLE_MODELS + BASELINES,
                                default=["LS-SVM", "LS-TWSVM", "LinearSVC"], key="ext3_names")
        n3 = st.slider("Documents par classe", 100, 2000, 500, 100, key="ext3_docs")
        f3 = st.slider("Plis", 2, 5, 5, key="ext3_folds")
        if st.button("Calculer les intervalles et le test", key="ext3_run", disabled=len(names3) < 2):
            with st.spinner("Validation crois├®e puis testsÔÇª"):
                sub_docs, sub_y = subsample_docs(toks, y, n3, seed)
                cfg3 = dict(models_cfg)
                cfg3["eps"] = 0.01
                s3, f3df, c3, p3 = cross_validate(sub_docs, sub_y, make_models(names=names3, **cfg3), f3,
                                                 tfidf_params, seed)
                ci = pd.DataFrame([{"mod├¿le": n, **bootstrap_accuracy_ci(sub_y, p3[n])} for n in names3]).set_index("mod├¿le")
                st.session_state["ext3"] = (s3, ci, p3, sub_y, names3)
        if "ext3" in st.session_state:
            s3, ci, p3, sub_y, names3 = st.session_state["ext3"]
            st.markdown("**Intervalle de confiance ├á 95 % de l'accuracy**")
            st.dataframe(ci.style.format("{:.4f}"))
            fig, ax = plt.subplots(figsize=(6, 2.8))
            ypos = np.arange(len(ci))
            ax.errorbar(ci["accuracy"], ypos, xerr=[ci["accuracy"] - ci["IC bas (95 %)"], ci["IC haut (95 %)"] - ci["accuracy"]],
                        fmt="o", color=PALETTE[0], capsize=4)
            ax.set_yticks(ypos)
            ax.set_yticklabels(ci.index, fontsize=9)
            ax.set_xlabel("accuracy")
            ax.set_title("Accuracy et intervalle de confiance bootstrap (95 %)")
            ax.grid(axis="x", alpha=0.25, lw=0.6)
            fig.tight_layout()
            st.pyplot(fig)
            a3, b3 = st.columns(2)
            ma = a3.selectbox("Mod├¿le A", names3, index=0, key="ext3_a")
            mb = b3.selectbox("Mod├¿le B", names3, index=min(1, len(names3) - 1), key="ext3_b")
            if ma != mb:
                res3 = mcnemar_test(sub_y, p3[ma], p3[mb])
                st.markdown(f"**Test de McNemar** : {ma} contre {mb}")
                st.dataframe(pd.DataFrame({
                    "A correct / B faux": [res3["A correct / B faux"]],
                    "A faux / B correct": [res3["A faux / B correct"]],
                    "statistique (chi2)": [res3["statistique"]],
                    "p-valeur": [res3["p-valeur"]],
                    "conclusion": [res3["conclusion"]],
                }), use_container_width=True)
                st.caption(f"Conclusion : **{res3['conclusion']}** (p = {res3['p-valeur']:.4f}). "
                           "Si p > 0.05, on ne peut pas affirmer que le meilleur mod├¿le est vraiment meilleur.")

with t_live:
    st.subheader("Classer un texte")
    if st.button("Entraîner LS-SVM, TWSVM et LS-TWSVM sur tout le jeu"):
        payload = {"key": data_key, "tfidf": tfidf_params, "models": models_cfg}
        cached = load_cache("live_models", payload)
        if cached is not None:
            st.session_state["live"] = cached
            st.info("Modèles chargés depuis le cache (aucun ré-entraînement).")
        else:
            with st.spinner("Entraînement…"):
                Xf = tf_all.transform(toks)
                trained = {n: m.fit(Xf, y) for n, m in make_models(names=ARTICLE_MODELS, **models_cfg).items()}
                save_cache("live_models", payload, trained)
                st.session_state["live"] = trained
    live = st.session_state.get("live")
    txt = st.text_area("Texte ├á classer (en anglais)", docs[0][:1200], height=160, key="livetxt")
    if live and st.button("Classer", type="primary"):
        xv = tf_all.transform([preprocess(txt)])
        if xv.nnz == 0:
            st.warning("Aucun mot connu dans ce texte : la pr├®diction n'a pas de sens.")
        res = pd.DataFrame({"mod├¿le": list(live), "classe pr├®dite": [m.predict(xv)[0] for m in live.values()]}).set_index("mod├¿le")
        st.dataframe(res)
        cols = st.columns(3)
        for col, (n, m) in zip(cols, live.items()):
            what = "score f_k (le plus grand gagne)" if n == "LS-SVM" else "distance d_k (la plus petite gagne)"
            col.markdown(f"**{n}** : {what}")
            col.bar_chart(pd.Series(m.decision_function(xv)[0], index=m.classes_))
    elif not live:
        st.info("Entra├«nez d'abord les mod├¿les avec le bouton ci-dessus.")
