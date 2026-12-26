# Classification de news par SVM : LS-SVM, TWSVM, LS-TWSVM

Impl\u00e9mentation de l'article de Saigal et Khanna (2020), *Multi-category news classification using Support Vector Machine based classifiers*, SN Applied Sciences 2:458.

## Pr\u00e9requis

- Python 3.10+
- Connexion internet au premier lancement (t\u00e9l\u00e9chargement de 20 Newsgroups et Reuters-21578)

## Installation

```bash
git clone <url-du-depot>
cd projet_svm_news
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
# source .venv/bin/activate
pip install -r requirements.txt
```

## Lancer l'application

```bash
streamlit run app.py
```

## V\u00e9rifier le code

```bash
python tests.py      # 4 v\u00e9rifications num\u00e9riques des formules
python test_app.py   # parcourt tous les onglets de l'interface (n\u00e9cessite internet pour Reuters)
```

## Structure du projet

| Fichier | R\u00f4le |
|---|---|
| `app.py` | Interface Streamlit (visualisation 2D, exp\u00e9riences, pr\u00e9diction) |
| `data.py` | Chargement des jeux de donn\u00e9es (Reuters-21578, 20 Newsgroups) |
| `preprocessing.py` | Tokenisation, stemming, stop words, MinDF, TF-IDF (\u00e9q. 24-25) |
| `models.py` | LS-SVM, TWSVM, LS-TWSVM et strat\u00e9gie One-Against-All (\u00e9q. 1-23) |
| `experiments.py` | Validation crois\u00e9e 5 plis, pr\u00e9cision, rappel, F1, temps |
| `extensions.py` | Recherche d'hyperparam\u00e8tres, tests statistiques, sous-\u00e9chantillonnage |
| `tests.py` | V\u00e9rifications num\u00e9riques des formules de l'article |
| `test_app.py` | Test de bout en bout de l'interface Streamlit |

## Correspondance avec l'article

| Article | Fichier |
|---|---|
| 3.2 Tokenisation, stemming, stop words, MinDF | `preprocessing.py` |
| 3.2.3 et 3.3 TF et TF-IDF, \u00e9quations (24) et (25) | `preprocessing.py`, classe `ArticleTfidf` |
| 2.2 LS-SVM, \u00e9quations (16) \u00e0 (18) | `models.py`, classe `LSSVM` |
| 2.1 TWSVM, \u00e9quations (2) \u00e0 (8) | `models.py`, classe `TWSVM` (dual r\u00e9solu par L-BFGS-B) |
| 2.3 LS-TWSVM, \u00e9quations (19) \u00e0 (23) | `models.py`, classe `LSTWSVM` |
| Versions \u00e0 noyau, \u00e9quations (9) \u00e0 (14) | option `kernel="rbf"` de chaque mod\u00e8le |
| 4 One-Against-All, algorithmes 1 et 2 | `models.py` (`argmax` des scores, `argmin` des distances) |
| 5.1 Reuters-21578 et 20 Newsgroups | `data.py` |
| 5 Validation crois\u00e9e 5 plis, pr\u00e9cision, rappel, F1, temps | `experiments.py` |
| Fig. 1, Fig. 4 \u00e0 6, Tableaux 1 \u00e0 9 | onglets "Visualisation 2D" et "Exp\u00e9riences" |

## D\u00e9monstration

Le d\u00e9roul\u00e9 de la d\u00e9mo (onglet par onglet, questions fr\u00e9quentes, plan de secours) est dans `PRESENTATION.md` (section 14).

Ordre conseill\u00e9 :
```bash
python tests.py
python test_app.py
streamlit run app.py
```

## \u00c9carts par rapport \u00e0 l'article

- **Stop words** : l'article (3.2.1) cite NLTK et mentionne "environ 2000" mots ; aucune liste standard n'atteint ce chiffre. On utilise l'union des listes NLTK et scikit-learn (397 mots), la plus large disponible.
- **Singularit\u00e9 des matrices (`eps`)** : l'article prend `(H'H)^-1` directement dans MATLAB, ce qui \u00e9choue sur du TF-IDF (plus de mots que de documents -> matrice singuli\u00e8re). Ici, `eps=0` (d\u00e9faut, conforme \u00e0 l'article) bascule automatiquement sur la pseudo-inverse de Moore-Penrose, qui co\u00efncide avec l'inverse quand la matrice est r\u00e9guli\u00e8re. Un `eps > 0` reste r\u00e9glable dans l'interface.
- **LS-SVM** est r\u00e9solu en forme primale ; le test `test_lssvm_dual_equals_primal` v\u00e9rifie l'\u00e9quivalence avec le syst\u00e8me dual (18).
- **Temps de TWSVM** : le QPP dual (\u00e9quation 4) est r\u00e9solu par L-BFGS-B (SciPy) au lieu du quadprog de MATLAB utilis\u00e9 dans l'article ; les temps ne sont donc pas comparables aux 3212 s publi\u00e9s.
- **Reuters** : conforme au 5.1.1 de l'article - on garde les documents appartenant \u00e0 exactement une des 4 classes choisies.

## R\u00e9f\u00e9rence

Saigal, P., Khanna, V. Multi-category news classification using Support Vector Machine based classifiers. *SN Appl. Sci.* 2, 458 (2020). https://doi.org/10.1007/s42452-020-2266-6
