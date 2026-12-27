# SVM News Classification (LS-SVM / TWSVM / LS-TWSVM)

Reproduction professionnelle du papier de Saigal & Khanna (2020), *Multi-category news classification using Support Vector Machine based classifiers*, SN Applied Sciences 2:458.

Le projet implémente les modèles de l'article, le pipeline TF-IDF décrit dans le papier, une interface Streamlit de démonstration, et des tests numériques des équations.

## Fonctionnalités

- Modèles : `LS-SVM`, `TWSVM`, `LS-TWSVM` (One-Against-All, noyau linéaire/RBF)
- Prétraitement : tokenisation, stemming Porter, stop words, TF-IDF conforme aux équations (24)-(25)
- Évaluation : validation croisée stratifiée, précision/rappel/F1, matrice de confusion, comparaison avec les valeurs de l'article
- Extensions : grid search, LSI/RBF, bootstrap CI, test de McNemar
- Interface Streamlit pour explorer les données, lancer les expériences et prédire un texte
- Cache disque des résultats d'entraînement/expériences (`artifacts/cache/`) pour éviter de recalculer

## Structure

```text
.
├── app.py                  # Interface Streamlit
├── svm_news/               # Package principal
│   ├── data.py             # Chargement Reuters-21578 / 20 Newsgroups
│   ├── preprocessing.py    # Pipeline NLP + TF-IDF (éq. 24-25)
│   ├── models.py           # LS-SVM, TWSVM, LS-TWSVM (éq. 1-23)
│   ├── experiments.py      # Validation croisée, métriques, balayages
│   ├── extensions.py       # Grid search / LSI / RBF / tests statistiques
│   └── cache.py            # Cache disque (joblib)
├── tests/                  # Tests (modèles + smoke test UI)
├── docs/PRESENTATION.md    # Notes de présentation
├── artifacts/              # Résultats/objets entraînés mis en cache (ignoré par git)
├── requirements.txt
└── README.md
```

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

## Utilisation

Lancer l'application :

```bash
streamlit run app.py
```

Le premier lancement peut télécharger les jeux de données (connexion internet requise).

## Cache (pas de ré-entraînement inutile)

Les validations croisées, balayages, grid search et modèles "live" sont mis en cache sur disque dans `artifacts/cache/`.
Si tu relances la même configuration (dataset, classes, paramètres, seed), les résultats sont rechargés au lieu d'être recalculés.

Pour forcer un recalcul complet, supprime le dossier :

```powershell
Remove-Item -Recurse -Force artifacts/cache
```

## Tests

```bash
python -m unittest tests.test_models
python -m unittest tests.test_app
```

`tests/test_app.py` est un smoke test Streamlit (il peut être lent selon la machine et nécessite les données disponibles).

## Correspondance avec l'article

| Article | Implémentation |
|---|---|
| 3.2 Tokenisation, stemming, stop words, MinDF | `svm_news/preprocessing.py` |
| 3.2.3 / 3.3 TF-IDF (éq. 24-25) | `svm_news/preprocessing.py` (`ArticleTfidf`) |
| 2.2 LS-SVM (éq. 16-18) | `svm_news/models.py` (`LSSVM`) |
| 2.1 TWSVM (éq. 2-8) | `svm_news/models.py` (`TWSVM`) |
| 2.3 LS-TWSVM (éq. 19-23) | `svm_news/models.py` (`LSTWSVM`) |
| 4 One-Against-All | `svm_news/models.py` |
| 5 Évaluation / CV 5 plis | `svm_news/experiments.py` |
| Visualisation / démo | `app.py` |

## Notes (écarts assumés)

- Les hyperparamètres exacts ne sont pas fournis dans l'article; l'interface permet de les régler.
- Le solveur TWSVM utilise SciPy (`L-BFGS-B`) plutôt que `quadprog` MATLAB, donc les temps ne sont pas directement comparables.
- Pour les matrices singulières en TF-IDF, `eps=0` utilise une pseudo-inverse (comportement robuste).

## Référence

Saigal, P., Khanna, V. Multi-category news classification using Support Vector Machine based classifiers. *SN Appl. Sci.* 2, 458 (2020). https://doi.org/10.1007/s42452-020-2266-6
