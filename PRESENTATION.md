# 📊 Guide de présentation — Projet SVM News Classification

> **À relire avant chaque présentation.** Pitch : « Nous avons **réimplémenté en Python**, à partir des équations de l'article **Saigal & Khanna (2020)**, trois classifieurs SVM — **LS-SVM**, **TWSVM** et **LS-TWSVM** — pour classifier des actualités en multi-classes (stratégie One-Against-All), avec une **application Streamlit interactive** pour explorer les données, le pipeline NLP et les résultats. »

---

## 1. Contexte & objectif

- **Article de référence** : *« Multi-category news classification using Support Vector Machine based classifiers »* (Saigal & Khanna, 2020) — PDF inclus dans le projet.
- **Problème** : classer des documents de presse/texte en **4 catégories** (classification supervisée multi-classe).
- **Objectif** : comparer **3 variantes de SVM** :
  - **LS-SVM** (Least-Squares SVM) — optimisation quadratique de type moindres carrés
  - **TWSVM** (Twin SVM) — deux plans de séparation par classe (« twin » = jumeau)
  - **LS-TWSVM** — combinaison des deux (forme close analytique)
- **Stratégie multi-classe** : **One-Against-All (OAA)** — on entraîne un classifieur binaire par classe, puis on arbitre.
- **Ce que l'article apporte** : une **comparaison quantitative** de 3 variantes SVM sur la catégorisation de news, et une réflexion sur le **compromis précision / temps de calcul**.
- 👉 **La théorie (notions de l'article) est détaillée dans la §2 ci-dessous — la lire AVANT le code.**

---

## 2. 🧠 Les notions de l'article (théorie) — à maîtriser AVANT le code

> Cette partie explique **ce que dit l'article** : les concepts, le raisonnement mathématique, la démarche expérimentale et ses résultats. Elle ne parle pas encore de code. Chaque notion est rattachée à son **§ dans l'article** et au **fichier du projet** qui l'implémente (table de correspondance en §2.17).

### 2.1 Le problème : la catégorisation de texte (Text Categorization) — §1

- **Définition de l'article** : « la méthode de catégorisation et/ou de tri d'entités textuelles dans un ensemble fini de catégories sémantiques (classes ou topics) ». Un document peut relever de **plusieurs**, **exactement une**, ou **aucune** catégorie.
- **Pourquoi c'est un problème** : internet déverse une quantité colossale de texte → classer manuellement (spam / non-spam, comptes rendus médicaux, articles scientifiques, polices d'assurance) devient ingérable.
- **Deux familles de méthodes** :
  1. **NLP « classique »** (McCallum & Nigam, 1998) : on utilise la **fréquence/occurrence des mots** comme caractéristiques, avec des modèles probabilistes simples (**Naive Bayes**).
  2. **Apprentissage automatique** : on remplace ces modèles probabilistes manuels par des algorithmes qui **apprennent** (SVM, etc.).
- **Notre cas** : 4 catégories, ~3 300 documents par corpus, apprentissage **supervisé**.

### 2.2 Les trois familles d'apprentissage — §1

| Famille | Principe | Dans notre projet |
|---|---|---|
| **Supervisé** | On apprend sur des données **étiquetées**, puis on teste sur des données brutes | ✅ **C'est notre cas** (labels `earn`, `acq`, … fournis par le corpus) |
| **Non supervisé** | Pas d'étiquettes → le modèle regroupe lui-même (clustering) | ❌ hors périmètre |
| **Semi-supervisé** | Médiateur : beaucoup de données **non** étiquetées + une petite part étiquetée | ❌ hors périmètre (Mentionné car l'article le cite) |

### 2.3 Le SVM : la notion de base — §2

- **Idée centrale** (Cortes & Vapnik, 1995) : trouver un **hyperplan optimal** qui sépare deux classes (+1 / −1).
- **Marge maximale** : le SVM maximise la **marge** (distance entre les deux plans de support parallèles), d'où sa meilleure capacité de **généralisation**.
- **Vocabulaire indispensable** :
  - `w`, `b` : vecteur normal et biais du plan séparateur `x'w + b = 0` (éq. 15).
  - **Vecteurs de support** : les points les plus proches du plan, qui définissent la marge (les seuls qui comptent).
  - **Variables d'écart** `ξ` (slack) : quantifient la violation de la marge ; le paramètre **C** (ou `c`) arbitre entre marge large et erreurs tolérées.
  - **QPP** (problème quadratique de programmation) **convexe** → **optimum global unique**, convergence en temps défini ⇒ le SVM est un « classifieur générique » applicable à de nombreux domaines (article §2).
- **Extension** : le SVM, d'abord proposé pour la classification, a ensuite été étendu à la **régression**.
- **Notion clé pour nous** : *« le SVM résout UN QPP complexe pour produire UN hyperplan à marge maximale »*. Tout le §2 de l'article part de cette phrase pour proposer mieux.

### 2.4 La généalogie des variantes SVM (et la Fig. 1 de l'article) — §1

```
SVM (Cortes & Vapnik 1995)  →  1 QPP complexe,  2 plans PARALLÈLES,  marge maximale
   ├── LSVM  (Lagrangian SVM, Mangasarian & Musicant 2001)
   ├── P-SVM (Proximal SVM, Mangasarian & Wild 2001)
   └── GEPSVM (Generalized Eigenvalue Proximal SVM, 2005)
          └── TWSVM (Jayadeva, Khemchandani & Chandra 2007)  →  2 QPP, 2 plans NON PARALLÈLES
                 └── LS-TWSVM (Kumar & Gopal 2009)            →  2 systèmes linéaires
```

- **Notion de plan « proximal »** : un plan **collant à sa propre classe** (et éloigné de l'autre) — c'est l'inverse du plan à marge maximale du SVM.
- **Notion de « jumeau » (twin)** : TWSVM = **T**win **SVM** → **deux** plans non parallèles, un par classe. C'est le sens de Fig. 1 de l'article (SVM : 2 plans parallèles ; TWSVM : 2 plans en V).
- **Le rôle du noyau** (§2.1) : GEPSVM résout un couple de **problèmes aux valeurs propres généralisées** ; TWSVM s'en inspire mais remplace les valeurs propres par **deux QPP** → plus simple à implémenter.
- **LSI (Latent Semantic Indexing)** : l'article cite cette technique d'**indexation documentaire** (matrice mot × document, pondération par fréquence, réduction de dimension par SVD) qui **capte les relations sémantiques** entre termes, là où le SVM « ne considère pas les relations sémantiques entre les termes » (Joachims, 1998 ; Mitra et al., 2004). ⚠️ **L'article cite le LSI mais ne l'implémente pas** → écart à citer (notre projet non plus).
- **Filiation des auteurs** : Saigal & Khanna (les auteurs de l'article) sont eux-mêmes auteurs de plusieurs variantes de TWSVM (réf. [10] Saigal et al. 2019, [11] Saigal 2017, [13] Khemchandani, Saigal & Chandra 2016, [15] Rastogi & Saigal 2017) → le papier s'inscrit dans leur propre programme de recherche.

### 2.5 TWSVM : les plans jumeaux et la paire de QPP — §2.1 (éq. 2 à 8)

**Notations** : `A` (m₁×n) = matrice des points de la classe **+1** ; `B` (m₂×n) = points de la classe **−1** ; `e₁`, `e₂` = vecteurs de 1 ; `c₁ > 0` = facteur de compromis.

**QPP 1 (TWSVM1, éq. 2)** :
```
min  ½ (Aw₁ + e₁b₁)'(Aw₁ + e₁b₁) + c₁ e₂'ξ₂
s.c. −(Bw₁ + e₂b₁) + ξ₂ ≥ e₂ ,   ξ₂ ≥ 0
```
**Comment le lire (c'est LA notion à expliquer à l'oral)** :
- **1er terme** = somme des **carrés des distances** du plan à **sa propre classe** → le minimiser **rapproche** le plan de ses points (plan *proximal*).
- **2e terme** = pénalité `c₁ × Σξ₂` → minimise les **violations**, c'est-à-dire les **mauvaises classifications** (points de l'autre classe trop proches).
- **Contraintes** : les points de l'**autre** classe doivent être à **distance au moins 1** du plan ; `ξ₂` mesure le manque.
- `c₁` arbitre donc entre **proximité du plan** et **erreurs admises** → l'article insiste : c'est le **compromis** central de TWSVM.

**QPP 2 (TWSVM2, éq. 3)** : symétrique (A ↔ B, c₁ → c₂).

**Passage au dual (notion KKT)** :
- Dual de Wolfe de (TWSVM1) (**éq. 4**) :
  `max e₂'α − ½ α'G(H'H)⁻¹G'α  s.c. 0 ≤ α ≤ c₁`
  avec `H = [A e₁]`, `G = [B e₂]` (et `P = [A e₁]`, `Q = [B e₂]` pour le dual de TWSVM2, **éq. 5**).
- **Solutions** : `u = −(H'H)⁻¹G'α` (**éq. 6**), `v = (Q'Q)⁻¹P'β` (**éq. 7**), avec `u = [w₁; b₁]`, `v = [w₂; b₂]`.
- **Règle de décision (éq. 8)** : `x'w_r + b_r = min_{l=1,2} |x'w_l + b_l| / ‖w_l‖` → **la classe du plan le plus proche** (distance perpendiculaire au plan).

**Notion de complexité (à citer) :** TWSVM est **≈ 4× plus rapide** que le SVM classique, car il remplace un QPP de taille `m` par **deux QPP de taille ≈ m/2** : `(m³) / (2 × (m/2)³) = 4`. C'est l'argument central de l'article : **plus de QPP, mais chacun plus petit**.

### 2.6 LS-SVM : la version « moindres carrés » — §2.2 (éq. 15 à 18)

- **Idée (Suykens & Vandewalle, 1999)** : le LS-SVM remplace les **contraintes d'inégalité** du SVM par des **contraintes d'égalité**, et la perte « hinge » par la **norme L2 des erreurs** (c'est le sens de *Least Squares*).
- **Problème (éq. 16)** : `min ½w'w + (c/2)‖ξ‖²  s.c.  Y[w'X + b] = e − ξ`
  - `X` (m×n) = données, `Y ∈ {+1,−1}^m` = labels, `ξ` = écarts, `c` = pénalité.
- **Conséquence revendiquée par l'article** : la solution s'obtient par **un système d'équations linéaires** au lieu d'un QPP → **meilleure capacité de généralisation** et **coût computationnel plus faible** que le SVM traditionnel.
- **Système KKT (éq. 17)** : un système **bloc 4×4** `[[I, 0, −Z'], [0, 0, −Y'], [ZY, I, 0]] · [w; b; ξ; α] = [0; 0; e; 0]` (variables `w`, `b`, `ξ`, `α`).
- **Après substitution de ξ (éq. 18)** : `[[−Y'; Y], [ZZ' + c⁻¹I]] · [b; α] = [0; e]` et `w = Z'α` avec `Z = [X'Y₁; … ; X'Y_N]`.
- **Dans notre code** : on résout la **forme primale** équivalente `(X'X + I/c)w + X'e b = X'y` ; le test `test_lssvm_dual_equals_primal` prouve l'**équivalence des deux formes**.

### 2.7 LS-TWSVM : le mélange des deux — §2.3 (éq. 19 à 23)

- **Principe (Kumar & Gopal, 2009)** : appliquer l'idée « moindres carrés » (contraintes d'égalité) au TWSVM → les **deux QPP deviennent deux systèmes d'équations linéaires**.
  - éq. 19/20 : `min ½‖Aw₁+e₁b₁‖² + (c₁/2)‖ξ₂‖²  s.c. −(Bw₁+e₂b₁) + ξ₂ = e₂` (et symétrique).
  - éq. 21 : après substitution de ξ → `min ½‖Aw₁+e₁b₁‖² + (c₁/2)‖Bw₁+e₂b₁+e₂‖²`.
  - éq. **22** : `[w₁; b₁] = −(G'G + (1/c₁)H'H)⁻¹ G'e₂` → **forme close analytique**.
  - éq. **23** : `[w₂; b₂] = (H'H + (1/c₂)G'G)⁻¹ H'e₁`.
- **Formulation primitive** (contrairement au TWSVM) → pas de QPP, pas d'itératif → **le plus rapide des trois**.
- **Règle de décision** : comme TWSVM, **distance minimale** au plan le plus proche.
- **Phrase de l'article à retenir** : « LS-TWSVM **incorpore les positifs de LS-SVM et de TWSVM** ».

### 2.8 Le noyau (kernel trick) : de la droite à la surface — §2.1 (éq. 9 à 14)

- **Notion** : pour traiter des données **non linéairement séparables**, on remplace le produit scalaire `x'x'` par un **noyau** `K(x, x')` → le plan devient une **surface** dans l'espace d'origine.
- **Surfaces (éq. 9, 10)** : `K(x', C_T)u₁ + b₁ = 0` et `K(x', C_T)u₂ + b₂ = 0`, avec `C_T = [A B]'` (tous les points d'entraînement) et `u₁ = [w₁; b₁]`, `u₂ = [w₂; b₂]`.
- **QPP primaux non linéaires (éq. 11, 12)** et **duals (éq. 13, 14)** avec `S = [K(A,C_T) e₁]`, `R = [K(B,C_T) e₂]`, `L = [K(A,C_T) e₁]`, `N = [K(B,C_T) e₂]`.
- **Dans notre code** : `kernel="linear"` (défaut) ou `kernel="rbf"` → `K(x,y) = exp(−γ‖x−y‖²)` via `sklearn.metrics.pairwise.rbf_kernel`. Le test 4 vérifie que le RBF fonctionne (blobs non linéairement séparables).

### 2.9 Primal, dual, KKT : les notions qui reviennent partout — §2

| Notion | Définition | Où ça sert dans l'article |
|---|---|---|
| **Problème primal** | On optimise directement les variables du modèle (`w`, `b`) | LS-SVM (éq. 16), LS-TWSVM (éq. 19-21) → **systèmes linéaires** |
| **Problème dual** | On optimise les **multiplicateurs de Lagrange** `α` | TWSVM (éq. 4-5) → **QP à bornes** `0 ≤ α ≤ c₁` |
| **KKT** | Conditions **nécessaires et suffisantes** d'optimalité d'un problème contraint (Mangasarian, 1993) | Base de tous les duals ; impose aussi `α_i ≥ 0` et la **complémentarité** |
| **Complémentarité** | `α_i × (violation_i) = 0` → si `α_i > 0`, le point i touche la marge | Définit les **vecteurs de support** |
| **Dual de Wolfe** | Forme duale *exploitable* (dérivée des KKT) | Éq. 4, 5, 13, 14 |

> **Phrase à dire** : « Le TWSVM est *formulé* en primale mais *résolu* en dual (via les KKT) ; les versions « moindres carrés » (LS-SVM, LS-TWSVM) suppriment les QPP et se résolvent directement en primale, par un système linéaire. »

### 2.10 Les notions du prétraitement (la Fig. 2 de l'article) — §3

| Notion | Définition dans l'article | Exemple / commentaire |
|---|---|---|
| **Tokenisation** (§3.2.1) | Transformer le texte en **liste de tokens** ; chaque mot est une entité unique | `["the", "market", "rose"]` |
| **Stemming** (§3.2.1) | « *storing the derived words in their base or root form only* » : ne garder que la **racine** | `stocks→stock`, `says→say` → réduit la complexité du document |
| **Stop words** (§3.2.1) | Mots **sans pertinence** pour la classification (`in`, `the`, `a`, `is`) qui ne font qu'augmenter le volume de tokens | L'article annonce « **~2000** » mots → **chiffre invérifiable** (aucune liste standard ne l'atteint) |
| **Document Frequency (DF)** (§3.2.2) | Nombre de **documents** contenant le terme `t` | — |
| **MinDF** (§3.2.2) | Seuil sur la DF : `MinDF=1` (défaut) supprime les termes présents dans **un seul** document ; `MinDF=5` supprime ceux présents dans **≤ 5 documents** | Termes jugés **insignifiants** → ici `min_df=2` |
| **TF — Term Frequency** (§3.2.3, **éq. 24**) | `TF(t,D) = nb d'occurrences de t dans D / nb total de termes de D` | Normalise la **longueur** du document (sinon un long texte aurait toujours plus de comptes). *Plus le TF est élevé, plus le terme est pertinent* |
| **DF / IDF** (§3.3, **éq. 25**) | `IDF(t,D) = log(|D| / DF(t,D))` | **Notion clé** : un terme **commun** a un pouvoir discriminant **nul** (exemple de l'article : « *India* » apparaît partout dans un corpus indien → inutile pour classer) ; un terme **rare** est très informatif |
| **TF-IDF** (§3.3, **éq. 25**) | `W(t,d) = TF(t,d) × log(|D| / DF(t,D))` | Le **poids** du terme. Le produit « term frequency × inverse document frequency » → **vecteur représentatif** par document |
| **Seuil** (§3.2.3) | « *below which all the tokens are considered insignificant* » | justification de MinDF et de l'hyperparamètre MinDF |

> **À dire** : « TF mesure la **force** d'un mot dans un document, IDF mesure sa **rareté** dans le corpus ; le produit donne un mot d'autant plus **discriminant** qu'il est fréquent dans le document et rare ailleurs. »

### 2.11 Multi-classe : OAA, OAO, DAGSVM (le §4 de l'article) — §4

- **Problème** : les 3 classifieurs sont **binaires** (+1 / −1) → il faut une stratégie pour K = 4 classes.

| Stratégie | Principe | Nb de classifieurs | Avantage / Inconvénient (selon l'article) |
|---|---|---|---|
| **OAA** (One-Against-All) ✅ *retenu* | Chaque classifieur oppose **une classe à toutes les autres** | **K** | Rapide (K comparaisons par document), mais **biaisé** car le rapport des effectifs entre classes est très déséquilibré |
| **OAO** (One-Against-One) | Chaque classifieur oppose **une paire** de classes | K(K−1)/2 = **6** | Plus de modèles → **complexité de calcul ↑** |
| **DAGSVM** | Entraînement = OAO ; **test** via un graphe orienté acyclique (K(K−1)/2 nœuds internes, K feuilles) | idem OAO | Hiérarchie de décision |

- **Algorithme 1 (LS-SVM, OAA)** : construire K modèles LS-SVM (classe `i` = positifs, les autres = négatifs), puis **Algorithme 1 étape 3** :
  `classe de x_test = argmax_{i=1..K} (w_i'x + b_i)` (**éq. 28**) → **le score le plus grand gagne**.
- **Algorithme 2 (TWSVM / LS-TWSVM, OAA)** : pour chaque classe `i`, on prend `A` = classe `i` et `B` = les (K−1) autres ; on obtient **2×K plans non parallèles** au total ; le **déséquilibre** entre classes est compensé en choisissant un **pénaliseur `c₁` adapté à chaque classe** ; puis **Algorithme 2 étape 3** : classification par **distance minimale** aux plans.
- **Dans notre implémentation** : en OAA, **un seul des deux QPP par classe suffit** (celui de la classe positive) → d'où la boucle `for k in self.classes_` qui produit **K plans** au total.

### 2.12 Les métriques d'évaluation — §5 (éq. 27 à 30)

- **TP / FP / FN / TN** : vrais positifs, faux positifs, faux négatifs, vrais négatifs.
- **Accuracy (éq. 27)** : `(TP + TN) / (TP + FP + TN + FN)` → proportion de bonnes prédictions ; l'article la reporte comme **moyenne sur les 5 plis**.
- **Précision (éq. 29)** : `TP / (TP + FP)` → parmi les prédits positifs, combien sont justes.
- **Rappel (éq. 30)** : `TP / (TP + FN)` → parmi les vrais positifs, combien ont été trouvés.
- **F1-score (éq. 28)** : `2 × Précision × Rappel / (Précision + Rappel)` → **moyenne harmonique** : elle **pénalise** le cas « précision élevée, rappel faible ». L'article l'utilise « *pour comparer statistiquement* » les 3 classifieurs (Tab. 4 et 8).
- **Matrice de confusion** : diagonale = bonnes prédictions, hors diagonale = erreurs. L'article note que pour LS-SVM/Reuters les **hors-diagonale = 13,33 %** → la classe **`grain`** est mal classée ; TWSVM et LS-TWSVM corrigent cela.

### 2.13 Les jeux de données : ce que sont Reuters-21578 et 20 Newsgroups — §5.1

**Reuters-21578 (§5.1.1)**
- **21 578** articles du *Reuters Newswire* de **1987**, assemblés et indexés par Reuters Ltd et le groupe Carnegie ; mis à disposition en **1990** par **David D. Lewis** (Information Retrieval Laboratory) pour la recherche.
- Fichiers nommés `reut2-*.sgm` (`*` de `000` à `021`), format proche du **XML** ; chaque entrée est dans un tag `Reuters` ; structure : attributs **Topics, Places, Companies, Title, Organizations, Body**.
- Sur les **135 catégories potentielles**, seules **90** ont au moins un document d'entraînement **et** un document de test.
- L'article ne garde que les **4 topics les plus populaires** : `earn` (earning), `acq` (corporate acquisitions), `money-fx` (money market), `grain`.
- Règle de sélection : **document à classe unique** (« *only those documents that have unique class* ») + chaque classe doit avoir ≥ 1 doc en train et ≥ 1 en test.

**20 Newsgroups (§5.1.2)**
- Corpus collecté par **Lang** : ≈ **20 000 articles** d'**Usenet** répartis **également** sur **20 groupes** ; chaque répertoire = une catégorie ; chaque fichier = une entrée.
- Les **métadonnées** en début de fichier (lignes d'en-tête) **ne sont pas** utilisées pour l'entraînement → seul le corps est extrait.
- **Pas de découpage train/test standard** (contrairement à Reuters).
- Vocabulaire **large**, mots « qui ont davantage de sens ».
- 4 groupes retenus : `alt.atheism`, `talk.religion.misc`, `comp.graphics`, `sci.space`.

### 2.14 Le protocole expérimental de l'article et ses résultats — §5

- **Environnement** : **MATLAB 8.0** sous Windows, CPU **3,40 GHz**, **8 Go** de RAM.
- **Protocole** : **validation croisée à 5 plis** + **approche OAA** ; l'**accuracy** reportée est la **moyenne sur les 5 plis**.
- **Résultats publiés** (à connaître pour la comparaison) :

| Jeu | LS-SVM | TWSVM | LS-TWSVM |
|---|---|---|---|
| **Reuters** — accuracy (Fig. 4) | 86,67 % | 96,72 % | **98,21 %** |
| **Reuters** — F1 moyen (Tab. 4) | 0,7516 | 0,9653 | **0,9843** |
| **20 Newsgroups** — accuracy (Fig. 5) | 83,33 % | 90,10 % | **92,96 %** |
| **20 Newsgroups** — F1 moyen (Tab. 8) | 0,7986 | 0,8824 | **0,9191** |
| **Temps d'entraînement (s)** (Tab. 9, Reuters) | 46,89 | **3212,34** | **22,30** |
| **Temps d'entraînement (s)** (Tab. 9, 20 NG) | 20,92 | **1216,85** | **12,36** |

- **Temps** : la Fig. 6 est en **échelle logarithmique** (l'écart entre LS-SVM et TWSVM est de ~2 ordres de grandeur).
- 🔍 **Recalcul depuis les matrices de confusion publiées** (Tab. 1-3 et 5-7) : on obtient des accuracies **très proches mais pas identiques** à celles des Fig. 4-5 (ex. 20 NG / LS-TWSVM : **93,25 %** recalculé depuis la Tab. 7 vs **92,96 %** annoncé en Fig. 5 ; Reuters / TWSVM : 96,87 % vs 96,72 %). Explication plausible : les figures donnent la **moyenne des 5 plis**, les matrices de confusion sont **cumulées** sur les 5 plis.
- **Argument de l'article (§5.4)** : LS-TWSVM est plus rapide car il résout **deux systèmes linéaires d'environ la moitié de la taille** du problème LS-SVM, et il **évite les QPP** que TWSVM doit résoudre.
- ⚠️ **Incohérence interne à signaler** : dans le texte du §5.3, l'article écrit « *LS-SVM outperforms the other two classifiers by achieving an accuracy of 92.96 %* », alors que **92,96 % est la valeur de LS-TWSVM** (Fig. 5) et que LS-SVM vaut 83,33 %. → le **texte** de l'article se contredit lui-même ; c'est un excellent point de discussion critique.

### 2.15 Les conclusions et perspectives de l'article — §6

- **Conclusion** : « LS-TWSVM outperforms the other two variants of SVM » — meilleure **capacité de généralisation** **et** **vitesse** (entraînement + test).
- **Pourquoi** : les versions « moindres carrés » résolvent des **systèmes d'équations linéaires** au lieu de **QPP**.
- **Perspectives proposées par l'article** : appliquer d'autres approches SVM multi-catégories, développer et expérimenter de **nouveaux classifieurs SVM** pour la catégorisation de texte.
- **Ce que l'article ne fait pas** (et que notre projet fait) : validation croisée **stratifiée**, réajustement du TF-IDF **par pli** (anti-fuite), **baselines** concurrentes, **balayage d'hyperparamètres**, **tests numériques** contre les équations, **application interactive**.

### 2.16 Glossaire des notations de l'article

| Symbole | Signification |
|---|---|
| `m`, `n` | nombre d'exemples d'entraînement, dimension des caractéristiques (`X` est m×n) |
| `K` | nombre de classes |
| `e`, `e₁`, `e₂` | vecteurs de 1 (de dimension appropriée) |
| `w`, `b` | vecteur normal et biais du plan ; `u = [w; b]`, `v = [w₂; b₂]` (vecteurs augmentés) |
| `ξ` (ξ₁, ξ₂) | variables d'écart (« slack »), mesure de violation des contraintes |
| `α`, `β` | multiplicateurs de Lagrange (variables duales) |
| `A`, `B` | matrices des points de la classe +1 et de la classe −1 |
| `H = [A e₁]`, `G = [B e₂]` | matrices augmentées utilisées dans le dual TWSVM et LS-TWSVM |
| `P = [A e₁]`, `Q = [B e₂]` | idem pour le second QPP |
| `S = [K(A,C_T) e₁]`, `R = [K(B,C_T) e₂]`, `L`, `N` | matrices augmentées dans les versions à noyau (éq. 13-14) |
| `C_T` | transposée de la matrice des points d'entraînement, utilisée par le noyau |
| `c`, `c₁`, `c₂` | paramètres de pénalité (compromis erreur / marge ou / proximité) |
| `Z`, `Y` | `Z = [X'Y₁; …]`, `Y = [Y₁; …]` (labels ±1) dans le système du LS-SVM |
| `TF`, `DF`, `IDF` | fréquence d'un terme, fréquence documentaire, fréquence documentaire inverse |
| `MinDF` | seuil minimal de fréquence documentaire pour garder un terme |
| `K(·,·)` | fonction noyau (`linear` ou `rbf`) |

### 2.17 Table de correspondance : **notion de l'article → code du projet**

| Notion | § de l'article | Implémentation | Emplacement |
|---|---|---|---|
| Tokenisation / stemming / stop words | §3.2.1 | `tokenize`, `_stem`, `STOP_WORDS` | `preprocessing.py:13-42` |
| MinDF | §3.2.2 | `CountVectorizer(min_df=…)` | `preprocessing.py:65` |
| TF (éq. 24) | §3.2.3 | normalisation L1 par la longueur du doc | `preprocessing.py:72-74` |
| IDF & TF-IDF (éq. 25) | §3.3 | `ArticleTfidf.fit/transform` | `preprocessing.py:64-75` |
| TWSVM : QPP (éq. 2-3) + dual (éq. 4) + u (éq. 6) | §2.1 | `TWSVM._solve`, `_box_qp` | `models.py:156-174`, `models.py:67-77` |
| Règle de décision TWSVM (éq. 8) | §2.1 | `_Twin.predict` (argmin des distances) | `models.py:127-133` |
| LS-SVM (éq. 16-18) | §2.2 | `LSSVM._solve` (forme primale) | `models.py:104-124` |
| LS-TWSVM (éq. 19-23) | §2.3 | `LSTWSVM._solve` (forme close éq. 22) | `models.py:136-153` |
| Noyau (éq. 9-14) | §2.1 | `_OAA._features_fit/_features` (`rbf_kernel`) | `models.py:80-101` |
| OAA — Algorithme 1 (éq. 28) | §4 | `LSSVM.predict` (argmax des scores) | `models.py:123-124` |
| OAA — Algorithme 2 | §4 | boucle `for k in self.classes_` | `models.py:145-153`, `models.py:166-174` |
| Accuracy / F1 (éq. 27-28) | §5 | `accuracy_score`, `precision_recall_fscore_support` | `experiments.py:8`, `experiments.py:65-67` |
| 5-fold CV | §5 | `StratifiedKFold(n_splits=5)` | `experiments.py:51` |
| Reuters / 20 NG | §5.1 | `load_reuters`, `load_20ng` | `data.py:27-46` |

---

## 3. Les jeux de données (`data.py`)

Deux corpus classiques en NLP, **4 classes chacun** :

| Corpus | Classes retenues | Nb documents (mesuré) |
|---|---|---|
| **Reuters-21578** | `earn`, `acq`, `money-fx`, `grain` | **3 292** (acq 1000, earn 1000, money-fx 714, grain 578) |
| **20 Newsgroups** | `alt.atheism`, `talk.religion.misc`, `comp.graphics`, `sci.space` | **3 387** (graphics 973, space 987, atheism 799, religion 628) |

**Points importants à dire :**
- Reuters : on ne garde que les documents appartenant à **exactement une** des 4 classes (filtre du §5.1.1 de l'article).
- 20 Newsgroups : `remove=("headers","footers","quotes")` → on retire en-têtes/quotes pour éviter la **fuite d'information** (le nom du groupe révélerait la classe).
- Paramètre `max_per_class=1000` : sous-échantillonnage avec graine fixe → **reproductibilité**.

### Code clé — `data.py`

**Chargement Reuters avec le filtre « exactement une classe »** (éq. §5.1.1) :
```python
# data.py:34-46
def load_reuters(classes, max_per_class=0, seed=0):
    import nltk
    nltk.download("reuters", quiet=True)
    from nltk.corpus import reuters
    docs, y = [], []
    for fid in reuters.fileids():
        hit = [c for c in reuters.categories(fid) if c in classes]
        if len(hit) == 1:                      # <-- exactement UNE classe
            docs.append(reuters.raw(fid))
            y.append(hit[0])
    return _subsample(docs, np.array(y), max_per_class, seed)
```

**20 Newsgroups sans fuite d'information** :
```python
# data.py:27-31
def load_20ng(classes, max_per_class=0, seed=0):
    from sklearn.datasets import fetch_20newsgroups
    d = fetch_20newsgroups(subset="all", categories=list(classes),
                           remove=("headers", "footers", "quotes"))  # <-- anti-leakage
    y = np.array([d.target_names[i] for i in d.target])
    return _subsample(list(d.data), y, max_per_class, seed)
```

**Sous-échantillonnage reproductible (graine fixe)** :
```python
# data.py:15-24
def _subsample(docs, y, max_per_class, seed):
    rng = np.random.RandomState(seed)           # <-- graine = reproductibilité
    keep = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if max_per_class and len(idx) > max_per_class:
            idx = rng.choice(idx, max_per_class, replace=False)
        keep.extend(idx)
    keep = np.sort(np.array(keep))
    return [docs[i] for i in keep], y[keep]
```

---

## 4. Le pipeline NLP (`preprocessing.py`) — 4 étapes

C'est le cœur du traitement du texte, correspondant au **§3 de l'article** :

### Étape 1 — Tokenisation (§3.2.1)
```python
_TOKEN = re.compile(r"[a-z]{2,}")  # mots alphabétiques ≥ 2 lettres
tokenize(text) → text.lower() + regex
```
→ Passage en minuscules, ponctuation/chiffres supprimés.

### Étape 2 — Stemming (Porter Stemmer, NLTK)
```
china → china, daily → daili, says → say, stocks → stock
```
→ Réduction des mots à leur **racine** pour regrouper les formes fléchies.

### Étape 3 — Suppression des stop words
- **Union** des listes NLTK + scikit-learn = **397 mots** (the, is, at…).
- Les mots vides sont détectés sur le mot **d'origine** avant stemming.

### Étape 4 — Vectorisation TF-IDF (éq. 24 & 25)
Implémentation **maison** (pas le `TfidfVectorizer` standard) :
```
TF(t,d) = occurrences de t / nb de termes du document   (éq. 24)
IDF(t)  = ln( |D| / DF(t) )                              (éq. 25)
poids   = TF × IDF
```
- **MinDF = 2** : mots présents dans ≥ 2 documents (§3.2.2)
- **max_features = 2000** : vocabulaire plafonné
- Normalisation **L1**, log **népérien** → conforme à l'article
- **Mesuré** : matrice `3292 × 2000`, seulement **1,94 % de valeurs non nulles** → matrice **très creuse**

### Code clé — `preprocessing.py`

**Tokenisation + stop words (union NLTK ∪ sklearn)** :
```python
# preprocessing.py:13-23
_TOKEN = re.compile(r"[a-z]{2,}")
_stemmer = PorterStemmer()
# Union des deux listes : l'article cite « ~2000 stop words », chiffre qu'aucune
# liste standard n'atteint → on prend l'union NLTK + scikit-learn = 397 mots.
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) | frozenset(_nltk_stopwords.words("english"))
```

**Pipeline complet (3 étapes visibles pour l'UI)** :
```python
# preprocessing.py:36-42
def preprocess_steps(text, stop_words=STOP_WORDS):
    tokens = tokenize(text)                                  # 1. tokenisation
    stems  = [_stem(t) for t in tokens]                      # 2. stemming Porter
    kept   = [s for s, t in zip(stems, tokens)
              if t not in stop_words]                        # 3. stop words sur le MOT ORIGINE
    return {"tokens": tokens, "stems": stems, "sans_stop": kept}
```

**TF-IDF maison (éq. 24 & 25) — le plus important à montrer** :
```python
# preprocessing.py:53-79
class ArticleTfidf(BaseEstimator, TransformerMixin):
    """TF(t,d) = occurrences / nb de termes   (éq. 24)
       IDF(t)  = log(|D| / DF(t))             (éq. 25, log népérien)
       poids   = TF x IDF ;  MinDF = seuil §3.2.2"""

    def __init__(self, min_df=2, max_features=2000):
        self.min_df, self.max_features = min_df, max_features

    def fit(self, docs, y=None):
        self.cv_ = CountVectorizer(analyzer=str.split,
                                   min_df=self.min_df,          # MinDF (§3.2.2)
                                   max_features=self.max_features)
        counts = self.cv_.fit_transform(docs)
        self.df_  = np.asarray((counts > 0).sum(axis=0)).ravel()
        self.idf_ = np.log(counts.shape[0] / self.df_)          # éq. 25
        return self

    def transform(self, docs):
        counts = self.cv_.transform(docs).astype(float)
        length = np.maximum(np.asarray(counts.sum(axis=1)).ravel(), 1.0)
        # normalisation L1 (TF = occurrences / longueur du document), éq. 24
        X = (sp.diags(1.0 / length) @ counts @ sp.diags(self.idf_)).tocsr()
        return X
```

---

## 5. Les 3 modèles SVM (`models.py`)

Convention : pour chaque classe `k`, on apprend un vecteur `u_k = [w_k ; b_k]`.

| Modèle | Équations | Résolution | Règle de décision OAA |
|---|---|---|---|
| **LS-SVM** | éq. 16–18 | Forme **primale** : `(X'X + I/c)w + X'e b = X'y` — testé équivalent au dual | `predict = argmax_k (w_k·x + b_k)` (score max) |
| **TWSVM** | éq. 2, 4, 6 | **Dual** QP à bornes `0 ≤ a ≤ c` résolu par **L-BFGS-B** (SciPy) | `predict = argmin_k |w_k·x+b_k| / ‖w_k‖` (distance min) |
| **LS-TWSVM** | éq. 19–23 | Forme close `u = −(G'G + H'H/c)⁻¹G'e` par **Cholesky** | argmin des distances |

**Détails techniques à souligner :**
- **Noyau RBF disponible** (éq. 9–14) : remplace `x` par `K(x,C)` via `rbf_kernel`.
- **Gestion de la singularité** (`_invert`) : si Cholesky échoue (matrice singulière du TF-IDF) → **pseudo-inverse de Moore-Penrose** automatique. L'article prenait `(H'H)⁻¹` directement en MATLAB → échouerait ici.
- Le QP du TWSVM est résolu par **L-BFGS-B** au lieu du `quadprog` MATLAB → **temps non comparables** aux 3212 s publiés.

### Code clé — `models.py`

#### 5.1 La classe abstraite OAA (One-Against-All) — LE CŒUR DE L'ARCHITECTURE

```python
# models.py:80-101
class _OAA(BaseEstimator, ClassifierMixin):
    """Base commune : 1 plan u_k = [w_k ; b_k] appris PAR CLASSE (§4 OAA)."""

    def _features_fit(self, X):                  # noyau RBF (éq. 9-14)
        X = _sparse(X)
        if self.kernel == "rbf":
            self.centers_ = X
            return rbf_kernel(X, X, gamma=self.gamma)
        return X

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        U = self._solve(_aug(self._features_fit(X)), y)   # 1 U[k] par classe
        self.W_, self.b_ = U[:, :-1], U[:, -1]            # w_k et b_k
        self.norms_ = np.maximum(np.linalg.norm(self.W_, axis=1), 1e-12)
        return self

    def _raw(self, X):
        return np.asarray(self._features(X) @ self.W_.T) + self.b_  # f_k(x)
```

**Arbre d'héritage OAA :**
```
_OAA (fit → 1 plan par classe, arbitrage OAA)
 ├── LSSVM      → prédiction = argmax_k (w_k·x + b_k)         [algorithme 1]
 └── _Twin
      ├── TWSVM     → prédiction = argmin_k |w_k·x+b_k|/‖w_k‖  [équation 8]
      └── LSTWSVM   → idem
```

#### 5.2 LS-SVM (éq. 16–18) — forme primale

```python
# models.py:104-124
class LSSVM(_OAA):
    """min 1/2||w||² + c/2||ξ||²  sous y_i(w.x_i+b) = 1-ξ_i  (éq. 16-17)
       Résolu en forme PRIMALE : (X'X + I/c)w + X'e b = X'y  (éq. 18)"""

    def __init__(self, c=1.0, kernel="linear", gamma=1.0):
        self.c, self.kernel, self.gamma = c, kernel, gamma

    def _solve(self, Z, y):
        S, s_all = _gram(Z), _colsum(Z)             # S = Z'Z, s_all = Z'e
        reg = np.eye(S.shape[0]) / self.c            # I/c (régularisation)
        reg[-1, -1] = 0.0                            # pas de régularisation sur b
        # 1 colonne PAR CLASSE = OAA vectorisé
        R = np.column_stack([2 * _colsum(Z[y == k]) - s_all for k in self.classes_])
        return np.linalg.solve(S + reg, R).T         # résolution linéaire directe

    def decision_function(self, X):
        return self._raw(X)                          # scores f_k(x)

    def predict(self, X):
        return self.classes_[np.argmax(self._raw(X), axis=1)]   # argmax (alg. 1)
```

#### 5.3 TWSVM (éq. 2, 4, 6) — résolution du dual QP

```python
# models.py:156-174
class TWSVM(_Twin):
    """Dual : max e'a - ½ a'G(H'H)⁻¹G'a  sous 0 ≤ a ≤ c1   (éq. 4)
       puis u = -(H'H)⁻¹G'a                                 (éq. 6)
       En OAA, un seul des 2 QPP par classe suffit (algorithme 2)."""

    def _solve(self, Z, y):
        U = []
        for k in self.classes_:                       # BOUCLE OAA
            mask = y == k
            H, G = Z[mask], Z[~mask]                  # H = classe k, G = le reste
            solve_H = _invert(H, self.eps)            # (H'H)⁻¹ par Cholesky/pinv
            alpha = _box_qp(lambda a: G @ solve_H(G.T @ a),
                            G.shape[0], self.c1)      # QP à bornes (éq. 4)
            U.append(-solve_H(G.T @ alpha))           # u = -(H'H)⁻¹G'a (éq. 6)
        return np.array(U)
```

**Le solveur QP à bornes (L-BFGS-B au lieu de quadprog MATLAB)** :
```python
# models.py:67-77
def _box_qp(matvec, m, c, max_iter=500, tol=1e-6):
    """max e'a - ½ a'Qa sous 0 ≤ a ≤ c  (dual TWSVM, éq. 4).
       Q n'est jamais formée : seul le produit Qa est demandé (économie mémoire)."""
    def fg(a):
        qa = matvec(a)
        return 0.5 * a @ qa - a.sum(), qa - 1.0       # valeur + gradient
    res = minimize(fg, np.zeros(m), jac=True, method="L-BFGS-B",
                   bounds=[(0.0, c)] * m, options={"maxiter": max_iter, "gtol": tol})
    return res.x
```

#### 5.4 LS-TWSVM (éq. 19–23) — forme close analytique

```python
# models.py:136-153
class LSTWSVM(_Twin):
    """u = -(G'G + (1/c1)H'H)⁻¹G'e2   (éq. 22), H = [A e1] (classe k), G = [B e2] (reste)
       G'G se déduit de la Gram globale : GtG = S - HtH (économie de calcul)"""

    def _solve(self, Z, y):
        S, s_all = _gram(Z), _colsum(Z)
        U = []
        for k in self.classes_:                       # BOUCLE OAA
            Zk = Z[y == k]
            HtH, sk = _gram(Zk), _colsum(Zk)
            M = (S - HtH) + HtH / self.c1 + self.eps * np.eye(S.shape[0])
            U.append(-_spd_solve(M, s_all - sk))      # Cholesky ou pseudo-inverse
        return np.array(U)
```

#### 5.5 Gestion de la singularité — `_invert` (point de discussion clé)

```python
# models.py:42-55
def _invert(G, eps):
    """L'article prend (H'H)⁻¹ directement dans MATLAB → ÉCHOUE sur TF-IDF singulier.
       Ici : Cholesky si définie positive, sinon pseudo-inverse de Moore-Penrose
       (qui coïncide avec l'inverse si la matrice est régulière)."""
    M = _gram(G)
    if eps:
        M = M + eps * np.eye(M.shape[0])              # régularisation optionnelle
    try:
        cf = cho_factor(M)                            # décomposition de Cholesky
        return lambda B: cho_solve(cf, B)
    except np.linalg.LinAlgError:                     # matrice singulière (TF-IDF)
        inv = np.linalg.pinv(M)                       # pseudo-inverse Moore-Penrose
        return lambda B: inv @ B
```

#### 5.6 Règles de décision OAA (les 2 algorithmes)

```python
# models.py:123-133
# LS-SVM — Algorithme 1 : score le plus grand gagne
def predict(self, X):
    return self.classes_[np.argmax(self._raw(X), axis=1)]

# TWSVM & LS-TWSVM — Algorithme 2 / éq. 8 : distance la plus petite gagne
def predict(self, X):
    return self.classes_[np.argmin(self.decision_function(X), axis=1)]
    # decision_function = |w_k.x + b_k| / ||w_k||   (distance au plan)
```

---

## 6. Protocole d'évaluation (`experiments.py`)

- **Validation croisée `StratifiedKFold` à 5 plis** (stratifiée = même proportion de classes par pli).
- 🔑 **Point capital** : le **TF-IDF est réajusté sur chaque pli d'entraînement** → pas de fuite de données (data leakage). Bonne pratique à citer !
- **Métriques** : accuracy, précision/rappel/F1 **macro**, temps d'entraînement/test, matrice de confusion cumulée, rapport par classe.
- **Baselines** de comparaison : `LinearSVC`, `LogisticRegression`, `ComplementNB`.
- **Balayage d'hyperparamètres** (`sweep_param`) : courbes accuracy/F1/temps selon `c`, `c1`, `eps`.

### Code clé — `experiments.py`

**Validation croisée sans fuite de données (LE code à montrer)** :
```python
# experiments.py:45-77
def cross_validate(docs, y, models, n_splits=5, tfidf_params=None, seed=0, progress=None):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (tr, te) in enumerate(skf.split(docs, y)):
        # >>> TF-IDF réajusté UNIQUEMENT sur le pli d'entraînement (anti-leakage)
        tf = ArticleTfidf(**tfidf_params)
        Xtr = tf.fit_transform([docs[i] for i in tr])    # fit sur TRAIN
        Xte = tf.transform([docs[i] for i in te])        # transform sur TEST
        for name, est in models.items():
            m = clone(est)                               # clone = fresh à chaque pli
            t0 = perf_counter()
            m.fit(Xtr, y[tr])
            t1 = perf_counter()
            yp = m.predict(Xte)
            t2 = perf_counter()
            p, r, f, _ = precision_recall_fscore_support(y[te], yp,
                             average="macro", zero_division=0)
            rows.append({... "accuracy": accuracy_score(y[te], yp), "F1": f, ...})
            conf[name] += confusion_matrix(y[te], yp, labels=classes)
```

**Instanciation des modèles (3 nôtres + 3 baselines)** :
```python
# experiments.py:32-42
def make_models(c_lssvm=1.0, c1_twsvm=1.0, c1_lstwsvm=1.0, eps=0.0,
                kernel="linear", gamma=1.0, names=None):
    all_models = {
        "LS-SVM":  LSSVM(c=c_lssvm, **kw),           # notre modèle
        "TWSVM":   TWSVM(c1=c1_twsvm, eps=eps, **kw),
        "LS-TWSVM": LSTWSVM(c1=c1_lstwsvm, eps=eps, **kw),
        "LinearSVC": LinearSVC(C=1.0),               # baseline sklearn
        "Régression logistique": LogisticRegression(C=10.0, max_iter=1000),
        "Naive Bayes": ComplementNB(),
    }
```

**Valeurs publiées de l'article (comparaison intégrée)** :
```python
# experiments.py:20-29
ARTICLE = {
    "Reuters-21578": {
        "accuracy": {"LS-SVM": 0.8667, "TWSVM": 0.9672, "LS-TWSVM": 0.9821},
        "f1":       {"LS-SVM": 0.7516, "TWSVM": 0.9653, "LS-TWSVM": 0.9843},
        "temps":    {"LS-SVM": 46.89,  "TWSVM": 3212.34, "LS-TWSVM": 22.30}},
    ...
}
```

---

## 7. 📈 Résultats chiffrés (à retenir absolument)

### Reuters-21578 (3 292 docs, CV 5 plis, noyau linéaire, c=1)

| Modèle | Accuracy | F1 | Temps |
|---|---|---|---|
| **LS-SVM** | **97,96 % ± 0,5** | 0,9815 | 0,25 s |
| TWSVM | 89,79 % ± 1,8 | 0,8961 | 18,8 s |
| LS-TWSVM | 44,04 % ± 26 | 0,3585 | 1,1 s |
| LinearSVC (baseline) | 98,24 % | 0,9839 | 0,06 s |
| Naive Bayes (baseline) | 96,81 % | 0,9702 | 0,004 s |

### 20 Newsgroups (3 387 docs)

| Modèle | Accuracy | F1 |
|---|---|---|
| **LS-SVM** | **78,18 % ± 0,8** | 0,7598 |
| TWSVM | 58,55 % ± 10 | 0,5639 |
| LS-TWSVM | 44,55 % ± 9 | 0,4046 |
| LinearSVC | 78,54 % | 0,7647 |

**Interprétation des matrices de confusion :**
- **Reuters / LS-SVM** : confusion faible partout ; légère confusion `money-fx ↔ acq` (22+15 erreurs). Toutes les classes F1 ≥ 0,97 → très équilibré.
- **20 NG / LS-SVM** : forte confusion **`alt.atheism` ↔ `talk.religion.misc`** (141 + 188 erreurs) → logique, sujets proches (religion/athéisme). `comp.graphics` et `sci.space` bien séparés (F1 0,90 / 0,84).

---

## 8. Comparaison honnête avec l'article (point de discussion clé)

| Jeu | Modèle | Ici | Article |
|---|---|---|---|
| Reuters | LS-SVM | **0,98** | 0,87 |
| Reuters | TWSVM | 0,90 | 0,97 |
| Reuters | LS-TWSVM | 0,44 | **0,98** |
| 20 NG | LS-SVM | 0,78 | 0,83 |
| 20 NG | TWSVM | 0,59 | 0,90 |
| 20 NG | LS-TWSVM | 0,45 | **0,93** |

**L'article trouve** LS-TWSVM ≫ TWSVM ≫ LS-SVM ; **ici LS-SVM domine** et LS-TWSVM s'effondre.

**Écarts légitimes à expliquer (déjà documentés dans le README) :**
1. **Hyperparamètres non fournis dans l'article** → ici valeurs par défaut (`c=c1=1`) non optimisées.
2. Découpage train/test différent, stop words différents (397 vs « ~2000 » annoncé).
3. Solveur QP différent (L-BFGS-B vs quadprog MATLAB).
4. **Singulier TF-IDF** (1,94 % de densité) → pseudo-inverse pour LS-TWSVM → instabilité (écart-type ± 0,26 sur Reuters).
5. LS-TWSVM s'effondre surtout sur `grain` (classe minoritaire, 578 docs).

> **À dire en soutenance** : « Le projet reproduit **fidèlement les formules** — prouvé par les tests — mais montre que les conclusions de l'article sont **très sensibles au réglage des hyperparamètres**. C'est un résultat scientifique intéressant en soi. »

---

## 9. Tests de robustesse (`tests.py` — 4 tests ✅)

1. `test_lssvm_dual_equals_primal` → primal = dual (éq. 18)
2. `test_lstwsvm_matches_equation_22` → LS-TWSVM = solution analytique
3. `test_twsvm_strong_duality` → dualité forte TWSVM, α ∈ [0, c]
4. `test_accuracy_on_blobs` → accuracy > 90 % sur données synthétiques (dont noyau RBF)

Plus `test_app.py` : parcours automatisé de **tous les onglets** Streamlit sans exception.

### Code clé — `tests.py`

**Équivalence primal/dual du LS-SVM (éq. 18)** :
```python
# tests.py:13-24
def test_lssvm_dual_equals_primal():
    X, y = binary_data()
    c = 2.0
    mod = LSSVM(c=c).fit(X, y)
    Z = y[:, None] * X
    m = len(y)
    # Système dual classique du SVM (matrice de KKT)
    M = np.block([[np.zeros((1, 1)), y[None, :]],
                  [y[:, None], Z @ Z.T + np.eye(m) / c]])
    sol = np.linalg.solve(M, np.concatenate([[0], np.ones(m)]))
    b, alpha = sol[0], sol[1:]
    w = Z.T @ alpha
    assert np.allclose(w, mod.W_[1], atol=1e-6)       # primal = dual
    assert np.allclose(alpha / c, 1 - y * (X @ w + b), atol=1e-6)  # éq. 17
```

**Exactitude analytique LS-TWSVM (éq. 22)** :
```python
# tests.py:27-34
def test_lstwsvm_matches_equation_22():
    mod = LSTWSVM(c1=3.0, eps=0.0).fit(X, y)
    H = np.hstack([X[y == 1],  ones])       # classe +1
    G = np.hstack([X[y == -1], ones])       # classe -1
    u = -np.linalg.inv(G.T @ G + H.T @ H / c1) @ G.T @ np.ones(len(G))  # éq. 22
    assert np.allclose(np.r_[mod.W_[1], mod.b_[1]], u, atol=1e-8)
```

**Dualité forte TWSVM (primal ≈ dual)** :
```python
# tests.py:37-48
def test_twsvm_strong_duality():
    ...
    primal = 0.5*np.sum((H@u)**2) + c1*np.maximum(0, 1+G@u).sum()
    dual   = alpha.sum() - 0.5*alpha @ G @ cho_solve(cf, G.T @ alpha)
    assert alpha.min() >= 0 and alpha.max() <= c1 + 1e-12   # contraintes bornes
    assert abs(primal - dual) / max(1, abs(primal)) < 1e-3  # dualité forte
```

---

## 10. L'application Streamlit (`app.py`) — 6 onglets

| Onglet | Contenu |
|---|---|
| **1. Données** | Nb documents, répartition par classe (histogramme), exemple |
| **2. Prétraitement & TF-IDF** | Visualisation tokens → stems → sans stop words ; poids TF-IDF top-15 ; nuage DF vs IDF |
| **3. Expériences** | Lancement CV, tableau synthèse (moyenne ± écart-type), courbes, **matrice de confusion**, rapport par classe, **comparaison avec l'article**, export CSV |
| **4. Visualisation 2D** | **Fig. 1 de l'article** : projection SVD + ré-entraînement des 3 modèles sur 2 axes → **zones de décision** + **frontière de décision exacte** (trait noir) + **plans par classe** (tirets) + légende + tableau des règles de décision |
| **5. Hyperparamètres** | Courbes de balayage de `c`/`c1`/`eps` |
| **6. Prédiction en direct** | Texte anglais libre → classe prédite + histogramme des scores |

**Barre latérale** : choix dataset, classes, MinDF, taille vocab, `c`, `c1`, `eps`, noyau (linéaire/RBF), `gamma`.

**Lancement** : `streamlit run app.py`

> **Lire l'onglet 4 (Fig. 1)** : les points sont les documents (2 classes, 2 formes) ; le **fond coloré** = la classe attribuée par le modèle ; le **trait noir plein** = la frontière de décision (lieu d'égalité des deux classes) ; les **tirets colorés** = le plan appris pour chaque classe (noyau linéaire uniquement). LS-SVM : 1 plan par classe, on garde le **score** maximal ; TWSVM / LS-TWSVM : 2 plans **jumeaux** collés à leur classe, on garde le plan **le plus proche**. Le pourcentage affiché est un **test** (70/30), pas l'apprentissage.

**Temps mesurés sur cette machine (Reuters, 3 292 docs, 4 modèles, 5 plis)** : chargement + prétraitement ~3 s · **CV ~112 s** · 2D ~2 s · balayage ~4 s · entraînement « direct » ~28 s · prédiction ~3 s.

---

## 11. Structure modulaire (table à montrer)

| Fichier | Rôle | Section de l'article |
|---|---|---|
| `data.py` | chargement Reuters + 20 NG | §5.1 |
| `preprocessing.py` | tokenisation, stemming, stop words, TF-IDF | §3.2–3.3 |
| `models.py` | LS-SVM, TWSVM, LS-TWSVM + OAA + noyau | §2, §4 |
| `experiments.py` | CV, métriques, comparaison article | §5 |
| `app.py` | interface interactive | Fig. 1, 4–6, Tabl. 1–9 |
| `tests.py` / `test_app.py` | validation numérique + UI | — |

---

## 12. Bibliothèques & environnement — rôles détaillés

| Bibliothèque | Version | Rôle DANS CE PROJET |
|---|---|---|
| **streamlit** | 1.58 | Interface web interactive : 6 onglets, barre latérale de paramètres, graphiques, prédiction en direct. `st.tabs`, `st.sidebar`, `st.bar_chart` |
| **numpy** | 2.4 | Algèbre linéaire : matrices, `np.linalg.solve`, `np.linalg.pinv`, `np.argmax/argmin` (arbitrage OAA), `np.log` (IDF) |
| **scipy** | 1.17 | `scipy.linalg.cho_factor/cho_solve` (décomposition Cholesky des formes closes), `scipy.optimize.minimize` avec **L-BFGS-B** (solveur du QP dual TWSVM) |
| **pandas** | 3.0 | DataFrames des résultats : tableaux de CV (moyenne ± écart-type), rapports par classe, export CSV |
| **scikit-learn** | 1.9 | Le plus utilisé : `StratifiedKFold` (CV), `CountVectorizer` (comptage pour TF-IDF), `fetch_20newsgroups` (données), `clone` (fresh estimator par pli), `accuracy_score`, `confusion_matrix`, `precision_recall_fscore_support`, `rbf_kernel` (noyau), baselines (`LinearSVC`, `LogisticRegression`, `ComplementNB`), `BaseEstimator/TransformerMixin` (compatibilité sklearn), `TruncatedSVD` (visualisation 2D) |
| **nltk** | 3.10 | `PorterStemmer` (racinisation), `stopwords` (mots vides anglais), `nltk.corpus.reuters` (chargement du corpus Reuters) |
| **matplotlib** | 3.11 | Graphiques : courbes de balayage d'hyperparamètres, zones de décision 2D, nuage DF vs IDF |

**Environnement** : Python 3.14, `requirements.txt` = `streamlit>=1.35, numpy, scipy, pandas, scikit-learn, nltk, matplotlib`.

**Installation / lancement** :
```bash
pip install -r requirements.txt
streamlit run app.py        # 1er lancement : téléchargement des données (internet requis)
python tests.py             # 4 tests numériques
python test_app.py          # test automatisé de l'UI
```

**Imports du projet (par module)** :
```python
# preprocessing.py : re, functools.lru_cache, nltk, numpy, scipy.sparse,
#                    nltk.corpus.stopwords, nltk.stem.PorterStemmer,
#                    sklearn.base, sklearn.feature_extraction.text
# models.py        : numpy, scipy.sparse, scipy.linalg, scipy.optimize,
#                    sklearn.base, sklearn.metrics.pairwise.rbf_kernel
# experiments.py   : time.perf_counter, numpy, pandas, sklearn.base.clone,
#                    sklearn.linear_model, sklearn.metrics,
#                    sklearn.model_selection, sklearn.naive_bayes, sklearn.svm
```

---

## 13. 🎯 Questions possibles du prof — réponses prêtes

### Q1. « Explique-moi la différence entre LS-SVM, TWSVM et LS-TWSVM. »

> - **LS-SVM** : transforme la contrainte du SVM classique en égalité (moindres carrés) → résolution par **un seul système linéaire** `(X'X + I/c)w = X'y`. Le plus simple et le plus rapide.
> - **TWSVM** : pose **deux plans par classe** (un qui colle aux positifs, un aux négatifs) au lieu d'un → résout un **problème quadratique à bornes** (QP) en forme duale. Plus puissant mais plus lent (L-BFGS-B).
> - **LS-TWSVM** : applique l'idée « moindres carrés » au TWSVM → le QP disparaît, on obtient une **forme close analytique** `u = −(G'G + H'H/c)⁻¹G'e`, résolue par **Cholesky**.

### Q2. « C'est quoi exactement One-Against-All (OAA) ? »

> Pour `k` classes, on entraîne **k classifieurs binaires** : le classifieur `k` oppose la classe `k` à toutes les autres. À la prédiction on **arbitre** :
> - LS-SVM : `argmax_k (w_k·x + b_k)` — le score le plus grand gagne (algorithme 1)
> - Twins : `argmin_k |w_k·x+b_k|/‖w_k‖` — la distance au plan la plus petite gagne (éq. 8)
>
> Dans le code, c'est la classe `_OAA` (`models.py:80`) qui fournit `fit` commun, et chaque modèle ne fait que fournir sa règle d'arbitrage. La boucle `for k in self.classes_` est dans `_solve`.

### Q3. « Pourquoi un TF-IDF maison et pas `TfidfVectorizer` ? »

> Parce que l'article définit TF-IDF **précisément** aux éq. 24–25 : `TF = occurrences / longueur du document` (**normalisation L1**) et `IDF = ln(N/DF)` (**log népérien**). Le `TfidfVectorizer` de sklearn utilise `TF = 1 + log(count)` (normalisation L2 par défaut) → **ne reproduit pas l'article**. Notre classe `ArticleTfidf` reproduit les formules à l'identique, tout en héritant de `BaseEstimator/TransformerMixin` pour être utilisable dans les pipelines sklearn.

### Q4. « Pourquoi les matrices sont-elles singulières et comment tu gères ? »

> Le TF-IDF donne une matrice `3292 × 2000` avec seulement **1,94 % de valeurs non nulles** (très creuse, vocabulaire > nb de documents) → `H'H` n'est **pas inversible**. L'article prend `(H'H)⁻¹` directement dans MATLAB → ça planterait. Notre `_invert` (`models.py:42`) essaie d'abord **Cholesky** (rapide) et retombe automatiquement sur la **pseudo-inverse de Moore-Penrose** (`np.linalg.pinv`) si la matrice est singulière. Pinv coïncide avec l'inverse ordinaire quand elle existe → on reste conforme à l'article.

### Q5. « Pourquoi tes résultats diffèrent de l'article ? »

> Cinq raisons documentées dans le README :
> 1. L'article **ne donne pas ses hyperparamètres** → on utilise `c=c1=1` par défaut, non optimisé.
> 2. Stop words différents (notre union = 397 mots vs « ~2000 » annoncé par l'article, chiffre qu'aucune liste standard n'atteint).
> 3. Solveur QP différent : **L-BFGS-B (SciPy)** vs `quadprog` (MATLAB) → résultats et temps différents.
> 4. La pseudo-inverse gère la singularité là où l'article suppose des matrices inversibles.
> 5. Découpage train/test et prétraitement potentiellement différents.
>
> **Phrase clé** : « Les formules sont reproduites fidèlement — prouvé par les 4 tests — mais les performances sont très sensibles au réglage. »

### Q6. « Qu'est-ce que la validation croisée et pourquoi stratifiée ? »

> On divise les données en **5 plis** ; à chaque tour, 4 plis pour l'entraînement, 1 pour le test → chaque document est testé une fois. **Stratifiée** = chaque pli garde la **même proportion de classes** que l'ensemble complet (crucial avec des classes déséquilibrées comme `grain` 578 vs `earn` 1000). Le TF-IDF est **réajusté sur chaque pli d'entraînement** (`fit_transform` sur train, `transform` sur test) → **pas de data leakage**. On reporte moyenne ± écart-type.

### Q7. « C'est quoi F1 macro vs accuracy ? »

> **Accuracy** = proportion de bonnes prédictions globales. **F1 macro** = moyenne non pondérée des F1 de chaque classe : `F1 = 2·P·R/(P+R)`. Le macro **pénalise un modèle qui échoue sur une classe minoritaire** (si `grain` est mal classée mais les 3 autres bien, l'accuracy reste haute mais le F1 macro chute). On l'utilise parce que les classes sont déséquilibrées.

### Q8. « Pourquoi utiliser un noyau RBF ? Quand ? »

> Le noyau RBF (éq. 9–14) projette implicitement les données dans un espace de **dimension inférieure** où elles deviennent linéairement séparables. Ici `kernel="linear"` par défaut (meilleur sur ce TF-IDF), mais l'UI permet `kernel="rbf"` avec paramètre `gamma` : on remplace `x` par `K(x,C) = exp(−γ‖x−c‖²)` via `sklearn.metrics.pairwise.rbf_kernel`. Le test 4 vérifie que le RBF marche (>90 % sur blobs non linéairement séparables).

### Q9. « Explique le stemming. Pourquoi Porter ? »

> Le stemming réduit les mots à leur **racine** : `stocks → stock`, `says → say`, `running → run`. Le **Porter Stemmer** est l'algorithme standard en NLP anglais (NLTK), le plus cité dans la littérature — l'article le référence aussi. Il évite que le modèle traite « stock » et « stocks » comme deux mots différents (vocabulaire gonflé, données fragmentées). Il est appliqué **après** la tokenisation et **avant/après** le filtre stop words (ici : stop words reconnus sur le mot original, puis on garde la racine).

### Q10. « Qu'est-ce que MinDF et pourquoi 2 ? »

> **MinDF** (minimum document frequency, §3.2.2) supprime les mots présents dans **moins de `min_df` documents**. Avec `min_df=2`, les mots qui n'apparaissent que dans 1 document (noms propres uniques, fautes de frappe) sont éliminés : ils ne peuvent pas généraliser et créent du bruit. C'est aussi une protection contre le surapprentissage et une réduction de dimensionnalité (avec `max_features=2000`, le vocabulaire est plafonné aux 2000 mots les plus fréquents).

### Q11. « Pourquoi TWSVM est-il 80× plus lent que LS-SVM ? »

> Par **complexité algorithmique** : LS-SVM résout **un seul système linéaire** `k×k` (résolution directe `np.linalg.solve`, ~0,25 s total). TWSVM résout, **pour chacune des 4 classes**, un **problème quadratique à bornes** (QP) via L-BFGS-B, itératif (jusqu'à 500 itérations, 18,8 s total). Un QP itératif est toujours plus coûteux qu'un solveur linéaire direct. L'article lui-même rapporte 3212 s pour TWSVM avec quadprog → notre L-BFGS-B est même plus rapide que MATLAB, ce qui invalide la comparaison de temps directe avec l'article.

### Q12. « Pourquoi LS-TWSVM s'effondre (44 %) alors que l'article dit 98 % ? »

> Trois causes combinées :
> 1. **Hyperparamètre `c1=1` non optimisé** — l'article ne donne pas sa valeur.
> 2. **Singulier TF-IDF** → la pseudo-inverse dans `(G'G + H'H/c1)⁻¹` produit des solutions instables : écart-type **± 0,26** sur Reuters (le modèle change complètement selon le pli).
> 3. Effondrement concentré sur `grain` (classe minoritaire, 578 docs) → F1 de 0,33 sur cette classe.
>
> C'est précisément ce qui motive les **perspectives** : ajouter un `GridSearchCV` sur `c1` et `eps`.

### Q13. « Pourquoi pas un GridSearchCV / pourquoi pas BERT ? »

> **Perspectives assumées** : le balayage manuel (`sweep_param`) sert à explorer, mais un vrai `GridSearchCV` en 5 plis permettrait d'optimiser `c`, `c1`, `eps` systématiquement — ce qui rapprocherait (peut-être) les résultats de l'article. Pour BERT/transformers : c'est une autre famille de modèles (fine-tuning de plongements pré-entraînés) qui dépasserait le cadre « reproduire cet article SVM ». On peut citer : SVM = baseline classique et interprétable, BERT = état de l'art mais coût computationnel.

### Q14. « Quelle est la complexité / le coût mémoire ? »

> - **TF-IDF** : matrice creuse `n_docs × 2000`, 1,94 % de densité → stockage sparse CSR.
> - **LS-SVM** : matrice Gram `d×d` avec `d=2000` → `2000² = 4M` flottants ≈ 32 Mo, résolution `O(d³)` une seule fois.
> - **TWSVM** : QP avec `m` variables = nb de docs de « G » (~2500) → `O(m)` par itération × 500 iters × 4 classes.
> - Le code n'a jamais formé la matrice Q du QP (seul le produit `Qa` via closure) → **économie mémoire** (`models.py:67` commentaire).

### Q15. « C'est quoi la différence entre primal et dual en SVM ? »

> - **Primal** : on cherche `(w, b)` directement, dans l'espace des features. LS-SVM résout ça : un système linéaire.
> - **Dual** : on cherche les multiplicateurs `α` (un par échantillon), via un QP. Le noyau apparaît naturellement dans le dual (produit scalaire remplacé par `K(x,y)`), ce qui permet les espaces de dimension infinie.
> - Notre test 1 (`test_lssvm_dual_equals_primal`) prouve que les deux formulations donnent **le même `w` et `b`** → l'implémentation primale est correcte.

### Q16. « Qu'est-ce que la pseudo-inverse de Moore-Penrose ? »

> Généralisation de l'inverse pour les matrices **non carrées ou singulières** : `A⁺ = (AᵀA)⁻¹Aᵀ` quand AᵀA est inversible, sinon limite par valeur singulière. Propriété clé : si `A` est inversible, `A⁺ = A⁻¹` → **on reste conforme à l'article** quand ça marche, et on a une solution minimale en norme (moindres carrés) quand la matrice est singulière. Utilisée dans `_invert` et `_spd_solve`.

### Q17. « Quelles sont les limites du projet ? »

> 1. **Hyperparamètres non optimisés** (pas de GridSearchCV) → résultats inférieurs à l'article.
> 2. **TWSVM lent** (~19 s par CV complète), LS-TWSVM **instable** (écart-type élevé).
> 3. Pas de **métriques statistiques** (test de significance, intervalles de confiance).
> 4. Stop words : liste standard ≠ « ~2000 » de l'article (chiffre invérifiable).
> 5. Pas de plongements de mots (word2vec, BERT) → limité au sac-de-mots TF-IDF.
> 6. Temps non comparables avec l'article (solveurs différents).

### Q18. « Comment je sais que mon implémentation est correcte ? »

> **4 tests numériques** (`python tests.py`) :
> 1. Primal = dual du LS-SVM (éq. 18) → même `w`, `b` à 1e-6 près.
> 2. LS-TWSVM = solution analytique éq. 22 → même `u` à 1e-8 près.
> 3. Dualité forte TWSVM : `|primal − dual|/|primal| < 1e-3` et `α ∈ [0, c1]`.
> 4. Accuracy > 90 % sur blobs 3 classes (linéaire + RBF).
>
> Plus `test_app.py` qui parcourt l'UI sans exception. Ce sont des **vérifications numériques contre les équations de l'article**, pas juste des tests de non-crash.

### Q19. « Pourquoi avoir choisi Streamlit plutôt que des notebooks Jupyter ? »

> L'article présente des **figures interactives** (Fig. 1, 4–6) et des **tableaux de paramètres** : Streamlit permet à l'utilisateur de **changer les hyperparamètres en direct** (c, c1, eps, noyau, MinDF, vocabulaire) et de relancer la CV sans toucher au code. C'est une **application démontrable** et reproductible (`streamlit run app.py`) plutôt qu'un notebook linéaire figé. On garde la rigueur scientifique via `tests.py`.

### Q20. « Le projet respecte-t-il la méthodologie de l'article ? Résume les écarts. »

> Oui pour la **théorie** (éq. 2–25 implémentées et testées numériquement). Écarts assumés documentés dans le README :
> 1. Stop words : union NLTK+sklearn (397) au lieu de « ~2000 ».
> 2. Singularité : pseudo-inverse au lieu d'inverse direct (MATLAB).
> 3. LS-SVM résolu en primale (testé équivalent au dual éq. 18).
> 4. Solveur QP : L-BFGS-B au lieu de quadprog → temps non comparables.
> 5. Reuters : filtre « exactement une classe » conforme au §5.1.1.
> 6. Hyperparamètres absents de l'article → valeurs par défaut.

### Q21. « Explique-moi les notions de l'article, pas le code. »

> **En 5 points :**
> 1. **Le problème** (§1) : la *text categorization* = trier des documents dans des catégories sémantiques predefined ; les SVM sont des classifieurs **supervisés** (apprentissage sur documents étiquetés) ; historiquement on utilisait le comptage de mots (Naive Bayes), puis le ML.
> 2. **SVM** (§2) : un **hyperplan** séparant deux classes, à **marge maximale** ; les **vecteurs de support** définissent la marge ; le problème est un **QPP convexe** → optimum global unique.
> 3. **La généalogie** : SVM (1 QPP, 2 plans **parallèles**) → GEPSVM (plans **proximaux** non parallèles) → **TWSVM** (2 QPP, plus petits → **≈ 4× plus rapide** : m³ / (2·(m/2)³) = 4) → **LS-TWSVM** (moindres carrés → **plus aucun QPP**).
> 4. **« Least Squares »** (§2.2-2.3) : on remplace les **contraintes d'inégalité** par des **contraintes d'égalité** et la perte par la **norme L2** → la solution devient un **système d'équations linéaires** (éq. 18, 22) au lieu d'un QPP itératif.
> 5. **TF-IDF** (§3) : **TF** = force du mot *dans* le document (éq. 24) ; **IDF** = rareté du mot *dans* le corpus (éq. 25) ; le produit isole les mots **discriminants** (l'exemple de l'article : « *India* », fréquent mais inutile pour classer).

### Q22. « Qu'est-ce que KKT et pourquoi l'article l'utilise-t-il ? »

> Les **conditions de Karush-Kuhn-Tucker** sont les conditions **nécessaires et suffisantes** d'optimalité d'un problème d'optimisation avec contraintes. Elles permettent d'écrire le **dual** d'un problème primale : le dual est plus facile à résoudre et fait apparaître le **noyau**. Elles imposent aussi la **complémentarité** (`α_i × violation_i = 0`) → les `α_i > 0` sont exactement les **vecteurs de support**. L'article les cite (réf. [22], Mangasarian 1993) pour obtenir les duals de Wolfe (éq. 4, 5, 13, 14) du TWSVM.

### Q23. « Qu'est-ce qu'un plan "proximal" ? Pourquoi deux plans ? »

> Un plan **proximal** est un plan qui **colle à sa propre classe** (minimise la somme des carrés des distances à ses points) tout en **repoussant** les points de l'autre classe (contrainte : distance ≥ 1, pénalisée par `c₁`). Le TWSVM (« twin » = jumeau) construit **deux** plans non parallèles, un par classe : au lieu d'un plan qui partage l'espace à mi-chemin, chaque plan reste « chez lui ». D'où la règle de décision par **distance minimale** (éq. 8) au lieu de l'argmax du SVM.

### Q24. « Pourquoi OAA et pas OAO ou DAGSVM ? »

> OAA = **K** classifieurs (une classe vs le reste) → **K** décisions par document ; OAO = K(K−1)/2 = **6** classifieurs → complexité de calcul ↑ ; DAGSVM = entraînement OAO mais test par graphe orienté acyclique. L'article choisit OAA malgré son **biais** lié au déséquilibre des effectifs, et le compense en ajustant `c₁` **classe par classe** (algorithme 2).

### Q25. « L'article est-il cohérent avec lui-même ? »

> Presque. Deux points relevables : (1) le §5.3 écrit « *LS-SVM ... 92,96 %* » alors que **92,96 % est la valeur de LS-TWSVM** (Fig. 5) et que LS-SVM vaut 83,33 % — le texte contredit la figure ; (2) l'article annonce « ~2000 stop words » (§3.2.1) alors qu'aucune liste standard (NLTK incluse, pourtant citée) ne dépasse ~400. Notre projet documente ces deux écarts et fournit des tests numériques qui, eux, ne reposent sur aucune ambiguïté.

---

## 14. 🎬 Démonstration orale de l'application devant le prof

> **Durée cible : 8 à 10 min** (hors questions). Tout est déjà mesuré sur cette machine : les temps ci-dessous sont **réels**.

### 14.1 Préparation (10 minutes avant)

| # | Action | Pourquoi |
|---|---|---|
| 1 | `python tests.py` → les **4 tests** doivent afficher ✅ | si le prof demande une preuve de correction, tu l'as sous la main |
| 2 | `streamlit run app.py` → laisser le **terminal ouvert** | montrer le code en cas de question |
| 3 | Navigateur en **plein écran**, zoom `Ctrl + +` (2 fois) | les tableaux sont petits |
| 4 | Vérifier que les données sont **déjà téléchargées** (1er onglet « Données » rempli) | sinon la démo part sur un téléchargement |
| 5 | Jeu de données = **Reuters-21578**, classes = les 4 de l'article, `MinDF=2`, vocab = **2000**, noyau = **linéaire**, `eps=0` | c'est la configuration de référence (les chiffres de la §7) |
| 6 | Dans un **2e terminal** : `python -c "import tests"` ou le script des tests | plan B |

> ⚠️ **Ne jamais fermer le terminal** pendant la démo : l'app est servie par ce processus.

### 14.2 Le déroulé, minute par minute (ce que je clique / ce que je dis)

| Temps | Onglet | Ce que je fais | Ce que je **dis** | Ce que le prof doit retenir |
|---|---|---|---|---|
| 0:00 | **Données** | Je pointe l'histogramme des classes | « 3 292 documents, 4 classes, mais **`grain` n'a que 578 documents** contre 1 000 pour `earn`. Ce déséquilibre va **biaiser** le One-Against-All : chaque classifieur oppose une petite classe à tout le reste. » | Le déséquilibre est **la** cause du rappel catastrophique sur `grain` |
| 0:40 | **Prétraitement et TF-IDF** | Je montre un document, puis les 3 colonnes tokens / stems / sans stop words, puis le graphe des 15 mots les plus lourds | « Le stemming ramène *stocks* à *stock*, les stop words retirent *the, is, at*… Puis TF-IDF : un mot qui revient **souvent dans ce document** et **peu dans le corpus** pèse lourd. Le nuage DF × IDF le montre. » | Le passage **texte → vecteur** est explicite, pas une boîte noire |
| 1:30 | **Expériences** | Je clique sur **« Lancer la validation croisée »** et je laisse tourner | « 5 plis **stratifiés**, et le TF-IDF est **réajusté sur chaque pli d'entraînement** — sinon on se paie une fuite de données. Ça prend 1 à 2 minutes : c'est la **pseudo-inverse** de la matrice de Gram 2001×2001 qui coûte cher, je l'explique pendant que ça tourne. » | La rigueur méthodologique + la singularité (théorie §2 / Q4) |
| 3:00 | **Expériences** | Tableau (moyenne ± écart-type) puis les 2 barres (accuracy / temps en échelle log) | « **LS-SVM 97,96 %**, et **TWSVM 80× plus lent** — un QPP itératif par classe contre un système linéaire unique. L'articleMESURE 3 212 s pour TWSVM ; nous, 19 s, mais avec un solveur différent, donc **les temps ne sont pas comparables**. » | Les deux résultats chiffrés clés + l'honnêteté sur les temps |
| 4:00 | **Expériences** | Matrice de confusion : LS-SVM, puis TWSVM (selectbox) | « Ici `money-fx` se confond avec `acq` : ce sont deux sujets financiers proches. Après TWSVM, la diagonale se remplit. » | Savoir **lire** une matrice de confusion |
| 5:00 | **Expériences** | Je descends au tableau **« Comparaison avec l'article »** | « **LS-SVM : 97,96 % chez nous contre 86,67 % dans l'article.** Mais **LS-TWSVM s'effondre à 44 %** contre 98,21 %. Les formules sont pourtant justes — les 4 tests le prouvent — donc l'écart vient du **réglage**, et l'article ne donne **pas** ses hyperparamètres. » | **Le moment de vérité** : on est honnête, on ne cache pas l'échec |
| 6:00 | **Effet des hyperparamètres** | Modèle = **LS-TWSVM**, paramètre = **eps**, « Balayer » | « Voilà la preuve : avec `eps > 0`, la matrice devient définie positive, la Cholesky suffit, **plus besoin de pseudo-inverse** — et LS-TWSVM passe de **44 % à 63 %**. L'écart avec l'article est donc une question de **réglage**, pas de théorie. » | **La rédemption** : on explique l'échec et on montre la piste |
| 7:00 | **Visualisation 2D** | Je clique **« Tracer »** | « C'est la **Fig. 1** de l'article : on projette en 2D (SVD) et on ré-entraîne. En noir, la **frontière de décision**. En pointillés, le plan de chaque classe. Chez le **LS-SVM**, c'est le **score** qui décide, le plan gagnant peut être loin du point ; chez les **jumeaux**, chaque plan est **collé à sa classe** et c'est la **distance** qui décide. » | La différence **géométrique** entre les deux familles |
| 8:00 | **Prédiction en direct** | « Entraîner » (28 s), puis je tape un texte maison | « Un texte écrit à la main, jamais vu : **les 3 modèles le classent**. Et les histogrammes montrent pourquoi : le LS-SVM regarde le **score**, les jumeaux regardent la **distance**. » | Le système **fonctionne de bout en bout** |
| 9:00 | — | Je termine | « En résumé : les **formules** de l'article sont reproduites et **vérifiées numériquement** ; nos chiffres diffèrent parce que l'article ne publie pas son réglage ; l'application permet de **rejouer** tout ça en direct. » | Conclusion |

### 14.3 Les 3 « money shots » (ce qui fait l'impression)

1. **La matrice de confusion qui se remplit** en passant de LS-SVM à TWSVM (effet visuel immédiat).
2. **Le tableau de comparaison avec l'article** → l'écart LS-SVM (mieux que l'article) / LS-TWSVM (pire) assumé et expliqué.
3. **La courbe `eps`** : 44 % → 63 % → on a **diagnostiqué** l'écart avec l'article.

### 14.4 Si le prof pose une question PENDANT la démo

| Question | Réponse en 1 phrase (à dire sans quitter l'écran) |
|---|---|
| « C'est quoi la différence entre les deux figures ? » | « Le LS-SVM trace **un plan par classe** et garde le **score** maximal ; les jumeaux gardent le plan **le plus proche**, chacun collé à sa classe. » |
| « Pourquoi c'est si long ? » | « La matrice de Gram est **singulière** (2 001 mots pour 3 292 documents) : on passe par une **pseudo-inverse de Moore-Penrose**, c'est-à-dire une **SVD** de 2 001×2 001, soit ~3 s par classe et par pli. » |
| « Tu as optimisé les paramètres ? » | « J'ai fait un **balayage** (onglet 5) mais pas de `GridSearchCV` complet — c'est ma première perspective. » |
| « C'est leakage que de recalculer le TF-IDF ? » | « Non : on ajuste le TF-IDF **uniquement sur le pli d'entraînement**, puis on `transform` le pli de test. » |
| « Pourquoi une accuracy et pas que le F1 ? » | « Les classes sont déséquilibrées : l'accuracy peut rester haute alors que `grain` est raté. Je reporte donc **F1 macro** en complément. » |
| « Ça marche avec d'autres données ? » | « Oui : les 4 classes sont paramétrables dans la barre latérale, et j'ai gardé les 10 classes Reuters pour montrer le passage à l'échelle. » |
| « Et les hyperparamètres de l'article ? » | « Justement, **l'article ne les donne pas** : c'est la cause principale de l'écart, et je l'ai vérifié par balayage. » |

### 14.5 Plan B (tout peutrater)

| Problème | Solution immédiate |
|---|---|
| **Pas d'internet** au moment de la démo | Les données sont **en cache** après le 1er lancement (scikit-learn + NLTK). Vérifier **avant** de commencer. Sinon : basculer sur l'autre corpus ou montrer les captures. |
| **La CV semble bloquée** | C'est **normal** (112 s mesurés). Dire : « pendant ce temps, laissez-moi vous expliquer la singularité » et enchaîner sur la théorie (§2.6-2.9). |
| **Trop long pour le prof** | Réduire « Taille maximale du vocabulaire » à **500** → CV passée de **112 s à ~13 s** (accuracy plus basse : le préciser). |
| **Crash / page blanche** | `Ctrl + R` ; si l'app ne répond pas : `Ctrl + C` puis `streamlit run app.py` (les données sont en cache, relance < 5 s). |
| **Le prof veut voir le code** | Terminal 2 : `python -c "import models; help(models.LSSVM._solve)"` ou ouvrir `models.py`. |
| **Le prof veut la preuve de correction** | `python tests.py` → 4 tests ✅ (primal=dual, éq. 22, dualité forte, blobs). |

### 14.6 Phrases à dire / phrases à éviter

| ✅ À dire | ❌ À éviter |
|---|---|
| « Les formules sont **reproduites fidèlement**, prouvé par les tests ; les **performances** dépendent fortement du réglage. » | « J'ai réimplémenté l'article **parfaitement**. » |
| « Ici LS-TWSVM s'effondre, **voilà pourquoi** : singularité + hyperparamètres absents. » | « L'article a tort. » |
| « Les **temps** ne sont pas comparables (L-BFGS-B vs quadprog MATLAB). » | « Nous sommes **80× plus rapides** que l'article. » |
| « L'article **cite** le LSI mais ne l'implémente pas ; nous non plus. » | « Nous implémentons tout l'article. » |
| « Voici ce que je ferais comme suite : un `GridSearchCV` sur `c`, `c₁`, `eps`. » | « Le projet est terminé. » |

### 14.7 Le fil rouge (à 目 avoir en tête, 3 temps)

1. **On rejoue l'article** : 3 variantes SVM, OAA, TF-IDF, 5 plis → on retrouve la méthode (§2 de l'**article**).
2. **On trouve un écart** : LS-TWSVM s'effondre, l'article dit 98 % → on **diagnostique** (réglage + singularité, pas la théorie).
3. **On montre la piste** : `eps` qui améliore, `GridSearchCV`, baselines (LinearSVC) qui disent que le problème n'est pas dans la famille SVM.

---

## 🎤 Plan de présentation suggéré (15–20 min)

1. **Contexte & objectif** (2 min) — article, 3 SVM, OAA, problème de catégorisation de texte
2. **🧠 Notions de l'article** (4 min) — SVM & marge → généalogie (SVM → GEPSVM → TWSVM → LS-TWSVM) → « moindres carrés » → KKT/primal-dual → TF-IDF → OAA/OAO/DAGSVM → métriques (voir §2)
3. **Données** (1,5 min) — 2 corpus, 4 classes, filtres
4. **Pipeline NLP** (2,5 min) — tokenisation → stemming → stop words → TF-IDF (éq. 24-25)
5. **Les 3 modèles** (3 min) — équations, résolution Cholesky/QP/pseudo-inverse, règles argmax/argmin
6. **Protocole** (1,5 min) — 5 plis stratifiés, TF-IDF réajusté par pli
7. **Résultats** (2 min) — tableaux + matrices de confusion + comparaison article
8. **Robustesse** (1 min) — 4 tests ✅
9. **Démo Streamlit** (8–10 min) — déroulé minute par minute dans la **§14** (données → prétraitement → CV → comparaison avec l'article → balayage `eps` → visualisation 2D → prédiction en direct)
10. **Limites & perspectives** (1 min) — GridSearchCV, BERT, TWSVM lent, LS-TWSVM instable

> **Version courte (10 min)** : garder 1, 3, 5, 7, 9 et ne garder de la théorie que la **généalogie des variantes** (2.4), l'**idée des moindres carrés** (2.6-2.7) et la **notion TF-IDF** (2.10).
>
> **Version « démo prioritaire »** : 5 min de theory (2.4, 2.6-2.7, 2.10) + 9 min de démo (§14) + 1 min de conclusion. Le reste est en annexe / questions.

---

## 💡 Chiffres magiques à retenir

**Nos résultats**
- Reuters : **LS-SVM 97,96 %** — 20 NG : **LS-SVM 78,18 %**
- Corpus : **3 292** / **3 387** documents, 4 classes
- Vocabulaire : **2 000 mots**, densité TF-IDF : **1,94 %**
- Stop words : **397 mots** (union NLTK + sklearn)
- **5 plis** de validation croisée, **4 tests** ✅
- TWSVM : ~19 s d'entraînement (lent) vs LS-SVM : 0,25 s

**Résultats de l'article (à connaître)**
- Reuters : LS-SVM **86,67 %** / TWSVM **96,72 %** / LS-TWSVM **98,21 %**
- 20 NG : LS-SVM **83,33 %** / TWSVM **90,10 %** / LS-TWSVM **92,96 %**
- Temps (s) : LS-SVM 46,89 / TWSVM **3212,34** / LS-TWSVM 22,30 (Reuters)
- TWSVM ≈ **4× plus rapide** que le SVM classique (m³ / (2·(m/2)³))
- Article : MATLAB 8.0, CPU 3,40 GHz, 8 Go RAM, **5 plis**, OAA

**Bibliothèques** : streamlit, numpy, scipy, pandas, scikit-learn, nltk, matplotlib
