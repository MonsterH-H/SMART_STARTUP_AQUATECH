---

## 7. Partie I.2 — Qualité des données et prétraitement

### Question 8. *Quelles colonnes contiennent des valeurs manquantes ? Avez-vous repéré des doublons ? Donnez les effectifs, puis expliquez les effets possibles sur l'apprentissage et le traitement choisi.*

**Démarche.** Comptage des valeurs manquantes par colonne (`isna().sum()`), des doublons exacts
(`duplicated()`), des doublons portant sur les seules variables explicatives (mesures X répétées),
et recherche de mesures X identiques portant des **cibles différentes** (incohérences
d'étiquetage). Un audit complémentaire a recensé les colonnes constantes, les points hors bornes
IQR et les valeurs physiquement impossibles.

**Tableau 5 — Audit de qualité (résultats des sorties).**

| Colonne ou problème | Effectif constaté | Décision prise | Justification |
|---|---|---|---|
| Valeurs manquantes (toutes colonnes) | **0** (0,00 % des 64 500 cellules) | Aucune imputation nécessaire | Jeu complet ; toute imputation aurait introduit de l'information artificielle |
| Doublons exacts (toutes colonnes) | **0** | Aucune suppression | Rien à traiter ; l'absence de doublons garantit qu'aucune observation ne pèse double dans l'apprentissage |
| Doublons sur X (mêmes mesures) | **0** | — | Aucune fuite possible par observation jumelle entre train et test |
| Mesures X identiques à cibles différentes | **0** groupe | — | Aucune contradiction d'étiquetage (données cohérentes) |
| Colonnes constantes | **0** | — | Toutes les variables portent de l'information |
| Points hors bornes IQR (k = 1,5) | 0 % (turbidité, phosphore) à 4,51 % (ammoniac), selon la variable | **Conservés** dans la baseline | Ce sont des valeurs générées, cohérentes avec les plages de « stress » [1], non des fautes de saisie ; l'expérience V2 teste les alternatives |
| pH hors de l'échelle [0 ; 14] | **16** observations (max 14,851) | **Conservées** dans la baseline ; suppression testée en V2d/V2e (train seul) | Impossibilité chimique pratique en bassin : artefact de génération documenté ; la suppression est quasi neutre (±0,002 en CV) et la winsorisation agressive dégrade KNN |
| Température > 45 °C | **100** observations (max 84,25 °C) | **Conservées** | Létales pour quasi tout poisson élevé : artefacts des plages de stress [1] ; suppressions testées et rejetées en V2 |

**Effets possibles sur l'apprentissage et traitements.** Des valeurs manquantes massives auraient
imposé une imputation ajustée sur le train (biais sinon) et réduit l'effectif utile ; des doublons
auraient gonflé artificiellement les scores de test si des jumeaux traversaient la séparation —
l'audit exclut ces deux risques. Les valeurs extrêmes, elles, **informent** : elles portent
largement la classe 2 (plages de stress), et l'expérience V2b le confirme expérimentalement (une
winsorisation agressive à k = 1,5 coûte 1,7 point de F1 macro au KNN). La décision documentée est
donc : **aucune suppression automatique** ; les stratégies de nettoyage sont des expériences
comparées, pas des prétraitement implicites.

### Question 9. *Quelles bibliothèques Python avez-vous utilisées et à quoi ont-elles servi ?*

**Tableau 6 — Bibliothèques et rôles** (versions effectives consignées dans
`results/experiment_metadata.json`).

| Bibliothèque | Version | Rôle dans le projet |
|---|---|---|
| `pandas` | 2.2.3 | Chargement CSV, tableaux, statistiques groupées, export des résultats |
| `numpy` | 2.1.3 | Calcul numérique, reproductibilité (graine 42), opérations matricielles |
| `openpyxl` | 3.1.5 | Lecture **brute** du fichier Excel (diagnostic du défaut de format et reconstruction) |
| `scikit-learn` | 1.5.2 | Séparation stratifiée, pipelines, 5 modèles, validation croisée, GridSearchCV, `permutation_importance`, métriques, courbes d'apprentissage/validation |
| `scipy` | 1.14.1 | Test de Kruskal-Wallis, tests appariés (Wilcoxon, t), quantiles |
| `statsmodels` | 0.14.5 | Test de McNemar (comparaison appariée des erreurs sur le test) |
| `matplotlib` | 3.9.2 | Figures 300 DPI en français (16 figures) |
| `seaborn` | 0.13.2 | Carte thermique des corrélations, boxplots par classe, stabilité des importances |
| `jupyter / nbformat / nbconvert` | 5.10.4 / 8.x | Notebook exécutable intégralement exécuté de haut en bas |
| `imbalanced-learn` | 0.12.4 | **Non mobilisée** : classes quasi équilibrées (rapport 1,07), SMOTE non justifié — décision documentée |

Les bibliothèques dont l'usage n'était pas justifié par le diagnostic (SHAP, Optuna, MLflow, plotly,
pandera, pytest) n'ont **pas** été installées : l'exigence « ne pas installer aveuglément » des
consignes a été appliquée et documentée dans `results/experiment_metadata.json`.

### Question 10. *Quelles transformations avez-vous appliquées ? Expliquez le rôle de l'encodage et justifiez toute variable retirée de X.*

**Transformations appliquées (baseline).**
1. **Reconstruction du fichier Excel** (scission sur virgule + validation croisée CSV) — question 2.
2. **Nettoyage des noms** de variables (Tableau 1) — sans perte de signification ni d'unités.
3. **Conversion numérique contrôlée** après vérification du contenu (zéro valeur non convertible).
4. **Standardisation z-score** (`StandardScaler`) pour KNN et la régression logistique **uniquement**,
   intégrée dans les pipelines et ajustée sur le seul entraînement (question 11).

**Encodage — rôle.** L'encodage transforme des catégories en nombres exploitables par les modèles.
**Ici, aucune variable catégorielle ne figure dans X** (14 colonnes numériques) et la cible est déjà
encodée en entiers {0, 1, 2} utilisables tels quels par scikit-learn : **aucun encodage n'était
nécessaire**. Nous le documentons explicitement plutôt que d'ajouter une opération artificielle — et
nous précisons que les modalités 0/1/2 sont traitées comme des **étiquettes nominales** (jamais comme
une variable ordinale dans les modèles).

**Variables retirées de X : aucune.** Aucun identifiant, aucune date, aucune localisation ni
dérivée de la cible n'existe dans le fichier (audit question 2 et audit de fuite, section I.5) ;
les expériences V4 (SelectKBest k=6/k=8, RFE) testant la sélection de variables ont été menées et
**rejetées sur résultats** : retirer des variables dégrade le Random Forest de 2,6 à 8,5 points de
F1 macro. La conservation des 14 variables est donc **démontrée**, pas supposée.

### Question 11. *Pour quels modèles le cahier pédagogique demande-t-il une standardisation ? Expliquez l'effet des différences d'échelles sur ces modèles.*

**Réponse.** Le cahier pédagogique impose la standardisation (`StandardScaler`, z-score) **avant le
KNN et la régression logistique** (et avant K-Means pour la partie clustering, hors périmètre ici).
Conformément, nos pipelines l'appliquent pour ces deux modèles seulement.

**Effet des différences d'échelles.**
- **KNN** classifie selon les observations d'entraînement **les plus proches** au sens d'une
  distance euclidienne. Sans standardisation, chaque variable contribue à la distance au
  prorata de son unité : ici, le plancton (79 à 7 460 unités/L) et l'alcalinité (25 à 300 mg/L)
  écraseraient totalement l'ammoniac (0 à 1 mg/L) ou le pH (échelle logarithmique) — un voisinage
  serait « décidé » par les variables de grande amplitude alors que l'information discriminante est
  concentrée sur les variables de faible amplitude. La standardisation ramène chaque variable à une
  moyenne de 0 et un écart-type de 1, rétablissant des contributions comparables.
- **Régression logistique** : l'optimisation itérative (descente de gradient, `lbfgs`) converge
  lentement, voire mal, quand les variables ont des échelles hétérogènes ; les coefficients ne sont
  comparables ou interprétables qu'à échelle commune.
- **Arbres, forêts et GaussianNB n'en ont pas besoin** : un arbre partitionne par seuils
  indépendamment de toute transformation monotone (un seuil à 0,02 mg/L ou à son z-score donne le
  même arbre) ; GaussianNB estime moyenne et variance par variable — un changement d'échelle
  transforme les paramètres sans modifier les prédictions. C'est pourquoi la baseline ne
  standardise que les deux modèles concernés, exactement comme l'impose le cahier.

### Question 12. *Indiquez les dimensions de X_train, X_test, y_train et y_test. Expliquez le rôle de random_state = 42 et celui de stratify = y, lorsque les effectifs par classe le permettent.*

**Tableau 7 — Dimensions et représentation des classes (sorties du notebook).**

| Objet | Dimensions | Détail |
|---|---|---|
| `X_train` | **(3440, 14)** | 3 440 observations × 14 variables |
| `X_test` | **(860, 14)** | 860 observations × 14 variables |
| `y_train` | **(3440,)** | classes : 1 120 / 1 120 / 1 200 (0 / 1 / 2) |
| `y_test` | **(860,)** | classes : 280 / 280 / 300 (0 / 1 / 2) |

La stratification est **vérifiée** : chaque ensemble reproduit exactement la distribution globale
(32,56 % / 32,56 % / 34,88 %) ; les effectifs par classe (≥ 1 400 au total, ≥ 280 au test)
autorisent largement la stratification, comme l'exige le cahier.

**Rôle de `random_state = 42`.** La séparation train/test (et toutes les opérations aléatoires :
bootstrap des arbres, folds mélangés, bootstrap statistique) repose sur un générateur pseudo-aléatoire.
Fixer la graine à 42 rend ces tirages **reproductibles** : quiconque relance le notebook obtient
exactement les mêmes ensembles, donc les mêmes scores — condition du protocole pédagogique
(« fixez random_state=42 lorsque le paramètre est disponible ») et de la reproductibilité
scientifique. Sans graine, chaque exécution produirait une partition différente et les résultats
fluctueraient d'une exécution à l'autre.

**Rôle de `stratify = y`.** Sans stratification, un tirage aléatoire peut, par malchance,
sous-représenter une classe dans le train (biaisant l'apprentissage) ou le test (rendant l'évaluation
instable), surtout si une classe est rare. `stratify=y` impose que chaque ensemble conserve **les
mêmes proportions de classes** que le jeu complet — essentiel ici pour que le rappel par classe soit
estimé sur des effectifs comparables. Précision honnête : avec des classes quasi équilibrées
(1,07 : 1), l'effet est ici modeste, mais le protocole l'impose et la comparaison par classe en
profite ; il serait décisif sur un jeu réellement déséquilibré.

---

## 8. Partie I.3 — Description du pipeline

### Question 13. *Complétez le tableau avec les choix de votre groupe. Précisez quelles transformations comportent un ajustement et sur quelles données il a été réalisé.*

**Tableau 8 — Pipeline complet du groupe** (chaque ligne renvoie à la section du notebook).

| Étape | Action du groupe | Outil ou méthode | Ajustement : sur quelles données ? |
|---|---|---|---|
| Importation et exploration | Lecture brute du XLSX (openpyxl), diagnostic du défaut « colonne unique », reconstruction par scission sur virgule, validation contre le CSV (0 cellule différente), audit complet (manquants, doublons, constantes, IQR, plausibilité) | `openpyxl`, `pandas`, `numpy` | Aucun ajustement statistique : lecture et vérification |
| Séparation entraînement–test | `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` ; vérification des effectifs par classe | `sklearn.model_selection` | Aucune transformation ; le test (860 observations) est mis de côté et n'interviendra qu'aux évaluations prévues |
| Ajustement du prétraitement sur l'entraînement | `StandardScaler` **uniquement** dans les pipelines de KNN et de la régression logistique | `Pipeline([("scaler", StandardScaler()), ...])` | **Ajusté sur X_train seul** (moyenne et écart-type calculés sur les 3 440 lignes d'entraînement, à l'intérieur de chaque pipeline et de chaque fold de validation croisée) — jamais sur le jeu complet ni le test |
| Transformation des données | Application du scaler ajusté aux données de test et de validation ; aucune imputation, aucun encodage (inapplicables : aucune valeur manquante, aucune catégorie) ; aucune suppression d'observation dans la baseline | `Pipeline.transform` implicite | Transformation « en lecture seule » : les paramètres appris sur le train sont appliqués tels quels |
| Entraînement et prédiction | Cinq modèles imposés ajustés sur `(X_train, y_train)` ; `predict` sur le train (diagnostic) puis sur le test (évaluation) ; `predict_proba` pour l'analyse d'incertitude | `KNeighborsClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, `GaussianNB`, `RandomForestClassifier` | Ajustement des modèles sur le train uniquement |
| Évaluation et interprétation | Métriques (accuracy, précision/rappel/F1 macro, par classe), matrices de confusion, validation croisée à 5 folds stratifiés, courbes d'apprentissage/validation, tests appariés, bootstrap, McNemar, importance de permutation, audit de quasi-doublons, robustesse au bruit | `sklearn.metrics`, `sklearn.model_selection`, `scipy.stats`, `statsmodels`, `sklearn.inspection` | Évaluations sur le train (CV) et sur le test réservé |
| Perspective de déploiement | Architecture Capteurs → Acquisition → Prétraitement → Modèle → API → Tableau de bord → Alertes ; conditions préalables (validation terrain, calibration, surveillance, réentraînement, traçabilité, supervision humaine) | — (conception, section I.7) | Le scaler et le modèle sérialisés seraient livrés **avec** les paramètres appris sur le train |

**Point anti-fuite central** : toutes les transformations « apprenantes » (standardisation,
winsorisation testée en V2, sélection testée en V4) vivent **à l'intérieur des pipelines**, ce qui
garantit qu'elles sont réajustées sur la seule partie entraînement de chaque fold. Aucune
statistique du test ne fuit dans l'apprentissage ; l'audit de quasi-doublons (section I.5) confirme
qu'aucune observation du test n'est quasi identique à une observation du train (distance
standardisée minimale de 0,21).

---

## 9. Partie I.4 — Modélisation

### Question 14. *Présentez le principe de fonctionnement de chaque modèle retenu. Indiquez les hyperparamètres imposés et les valeurs effectivement utilisées.*

Les cinq modèles imposés par le cahier pédagogique ont tous été entraînés (le cahier en exige au
moins trois). **Tableau 9 — Modèles, principes, hyperparamètres.**

| Modèle (principe en bref) | Hyperparamètre imposé | Valeurs effectivement utilisées | Autres paramètres |
|---|---|---|---|
| **K plus proches voisins** — classe une observation par vote majoritaire de ses k voisins les plus proches au sens d'une distance ; aucune phase d'apprentissage autre que la mémorisation | `n_neighbors = 5` | `n_neighbors=5`, distance euclidienne, pondération uniforme, `algorithm='auto'` | `StandardScaler` en amont (imposé) |
| **Régression logistique** — ajuste une fonction linéaire par classe (softmax par défaut) ; frontières hyperplaniques ; coefficients interprétables | `max_iter = 1000` | `max_iter=1000`, `C=1.0` (défaut), pénalité l2, solveur `lbfgs`, `random_state=42` | `StandardScaler` en amont (imposé) |
| **Arbre de décision** — partitions récursives par seuils (indice de Gini) ; chaque feuille prédit la classe majoritaire locale ; lisible et invariant aux échelles | `max_depth = 5` | `max_depth=5`, `criterion='gini'`, `random_state=42` | 18 feuilles produites sur le train |
| **Naive Bayes gaussien** — modélise chaque variable par une loi gaussienne indépendante par classe et prédit par maximum de vraisemblance composée | `var_smoothing = 1e-9` | `var_smoothing=1e-9` | — |
| **Forêt aléatoire** — agrégation « bagging » de 100 arbres profonds entraînés sur échantillons bootstrap et sous-ensembles aléatoires de variables ; prédiction par vote majoritaire | `n_estimators = 100` | `n_estimators=100`, `random_state=42`, Gini, `max_features='sqrt'` (défaut) | Aucune standardisation (inutile) |

**Justification du choix de chaque modèle dans le contexte.** KNN sert de référence locale non
paramétrique ; la régression logistique, de référence linéaire interprétable ; l'arbre, de référence
« règles de seuils » lisible par un exploitant ; GaussianNB, de référence probabiliste très rapide ;
la forêt aléatoire cumule la capacité d'analyse par seuils des arbres et la réduction de variance
par agrégation — a priori la mieux placée au vu de la structure par plages démontrée en I.1.

**Modèles complémentaires explorés** (section expérimentale, hors baseline) : `ExtraTreesClassifier`,
`GradientBoostingClassifier`, `HistGradientBoostingClassifier` et un `VotingClassifier` à vote doux
— testés uniquement pour mesurer si un bénéfice réel existe au-delà des cinq modèles imposés
(résultats en I.5).

### Question 15. *Distinguez la transformation des données, l'entraînement d'un modèle et la prédiction. Illustrez ces trois opérations à partir de votre pipeline.*

**Trois opérations distinctes.**
1. **Transformation des données** — calcul **sans apprentissage de modèle prédictif** : la
   standardisation apprend deux statistiques par variable (moyenne μ, écart-type σ) sur le train et
   applique z = (x − μ)/σ à toute donnée entrante. C'est une opération de changement d'échelle,
   déterministe une fois les paramètres appris ; elle ne « connaît » pas la cible.
2. **Entraînement d'un modèle** — ajustement des paramètres **prédictifs** à partir des couples
   (X, y) d'entraînement : le KNN mémorise les points ; la régression logistique ajuste ses
   coefficients en minimisant une loss ; un arbre choisit ses seuils ; une forêt répète l'opération
   sur 100 échantillons bootstrap.
3. **Prédiction** — application du modèle entraîné (et du scaler ajusté) à des données **non
   étiquetées** pour produire une classe (`predict`) ou des probabilités (`predict_proba`) ; aucune
   mise à jour des paramètres n'a lieu.

**Illustration sur notre pipeline (KNN).**
```python
pipeline = Pipeline([("scaler", StandardScaler()),      # 1) transformation
                     ("knn", KNeighborsClassifier(n_neighbors=5))])
pipeline.fit(X_train, y_train)                          # 2) entraînement :
                                                       #    le scaler apprend μ, σ sur X_train SEUL,
                                                       #    puis le KNN mémorise X_train standardisé
y_pred = pipeline.predict(X_test)                      # 3) prédiction :
                                                       #    X_test est standardisé AVEC les μ, σ du train,
                                                       #    puis classé par vote des 5 voisins
```
L'ordre est essentiel : si l'on standardisait tout le jeu avant la séparation (erreur classique),
les μ/σ du test contamineraient l'entraînement — une **fuite de données**. Le `Pipeline` empêche
structurellement cette erreur : `fit` n'expose jamais les données de test à `StandardScaler`, et la
validation croisée `cross_validate(pipeline, X_train, ...)` réajuste le scaler fold par fold.
La même distinction se retrouve au déploiement : le service livré embarque μ, σ et le modèle
**figés après l'entraînement**, et ne fait que transformer puis prédire en production.

**Au-delà de la baseline : la recherche expérimentale organisée (V0 → V7).** Conformément à
l'exigence de ne pas s'arrêter à la baseline, une démarche expérimentale structurée a été menée
après la baseline officielle V0, chaque hypothèse étant testée sur les mêmes folds de validation
croisée (train uniquement) puis tranchée sur résultats :

- **V1 — qualité des données** : RobustScaler, transformation log1p des cinq variables asymétriques
  pour KNN, GaussianNB et la régression logistique.
- **V2 — valeurs extrêmes** : winsorisation IQR (k = 3 puis 1,5) ; suppression des pH hors [0 ; 14]
  dans le train seul.
- **V3 — feature engineering** : rapport Ca/dureté, rapport Ca/alcalinité, interaction DO×DBO ;
  élargissement polynomial d'ordre 2 pour la régression logistique.
- **V4 — sélection de variables** : SelectKBest (information mutuelle, k = 6 et k = 8), RFE
  (8 variables), stabilité inter-folds.
- **V5 — optimisation** : GridSearchCV (cv = StratifiedKFold(5, shuffle, rs42), scoring f1_macro)
  sur les cinq modèles, grilles raisonnables (18 à 72 combinaisons selon le modèle).
- **V6 — modèles complémentaires** : ExtraTrees, GradientBoosting, HistGradientBoosting, Voting doux.
- **V7 — sélection finale** : classement, test de Wilcoxon apparié face à la baseline, validation
  croisée imbriquée (5 × 5, grille compacte), évaluation finale unique sur le test.

Les résultats détaillés font l'objet du Tableau 12 (section I.5) et de la Figure 16 ; les décisions
motivées (retenue/rejet) y figurent explicitement.
