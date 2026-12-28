# Rapport de projet appliqué — Smart Startup Aquatech

## Partie II — Régression : prédiction du prix du poisson (FishPrice)

**Module** : Digital Skills & IA — cycle d'ingénieur IAGE, filière Aquaculture et Gestion des Exploitations
**Groupe** : 5 — startup fictive « AquaSentinel » | **Année universitaire** : 2026–2027
**Jeu de données** : `REGRESSION_FishPrice.csv` — cible `Price.TL` (prix continu en livres turques)

---

## Table des matières

1. Introduction
2. Contexte du projet et concept de startup
3. Problématique et objectifs
4. Présentation du dataset
5. Méthodologie et protocole expérimental
6. Partie II.1 — Analyse des données (questions 1 à 3)
7. Partie II.2 — Prétraitement et modélisation (questions 4 et 5)
8. Partie II.3 — Évaluation des trois modèles (questions 6 et 7)
9. Explicabilité du modèle retenu
10. Conclusion de la Partie II
11. Bibliographie (style IEEE)
12. Annexes

---

## 1. Introduction

Ce rapport documente la **Partie II** du projet Smart Startup Aquatech : l'estimation du
**prix d'un poisson** à partir de ses caractéristiques biométriques et d'élevage par
régression supervisée. Il complète la Partie I (classification de la qualité de l'eau,
rapport séparé) et précède la Partie III (clustering des bassins, rapport séparé) : les
trois parties forment le socle expérimental de la startup AquaSentinel, chacune sur un
jeu de données distinct et avec un livrable indépendant.

La démarche suit intégralement le cahier des charges technique (Partie II, questions 1 à
7) et le cahier pédagogique (section 6.4 : trois modèles obligatoires, hyperparamètres
imposés, métriques minimales MAE/RMSE/R²). Toutes les analyses sont reproduites dans le
notebook `notebooks/regression_fishprice.ipynb` (exécuté de bout en bout, 34 cellules),
s'appuient sur le paquet Python `src/aqua_ml/regression/` et produisent des artefacts
versionnés (`results/regression/`, `figures/regression/`). Chaque question du cahier est
traitée dans une section dédiée, avec le code, les sorties et l'interprétation métier.

## 2. Contexte du projet et concept de startup

**AquaSentinel** est une startup fictive montée dans le cadre du module : son service
aide les exploitations aquacoles à valoriser leurs lots. La Partie I a établi le socle
« qualité de l'eau » (classification en trois classes). La Partie II attaque l'autre
bout de la chaîne de valeur : **le prix de vente**. Sur les marchés, le prix d'un
poisson dépend du poids — mais l'exploitant qui trie ses lots manuellement perd du temps
et de la précision. Un estimateur embarqué qui lit les caractéristiques du poisson
(poids, longueur, coût d'élevage, âge, score de qualité) et **sort un prix instantané
en livres turques** accélère la mise en marché et homogénéise la facturation entre les
sites. C'est la brique « pricing » du service AquaSentinel : le module de classification
décide si le bassin est sain, le module de regression estime ce que vaut le poisson qui
en sort.

## 3. Problématique et objectifs

**Problématique** : peut-on prédire le prix continu (`Price.TL`) d'un poisson à partir
de 8 caractéristiques mesurables à la récolte, avec une précision exploitable par un
exploitant, et quel modèle retenir parmi les trois approches imposées ?

**Objectifs opérationnels** : (i) quantifier la distribution de la cible et ses
relations avec les variables (section II.1) ; (ii) appliquer fidèlement les trois
modèles obligatoires — régression linéaire (`fit_intercept=True`), arbre de régression
(`max_depth=5`), KNN (`n_neighbors=5`, standardisé) — sur une séparation 80/20 avec
graine 42 (section II.2) ; (iii) comparer MAE, RMSE et R² sur le même test et recommander
un modèle au regard des contraintes d'usage de la startup (section II.3). Critère de
succès retenu par le groupe : une erreur moyenne inférieure à 10 % du prix moyen
(moyenne du jeu : 415,88 TL, donc MAE cible < 42 TL).

## 4. Présentation du dataset

**Fichier** : `REGRESSION_FishPrice.csv` (fichier autorisé par le cahier pédagogique,
section 3.B — « Prix continu (Price.TL) »). **2 281 observations × 9 colonnes** :
8 variables explicatives numériques continues et la cible. Aucune variable catégorielle
n'est présente dans ce jeu : la question des effectifs par modalité (II.1-Q2) ne
s'applique donc pas — tous les prédicteurs sont quantitatifs.

| Variable | Rôle | Unité | Plage observée |
|---|---|---|---|
| `Weight.g` | explicative | grammes | 178,6 – 1 077,9 |
| `Length.cm` | explicative | centimètres | 16,2 – 79,3 |
| `Width.cm` | explicative | centimètres | 3,2 – 19,3 |
| `Height.cm` | explicative | centimètres | 3,4 – 15,1 |
| `Cost.TL` | explicative | livres turques | 9,8 – 117,6 |
| `Age.years` | explicative | années (entier) | 0 – 19 |
| `Quality Score` | explicative | score (0-100) | 0 – 99,97 |
| `Season Availability` | explicative | fraction (0-1) | 0 – 1 |
| **`Price.TL`** | **cible** | **livres turques** | **118,27 – 769,72** |

Le jeu est **complet** : 0 valeur manquante, 0 doublon strict (audit du module
`aqua_ml.regression.data`, invariants vérifiés au chargement).

## 5. Méthodologie et protocole expérimental

Le protocole commun aux trois parties (cahier pédagogique, section 5) s'applique
fidèlement :

1. **Séparation** : 80 % entraînement / 20 % test (`test_size=0.2`,
   `random_state=42`). **Pas de stratification** : la cible est continue (cahier
   technique, Partie II).
2. **Prévention des fuites** : le `StandardScaler` du pipeline KNN est ajusté sur le
   seul entraînement puis appliqué au test ; aucun ajustement sur le test.
3. **Modèles imposés** (cahier pédagogique 6.4) : approche linéaire
   (`LinearRegression`, `fit_intercept=True`), approche par arbre
   (`DecisionTreeRegressor`, `max_depth=5`, graine 42), approche par voisinage
   (`KNeighborsRegressor`, `n_neighbors=5` avec `StandardScaler`).
4. **Métriques minimales** : MAE, RMSE, R² sur le même jeu de test, interprétées dans
   l'unité de la cible (TL). Compléments d'analyse : métriques d'entraînement
   (diagnostic de surapprentissage), validation croisée 5 folds sur le train
   (stabilité), analyse des résidus du modèle retenu.
5. **Traçabilité** : toutes les métriques sont consignées dans
   `results/regression/` (CSV + JSON) et les figures en 300 DPI dans
   `figures/regression/` ; le notebook est exécuté séquentiellement de haut en bas.

## 6. Partie II.1 — Analyse des données

### Question 1. *Quelle est votre cible, Price.TL en livres turques ou Weight en grammes ? Donnez le minimum, le maximum, la moyenne et l'écart-type.*

**Cible choisie : `Price.TL`, le prix en livres turques** (fichier FishPrice ; l'option
Weight du fichier alternatif ne s'applique pas). Statistiques calculées sur les
2 281 observations :

| Statistique | Valeur (TL) |
|---|---|
| Minimum | **118,27** |
| Maximum | **769,72** |
| Moyenne | **415,88** |
| Écart-type | **92,77** |

Compléments utiles à la lecture : médiane 416,74 TL (la distribution est centrée :
moyenne ≈ médiane), quartiles Q1 = 352,36 TL et Q3 = 478,22 TL, skewness = +0,08,
kurtosis = +0,03. La cible est donc **quasi gaussienne** : pas de transformation
logarithmique nécessaire, les métriques MAE/RMSE se liront directement en TL.

### Question 2. *Représentez la distribution de la cible et des variables utiles. Pour les variables quantitatives, précisez les classes d'un histogramme et leurs effectifs.*

La figure R1 (notebook, section 2) représente l'histogramme de la cible en **10 classes
d'égale largeur** (amplitude 65,1 TL), avec les effectifs affichés sur chaque barre :

| Classe (TL) | Effectif | Part |
|---|---|---|
| [118,3 ; 183,4) | 9 | 0,4 % |
| [183,4 ; 248,6) | 71 | 3,1 % |
| [248,6 ; 313,7) | 230 | 10,1 % |
| [313,7 ; 378,8) | 484 | 21,2 % |
| [378,8 ; 444,0) | 613 | 26,9 % |
| [444,0 ; 509,1) | 521 | 22,8 % |
| [509,1 ; 574,3) | 257 | 11,3 % |
| [574,3 ; 639,4) | 69 | 3,0 % |
| [639,4 ; 704,6) | 23 | 1,0 % |
| [704,6 ; 769,7] | 4 | 0,2 % |

**Lecture** : distribution unimodale et resserrée — **49,7 %** des poissons entre
378,8 et 509,1 TL, **82,2 %** entre 313,7 et 574,3 TL. Les queues sont peu chargées ;
15 observations dépassent la moustache supérieure de la boîte à moustaches (grands
individus chers : un poisson de 1,08 kg à 770 TL est physiquement plausible), aucune
n'est une erreur de saisie. Toutes les variables explicatives sont quantitatives
continues (figure R1, panneaux c-d) ; **il n'y a aucune variable catégorielle dans ce
jeu**, donc pas d'effectifs par modalité à présenter.

### Question 3. *Pour les variables numériques, calculez la corrélation avec la cible, classez-les par valeur absolue du coefficient et indiquez le signe de la relation.*

Tableau complet (consigné dans `results/regression/correlations_cible.csv`), classé par
|r| décroissant :

| Variable | Moyenne | Écart-type | Coefficient de corrélation (Pearson) | Lecture |
|---|---|---|---|---|
| `Weight.g` | 504,96 | 147,76 | **+0,794** | liaison forte et croissante |
| `Length.cm` | 39,82 | 10,03 | +0,234 | liaison modérée |
| `Cost.TL` | 49,61 | 18,89 | +0,175 | liaison faible |
| `Height.cm` | 8,04 | 2,05 | +0,042 | négligeable |
| `Age.years` | 9,89 | 5,52 | +0,030 | négligeable |
| `Quality Score` | 49,57 | 28,37 | −0,019 | négligeable |
| `Season Availability` | 0,55 | 0,26 | +0,017 | négligeable |
| `Width.cm` | 9,90 | 3,02 | −0,009 | négligeable |

**Interprétation des valeurs les plus fortes (sans conclure à une causalité)** : le
**poids** domine (r = +0,794 ; Spearman ρ = +0,779, robuste aux extrêmes) : un poisson
lourd se vend nettement plus cher — c'est la relation attendue d'un marché qui facture
au kilogramme. La **longueur** (r = +0,234) et le **coût d'élevage** (r = +0,175)
apportent un signal positif plus modeste : les longs poissons et ceux qui ont coûté
cher à produire valent un peu plus, indépendamment du poids. Les cinq autres variables
ont une association quasi nulle (|r| ≤ 0,05). Attention : ces coefficients mesurent des
**associations statistiques** ; ils ne disent pas que « faire grossir le poisson cause
une hausse de prix » au sens d'une intervention — le prix dépend aussi du marché, absent
du jeu.

**Multicolinéarité (figure R2).** La carte thermique des corrélations du jeu complet
(triangle inférieur) montre que les corrélations **entre variables explicatives** sont
toutes faibles (|r| < 0,06 hors cible — VIF ≈ 1,0 pour les 8 variables) : la régression
linéaire n'est pas déstabilisée par la colinéarité et les coefficients restent
interprétables tels quels.

## 7. Partie II.2 — Prétraitement et modélisation

### Question 4. *Décrivez les transformations effectuées et donnez le nombre d'observations dans les jeux d'entraînement et de test.*

**Transformations : aucune.** Le jeu est complet (0 manquant, 0 doublon, valeurs toutes
plausibles) et 100 % numérique : ni imputation, ni encodage, ni retrait de colonne. La
seule transformation du protocole est la **standardisation z-score intégrée au pipeline
KNN** (`StandardScaler`), ajustée sur le seul entraînement puis appliquée au test — elle
n'affecte pas les deux autres modèles (l'arbre est invariant d'échelle ; la régression
linéaire recalibre simplement ses coefficients).

**Dimensions des jeux** (séparation 80/20, `random_state=42`, non stratifiée) :

| Jeu | Observations | Colonnes |
|---|---|---|
| `X_train` | **1 824** | 8 |
| `X_test` | **457** | 8 |
| `y_train` | 1 824 | 1 (cible) |
| `y_test` | 457 | 1 (cible) |

### Question 5. *Expliquez le principe des trois modèles obligatoires. Indiquez pour chacun l'hyperparamètre fixé par le cahier pédagogique et la valeur effectivement utilisée.*

| Modèle | Approche | Hyperparamètre imposé | Valeur utilisée |
|---|---|---|---|
| Régression linéaire | linéaire | `fit_intercept` | `True` |
| Arbre de régression | par arbre | `max_depth` | `5` (graine 42) |
| KNN régression | par voisinage | `n_neighbors` | `5` (+ `StandardScaler`) |

**Principes.**
1. **Régression linéaire** (`LinearRegression`) — ajuste un hyperplan
   `ŷ = β₀ + Σ βⱼ·xⱼ` par **moindres carrés ordinaires** : minimiser la somme des carrés
   des écarts entre prix prédits et prix réels. Hypothèse centrale : **linéarité** —
   chaque gramme supplémentaire ajoute le même prix, toutes choses égales par ailleurs.
   C'est le modèle de référence : 9 paramètres seulement (8 coefficients + intercept),
   directement interprétables en TL par unité.
2. **Arbre de régression** (`DecisionTreeRegressor`, `max_depth=5`) — partitionne
   récursivement l'espace des variables en régions où la variance des prix est
   minimale (critère `squared_error`), et prédit la **moyenne des prix de chaque
   feuille**. `max_depth=5` borne l'arbre à 32 feuilles : c'est un contrôle de
   complexité qui empêche le rognage du bruit (surapprentissage) au prix d'un biais de
   quantification — les prédictions sont en escaliers, elles n'extrapolent pas au-delà
   des plages vues à l'entraînement.
3. **KNN régression** (`KNeighborsRegressor`, `n_neighbors=5`) — pour un nouveau
   poisson, cherche les **5 poissons les plus proches** dans l'espace (standardisé)
   des 8 variables et prédit la **moyenne de leurs prix**. Aucune hypothèse de forme,
   mais deux fragilités connues : la **sensibilité aux échelles** (d'où le scaler
   obligatoire) et la **dilution des distances** quand beaucoup de variables sont
   non informatives — ici 7 sur 8 le sont.

## 8. Partie II.3 — Évaluation des trois modèles

### Les trois métriques, avant de les lire

Aucune métrique ne se lit sans savoir ce qu'elle mesure. Les trois utilisées ici se
complètent et se contrôlent mutuellement :

- **MAE** (*mean absolute error*, erreur absolue moyenne) : la moyenne des écarts
  absolus entre prix prédit et prix réel. Elle se lit **directement en livres turques**
  — « en moyenne, le modèle se trompe de X TL » — et donne un poids identique à chaque
  erreur, petite ou grande. C'est la métrique la plus parlante pour un exploitant.
- **RMSE** (*root mean squared error*) : la racine carrée de la moyenne des écarts au
  carré. Elle aussi s'exprime en TL, mais elle **pénalise davantage les grandes erreurs**
  (un écart de 100 TL compte pour 10 000, un écart de 10 TL pour 100). Quand
  RMSE ≫ MAE, quelques poissons très mal estimés tirent la moyenne quadratique.
- **R²** (*coefficient de détermination*) : la part de la variance des prix réels
  expliquée par le modèle, de 0 % (pas mieux que prédire systématiquement le prix moyen)
  à 100 % (prédiction parfaite). Il se lit en **pourcentage de variance expliquée** —
  ici 70,07 % pour le modèle retenu, soit 29,93 % de variance qui échappe aux 8
  caractéristiques disponibles. Attention : un bon R² global peut masquer des erreurs
  localisés, d'où la lecture conjointe des trois métriques.

La **validation croisée** 5 plis citée en complément découpe l'entraînement en cinq
blocs : le modèle apprend sur cinq fois quatre blocs et est évalué sur le cinquième,
cinq fois de suite. La moyenne des cinq scores résume la performance atteignable, et
l'écart-type mesure sa **stabilité** — un modèle à 71,00 % ± 2,30 points est préférable
à un modèle à 71 % ± 10 points, aussi bon soit-il en apparence.

### Question 6. *Comparez les résultats des trois modèles sur le même jeu de test. Interprétez la MAE et la RMSE dans l'unité de la cible.*

**Tableau imposé par le cahier** (test n = 457, consigné dans
`results/regression/regression_metrics.csv`) :

| Modèle | MAE (TL) | RMSE (TL) | R² (variance expliquée) |
|---|---|---|---|
| Régression linéaire | **42,12** | **52,16** | **70,07 %** |
| Arbre de régression | 46,81 | 58,52 | 62,33 % |
| KNN régression | 50,72 | 62,59 | 56,91 % |

Diagnostic du surapprentissage (métriques d'entraînement) : linéaire
R²_train = 71,40 % (écart train-test 1,33 point) ; arbre R²_train = 71,46 % (écart 9,13
points — l'arbre de profondeur 5 absorbe du bruit de quantification) ; KNN R²_train =
71,11 % (écart 14,19 points — le voisinage mémorise le train). La validation croisée 5 folds sur le
train (`results/regression/regression_cv.csv`) confirme le classement : linéaire
**71,00 % ± 2,30 points**, arbre 61,20 % ± 2,49 points, KNN 56,50 % ± 2,40 points.

**Interprétation dans l'unité de la cible (livres turques)** :
- **MAE = 42,12 TL** (linéaire) : en moyenne, l'estimation du prix se trompe de
  **42,12 TL** — soit **10,1 % du prix moyen** (415,88 TL). L'erreur médiane absolue
  est de 35,6 TL : la moitié des poissons sont estimés à ±35,6 TL près.
- **RMSE = 52,16 TL** (linéaire) : la racine de l'erreur quadratique moyenne vaut
  **52,16 TL**. RMSE > MAE (52,2 > 42,1) signale **quelques grandes erreurs** qui
  pèsent davantage dans la moyenne quadratique : le p95 des erreurs absolues atteint
  **102,4 TL**. Pour un prix moyen de 415,88 TL, la RMSE du modèle reste nettement
  sous l'écart-type du marché (92,77 TL) : le modèle **réduit l'incertitude de 43,8 %**
  par rapport à l'estimateur trivial « toujours prédire la moyenne ».
- **R² = 70,07 %** : 70,07 % de la variance des prix est expliquée par les 8
  caractéristiques ; les 29,93 % restants relèvent de facteurs absents du jeu (marché,
  demande, présentation du lot).
- **56,7 % des prédictions tombent à ±10 % du prix réel** et 29,3 % à ±5 % ; les
  sous-estimations représentent 50,5 % des cas (le modèle n'est pas biaisé
  systématiquement bas ou haut).

**Comparaison** : le classement est **identique sur les trois métriques** — linéaire >
arbre > KNN. L'arbre paie sa quantification en escaliers (il ne peut pas prédire un
continu fin) ; le KNN est pénalisé par les 7 variables non informatives qui diluent les
distances euclidiennes même standardisées. La figure R3 (prédictions vs valeurs
réelles) montre la droite du linéaire bien calée sur la diagonale, l'arbre en marches
d'escalier, le KNN plus dispersé.

### Analyse individuelle des trois modèles

**Régression linéaire — l'hyperplan de référence.** Objectif : établir la relation
moyenne entre les 8 caractéristiques et le prix sous hypothèse de linéarité. Elle
apprend 9 nombres (8 coefficients + intercept) en une passe, sans hyperparamètre à
régler au-delà de `fit_intercept=True` imposé. Résultats : MAE 42,12 TL, RMSE 52,16 TL,
R² 70,07 % sur le test, quasiment identiques côté entraînement (71,40 %) — l'écart
train-test de 1,33 point signale un modèle **qui ne surapprend pas** : ses erreurs de
test sont structurelles (relation incomplète), pas de la mémorisation. La CV
(71,00 % ± 2,30 points) montre la même stabilité d'un pli à l'autre. Points forts :
interprétabilité totale (chaque coefficient se lit en TL par unité — ≈ 494 TL/kg pour
le poids), coût de calcul négligeable (une multiplication vectorielle), extrapolation
continue au-delà des plages vues. Limites : la linéarité est une hypothèse forte ; si
le marché pratiquait des prix non linéaires (paliers de poids, prime de rareté), le
modèle les raterait systématiquement ; l'hétéroscédasticité modérée observée sur les
résidus (variance croissante aux prix élevés) rappelle que ses intervalles de
confiance naïfs seraient trop optimistes pour les poissons chers. Comportement face
aux erreurs : elles sont symétriques (50,5 % de sous-estimations) et concentrées
(médiane 35,6 TL), sans direction systématique. **Conclusion : meilleur modèle sur
les trois métriques, et le seul qui répond aux contraintes embarquées ; retenu.**

**Arbre de régression — les seuils en escalier.** Objectif : capter des relations non
linéaires par découpage récursif de l'espace en régions à prix homogène, borné à
`max_depth=5` imposé (32 feuilles au maximum). Résultats : MAE 46,81 TL, RMSE
58,52 TL, R² 62,33 % en test contre 71,46 % en entraînement — un écart de 9,13 points
qui révèle la limite de la profondeur imposée : l'arbre apprend des seuils très
découpés sur le train qui ne se transfèrent qu'imparfaitement au test. Points forts :
captation naturelle des paliers et interactions ; lisibilité des règles feuille à
feuille ; insensibilité aux échelles (pas de standardisation requise). Limites :
prédictions en **escalier** — impossible d'émettre un prix fin entre deux seuils,
alors que le prix croît continûment avec le poids ; **pas d'extrapolation** au-delà
des plages d'entraînement (un poisson plus lourd que tout ce qui a été vu reçoit la
moyenne de la feuille extrême) ; instabilité des seuils d'un échantillon à l'autre.
Face aux erreurs : concentration sur les paliers de prix où les sauts de feuille
créent des écarts abrupts. **Conclusion : second crédible (62,33 %), précieux pour
détecter d'éventuels effets de seuil, mais moins adapté à une cible continue et
contre-indiqué pour l'embarqué en l'état.**

**KNN régression — la mémoire des voisins.** Objectif : prédire par analogie — le prix
d'un poisson vaut la moyenne des 5 poissons les plus semblables (distance euclidienne
dans l'espace standardisé des 8 variables, `n_neighbors=5` imposé). Résultats : MAE
50,72 TL, RMSE 62,59 TL, R² 56,91 % en test contre 71,11 % en entraînement — l'écart
de 14,19 points est le plus fort des trois : le voisinage **mémorise** l'entraînement
(chaque point du train est son propre voisin) puis dégrade nettement sur des poissons
sans jumeaux proches. Points forts : aucune hypothèse de forme ; gratuit à entraîner ;
s'adapte localement aux zones denses. Limites : les 7 variables quasi non informatives
(quality, season, width…) **diluent les distances** — le voisinage se calcule surtout
sur des dimensions qui n'ont rien à voir avec le prix, et le « plus proche voisin »
n'est pas le plus ressemblant ; coût de calcul croissant avec le jeu ; nécessite de
transporter les données en mémoire (1 824 vecteurs) pour chaque prédiction, inadapté à
une balance connectée autonome. Face aux erreurs : les poissons des zones clairsemées
de l'espace des caractéristiques sont les plus mal estimés. **Conclusion : distancé
(56,91 %) pour des raisons structurelles et non accidentelles ; écarté.**

**Comparaison transversale.** L'écart linéaire-arbre (7,74 points de R²) et
arbre-KNN (5,42 points) racontent la même histoire : le prix FishPrice est **quasi
linéaire dans le poids** (r = +0,794, 7 autres variables marginales), un régime qui
avantagent la forme la plus simple. L'arbre perd à traduire un continu en seuils, le
KNN à retrouver des voisins pertinents dans 8 dimensions dont 7 sont du bruit pour la
cible. Les trois courbes prédictions-réelles (figure R3) le montrent visuellement :
droite bien calée pour le linéaire, marches d'escalier pour l'arbre, nuage plus diffus
pour le KNN. Aucune contradiction à signaler entre métriques, CV et analyse des
résidus : la conclusion est robuste.

### Question 7. *Le meilleur R² suffit-il à choisir un modèle pour votre startup ? Justifiez votre recommandation à partir des trois métriques et des contraintes de l'usage envisagé.*

**Non, le meilleur R² ne suffit pas** — il faut le croiser avec les erreurs métier et les
contraintes de déploiement. La recommandation du groupe procède en quatre temps :

1. **Cohérence des métriques.** La régression linéaire gagne sur **les trois métriques
   simultanément** (R² 70,07 % ; MAE 42,12 TL ; RMSE 52,16 TL), et la CV confirme
   (71,00 % ± 2,30 points : l'écart avec l'arbre, 7,87 points de R², vaut plus de 3
   écarts-types de fold). Ce
   n'est pas un artefact du split.
2. **Erreurs qui comptent pour AquaSentinel.** L'usage est une **aide à la fixation du
   prix** : sous-estimer un lot ampute la marge, sur-estimer décrédibilise le service
   vis-à-vis des acheteurs. La MAE de 42,12 TL (≈ 10 % du prix) est **acceptable pour
   un outil d'aide**, pas pour une facturation automatique : le groupe recommande
   d'encadrer les estimations d'un prix plancher/plafond (± 1 RMSE ≈ ± 52 TL) et de
   vérifier humainement les prédictions extrêmes (p95 > 102 TL).
3. **Contraintes de l'usage envisagé.** L'estimateur doit tourner **sur une balance
   connectée** à la pesée (mono-utilisateur, hors ligne) : le modèle linéaire est le
   plus léger (9 paramètres, une multiplication vectorielle), **le seul
   interprétable** (le coefficient du poids se lit directement : ≈ 494 TL/kg, +1,95
   TL/cm — un argument commercial face aux exploitants qui veulent comprendre le
   prix), et le plus stable dans le temps. L'arbre est un bon second (62,33 %) mais
   n'extrapole pas hors des plages vues ; le KNN exige de transporter tout le jeu
   d'entraînement en mémoire — inadapté à l'embarqué.
4. **Verdict.** **La régression linéaire est retenue** pour le service de pricing
   AquaSentinel. Le R² seul l'aurait aussi désignée, mais c'est la **convergence des
   trois métriques, la lisibilité métier et la faisabilité embarquée** qui rendent le
   choix robuste. Limite assumée : 30 % de variance inexpliquée — l'outil affichera un
   prix indicatif, jamais une facture.

## 9. Explicabilité du modèle retenu

La figure R5 présente les **coefficients standardisés** du modèle linéaire (effet sur
le prix par écart-type de chaque variable). Lecture métier (coefficients exacts du
modèle ajusté) :

- **Poids : +0,494 TL par gramme** (≈ 494 TL/kg) — à lui seul, le poids explique la
  quasi-totalité du signal (coefficient standardisé ≈ +0,77 σ). Le prix suit la règle
  de marché « au kilo ».
- **Longueur : +1,95 TL par cm** — petit premium morphologique après contrôle du poids.
- **Coût d'élevage : +0,79 TL par TL de coût** — le coût de production se répercute
  partiellement sur le prix ; intercept ≈ 12,6 TL.
- **Les 5 autres variables** ont des effets négligeables devant leurs écarts-types
  (|effet standardisé| < 0,05 σ) : ni l'âge, ni le score de qualité, ni la
  disponibilité saisonnière, ni la largeur/hauteur ne déplacent le prix une fois le
  poids connu.

**Portée pour la startup** : un prototype embarqué minimaliste (poids seul) capterait
déjà l'essentiel du signal ; conserver les 8 variables ne coûte rien (9 paramètres) et
garde le modèle conforme au cahier. Les résidus (figure R4) sont centrés, symétriques,
quasi gaussiens, avec une hétéroscédasticité modérée aux prix élevés (entonnoir léger) —
sans conséquence pour la prédiction ponctuelle, à surveiller pour tout intervalle de
confiance.

## 10. Conclusion de la Partie II

Le jeu FishPrice (2 281 poissons, 9 colonnes) est **propre par construction** : aucun
nettoyage n'a été nécessaire, la seule transformation est la standardisation du pipeline
KNN. L'analyse exploratoire a établi une **structure quasi exclusivement pilotée par le
poids** (r = +0,794), les 7 autres variables étant marginales ou décorrélatives de la
cible. Sur la séparation 80/20 officielle (1 824 / 457, graine 42), les trois modèles
obligatoires sont comparés loyalement : la **régression linéaire domine sur les trois
métriques** (MAE 42,12 TL ; RMSE 52,16 TL ; R² 70,07 %), devant l'arbre de profondeur 5
(MAE 46,81 TL ; R² 62,33 %) et le KNN à 5 voisins (MAE 50,72 TL ; R² 56,91 %) ; la validation
croisée confirme le classement et écarte l'hypothèse du hasard de split.

**Recommandation** : la régression linéaire est retenue pour le module de pricing
d'AquaSentinel — précision suffisante pour un prix indicatif (10 % d'erreur moyenne),
interprétabilité métier directe (≈ 494 TL/kg, +1,95 TL/cm), coût de déploiement
minimal sur balance connectée. **Limites documentées** : 30 % de la variance du prix
reste inexpliquée (marché, saison, présentation — absents du jeu) ; une hétéroscédasticité
modérée apparaît aux prix élevés ; et le jeu, fourni pour l'exercice, devra être remplacé
par des prix réels de marché avant tout usage commercial. La conformité aux questions
1 à 7 du cahier des charges technique est détaillée en annexe A.

## 11. Bibliographie (style IEEE)

[1] F. Pedregosa *et al.*, « Scikit-learn: Machine Learning in Python », *Journal of
Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[2] C. M. Bishop, *Pattern Recognition and Machine Learning*. New York : Springer,
2006.

[3] T. Hastie, R. Tibshirani et J. Friedman, *The Elements of Statistical Learning*,
2ᵉ éd. New York : Springer, 2009.

[4] D. A. Belsley, E. Kuh et R. E. Welsch, *Regression Diagnostics: Identifying
Influential Data and Sources of Collinearity*. Hoboken : Wiley, 1980.

[5] C. J. Willmott et K. Matsuura, « On the use of dimensioned measures of error to
determine the goodness of fit », *International Journal of Climatology*, vol. 25,
no 5, pp. 655–680, 2005.

## 12. Annexes

### Annexe A — Matrice de conformité aux 7 questions du cahier des charges technique (Partie II)

| N° | Exigence du cahier | Où ce rapport y répond | Statut |
|---|---|---|---|
| II.1-Q1 | Cible, min/max/moyenne/écart-type | §6, Question 1 (tableau exact) | Traité |
| II.1-Q2 | Distribution cible + variables, classes et effectifs ; effectifs par modalité si catégorielles | §6, Question 2 (10 classes, tableau des effectifs ; pas de variable catégorielle — documenté) | Traité |
| II.1-Q3 | Corrélations classées par \|r\| avec signe, interprétation sans causalité | §6, Question 3 (tableau + lecture) | Traité |
| II.2-Q4 | Transformations + effectifs train/test | §7, Question 4 (aucune transformation justifiée ; 1 824/457) | Traité |
| II.2-Q5 | Principe des 3 modèles + hyperparamètres imposés et valeurs | §7, Question 5 (tableau + principes détaillés) | Traité |
| II.3-Q6 | Tableau MAE/RMSE/R² des 3 modèles + interprétation en unité de la cible | §8, Question 6 (tableau + lecture en TL) | Traité |
| II.3-Q7 | Le meilleur R² suffit-il ? recommandation argumentée | §8, Question 7 (4 critères, verdict) | Traité |

### Annexe B — Artefacts produits

| Artefact | Contenu | Statut |
|---|---|---|
| `notebooks/regression_fishprice.ipynb` | Analyse intégrale exécutée (34 cellules, 0 erreur) | Référence |
| `src/aqua_ml/regression/` | Paquet Python (config, data, training, evaluation) — audit invariants, split 80/20, 3 pipelines | Code source |
| `data/processed/regression_fishprice.csv` | Jeu audité (2 281 × 9, ordre canonique) | Donnée |
| `results/regression/regression_metrics.{csv,json}` | MAE/RMSE/R² test + train des 3 modèles | Résultat |
| `results/regression/regression_cv.{csv,json}` | CV 5 folds (R², MAE, RMSE) | Résultat |
| `results/regression/correlations_cible.csv` | Corrélations Pearson + Spearman avec la cible | Résultat |
| `results/regression/final_model_evaluation.json` | Évaluation du modèle retenu + résidus | Résultat |
| `figures/regression/R1..R5` | 5 figures 300 DPI (distributions, corrélations, prédictions, résidus, coefficients) | Figures |
