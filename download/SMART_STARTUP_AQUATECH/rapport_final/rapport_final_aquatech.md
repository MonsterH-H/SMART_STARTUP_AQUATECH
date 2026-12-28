# Remerciements

Nous remercions le Pr. Abdellah Azmani (supervision académique), ainsi que
Said Amghar et Houda Lahrache (animation pédagogique), pour le cadre de travail,
les ateliers pratiques et les conseils méthodologiques dispensés tout au long du
module Digital Skills & IA. Leurs retours sur notre démarche expérimentale ont
directement orienté la rigueur du protocole présenté dans ce rapport.

# Résumé

Dans le cadre du projet Smart Startup Aquatech, notre groupe (Groupe 5) a créé
AquaSentinel, startup fictive proposant un service intelligent de suivi de la
qualité de l'eau et d'aide à la valorisation des poissons d'élevage. Trois
activités de Machine Learning fondent notre preuve de concept. (1) La
classification, sur 4 300 mesures de 14 paramètres physico-chimiques de bassins,
prédit la classe de qualité de l'eau (excellente, bonne, mauvaise) : cinq modèles
imposés sont comparés : la Random Forest atteint 98,72 % de bonnes prédictions
sur le jeu de test (F1 macro 98,73 %), confirmées par validation croisée
(score F1 moyen de 99,22 %, écart-type 0,52 point de pourcentage entre les
plis). (2) La
régression, sur 2 281 poissons, estime le prix en livres turques à partir de huit
caractéristiques : parmi les trois modèles obligatoires, la régression linéaire
est retenue (MAE 42,12 TL, R² 70,07 %), le poids expliquant l'essentiel de la variance du prix. (3) Le clustering, sur
18 053 mesures de bassins sans étiquette, identifie
par K-Means trois régimes de qualité (coefficient de silhouette 0,40) : sain, intermédiaire,
dégradé. Les résultats alimentent une architecture de déploiement à base de
capteurs IoT et d'API de prédiction, dont une démonstration fonctionnelle est
réalisée. Les limites sont discutées : données synthétiques ou pédagogiques,
généralisation non démontrée, dépendance à la qualité métrologique des capteurs.

# Sommaire

# Liste des figures

Figure 1 — Distribution des classes de qualité de l'eau (Partie I.1).
Figure 2 — Carte thermique des corrélations de Pearson entre les 14 variables (Partie I.1).
Figure 3 — Boîtes à moustaches des variables discriminantes par classe (Partie I.1).
Figure 4 — Comparaison des métriques des cinq modèles (Partie I.5).
Figure 5 — Distribution de la cible Price.TL et des variables (Partie II.1).
Figure 6 — Prix prédits en fonction des prix réels, trois modèles (Partie II.3).
Figure 7 — Résidus du modèle linéaire retenu (Partie II.3).
Figure 8 — Méthode du coude et coefficients de silhouette, k = 2 à 8 (Partie III.2).
Figure 9 — Regroupements K-Means projetés sur ACP (Partie III.3).
Figure 10 — Chaîne de décision hybride d'AquaSentinel : validation par règles métier, classification Random Forest et seuil d'action à 99 % de confiance (Partie IV.1).
Figure 11 — Architecture de déploiement d'AquaSentinel : quatre couches du bassin au tableau de bord, technologies retenues et services transverses (Partie IV.2).

# Liste des tableaux

Tableau 1 — Effectifs et parts des classes (Partie I.1).
Tableau 2 — Statistiques de deux variables numériques (Partie I.1).
Tableau 3 — Audit des valeurs manquantes et doublons (Partie I.2).
Tableau 4 — Étapes du pipeline (Partie I.3).
Tableau 5 — Taux de bonnes prédictions et scores des cinq modèles sur le jeu de test (Partie I.5).
Tableau 6 — Matrice de confusion de la forêt aléatoire avec totaux (Partie I.5).
Tableau 7 — Corrélations des huit variables avec le prix (Partie II.1).
Tableau 8 — Erreurs de prédiction et qualité d'ajustement des trois modèles (Partie II.3).
Tableau 9 — Paramètres K-Means et nombre de groupes obtenus (Partie III.2).
Tableau 10 — Profils moyens des trois groupes de bassins (Partie III.3).
Tableau 11 — Exercice théorique : distances et affectations (Partie III.4).
Tableau 12 — Composants et technologies de l'architecture (Partie IV.2).

# Liste des abréviations

API — Application Programming Interface (interface de programmation).
BOD — Biochemical Oxygen Demand (demande biochimique en oxygène).
CI — Continuous Integration (intégration continue).
CV — Cross-Validation (validation croisée).
DO — Dissolved Oxygen (oxygène dissous).
F1 — Score F1 (moyenne harmonique précision-rappel).
IAGE — Cycle d'ingénieur (filière du projet).
IoT — Internet of Things (internet des objets).
KNN — K-Nearest Neighbors (k plus proches voisins).
MAE — Mean Absolute Error (erreur absolue moyenne).
MAPE — Mean Absolute Percentage Error.
NTU — Nephelometric Turbidity Units (unités néphélométriques de turbidité).
PCA/ACP — (Analyse en) composantes principales.
RF — Random Forest (forêt aléatoire).
RMSE — Root Mean Squared Error (erreur quadratique moyenne).
TL — Livre turque (unité monétaire de la cible de régression).
VIF — Variance Inflation Factor (facteur d'inflation de la variance).


# Introduction générale

L'aquaculture intensive repose sur un équilibre fragile : la qualité de l'eau
détermine la survie, la croissance et la valeur marchande des poissons, tandis que
la valorisation des lots dépend de caractéristiques mesurables au moment de la
vente. Or, dans la majorité des exploitations, ces décisions — intervenir sur un
bassin, retirer un lot, fixer un prix — reposent encore sur l'expérience de
l'éleveur plutôt que sur des données consolidées. Le projet Smart Startup Aquatech nous a demandé d'endosser le rôle de
fondateurs d'une startup pour répondre à ce besoin avec le Machine Learning.

Nous présentons dans ce rapport le travail que notre groupe (Groupe 5) a mené
autour de trois activités distinctes :
la **classification** de la qualité de l'eau (prédiction d'une catégorie),
la **régression** du prix du poisson (estimation d'une grandeur continue) et le
**clustering** de bassins (découverte de profils sans étiquette). Nous avons suivi pour chaque activité la démarche imposée par le cahier des
charges : identification de la source, analyse exploratoire, prétraitement
justifié, modèles et paramètres fixés, évaluation honnête et interprétation
métier. Nous avons veillé à ce que nos trois expérimentations soient
reproductibles — notebooks exécutables de bout en bout, graine fixée à 42, tests
automatisés — et leurs chiffres proviennent exclusivement de nos exécutions.

Nous présentons d'abord la startup AquaSentinel et son positionnement, puis
nous traitons les trois activités en respectant la structure du template
institutionnel : Partie I pour la classification, Partie II pour la régression,
Partie III pour le clustering et son exercice théorique, Partie IV pour
l'innovation et le déploiement. Notre conclusion générale relie les résultats au
concept de startup, avant les références et les annexes.

# Présentation de la startup

## Identité, activité et positionnement

AquaSentinel est une startup fictive créée pour ce projet, positionnée sur la
**surveillance intelligente des bassins d'élevage** et l'**aide à la valorisation
des lots**. Son service cible les exploitations aquacoles de taille petite à
moyenne, qui disposent de mesures physico-chimiques (capteurs manuels ou IoT)
mais n'en tirent ni alerte anticipée ni aide à la décision commerciale. La
proposition de valeur tient en trois fonctions, chacune adossée à l'une des
activités du projet : une **alerte de qualité d'eau** en trois classes
(classification), une **estimation de prix au moment de la sortie d'eau**
(régression) et une **typologie de bassins** comparable entre sites
(clustering). Les utilisateurs visés sont l'éleveur (suivi quotidien), le
responsable de site (comparaison de bassins) et le commercial (négociation du
prix). Le marché est celui des solutions d'aide à la décision pour l'aquaculture
méditerranéenne et africaine, où la digitalisation progresse mais reste réservée
aux grands groupes : AquaSentinel vise le segment intermédiaire délaissé.

## Problématique, marché et stratégie envisagée

Trois difficultés structurent la problématique. D'abord, une dérive de qualité
d'eau n'est détectée que trop tard, lorsque les poissons montrent des signes de
stress ; une classification automatique des mesures peut déclencher l'alerte
avant la mortalité. Ensuite, le prix de vente est négocié à l'aveugle : une
estimation objective fondée sur les caractéristiques du lot donne à l'éleveur un
point d'appui dans la négociation. Enfin, chaque bassin est suivi isolément :
une typologie de bassins permet de comparer les pratiques entre sites et
d'identifier les profils à risque. La stratégie consiste à entrer par la
fonction d'alerte (valeur immédiate, démontrée par le modèle de classification),
puis à ajouter estimation de prix et typologie comme services complémentaires à
plus forte valeur. Le prototype se limite à des modèles fiables et explicables,
en cohérence avec les capacités de la démonstration présentée en Partie IV.

# I. Classification

*Notre protocole suit les exigences du cahier technique (pages 4 à 7) : partage
80/20 stratifié, random_state = 42, cinq modèles imposés, métriques minimales
accuracy (taux de bonnes prédictions), précision, rappel, F1 macro et matrice de confusion.*

## I.1 Analyse exploratoire des données

### Provenance du jeu de données et contexte aquacole

Le fichier attribué au Groupe 5 est `CLASSIFICATION_Groupe5_AquacultureWaterQuality`
(excel et CSV), un jeu de mesures de qualité d'eau pour bassins d'élevage publié
sur Mendeley Data (DOI 10.17632/y78ty2g293.1, licence CC BY 4.0) [1]. Le contexte
aquacole est le suivi physico-chimique de l'eau : température, turbidité,
oxygène dissous, demande biochimique en oxygène, CO₂, pH, alcalinité, dureté,
calcium, ammoniac, nitrite, phosphore, sulfure d'hydrogène et plancton. La
catégorie à prédire est la **classe de qualité de l'eau**, codée 0, 1 ou 2,
correspondant respectivement à une qualité excellente, bonne et mauvaise. Pour la
startup, cette cible est le cœur du service : elle déclenche l'alerte envoyée à
l'éleveur.

### Structure du jeu de données

Le jeu contient **4 300 observations et 15 colonnes** (14 variables explicatives
numériques + 1 cible entière). Le fichier Excel attribué présentait un défaut de
format — les 15 colonnes fusionnées en une colonne textuelle séparée par des
points-virgules. La structure a été reconstruite par scission puis **validée
cellule par cellule** contre le CSV officiel : 0 différence sur les 64 500
valeurs. Le code d'audit (lecture brute via openpyxl, scission, comparaison) et
ses sorties figurent dans le notebook et l'annexe A.

### Variables explicatives, cible et distribution des classes

Les 14 variables explicatives sont toutes quantitatives continues ; la cible
`Water_Quality` est catégorielle ordinale (0, 1, 2). Les rôles sont classiques :
les mesures physico-chimiques forment la matrice X, la classe forme le vecteur
y. La distribution des classes est quasi équilibrée : 1 400 (32,6 %), 1 400
(32,6 %) et 1 500 (34,9 %) — figure 1.

[[FIGURE:figures/classification/03_distribution_classes.png|Distribution des classes de qualité de l'eau (1 400 / 1 400 / 1 500 observations).]]

### Équilibre des classes et choix des métriques

Le tableau 1 récapitule les effectifs et les parts des trois classes de
qualité de l'eau.

| Classe | Effectif | Part (%) | Commentaire |
|---|---|---|---|
| 0 — excellente | 1 400 | 32,56 | référence de base |
| 1 — bonne | 1 400 | 32,56 | classes 0 et 1 équilibrées |
| 2 — mauvaise | 1 500 | 34,88 | légèrement majoritaire |

Les classes sont quasi équilibrées : la stratification du partage (section I.2)
suffit à garantir des effectifs comparables dans les jeux. Le seul taux de
bonnes prédictions resterait trompeuse malgré tout : un modèle qui prédit systématiquement la
classe 2 atteindrait 34,9 % de bonnes prédictions sans aucune valeur
opérationnelle, et un taux global élevé peut masquer une classe
systématiquement mal reconnue.
C'est pourquoi l'évaluation mobilise la précision, le rappel et le F1 **par
classe**, puis leurs moyennes macro, en plus de la matrice de confusion.

### Statistiques descriptives de deux variables clés

Le tableau 2 rapporte moyenne et écart-type des deux variables numériques
centrales de la charge organique.

| Statistique | Temp (unité non précisée) | DO (mg/L) | Interprétation métier |
|---|---|---|---|
| Moyenne | 25,70 | 5,30 | DO moyen au-dessus du seuil de stress (4 mg/L) |
| Écart-type | 9,67 | 1,83 | Température très dispersée — bassins chauds et froids mêlés |
| Médiane | 25,04 | 5,00 | distributions étalées vers la droite (asymétrie 2,53 / 1,11) |
| Min / max | 0,19 / 84,25 | 0,13 / 14,97 | valeurs extrêmes : minima critiques, maxima hors normes |
| Q1 / Q3 | 19,78 / 30,28 | 3,98 / 6,52 | un quart des relevés sous 3,98 mg/L de DO |

La moyenne et l'écart-type révèlent une exploitation aux conditions très
variables : l'écart-type de la température (9,67) et son maximum (84,25)
signalent des relevés chauds extrêmes — probablement des mesures en zone
tropicale ou des incidents — tandis qu'un quart des bassins vit sous
3,98 mg/L d'oxygène, à la limite du stress : ce sont précisément les situations
où l'alerte automatique a le plus de valeur.

### Carte thermique des corrélations

La carte thermique (figure 2) des 14 variables révèle des blocs structurés :
température et oxygène dissous corrélés négativement (l'eau chaude retient
moins d'oxygène), dureté-calcium-alcalinité fortement liées (géochimie du
bassin), et le plancton lié positivement aux nutriments. Ces relations sont
physiquement attendues et confirment la cohérence des mesures ; elles
annoncent aussi la multicolinéarité prise en compte lors de l'analyse.

[[FIGURE:figures/classification/04_correlation_heatmap.png|Carte thermique des corrélations de Pearson entre les 14 variables physico-chimiques.]]

### Variables les plus liées à la classe

Pour une cible catégorielle face à des explicatives continues, la comparaison
des distributions par classe (boxplots, figure 3) et un test non paramétrique
de Kruskal-Wallis complété par l'information mutuelle ont été retenus, comme
tri qualitatif : les distributions étant étagées par classe, le test signale
les variables dont l'écart entre classes peut difficilement être attribué au
hasard et l'information mutuelle quantifie l'apport de chaque variable sans
hypothèse de linéarité. Résultat : DO, BOD, CO₂, ammoniac et plancton sont
les variables les plus discriminantes ; l'interprétation métier est directe —
ce sont les indicateurs classiques de la charge organique et de l'eutrophisation.

[[FIGURE:figures/classification/05_boxplots_par_classe.png|Boîtes à moustaches des variables les plus discriminantes, par classe de qualité.]]

## I.2 Qualité des données et prétraitement

### Valeurs manquantes et doublons

Le tableau 3 synthétise l'audit de qualité mené sur le jeu brut.

| Colonne / problème | Manquantes / doublons | Décision | Justification |
|---|---|---|---|
| aucune des 15 | 0 manquante | rien à imputer | complétude vérifiée par audit |
| toutes colonnes | 0 doublon strict | rien à supprimer | les quasi-doublons (distance min 0,21) sont des mesures proches mais distinctes |

L'audit a confirmé l'absence totale de valeurs manquantes et de doublons. Si des
manquantes étaient apparues, l'imputation aurait été ajustée sur le seul
entraînement (prévention des fuites) ; ici le gain eût été nul.

### Bibliothèques mobilisées

`pandas` et `numpy` (manipulation, calcul), `openpyxl` (lecture brute du XLSX),
`matplotlib` et `seaborn` (visualisation), `scipy` (tests statistiques),
`scikit-learn` (pipelines, modèles, métriques, validation croisée),
`joblib` (persistance des artefacts). Chaque bibliothèque sert une étape
clairement délimitée du protocole.

### Transformations et encodage

Toutes les explicatives étant numériques, aucun encodage de catégories n'était
requis. Le jeu validé servant directement d'entrée, aucune variable n'a été
retirée de X : les 14 variables sont conservées, y compris celles liées entre
elles, car les modèles retenus (arbres, forêts) sont insensibles à la
multicolinéarité et les modèles linéaires servent de comparaison. La seule
transformation « apprenante » est la standardisation (section I.2), intégrée
dans les pipelines.

### Standardisation et effet des différences d'échelle

Le cahier pédagogique impose `StandardScaler` (score z) avant KNN et régression
logistique, et avant K-Means pour la Partie III. KNN et la régression logistique
comparent ou pondèrent les variables : sans standardisation, le plancton (milliers
d'unités) écraserait le pH (unités) dans le calcul des distances ou des
coefficients. Les modèles à arbres, eux, fondent leurs décisions sur des seuils
par variable et sont insensibles aux échelles.

### Dimensions des jeux et rôle des paramètres de partage

Le partage stratifié 80/20 donne **X_train : 3 440 lignes**, **X_test : 860**,
y_train et y_test de dimensions correspondantes. `random_state = 42` fixe
l'aléa du tirage pour la reproductibilité (le même jeu redonné, la même
découpe). `stratify = y` maintient la répartition des classes (32,6 / 32,6 /
34,9 %) dans chaque jeu : indispensable ici pour que le test mesure
équitablement chaque classe.

## I.3 Description du pipeline

### Pipeline de traitement de bout en bout

Le tableau 4 décrit les étapes du pipeline et leur rôle exact.

| Étape | Action du groupe | Outil / méthode |
|---|---|---|
| Importation et exploration | lecture brute du XLSX, scission, validation cellule par cellule | openpyxl, pandas |
| Séparation entraînement–test | 80/20 stratifié, graine 42 | train_test_split |
| Ajustement du prétraitement | scaler appris dans le pipeline, sur le seul entraînement de chaque pli | StandardScaler dans Pipeline |
| Transformation des données | score z appliqué aux 14 variables pour KNN et régression logistique | Pipeline.transform |
| Entraînement et prédiction | 5 modèles imposés entraînés sur les mêmes données | scikit-learn |
| Évaluation et interprétation | métriques, matrices, CV 5 plis, comparaison | scikit-learn, matplotlib |
| Perspective de déploiement | export des pipelines complets, API FastAPI | joblib, FastAPI |

Les transformations comportant un ajustement (le scaler) l'ont été
**exclusivement sur les données d'entraînement**, à l'intérieur des pipelines :
aucune information du test ne peut fuiter dans le prétraitement.

## I.4 Modélisation

### Principes des cinq modèles et hyperparamètres imposés

- **KNN (k=5)** : classe un relevé d'eau selon la majorité des cinq relevés les
  plus proches ; impose la standardisation ; k=5 imposé.
- **Régression logistique (max_iter=1000)** : frontières linéaires entre classes
  via probabilités ; 1000 itérations pour la convergence ; standardisation
  exigée.
- **Arbre de décision (max_depth=5)** : seuils successifs sur une variable à la
  fois, 5 niveaux au plus ; lisibilité maximale.
- **GaussianNB (var_smoothing=1e-9)** : suppose chaque variable gaussienne par
  classe ; extrêmement rapide ; paramètre de stabilité numérique fixé.
- **Random Forest (n_estimators=100)** : 100 arbres sur sous-échantillons et
  sous-ensembles de variables, vote majoritaire ; réduit la variance de l'arbre
  seul ; graine 42.

### Application du pipeline et entraînement

Trois opérations distinctes dans le pipeline : la **transformation**
(StandardScaler apprend moyenne et écart-type sur l'entraînement, puis recentre
et réduit chaque observation), l'**entraînement** (le modèle apprend ses
paramètres sur les données transformées) et la **prédiction** (une nouvelle
observation traverse le pipeline — transformation appliquée avec les paramètres
déjà appris, puis décision du modèle). L'exemple complet : à la ligne 2900 du
jeu (température 26,0, DO 5,5...), le pipeline transforme, la forêt vote et
renvoie classe 0 avec confiance > 0,99 — reproductible par script et par API.

## I.5 Évaluation des modèles

### Matrices de confusion des cinq modèles

La matrice du modèle retenu (Random Forest) sur le test (860 observations)
montre 11 erreurs seulement : la classe 1 (bonne) est la mieux reconnue
(rappel 99,29 %), la classe 2 (mauvaise) la moins bien (98,00 %). Le détail
des flux importe : six erreurs sur onze opposent les classes extrêmes (trois
relevés 0→2, trois 2→0), cinq concernent les classes adjacentes (trois 2→1,
deux 1→2) et aucune confusion n'apparaît entre les classes 0 et 1. Ces rares
confusions entre classes extrêmes (0,7 % du test) concernent des relevés
situés près des frontières de décision ; elles motivent précisément la règle
d'abstention à 99 % de confiance que nous exposons en IV.1, toutes ces
erreurs se situant sous ce seuil (confiance maximale observée : 0,83). Les
matrices des cinq modèles sont disponibles dans le dépôt
(results/classification/confusion_matrices) ; celle du modèle retenu est
détaillée ci-dessous.

### Métriques de performance et comparaison des modèles

Le tableau 5 compare les cinq modèles sur les quatre métriques du jeu de
test.

| Modèle | Taux de bonnes prédictions | Précision moyenne par classe | Rappel moyen par classe | Score F1 moyen |
|---|---|---|---|---|
| KNN (k=5) | 85,58 % | 88,21 % | 86,22 % | 84,77 % |
| Régression logistique | 81,40 % | 81,37 % | 81,90 % | 80,80 % |
| Arbre de décision (prof. 5) | 92,33 % | 92,80 % | 92,48 % | 92,41 % |
| GaussianNB | 86,98 % | 89,22 % | 87,56 % | 86,40 % |
| **Random Forest (100)** | **98,72 %** | **98,73 %** | **98,74 %** | **98,73 %** |

Les quatre indicateurs évoluent de concert : un taux de bonnes prédictions de
98,72 % signifie que la forêt aléatoire classe correctement environ 99 relevés
sur 100 du jeu de test ; le score F1 moyen, qui équilibre précision et rappel
sur les trois classes, confirme que cette performance ne repose pas sur une
catégorie favorisée.

La figure comparative (figure 4) représente ces quatre métriques par modèle
avec légende complète : la forêt domine sur toutes, l'arbre forme un bon second
malgré sa profondeur bridée, les modèles linéaires et de voisinage restent en
retrait sur ce jeu — l'explication tient aux seuils non linéaires qui séparent
les classes de qualité.

[[FIGURE:figures/classification/07_comparaison_modeles.png|Comparaison des quatre métriques (taux de bonnes prédictions, précision, rappel, F1 macro) pour les cinq modèles.]]

### Matrice de confusion détaillée du modèle retenu

Le tableau 6 détaille la matrice de confusion du modèle retenu, totaux
compris.

| Réel \ Prédit | Classe 0 | Classe 1 | Classe 2 | Total |
|---|---|---|---|---|
| Classe 0 | 277 | 0 | 3 | 280 |
| Classe 1 | 0 | 278 | 2 | 280 |
| Classe 2 | 3 | 3 | 294 | 300 |
| **Total** | 280 | 281 | 299 | 860 |

*(matrice Random Forest, jeu de test stratifié ; reproduite depuis
results/classification/confusion_matrices/cm_random.csv)*

### Vérification manuelle des métriques

Formules : taux de bonnes prédictions (accuracy) = (VP de toutes classes) / total ; précision_classe =
VP / (VP + FP) ; rappel_classe = VP / (VP + FN) ; F1_classe =
2·(précision·rappel)/(précision + rappel). Convention retenue pour un
dénominateur nul : score 0 (identique dans le code). Depuis la matrice :
849 observations correctes → 849/860 = 98,72 % de bonnes prédictions. Classe 2 :
précision = 294/299 = 98,33 %, rappel = 294/300 = 98,00 %,
F1 = 2·(98,33·98,00)/(98,33+98,00) = 98,16 %. Les moyennes macro suivent.
Le calcul manuel, reporté dans `verification_manuelle_globale.csv`, coïncide
**exactement** avec les sorties de scikit-learn (écart nul), y compris sur
les conventions de division.

## I.6 Interprétation et recommandation

### Robustesse du modèle retenu et recommandation

La **Random Forest de référence (100 arbres)** est recommandée : elle domine sur
toutes les métriques (F1 macro 98,73 %), reste stable par validation croisée
sur le seul jeu d'entraînement (99,22 % ± 0,52 point) et résiste à une
recherche d'optimisation poussée — les variantes V1-V7 (scalers, sélection
de variables, GridSearchCV, modèles complémentaires) ne l'ont pas dépassée
de façon statistiquement significative (test de Wilcoxon apparié sur les
cinq plis, p = 0,0625, test peu puissant à ce nombre de plis ; validation
croisée imbriquée : 99,28 % ± 0,44 point), si bien que nous avons retenu la
version la plus simple. Limites : (i) le jeu est
synthétique — les excellentes métriques mesurent la reconstruction des seuils
de génération, pas une performance terrain ; (ii) la proximité des classes 1
et 2 laisse quelques confusions inévitables ; (iii) la robustesse au bruit de
mesure chute (F1 93 % avec 2 % de bruit relatif) : la précision métrologique
des capteurs est le prérequis n° 1 du déploiement ; (iv) des variables
absentes du jeu (alimentation, densité, saison) expliqueraient peut-être les
erreurs restantes.

### Intégration au service AquaSentinel

Le modèle se prête à cette intégration : il classe une mesure en une dizaine
de millisecondes et peut alimenter directement
le service d'alerte. Il jouerait le rôle de moteur de décision entre capteurs
et notification : chaque relevé est classé, les classes 1 et 2 déclenchent
des recommandations graduées (aération, renouvellement d'eau). Conditions
d'usage : capteurs calibrés sur les plages du jeu d'entraînement (l'API
signale toute extrapolation), probabilité minimale de 0,99 (soit 99 % de confiance)
attribuée par le modèle pour déclencher une décision
automatique (au-dessous, abstention et expertise humaine), et réentraînement
périodique sur des données réelles locales. Une API FastAPI de démonstration
(quatre endpoints, tests intégrés) prouve la faisabilité technique.

# II. Régression

La classification nous a permis d'anticiper la qualité de l'eau ; la deuxième
brique du service AquaSentinel s'attaque à la valorisation : estimer le prix
d'un poisson à partir de caractéristiques mesurables au moment de la vente.

*Notre protocole suit le cahier technique (page 7) : partage 80/20,
random_state = 42, pas de stratification (cible continue), trois modèles
obligatoires évalués par MAE, RMSE et R².*

Le jeu que nous avons retenu parmi les fichiers autorisés est `REGRESSION_FishPrice.csv`
(2 281 poissons, 9 colonnes) : il contient le prix de vente en livres turques,
une grandeur continue directement liée à la valorisation des lots — deuxième
fonction du service AquaSentinel. Le jeu ne précise pas l'espèce élevée ; les
variables décrivent le poisson (poids, dimensions, âge, coût d'élevage,
qualité, saison).

## II.1 Analyse des données

### Cible étudiée et statistiques descriptives

La cible est **Price.TL en livres turques** (Weight en grammes servira
d'explicative, plus utile en entrée qu'en sortie pour une balance connectée).
Statistiques : minimum 118,27 TL ; maximum 769,72 TL ; moyenne 415,88 TL ;
écart-type 92,77 TL. L'écart entre moyenne et maximum reste modéré : le marché
du jeu couvre des lots de prix homogènes, avec une queue haute pour les
poissons les plus lourds.

### Distributions de la cible et des variables

La distribution de Price.TL (figure 5) s'étale de 118 à 770 TL autour d'un
mode voisin de la moyenne (415,88 TL), avec des queues plus fines aux deux
extrémités. Les histogrammes des explicatives (classes régulières pour les
continues) montrent le poids et la longueur distribués sur toute leur plage ;
les variables catégorielles (qualité, saison) présentent des effectifs par
modalité équilibrés et sont encodées pour la modélisation.

[[FIGURE:figures/regression/R1_distribution_cible_variables.png|Distribution de la cible Price.TL et des variables explicatives du jeu FishPrice.]]

### Corrélations des variables avec le prix

Le tableau 7 classe les huit variables explicatives selon leur corrélation
avec le prix.

| Variable | Moyenne | Écart-type | Coefficient de corrélation avec le prix | Lecture |
|---|---|---|---|---|
| Weight.g | 504,96 | 147,76 | **+0,794** | liaison forte et croissante |
| Length.cm | 39,82 | 10,03 | +0,234 | liaison modérée |
| Cost.TL | 49,61 | 18,89 | +0,175 | liaison faible |
| Height.cm | 8,04 | 2,06 | +0,042 | négligeable |
| Age.years | 9,89 | 5,52 | +0,030 | négligeable |
| Quality Score | 49,57 | 28,38 | −0,019 | négligeable |
| Season Availability | 0,55 | 0,26 | +0,017 | négligeable |
| Width.cm | 9,90 | 3,02 | −0,009 | négligeable |

Classement par valeur absolue : le **poids domine** (r = +0,79) ; la longueur
et le coût d'élevage apportent des signaux faibles ; les cinq autres variables
sont marginales (|r| ≤ 0,05). La relation positive poids-prix est
physiquement attendue mais ne dit rien de causal : le prix est construit à
partir du poids dans la plupart des marchés ; le modèle n'en tire que la
corrélation utile à l'estimation.

## II.2 Prétraitement et modélisation

### Transformations et effectifs des jeux

Encodage des variables catégorielles en indicatrices, standardisation pour le
KNN (dans le pipeline, ajustée sur le seul entraînement), aucune imputation
(0 manquante). Le partage 80/20 fixé à la graine 42 donne **1 824 observations
d'entraînement et 457 de test**.

### Principes des trois modèles et hyperparamètres imposés

- **Régression linéaire** (`fit_intercept=True`) : prix prédit comme somme
  pondérée des caractéristiques ; chaque coefficient se lit en TL par unité.
- **Arbre de régression** (`max_depth=5`) : découpe l'espace en régions à prix
  moyen constant ; capte des paliers non linéaires, mais prédit en escalier.
- **KNN régression** (`n_neighbors=5`) : prix moyen des 5 poissons les plus
  proches dans l'espace standardisé ; aucune hypothèse de forme.

## II.3 Évaluation des trois modèles

Le tableau 8 confronte erreurs de prédiction et qualité d'ajustement des
trois modèles.

| Modèle | Erreur absolue moyenne (TL) | Erreur quadratique moyenne, racine (TL) | Part de variance expliquée (R²) |
|---|---|---|---|
| **Régression linéaire** | **42,12** | **52,16** | **70,07 %** |
| Arbre de régression | 46,81 | 58,52 | 62,33 % |
| KNN régression | 50,72 | 62,59 | 56,91 % |

### Comparaison des trois modèles dans l'unité du prix

La figure 6 confronte, pour chaque modèle, les prix prédits aux prix réels du
jeu de test : le nuage de la régression linéaire s'aligne au plus près de
la diagonale, l'arbre s'organise en paliers et le KNN écrase les prix élevés.
La MAE du modèle retenu se lit : « en moyenne, l'estimation du prix se trompe
de 42 TL » ; la RMSE (52 TL), sensible aux grandes erreurs, reste du même
ordre — quelques poissons chers sont mal estimés mais aucune erreur
catastrophique ne domine. Le R² de 70,07 % signifie que 70 % de la variance
des prix est expliquée par les huit caractéristiques ; les 30 % restants
relèvent de facteurs absents du jeu (marché, saison commerciale, négociation).
L'erreur absolue moyenne en pourcentage (MAPE) du modèle retenu vaut 10,66 % :
l'estimation se trompe en moyenne d'un dixième du prix, ce qui borne l'usage
commercial du repère. Validation croisée sur 5 plis : R² moyen de 70,97 %,
avec un écart-type de 2,31 points de pourcentage entre les plis — la
hiérarchie est stable. La figure 7 complète ce diagnostic par l'analyse des
résidus du modèle retenu : centrés sur zéro et dépourvus de courbure, ils
confirment qu'aucun biais systématique ne subsiste ; leur dispersion croît
toutefois avec le prix (légère hétéroscédasticité), les fortes erreurs se
concentrant sur les poissons chers.

[[FIGURE:figures/regression/R3_predictions_vs_reels.png|Prix prédits en fonction des prix réels pour les trois modèles (jeu de test, 457 observations).]]

[[FIGURE:figures/regression/R4_residus.png|Résidus du modèle linéaire retenu : valeurs centrées autour de zéro, dispersion croissante sur les poissons chers.]]

### Le meilleur R² suffit-il à choisir un modèle ?

Le meilleur R² n'aurait pas suffi à lui seul : notre recommandation croise
trois métriques et des contraintes d'usage. La linéaire gagne sur les trois
simultanément (70,07 / 42,12 / 52,16), et la validation croisée confirme
(l'écart avec l'arbre, 7,7 points de R², vaut plusieurs écarts-types de pli).
L'argument décisif tient à l'usage visé, une balance connectée embarquée :
la linéaire est
une multiplication vectorielle (coût nul), s'extrapole de façon continue
au-delà des plages vues, et son coefficient du poids se lit en TL par gramme
(≈ 0,4938 TL par gramme supplémentaire, soit ≈ 493,80 TL par kilogramme
supplémentaire, toutes autres caractéristiques inchangées — à distinguer du
prix moyen observé sur le jeu, ≈ 864 TL/kg, qui reflète l'ensemble des
caractéristiques) — un argument commercial direct, à manier avec cette
précaution. L'arbre
prédit par paliers et n'extrapole pas ; le KNN dégrade sur des poissons sans
jumeaux proches et exige de transporter le jeu complet. Le R² seul aurait
désigné le même modèle ici ; c'est la convergence des trois métriques et des
contraintes embarquées qui fonde la recommandation.

# III. Clustering

Prix et qualité prédits ne suffisent pas à piloter un parc de bassins : il
reste à savoir quels bassins se ressemblent, sans aucune étiquette
préexistante. Cette troisième activité explore cette typologie par
regroupement non supervisé.

*Notre protocole suit le cahier technique (pages 8-9), exercice théorique
compris. K-Means imposé : n_clusters = 3, n_init = 10, random_state = 42,
variables standardisées avant le regroupement.*

Le jeu sans étiquette choisi parmi les fichiers autorisés est
`CLUSTERING_Pondsdata.csv` : des mesures environnementales de bassins
(nitrates, pH, ammoniac, température, oxygène, turbidité, manganèse). Objectif :
découvrir des typologies de bassins comparables entre sites — la troisième
fonction du service AquaSentinel.

## III.1 Données et prétraitement

### Structure du jeu de données et audit de qualité

Le jeu brut contient **18 102 observations et 9 colonnes**. L'audit relève
47 lignes incomplètes et 2 valeurs de pH physiquement impossibles (pH = 0) :
ces 49 lignes sont écartées et documentées, laissant **18 053 relevés**
exploitables. Ce traitement conservateur (suppression documentée plutôt
qu'imputation inventée) se justifie par la faible proportion concernée (0,27 %)
et par le risque de biais qu'introduirait une imputation sur des mesures
physiques.

### Variables retenues pour le regroupement

Sept variables numériques sont retenues : nitrates, pH, ammoniac,
température, oxygène dissous, turbidité et manganèse. Les colonnes
identifiantes du fichier source (Station, Date) sont écartées du calcul des
distances — un numéro de station n'a pas de sens métrique et une date ne se
compare pas utilement à une autre par distance euclidienne — mais conservées
pour l'interprétation des groupes.

### Nécessité de la standardisation avant K-Means

K-Means minimise des distances euclidiennes : sans standardisation, la
turbidité (0 à 500 unités) domine totalement le pH (0 à 14) dans le calcul —
les clusters découverts refléteraient la seule échelle la plus large. Le score z
place chaque variable à contribution comparable, ce qui est la condition pour
que « distance » ait un sens multidimensionnel.

## III.2 Modélisation

### Paramètres imposés et stabilité du regroupement

Le tableau 9 consigne les paramètres K-Means imposés et le nombre de groupes
obtenus.

| Modèle | Paramètres imposés | Valeurs utilisées | Nombre de clusters |
|---|---|---|---|
| K-Means | n_clusters, n_init, random_state | 3, 10, 42 | **3** |

### Inertie et coefficient de silhouette : définitions et exploration du nombre de groupes

L'**inertie** est la somme des carrés des distances de chaque point à son
centroïde : I = Σ Σ ‖x − μ_c‖² ; elle mesure la compacité — plus elle est
faible, plus les clusters sont serrés — mais décroît mécaniquement quand k
augmente. Le **score de silhouette** d'un point compare sa distance moyenne à
son propre cluster (a) et la distance moyenne au cluster voisin le plus proche
(b) : s = (b − a)/max(a, b) ; il est compris entre −1 (point mal classé) et
+1 (point bien séparé), et la moyenne sur tous les points évalue la qualité
globale de la partition, k par k.

L'exploration k = 2 à 8 (figure 8 : coude de l'inertie, silhouette par k)
montre un coefficient maximal à k = 2 (0,56), 0,40 à k = 3, puis un
plateau décroissant. k = 2 séparerait brutalement « sain / dégradé » ;
k = 3, imposé par le cahier et confirmé par l'analyse métier, capture un
régime **intermédiaire** que la coupure bimodale effacerait. Le modèle final
conserve donc **k = 3**.

[[FIGURE:figures/clustering/C1_coude_silhouette.png|Méthode du coude (inertie) et scores de silhouette pour k = 2 à 8.]]

## III.3 Évaluation et interprétation

### Coefficient de silhouette du modèle final

**Coefficient de silhouette du modèle final (k = 3) : s = 0,404** (18 053
points ; 0,4041 sur la passe d'exploration, l'ajustement final étant recalculé
sur l'ensemble complet). Pour lire ce chiffre, il faut le rapporter à son
échelle : un coefficient proche de +1 signifie des clusters denses et bien
séparés ; proche de 0, des frontières indécises (points à égale distance de
deux clusters) ; négatif, des points plus proches d'un cluster voisin que du
leur — signe d'une partition erronée. Un coefficient de 0,404 se situe ainsi à
40 % environ du chemin entre une partition aléatoire (0) et une séparation
parfaite (1) — une mise à l'échelle commode pour situer le résultat, mais qui
n'a pas le sens d'un taux de réussite : il ne s'agit pas d'un score de
classification. La structure est réelle et exploitable, sans être une
séparation tranchée — cohérent avec des régimes de qualité qui se dégradent
progressivement et non par paliers nets.

### Regroupements obtenus et profils des bassins

Le tableau 10 présente les profils moyens des trois groupes et leur lecture
métier.

| Groupe | Effectif | Part du total | Profil moyen (variables clés) | Interprétation métier |
|---|---|---|---|---|
| 1 | 7 580 | 41,99 % | pH 5,5 ; nitrate 19 ; NH₃ 0,05 ; 17,4 °C ; DO 7,7 | **Eaux saines** : faible charge, oxygénation haute |
| 2 | 6 588 | 36,49 % | pH 7,6 ; nitrate 70 ; NH₃ 0,50 ; 29,5 °C ; DO 3,9 | **Charge organique élevée** : eutrophisation installée |
| 0 | 3 885 | 21,52 % | pH 8,3 ; nitrate 89 ; NH₃ 0,83 ; 34,0 °C ; DO 3,1 | **Eaux dégradées** : stress multiple, risque fort |

La figure 9 projette les regroupements sur les deux premières composantes
(ACP) : le cluster sain est compact et séparé ; les clusters intermédiaire et
dégradé partagent une frontière progressive — traduction graphique de ce
coefficient de 0,40. En unités initiales, les trois groupes racontent la
dynamique classique d'un bassin : quand la température et la charge en
nutriments montent, l'oxygène dissous chute (solubilité et consommation
bactérienne), l'ammoniac s'accumule — le cluster dégradé cumule tous les
signaux de stress. Une réserve toutefois : le pH moyen de 5,5 du groupe
sains est légèrement acide ; l'étiquette « sains » renvoie ici à la charge
organique et à l'oxygénation, et ce pH atypique — cohérent avec le caractère
synthétique du jeu déjà relevé — serait à confronter aux normes d'élevage
avant tout usage réel.

[[FIGURE:figures/clustering/C2_clusters.png|Regroupements K-Means (k = 3) projetés sur les deux premières composantes principales.]]

### Observations atypiques

Les points atypiques ont été repérés par leur distance à leur centroïde :
181 observations (1,00 %) dépassent le 99ᵉ centile de distance, toutes dans le
cluster dégradé — des bassins en crise avancée. Elles peuvent représenter des
mesures en cours d'incident (hypoxie sévère, effluent ponctuel) ; pour la
startup, elles sont précieuses : ce sont les cas où l'alerte doit être
immédiate. La liste figure dans `results/clustering/observations_atypiques.csv`.

## III.4 Exercice théorique sur K-Means

Six points fictifs (température °C, turbidité NTU) : A(20,10), B(22,12),
C(38,45), D(40,50), E(21,8), F(39,47). Centroïdes initiaux C₁ = (20,10) et
C₂ = (40,50). Une seule itération est demandée.

### Étape 1 — Distances aux centroïdes initiaux et affectations

Le tableau 11 déroule les distances et affectations demandées par
l'exercice.

| Point | d(→C₁) | d(→C₂) | Cluster |
|---|---|---|---|
| A | 0,00 | 44,72 | C₁ |
| B | 2,83 | 42,05 | C₁ |
| C | 39,36 | 5,39 | C₂ |
| D | 44,72 | 0,00 | C₂ |
| E | 2,24 | 46,10 | C₁ |
| F | 41,59 | 3,16 | C₂ |

Exemple de calcul : d(B→C₁) = √((22−20)² + (12−10)²) = √8 = 2,83 ;
d(B→C₂) = √((22−40)² + (12−50)²) = √(324+1444) = √1768 = 42,05. Chaque point
rejoint le centroïde le plus proche. *(Calcul vérifié par code :
`results/clustering/exercice_theorique_distances.csv`.)*

### Étape 2 — Recalcul des centroïdes

Après affectation, chaque centroïde devient la moyenne variable par variable
des points de son cluster. C₁ reçoit {A, B, E} : température
(20+22+21)/3 = **21,00 °C** ; turbidité (10+12+8)/3 = **10,00 NTU**. C₂ reçoit
{C, D, F} : température (38+40+39)/3 = **39,00 °C** ; turbidité
(45+50+47)/3 = **47,33 NTU**.

### Étape 3 — Convergence et lecture des groupes

Le premier groupe (C₁ : ~21 °C, ~10 NTU) réunit des eaux **froides et claires**
— turbidité faible, conditions favorables. Le second (C₂ : ~39 °C, ~47 NTU)
réunit des eaux **chaudes et troubles** — turbidité élevée, situation de
stress thermique et de charge en suspension. La séparation est nette sur les
deux axes : l'itération a isolé deux régimes de qualité sans qu'aucune étiquette
ne soit fournie, ce qui illustre précisément l'usage du clustering pour la
typologie de bassins.

# IV. Innovation et déploiement

Les trois briques expérimentales étant validées, il nous restait à les
assembler en un service réel ; cette partie traite de la solution
AquaSentinel, de son architecture, de sa faisabilité et de sa démonstration.

*Notre démarche répond aux exigences du cahier technique (page 10) : solution,
architecture, faisabilité et démonstration.*

## IV.1 Choix de la solution

### Choix du modèle de production

Le **modèle de classification (Random Forest)** sert la fonctionnalité
principale : l'alerte qualité. C'est lui qui obtient les résultats les plus
solides (F1 macro 98,73 % en test, 99,22 % ± 0,52 point en validation croisée), et son inférence
est quasi instantanée. La régression linéaire du prix (MAE 42,12 TL) et la
typologie K-Means complètent le service comme modules secondaires, la
démonstration s'appuie donc sur la classification.

### Approche à règles, à données ou hybride

Une approche à **règles explicites** (seuils physico-chimiques fixes, normes
d'élevage) est transparente et ne demande pas de données, mais elle est
rigide : les interactions entre variables dépassent vite ce qu'un cahier de
seuils peut coder, et chaque espèce ou site exigerait sa propre grille. Une
approche **fondée sur les données** apprend ces interactions directement
mais exige des volumes de mesures étiquetées et dérive si les conditions
changent. L'approche **hybride** convient le mieux : les règles métier
traduisent les normes et bornes physiques (température létale, seuil
d'hypoxie) et encadrent les entrées du modèle ; le modèle gère la décision
finement graduée. Le service retient l'hybride : validation des plages par
règles (l'API rejette les valeurs impossibles), classification par modèle,
et règles de graduation des alertes selon la classe et la confiance.

La figure 10 récapitule cette chaîne de décision : une mesure franchit
d'abord les règles de plages métier, puis le modèle de classification lui
attribue une classe et une confiance ; l'action n'est déclenchée que si
cette confiance atteint 99 %, sinon le service s'abstient et l'éleveur reste
décisionnaire. Ce découplage entre performance statistique (F1 macro
98,73 %) et seuil d'action (99 %) est délibéré : il privilégie la sécurité
de l'élevage sur le taux d'automatisation.

[[FIGURE:figures/architecture/A1_chaine_decision_hybride.png|Chaîne de décision hybride d'AquaSentinel : validation par règles métier, classification Random Forest et seuil d'action à 99 % de confiance.]]

Cette règle a un coût et un gain mesurés sur le jeu de test : au seuil de
0,99, le service n'automatise que 61 % des prédictions (528 sur 860, le
reste partant en abstention — audit complet dans
results/classification/seuil_confiance_99.json), mais les onze erreurs du
modèle portent toutes une confiance inférieure ou égale à 0,83 — aucune
n'aurait déclenché d'action automatique — et le F1 macro des prédictions
au-dessus du seuil vaut 100 %. La confiance reste néanmoins une fréquence
de votes de la forêt (granularité 0,01, non calibrée) : une calibration
(isotonique) et le suivi du taux d'abstention en exploitation figurent à
notre feuille de route.

### Limites pratiques et éthiques

Biais des données : les jeux sont synthétiques ou pédagogiques ; un déploiement
réel exigerait des mesures locales étiquetées par des experts, sous peine de
décisions socialement coûteuses pour des éleveurs (fausses alertes = pertes
d'exploitation, alertes manquées = mortalité). Qualité des capteurs : la
robustesse chute avec 2 % de bruit relatif (F1 93 %) — l'étalonnage et la
maintenance des capteurs sont un poste de coût permanent. Confidentialité :
les mesures de bassins sont des données d'exploitation sensibles (performance
économique) : elles doivent rester la propriété de l'éleveur, chiffrées en
transit et en stockage, sans revente. Erreur de prédiction : l'impact d'une
erreur sur le prix (estimer un lot 42 TL en moyenne) est commercial, mais
une erreur de qualité d'eau mal gérée peut coûter un bassin entier —
d'où la règle d'abstention déjà exposée : sous 99 % de confiance, le
service s'en remet à l'expertise humaine.

## IV.2 Architecture de déploiement

### Architecture fonctionnelle et technologies

Les capteurs immergés (température, oxygène, pH, turbidité, ammoniac)
transmettent leurs mesures à une **passerelle IoT** qui valide les plages,
horodate et compresse ; le serveur applique ensuite le même
**prétraitement** que le pipeline, versionné avec le modèle, avant
d'interroger les **modèles** — modèle d'alerte en priorité, estimateur de
prix, typologie hebdomadaire ; l'**API FastAPI** expose enfin prédiction et
explication à l'**interface** du tableau de bord (alertes, profils, prix
estimé).

La figure 11 représente cette chaîne : les couches 1 et 2 (capteurs,
passerelle) alimentent l'API FastAPI (couche 3), qui applique le
prétraitement versionné, interroge les trois modèles et applique les
garde-fous, avant d'alimenter le tableau de bord de l'éleveur (couche 4) ;
la bande transversale récapitule les services d'encadrement — tests,
monitoring, réentraînement, chiffrement — et le tableau 12 justifie chaque
technologie.

[[FIGURE:figures/architecture/A2_architecture_technique.png|Architecture de déploiement d'AquaSentinel : quatre couches du bassin au tableau de bord, technologies retenues et services transverses.]]

Une limite du prototype doit être dite : le modèle de classification requiert
14 variables d'entrée, dont neuf (BOD, CO₂, alcalinité, dureté, calcium,
nitrite, phosphore, H₂S, plancton) ne relèvent pas de la mesure capteur
continue. En production, nous les alimenterions par des analyses de
laboratoire périodiques saisies depuis le tableau de bord, le service
signalant toute donnée périmée ; un second modèle re-entraîné sur les cinq
seules variables capteurs servirait de mode dégradé en attendant la saisie.

| Composant | Technologie | Justification | Limite |
|---|---|---|---|
| Capteurs / source | sondes multiparamètres + passerelle IoT | mesure continue in situ | dérive, coût de maintenance |
| Prétraitement | pipeline Python (StandardScaler versionné) | exactitude des transformations | doit suivre la version du modèle |
| Modèle ML | scikit-learn (RF, linéaire, K-Means) | rapidité, explicabilité, CPU | réentraînement périodique requis |
| API / service | FastAPI + joblib | léger, documenté, testé | prototype mono-instance |
| Interface | tableau de bord web | lecture temps réel | à développer pour la production |

### Options de déploiement comparées

**API sur cloud** : inférence centralisée, mises à jour faciles, mais
connectivité requise et coût récurrent. **Système embarqué en edge** :
décision locale près du bassin, même hors connexion, mais déploiement et
mises à jour sur chaque site. Pour un prototype destiné à des exploitations
de taille moyenne, **nous retenons l'API cloud en premier** : coût de démarrage
minimal, une seule instance à maintenir, itérations rapides ; l'edge devient
pertinent à l'échelle industrielle où la latence et la résilience réseau
comptent.

### Contraintes techniques, financières et de maintenance

Techniques : calibration capteurs (poste dominant), disponibilité réseau en
zone rurale — atténuée par une mémoire tampon sur la passerelle, qui conserve
les trames validées et les rejoue à la reconnexion —, versionnement couplé
modèle-transformations. L'ordre de grandeur nous rassure sur la capacité :
cinquante bassins à un relevé par minute représentent moins d'une requête
par seconde, très en deçà d'une instance unique dont l'inférence prend une
dizaine de millisecondes ; le passage au multi-instance ne se justifierait
qu'avec plusieurs exploitations connectées. Financières : coût d'entrée
faible (API + capteurs existants), modèle économique par abonnement par
bassin, point mort dépendant du taux d'adoption — un chiffrage précis exige
le pilote terrain et des devis capteurs, que le prototype ne prétend pas
fournir. Maintenance : monitoring de dérive des données (distribution des
mesures qui change avec les saisons), réentraînement périodique supervisé
par un expert, tests de non-régression automatisés (déjà en place dans ce
dépôt : 59 tests, CI à chaque push).

### Démonstration fonctionnelle

La démonstration réalisée est une **API FastAPI fonctionnelle** : quatre
endpoints (/health, /model-info, /predict, /predict-batch), chaque prédiction
accompagnée de sa confiance et des avertissements d'extrapolation. Elle
permet de vérifier trois choses : que le pipeline exporté (joblib) reproduit
exactement les performances mesurées (ligne 2900 du jeu → classe 0,
confiance > 0,99) ; que le service répond en conditions réelles de charge
(tests d'endpoints intégrés à la CI) ; que les garanties de sécurité
d'usage (rejet des valeurs hors plage, abstention sous le seuil de
confiance) sont implémentées et testées.

# Discussion générale

Les trois activités ont été menées sur des jeux de natures différentes — mesures
physico-chimiques étiquetées, caractéristiques commerciales de poissons, relevés
environnementaux sans étiquette — mais elles convergent sur un même enseignement
pour AquaSentinel : les modèles apprennent des relations réelles et exploitables
dans le périmètre des données observées, et leur valeur opérationnelle dépend
davantage de la qualité métrologique et de la fraîcheur des mesures que du choix
de l'algorithme.

La comparaison des niveaux de preuve éclairerait mal si elle juxtaposait les
scores : 98,72 % de bonnes prédictions en classification, R² de 70,07 % en
régression et coefficient de silhouette de 0,40 en clustering mesurent des
choses différentes. Le premier
mesure la reconstruction de seuils de génération sur un jeu synthétique —
l'avertissement scientifique du rapport en limite la portée. Le deuxième
quantifie une relation commerciale (le poids porte l'essentiel du prix, MAPE
10,66 % sur le test) que seule la validation sur un vrai marché confirmerait.
Le troisième décrit une structure réelle des bassins, sans vérité terrain pour
la valider : le coefficient de 0,40 situe des régimes progressifs plutôt que
des groupes tranchés. La prudence d'interprétation doit donc être graduée :
confiance technique élevée sur la classification, confiance relative sur la
régression, hypothèse de travail forte sur le clustering.

Un second point commun mérite d'être explicite : l'importance de l'incertitude
chiffrée. Les intervalles bootstrap à 95 % de la Random Forest (F1 macro entre
97,91 % et 99,42 %) et l'écart-type de validation croisée de la régression
(± 2,31 points de pourcentage de R²) transforment un score ponctuel en fourchette défendable
devant un exploitant : la classification alerte de façon fiable, l'estimation
de prix se donne comme un ordre de grandeur (± 42 TL en moyenne) et non comme
une promesse. Cette graduation alimente directement les règles de service de la
Partie IV — seuil de confiance de 99 %, abstention au-dessous, typologie présentée
comme indicateur et non comme verdict.

Enfin, les trois études partagent la même frontière : aucune ne démontre une
généralisation hors des plages d'entraînement. Les variables structurantes
(température, charge organique, poids) sont physiquement stables, ce qui est
rassurant, mais les modèles devront être réentraînés sur des mesures locales
avant toute décision d'exploitation réelle. C'est le coût d'entrée assumé du
prototype, et le premier poste du plan de déploiement.

# Conclusion générale

Notre projet démontre la faisabilité technique des trois briques du service
AquaSentinel. La **classification** de la qualité de l'eau atteint 98,72 %
de bonnes prédictions (Random Forest, F1 macro 98,73 % confirmé par
validation croisée à 99,22 % ± 0,52 point) et suffit à
déclencher des alertes graduées ; l'**estimation de prix** par régression
linéaire (MAE 42,12 TL, R² 70,07 %) donne à l'éleveur un repère objectif de
négociation fondé presque uniquement sur le poids (≈ 493,80 TL par
kilogramme supplémentaire, à distinguer du prix moyen observé de ≈ 864
TL/kg) ; la
**typologie de bassins** par K-Means (coefficient de silhouette 0,40) sépare eaux saines,
intermédiaires et dégradées et identifie 1 % de bassins en crise. Ces
résultats, reproductibles de bout en bout (graine 42, notebooks exécutables,
59 tests, CI non-régression à 1e-6), fondent la preuve de concept demandée.

Les limites sont assumées et documentées : jeux synthétiques ou pédagogiques —
les métriques excellentes mesurent la reconstruction des règles de génération,
pas une performance terrain —, dépendance forte à la qualité métrologique, et
généralisation non démontrée hors des plages observées. Les améliorations
envisagées suivent : collecte de données réelles étiquetées avec des
partenaires d'exploitation, réentraînement local par site, couplage de
l'alerte à des recommandations d'action chiffrées, et extension du modèle de
prix à des variables de marché. Le chemin proposé — hybride règles/données,
confiance minimale, abstention — dessine un service honnête : il aide la
décision sans prétendre la remplacer.

# Références bibliographiques

*(Style IEEE. Les références [1]-[2] décrivent le jeu de classification ; les
jeux de régression et de clustering sont des fichiers autorisés distribués
dans le dossier commun du module — aucune URL publique propre n'existe pour
eux, ils sont donc cités via le cahier des charges [3].)*

[1] V. Veeramsetty, R. Arabelli et T. Bernatin, « Aquaculture - Water Quality
Dataset », Mendeley Data, V1, 2024. DOI : 10.17632/y78ty2g293.1. Licence
CC BY 4.0. (Jeu attribué au Groupe 5 : 4 300 observations, 14 variables
physico-chimiques + cible de qualité en 3 classes.)

[2] A. Rahman, G. C. Chung, Y. H. Ng, K. Y. Chan et S. F. Tan, « Few-Shot
Learning-Based Water Quality Classification Under Limited Data Conditions for
Smart Aquaculture Monitoring », *Water*, vol. 18, n° 12, art. 1523, 2026.
DOI : 10.3390/w18121523. (Utilise le même jeu Mendeley ; documente la
construction des étiquettes par seuillage et la distribution
1 400 / 1 400 / 1 500.)

[3] Équipe pédagogique du module Digital Skills et IA, *Cahier des charges
pédagogique — Smart Startup Aquatech*, Université Abdelmalek Essaâdi, FST
Tanger, 2026. (Protocole commun 80/20, graine 42, modèles et hyperparamètres
imposés ; liste des fichiers autorisés : REGRESSION_FishPrice.csv,
CLUSTERING_Pondsdata.csv.)

[4] Équipe pédagogique du module Digital Skills et IA, *Cahier des charges
technique — Smart Startup Aquatech (template de rapport)*, Université
Abdelmalek Essaâdi, FST Tanger, 2026. (Structure des quatre parties, exigences détaillées,
tableaux attendus.)

[5] F. Pedregosa, G. Varoquaux *et al.*, « Scikit-learn: Machine Learning in
Python », *Journal of Machine Learning Research*, vol. 12, pp. 2825-2830,
2011. (Bibliothèque des trois activités.)

[6] T. Hastie, R. Tibshirani et J. Friedman, *The Elements of Statistical
Learning*, 2ᵉ éd. New York : Springer, 2009. (Fondements : linéaires,
arbres, voisinage.)

[7] L. Breiman, « Random Forests », *Machine Learning*, vol. 45, n° 1,
pp. 5-32, 2001. (Modèle retenu pour la classification.)

[8] J. MacQueen, « Some methods for classification and analysis of
multivariate observations », in *Proc. Fifth Berkeley Symposium on
Mathematical Statistics and Probability*, vol. 1, Berkeley : University of
California Press, 1967, pp. 281-297. (K-Means ; actes imprimés.)

[9] P. J. Rousseeuw, « Silhouettes: A graphical aid to the interpretation and
validation of cluster analysis », *Journal of Computational and Applied
Mathematics*, vol. 20, pp. 53-65, 1987. (Score de silhouette.)

[10] C. E. Boyd et C. S. Tucker, *Pond Aquaculture Water Quality Management*.
Boston, MA : Kluwer Academic Publishers, 1998. (Seuils métier de qualité
d'eau.)

[11] W. H. Kruskal et W. A. Wallis, « Use of ranks in one-criterion variance
analysis », *Journal of the American Statistical Association*, vol. 47,
pp. 583-621, 1952. (Association variables-classe, I.1.)

[12] F. Wilcoxon, « Individual comparisons by ranking methods », *Biometrics
Bulletin*, vol. 1, n° 6, pp. 80-83, 1945. (Comparaison appariée des
modèles, Partie I.)

# Annexes

## Annexe A — Audit du fichier source et extraits de code commentés

L'audit du fichier attribué (section I.1) est mené en lecture brute du XLSX
via openpyxl : diagnostic du défaut de fusion, scission sur le séparateur
point-virgule, puis validation exhaustive contre le CSV officiel —
**0 différence sur 64 500 valeurs**, 0 manquante, 0 doublon. Extraits
commentés (notebook complet dans le dépôt) :

```python
# Lecture brute pour diagnostiquer le défaut de format (15 colonnes fusionnées en une)
wb = openpyxl.load_workbook(CHEMIN_XLSX, read_only=True, data_only=True)
premiere = next(wb.active.iter_rows(values_only=True))
assert len(premiere) == 1
# Scission et reconstruction, puis validation cellule par cellule
diff = (premiere[0].split(";") != attendu_csv)  # 0 différence sur 64 500 valeurs
```

Le même audit existe pour la Partie III : 18 102 lignes brutes, 47 incomplètes
et 2 pH impossibles écartés — 18 053 relevés retenus, décision documentée.

## Annexe B — Matrices de confusion des cinq modèles

Matrices du jeu de test (860 observations) dans
`results/classification/confusion_matrices/` : une par modèle, plus
`cm_finale_avec_totaux`. La lecture exacte : six erreurs entre classes
extrêmes (0↔2) et cinq entre classes adjacentes (1↔2) — c'est elle qui
motive la règle d'abstention de la partie IV. Le seuil de confiance 99 %
est audité dans `results/classification/seuil_confiance_99.json`.

## Annexe C — Reproductibilité et preuves

Graine unique 42 ; jeux consignés par SHA-256 ; notebooks exécutables
(0 erreur) ; 59 tests pytest ; CI rejouant la non-régression à 1e-6 près.
La **matrice de conformité** (`rapport_final/`) croise exigences et preuves :
toutes « Conforme ».
