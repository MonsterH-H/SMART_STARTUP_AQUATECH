# Remerciements

Les auteurs remercient le Pr. Abdellah Azmani (supervision académique), ainsi que
Said Amghar et Houda Lahrache (animation pédagogique), pour le cadre de travail,
les ateliers pratiques et les conseils méthodologiques dispensés tout au long du
module Digital Skills & IA. Leurs retours sur la démarche expérimentale ont
directement orienté la rigueur du protocole présenté dans ce rapport.

# Résumé

AquaSentinel, startup fictive du Groupe 5, propose un service intelligent de
suivi de la qualité de l'eau et d'aide à la valorisation des poissons d'élevage.
Trois activités de Machine Learning fondent la preuve de concept. (1) La
classification, sur 4 300 mesures de 14 paramètres physico-chimiques de bassins,
prédit la classe de qualité de l'eau (excellente, bonne, mauvaise) : cinq modèles
imposés sont comparés et la Random Forest atteint 98,72 % d'accuracy sur le jeu de
test, confirmée par validation croisée (99,22 % ± 0,52 point de F1 macro). (2) La
régression, sur 2 281 poissons, estime le prix en livres turques à partir de huit
caractéristiques : parmi les trois modèles obligatoires, la régression linéaire
est retenue (MAE 42,12 TL, R² 70,07 %), le prix dépendant quasi exclusivement du
poids. (3) Le clustering, sur 18 053 mesures de bassins sans étiquette, identifie
par K-Means trois régimes de qualité (silhouette 40,41 %) : sain, intermédiaire,
dégradé. Les résultats alimentent une architecture de déploiement à base de
capteurs IoT et d'API de prédiction, dont une démonstration fonctionnelle est
réalisée. Les limites sont discutées : données synthétiques ou pédagogiques,
généralisation non démontrée, dépendance à la qualité métrologique des capteurs.

# Sommaire

Remerciements / Résumé / Sommaire / Liste des figures / Liste des tableaux /
Liste des abréviations — puis : Introduction générale ; Présentation de la
startup ; I. Classification ; II. Régression ; III. Clustering ; IV. Innovation et
déploiement ; Conclusion générale ; Références bibliographiques ; Annexes.

# Introduction générale

L'aquaculture intensive repose sur un équilibre fragile : la qualité de l'eau
détermine la survie, la croissance et la valeur marchande des poissons, tandis que
la valorisation des lots dépend de caractéristiques mesurables au moment de la
vente. Or, dans la majorité des exploitations, ces décisions — intervene sur un
bassin, retirer un lot, fixer un prix — reposent encore sur l'expérience de
l'éleveur plutôt que sur des données consolidées. Le projet Smart Startup Aquatech
demande d'endosser le rôle de fondateurs d'une startup pour répondre à ce besoin
avec le Machine Learning.

Ce rapport présente le travail du Groupe 5 autour de trois activités distinctes :
la **classification** de la qualité de l'eau (prédiction d'une catégorie),
la **régression** du prix du poisson (estimation d'une grandeur continue) et le
**clustering** de bassins (découverte de profils sans étiquette). Chaque activité
suit la démarche imposée par le cahier des charges : identification de la source,
analyse exploratoire, prétraitement justifié, modèles et paramètres fixés,
évaluation honnête et interprétation métier. Les trois expérimentations sont
reproductibles — notebooks exécutables de bout en bout, graine fixée à 42, tests
automatisés — et leurs chiffres proviennent exclusivement des exécutions réelles.

La suite du document présente d'abord la startup AquaSentinel et son
positionnement (section suivante), puis traite les trois activités en respectant
la structure du template institutionnel : Partie I pour la classification, Partie
II pour la régression, Partie III pour le clustering et son exercice théorique,
Partie IV pour l'innovation et le déploiement. Une conclusion générale relie les
résultats au concept de startup, avant les références et les annexes.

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

*Bandereau : pages 4 à 7 du template — 21 questions.*

## I.1 Analyse exploratoire des données

### Question 1 — Source du fichier et contexte aquacole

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

### Question 2 — Observations, colonnes et structure

Le jeu contient **4 300 observations et 15 colonnes** (14 variables explicatives
numériques + 1 cible entière). Le fichier Excel attribué présentait un défaut de
format — les 15 colonnes fusionnées en une colonne textuelle séparée par des
points-virgules. La structure a été reconstruite par scission puis **validée
cellule par cellule** contre le CSV officiel : 0 différence sur les 64 500
valeurs. Le code d'audit (lecture brute via openpyxl, scission, comparaison) et
ses sorties figurent dans le notebook et l'annexe A.

### Question 3 — Variables explicatives, cible et distribution des classes

Les 14 variables explicatives sont toutes quantitatives continues ; la cible
`Water_Quality` est catégorielle ordinale (0, 1, 2). Les rôles sont classiques :
les mesures physico-chimiques forment la matrice X, la classe forme le vecteur
y. La distribution des classes est quasi équilibrée : 1 400 (32,6 %), 1 400
(32,6 %) et 1 500 (34,9 %) — figure 03 du rapport.

### Question 4 — Déséquilibre des classes et piège de l'accuracy

| Classe | Effectif | Part ( %) | Commentaire |
|---|---|---|---|
| 0 — excellente | 1 400 | 32,56 | référence de base |
| 1 — bonne | 1 400 | 32,56 | classes 0 et 1 équilibrées |
| 2 — mauvaise | 1 500 | 34,88 | légèrement majoritaire |

Les classes sont quasi équilibrées : la stratification du partage (Question 12)
suffit à garantir des effectifs comparables dans les jeux. L'accuracy seule
resterait trompeuse malgré tout : un modèle qui prédit systématiquement la
classe 2 atteindrait 34,9 % d'accuracy sans aucune valeur opérationnelle, et une
accuracy globale élevée peut masquer une classe systématiquement mal reconnue.
C'est pourquoi l'évaluation mobilise la précision, le rappel et le F1 **par
classe**, puis leurs moyennes macro, en plus de la matrice de confusion.

### Question 5 — Statistiques de deux variables numériques

| Statistique | Temp (unité non précisée) | DO (mg/L) | Interprétation métier |
|---|---|---|---|
| Moyenne | 25,70 | 5,30 | DO moyen au-dessus du seuil de stress (4 mg/L) |
| Écart-type | 9,67 | 1,83 | Température très dispersée — bassins chauds et froids mêlés |
| Médiane | 25,05 | 5,00 | distributions étalées vers la droite (asymétrie 2,53 / 1,11) |
| Min / max | 0,19 / 84,25 | 0,13 / 14,97 | valeurs extrêmes : minima critiques, maxima hors normes |
| Q1 / Q3 | 19,78 / 30,28 | 3,98 / 6,52 | un quart des relevés sous 3,98 mg/L de DO |

La moyenne et l'écart-type révèlent une exploitation aux conditions très
variables : l'écart-type de la température (9,67) et son maximum (84,25)
signalent des relevés chauds extrêmes — probablement des mesures en zone
tropicale ou des incidents — tandis qu'un quart des bassins vit sous
3,98 mg/L d'oxygène, à la limite du stress : ce sont précisément les situations
où l'alerte automatique a le plus de valeur.

### Question 6 — Carte thermique des corrélations

La carte thermique (figure 04) des 14 variables révèle des blocs structurés :
température et oxygène dissous corrélés négativement (l'eau chaude retient
moins d'oxygène), dureté-calcium-alcalinité fortement liées (géochimie du
bassin), et le plancton lié positivement aux nutriments. Ces relations sont
physiquement attendues et confirment la cohérence des mesures ; elles
annoncent aussi la multicolinéarité prise en compte lors de l'analyse.

### Question 7 — Variables liées à la classe

Pour une cible catégorielle face à des explicatives continues, la comparaison
des distributions par classe (boxplots, figure 05) et un test non paramétrique
de Kruskal-Wallis complété par l'information mutuelle ont été retenus : les
distributions étant étagées par classe, le test vérifie que l'écart n'est pas
dû au hasard et l'information mutuelle quantifie l'apport de chaque variable
sans hypothèse de linéarité. Résultat : DO, BOD, CO₂, ammoniac et plancton sont
les variables les plus discriminantes ; l'interprétation métier est directe —
ce sont les indicateurs classiques de la charge organique et de l'eutrophisation.

## I.2 Qualité des données et prétraitement

### Question 8 — Valeurs manquantes et doublons

| Colonne / problème | Manquantes / doublons | Décision | Justification |
|---|---|---|---|
| aucune des 15 | 0 manquante | rien à imputer | complétude vérifiée par audit |
| toutes colonnes | 0 doublon strict | rien à supprimer | les quasi-doublons (distance min 0,21) sont des mesures proches mais distinctes |

L'audit a confirmé l'absence totale de valeurs manquantes et de doublons. Si des
manquantes étaient apparues, l'imputation aurait été ajustée sur le seul
entraînement (prévention des fuites) ; ici le gain eût été nul.

### Question 9 — Bibliothèques utilisées

`pandas` et `numpy` (manipulation, calcul), `openpyxl` (lecture brute du XLSX),
`matplotlib` et `seaborn` (visualisation), `scipy` (tests statistiques),
`scikit-learn` (pipelines, modèles, métriques, validation croisée),
`joblib` (persistance des artefacts). Chaque bibliothèque sert une étape
clairement délimitée du protocole.

### Question 10 — Transformations et encodage

Toutes les explicatives étant numériques, aucun encodage de catégories n'était
requis. Le jeu validé servant directement d'entrée, aucune variable n'a été
retirée de X : les 14 variables sont conservées, y compris celles liées entre
elles, car les modèles retenus (arbres, forêts) sont insensibles à la
multicolinéarité et les modèles linéaires servent de comparaison. La seule
transformation « apprenante » est la standardisation (Question 11), intégrée
dans les pipelines.

### Question 11 — Standardisation exigée et effet des échelles

Le cahier pédagogique impose `StandardScaler` (score z) avant KNN et régression
logistique, et avant K-Means pour la Partie III. KNN et la régression logistique
comparent ou pondèrent les variables : sans standardisation, le plancton (milliers
d'unités) écraserait le pH (unités) dans le calcul des distances ou des
coefficients. Les modèles à arbres, eux, fondent leurs décisions sur des seuils
par variable et sont insensibles aux échelles.

### Question 12 — Dimensions et rôles des paramètres de partage

Le partage stratifié 80/20 donne **X_train : 3 440 lignes**, **X_test : 860**,
y_train et y_test de dimensions correspondantes. `random_state = 42` fixe
l'aléa du tirage pour la reproductibilité (le même jeu redonné, la même
découpe). `stratify = y` maintient la répartition des classes (32,6 / 32,6 /
34,9 %) dans chaque jeu : indispensable ici pour que le test mesure
équitablement chaque classe.

## I.3 Description du pipeline

### Question 13 — Tableau du pipeline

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

### Question 14 — Principe des modèles et hyperparamètres

- **KNN (k=5)** : classe un poisson d'eau selon la majorité des 5 mesures les plus
  proches ; impose la standardisation ; k=5 imposé.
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

### Question 15 — Transformation, entraînement, prédiction

Trois opérations distinctes dans le pipeline : la **transformation**
(StandardScaler apprend moyenne et écart-type sur l'entraînement, puis recentre
et réduit chaque observation), l'**entraînement** (le modèle apprend ses
paramètres sur les données transformées) et la **prédiction** (une nouvelle
observation traverse le pipeline — transformation appliquée avec les paramètres
déjà appris, puis décision du modèle). L'exemple complet : à la ligne 2900 du
jeu (température 26,0, DO 5,5...), le pipeline transforme, la forêt vote et
renvoie classe 0 avec confiance > 0,99 — reproductible par script et par API.
