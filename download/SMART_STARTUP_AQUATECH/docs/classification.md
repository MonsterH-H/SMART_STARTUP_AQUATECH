# Rapport de projet appliqué — Smart Startup Aquatech

## Partie I — Classification de la qualité de l'eau en aquaculture

| | |
|---|---|
| **Module** | Digital Skills & IA — cycle d'ingénieur IAGE, filière Aquaculture et Gestion des Exploitations |
| **Groupe** | Groupe 5 — startup fictive « AquaSentinel » |
| **Année universitaire** | 2026–2027 |
| **Jeu de données attribué** | `CLASSIFICATION_Groupe5_AquacultureWaterQuality.xlsx` |
| **Livrables associés** | `notebooks/classification_aquaculture.ipynb` (exécuté de bout en bout), `figures/` (16 figures, 300 DPI), `results/` (41 fichiers), `models/` (artefacts joblib + `model_metadata.json`), `src/aqua_ml/` (paquet Python), `scripts/` (CLI train/evaluate/export/predict), `api/` (FastAPI), `tests/` (33 tests pytest), `references/bibliographie.md`, `README.md` |

> **Avertissement d'intégrité scientifique** : tous les chiffres, tableaux et figures de ce rapport
> proviennent exclusivement de l'exécution réelle du notebook `notebooks/classification_aquaculture.ipynb`
> (61 cellules de code exécutées sans erreur, graine aléatoire 42). Les interprétations distinguent
> explicitement (a) les faits démontrés par les données, (b) les informations documentées par la
> source du jeu de données, et (c) les connaissances scientifiques générales citées en bibliographie.

---

## Table des matières

1. Introduction
2. Contexte du projet et concept de startup
3. Problématique et objectifs
4. Présentation du dataset
5. Méthodologie et protocole expérimental
6. **I.1 Analyse exploratoire des données (questions 1 à 7)**
7. **I.2 Qualité des données et prétraitement (questions 8 à 12)**
8. **I.3 Description du pipeline (question 13)**
9. **I.4 Modélisation (questions 14 et 15) et recherche expérimentale V0–V7**
10. **I.5 Évaluation des modèles (questions 16 et 17)**
11. **I.6 Vérification mathématique des métriques (questions 18 et 19)**
12. Explicabilité et importance des variables
13. **I.7 Interprétation, limites et recommandations (questions 20 et 21)**
14. Conclusion générale
15. Bibliographie (style IEEE)
16. Annexes (conformité aux 21 questions, tableau des expérimentations, erreurs, environnement)

**Liste des figures.** Figure 1 : boîtes à moustaches et valeurs atypiques (`01_boxplots_outliers.png`) ·
Figure 2 : histogrammes et densités (`02_distributions_histogrammes.png`) · Figure 3 : répartition des
classes (`03_distribution_classes.png`) · Figure 4 : carte thermique des corrélations
(`04_correlation_heatmap.png`) · Figure 5 : distributions par classe (`05_boxplots_par_classe.png`) ·
Figure 6 : profils moyens normalisés (`06_profils_moyens_classes.png`) · Figure 7 : comparaison des
modèles (`07_comparaison_modeles.png`) · Figure 8 : matrices de confusion (`08_matrices_confusion_tous.png`) ·
Figure 9 : importances du Random Forest (`09_feature_importance_rf.png`) · Figure 10 : arbre de décision
(`10_arbre_decision_visuel.png`) · Figure 11 : courbes d'apprentissage · Figure 12 : courbes de
validation · Figure 13 : analyse des erreurs · Figure 14 : intervalles bootstrap · Figure 15 : stabilité
des importances · Figure 16 : synthèse des expérimentations.

**Liste des tableaux.** Tableau 1 : correspondance des variables · Tableau 2 : distribution des
classes · Tableau 3 : statistiques de deux variables (question 5) · Tableau 4 : associations
variable–cible · Tableau 5 : audit de qualité · Tableau 6 : bibliothèques · Tableau 7 : dimensions et
représentation après séparation · Tableau 8 : pipeline (question 13) · Tableau 9 : modèles et
hyperparamètres · Tableau 10 : métriques des cinq modèles · Tableau 11 : validation croisée ·
Tableau 12 : expérimentations V1–V6 · Tableau 13 : classement final V7 · Tableau 14 : matrice de
confusion du modèle final · Tableau 15 : calculs manuels par classe · Tableau 16 : comparaison
manuel/scikit-learn · Tableau 17 : importances des variables · Tableau 18 : robustesse au bruit ·
Tableau 19 : erreurs du modèle final · Tableau A1 : conformité aux 21 questions · Tableau B1 : suivi
expérimental V0–V7 · Tableau A2 : environnement et compétences mobilisées.

---

## 1. Introduction

La surveillance de la qualité de l'eau constitue le poste critique de toute exploitation aquacole :
la physico-chimie du bassin conditionne la survie, la croissance et la santé des poissons, et les
dérives mortelles peuvent s'installer en quelques heures. Ce rapport présente la **Partie I —
Classification** du projet Smart Startup Aquatech conduite par le Groupe 5 : la construction,
l'évaluation et la défense scientifique d'un modèle prédisant la **classe de qualité de l'eau** à
partir de quatorze paramètres physico-chimiques mesurés. Le travail couvre l'intégralité des
exigences des deux cahiers des charges : audit du fichier (dont un défaut de format Excel corrigé et
validé), analyse exploratoire, préparation sans fuite de données, les cinq modèles imposés,
validation croisée, recherche expérimentale organisée en versions (V0 à V7), vérification
mathématique manuelle des métriques, explicabilité, interprétation aquacole et analyse critique des
limites. Chacune des **21 questions** du cahier des charges technique est traitée dans son ordre et
dans sa formulation exacte (sections I.1 à I.7).

## 2. Contexte du projet et concept de startup

Dans le cadre du module, l'équipe incarne la startup fictive **AquaSentinel**, qui conçoit un service
de surveillance intelligente de la qualité de l'eau pour les exploitations aquacoles. Le concept
vise des utilisateurs concrets : gestionnaires de bassins et techniciens d'exploitation, qui
n'ont ni le temps ni les moyens d'interpréter manuellement quatorze paramètres de mesure. Le
service envisagé combine des capteurs IoT, un moteur de classification automatique et un tableau de
bord avec alertes ; la présente étude fournit la **preuve de concept** de ce moteur — et, tout
autant, l'analyse honnête de ce qu'il ne prouve pas (section I.7 et annexe).

## 3. Problématique et objectifs

**Problématique.** Peut-on prédire la classe de qualité de l'eau (variable `Water Quality`, trois
modalités) à partir d'une mesure ponctuelle de quatorze paramètres physico-chimiques, avec un
niveau de fiabilité suffisant pour alerter utilement un exploitant ?

**Objectifs opérationnels.** (1) Auditer et fiabiliser le fichier attribué ; (2) caractériser les
relations variables–cible ; (3) entraîner les cinq modèles imposés avec le protocole 80/20
stratifié, `random_state=42` ; (4) diagnostiquer sur/sous-apprentissage par validation croisée,
courbes d'apprentissage et de validation ; (5) mener une recherche expérimentale honnête au-delà de
la baseline sans jamais la remplacer ; (6) vérifier les métriques à la main ; (7) expliciter le
modèle ; (8) formuler limites et conditions de déploiement. **Objectif scientifique transversal** :
ne jamais présenter un résultat non exécuté ni une interprétation dépassant les données.

## 4. Présentation du dataset

Le fichier attribué au Groupe 5 est `CLASSIFICATION_Groupe5_AquacultureWaterQuality.xlsx`. Il est
identique au jeu de données public **« Aquaculture - Water Quality Dataset »** publié sur Mendeley
Data par V. Veeramsetty, R. Arabelli et T. Bernatin (V1, 2024, DOI : 10.17632/y78ty2g293.1, licence
CC BY 4.0) [1] — identifié par recoupement vérifiable : mêmes 4 300 observations, mêmes quatorze
variables, même distribution de classes (1 400 / 1 400 / 1 500). Deux éléments documentés par cette
source encadrent toute l'interprétation :

- le jeu de données est **synthétique** : « préparé à partir des valeurs seuils de chaque variable
  pour les plages acceptable, souhaitable et de stress pour la croissance des poissons en bassin » [1] ;
- la cible est documentée comme **classe de qualité de l'eau**, avec la correspondance 0 = qualité
  excellente, 1 = bonne, 2 = mauvaise (1 400 / 1 400 / 1 500 observations) [1] ; un article évalué par
  les pairs utilisant ce même jeu précise que les étiquettes ont été construites par seuillage d'un
  indice de qualité (WQI) et n'ont pas été modifiées [2].

Cette correspondance entre modalités et niveaux de qualité est donc **documentée**, mais elle ne
provient pas du fichier lui-même : nous parlerons des « classes 0, 1, 2 » dans les analyses et
rappellerons la correspondance citée chaque fois qu'elle sert une interprétation métier.

Le jeu ne mentionne ni espèce élevée, ni site, ni saison, ni protocole de mesure : aucune
interprétation ne sera donc formulée sur ces éléments absents.

## 5. Méthodologie et protocole expérimental

**Protocole imposé** (cahier pédagogique) : séparation 80/20 (`test_size=0.2`), reproductibilité
(`random_state=42`), stratification (`stratify=y`), standardisation `StandardScaler` exigée avant
KNN et régression logistique, ajustement des transformations sur les seules données
d'entraînement, jeu de test réservé à l'évaluation finale. Les cinq modèles autorisés sont
entraînés avec leurs hyperparamètres imposés (le cahier demande « au moins trois » ; les cinq ont
été réalisés). Les métriques minimales — accuracy, précision, rappel, F1 macro, matrices de
confusion — sont calculées pour chaque modèle.

**Extension expérimentale** (recherche au-delà de la baseline) : la baseline officielle V0 est
conservée intacte comme référence. Les versions V1 (qualité des données), V2 (valeurs extrêmes),
V3 (feature engineering), V4 (sélection de variables), V5 (GridSearchCV), V6 (modèles
complémentaires) et V7 (sélection finale) sont évaluées **uniquement** par validation croisée
stratifiée à 5 folds sur le jeu d'entraînement — les mêmes folds pour toutes les comparaisons —
puis le pipeline final retenu est évalué **une seule fois** sur le test resté intact. Un test
apparié de Wilcoxon (seuil 5 %) protège la sélection contre des gains de score non significatifs ;
une validation croisée **imbriquée** (5 folds externes × 5 internes, grille compacte) estime la
performance non biaisée du processus complet de réglage. Les symétries de comparaison (bootstrap,
McNemar, audit de quasi-doublons, robustesse au bruit) complètent le diagnostic. Tous les résultats
sont reproductibles : graine 42, environnement figé consigné dans `results/experiment_metadata.json`.

---

## 6. Partie I.1 — Analyse exploratoire des données

### Question 1. *Quelle est la source du fichier attribué à votre groupe ? Dans quel contexte aquacole s'inscrit-il et quelle catégorie cherchez-vous à prédire ?*

**Démarche.** La source a été établie en deux temps : (a) le fichier est celui **attribué au Groupe 5**
par l'équipe pédagogique (« Classification de la qualité de l'eau », mission du Groupe 5 dans le
cahier pédagogique) ; (b) l'identification de la source publique a été faite par recoupement
vérifiable (effectifs, variables, distribution des classes) avec le jeu Mendeley Data
10.17632/y78ty2g293.1 [1], complété par la lecture du dépôt et de l'article [2] qui l'utilise.

**Catégorie prédite.** La cible est la **classe de qualité de l'eau** (`Water Quality`) — une
catégorie qualitative à trois modalités (0, 1, 2) que la source documente comme excellente, bonne
et mauvaise qualité [1]. Le contexte aquacole est celui de la **croissance des poissons en bassin** :
la description officielle du jeu indique que les plages de valeurs ont été construites autour de
plages acceptables, souhaitables et de stress pour la croissance des poissons [1].

**Conclusion partielle.** Nous prédisons une catégorie de qualité d'eau de bassin d'élevage à partir
de quatorze paramètres physico-chimiques ; l'origine synthétique du jeu et la construction de la
cible par seuils seront déterminantes pour l'interprétation des performances (sections I.1.7,
explicabilité et I.7).

### Question 2. *Combien d'observations et de colonnes contient le fichier ? Présentez sa structure à l'aide du code Python utilisé et des sorties obtenues.*

**Démarche.** Le fichier Excel attribué a d'abord été ouvert **brut** avec `openpyxl` (sans
interprétation automatique), révélant un défaut de format classique : la feuille unique `in`
contient **4 301 lignes × 1 colonne**, chaque ligne étant une chaîne de texte où les valeurs sont
séparées par des virgules — les 15 colonnes réelles sont donc fusionnées dans une colonne textuelle
unique. Le séparateur a été vérifié (virgule), les colonnes reconstruites par scission (`str.split(",")`)
et la reconstruction **validée** : le tableau reconstruit coïncide cellule par cellule (0 cellule
différente sur 64 500) avec le fichier CSV fourni, chargé par `pandas.read_csv`.

**Sorties obtenues (notebook, section 2)** : tableau reconstruit depuis le XLSX : (4300, 15) ;
tableau chargé depuis le CSV : (4300, 15) ; concordance totale vérifiée. Les noms de variables ont
ensuite été nettoyés sans perte de sens (Tableau 1) : suppression du caractère parasite à la fin de
« pH` », des espaces parasites et des parenthèses ; les unités portées par les noms d'origine sont
conservées dans la table de correspondance (`results/correspondance_variables.csv`).

**Tableau 1 — Correspondance des variables** (extrait ; table complète dans le notebook).

| Nom d'origine | Nom nettoyé | Signification |
|---|---|---|
| `Temp` | `Temp` | Température (unité non précisée dans le fichier ; °C présumés, cf. [1]) |
| `Turbidity (cm)` | `Turbidity_cm` | Turbidité/transparence en cm (une lecture au disque de Secchi est suggérée par l'unité, sans certitude documentée) |
| `DO(mg/L)` | `DO_mgL` | Oxygène dissous (mg/L) |
| `BOD (mg/L)` | `BOD_mgL` | Demande biochimique en oxygène (mg/L) |
| `CO2` | `CO2` | Dioxyde de carbone (unité non précisée ; mg/L présumés) |
| `pH\`` | `pH` | Potentiel hydrogène |
| `Alkalinity (mg L-1 )` | `Alkalinity_mgL` | Alcalinité totale (mg/L) |
| `Hardness (mg L-1 )` | `Hardness_mgL` | Dureté totale (mg/L) |
| `Calcium (mg L-1 )` | `Calcium_mgL` | Calcium (mg/L) |
| `Ammonia (mg L-1 )` | `Ammonia_mgL` | Ammoniac (mg/L) |
| `Nitrite (mg L-1 )` | `Nitrite_mgL` | Nitrite (mg/L) |
| `Phosphorus (mg L-1 )` | `Phosphorus_mgL` | Phosphore (mg/L) |
| `H2S (mg L-1 )` | `H2S_mgL` | Sulfure d'hydrogène (mg/L) |
| `Plankton (No. L-1)` | `Plankton_noL` | Plancton (nombre par litre) |
| `Water Quality` | `Water_Quality` | **Cible** : classe de qualité (0, 1, 2) |

**Réponse.** Le fichier contient **4 300 observations et 15 colonnes** (14 variables explicatives
numériques + 1 cible entière). Tous les types sont numériques après conversion contrôlée ; aucune
valeur n'a été inventée par le nettoyage, qui ne porte que sur les noms.

### Question 3. *Quelles sont les variables explicatives et la cible ? Indiquez leur type et leur rôle, puis représentez graphiquement la distribution des classes.*

**Démarche et choix.** Les 14 variables physico-chimiques forment **X** ; leur rôle est de décrire
l'état du bassin (température, turbidité, oxygénation, charge organique, azote minéral, phosphore,
sulfures, dureté/alcalinité, plancton). La cible **y** est `Water_Quality` (entier, trois modalités),
prédite et jamais utilisée comme entrée. Toutes les variables explicatives sont **quantitatives
continues** ; la cible est **qualitative nominale-ordinale** (trois modalités).

**Distribution des classes** (notebook, section 4.1 ; Figure 3). L'effectif de chaque classe a été
compté et représenté en diagramme en barres annoté (effectifs et pourcentages).

**Tableau 2 — Distribution des classes.**

| Classe | Effectif | Part (%) |
|---|---|---|
| 0 | 1 400 | 32,56 |
| 1 | 1 400 | 32,56 |
| 2 | 1 500 | 34,88 |
| **Total** | **4 300** | **100** |

**Interprétation.** La répartition est quasi uniforme — cohérente avec la description de la source
(1 400 / 1 400 / 1 500) [1]. Aucune transformation des modalités en libellés (« bonne »,
« moyenne », « mauvaise ») n'est appliquée dans le code : la correspondance documentée [1] est
citée à part, et les graphiques parlent de classes 0, 1, 2.

### Question 4. *Les classes sont-elles déséquilibrées ? Comment ce déséquilibre doit-il être pris en compte dans l'évaluation ? Pourquoi l'accuracy seule pourrait-elle être trompeuse ?*

**Démarche.** Diagnostic quantitatif du déséquilibre : rapport classe majoritaire/minoritaire et
parts relatives (Tableau 2).

**Résultat.** Rapport de **1,07** entre la classe la plus fréquente (2, 34,88 %) et la moins
fréquente (0 et 1, 32,56 %) : le jeu est **quasi équilibré** ; il n'y a pas de déséquilibre
significatif.

**Prise en compte dans l'évaluation.** Même en l'absence de déséquilibre, nous avons : (i) conservé
la **stratification** du split (protocole imposé), qui maintient exactement 32,56 % / 32,56 % /
34,88 % dans le train et le test ; (ii) évalué les métriques **macro** (moyenne arithmétique sur les
trois classes, chaque classe pesant 1/3 quel que soit son effectif) en plus de l'accuracy ; (iii)
systématiquement analysé les **métriques par classe** et les matrices de confusion. Les stratégies
de rééquilibrage (suréchantillonnage, SMOTE, `class_weight='balanced'`) ont été écartées : le
déséquilibre mesuré (≤ 7 % relatif) ne les justifie pas, et la section I.5 montre que le modèle
retenu a un rappel homogène (0,989 / 0,993 / 0,980) sans aucune de ces techniques — les tester
serait de la complexité sans bénéfice démontrable.

**Pourquoi l'accuracy seule serait trompeuse.** L'accuracy agrège toutes les classes dans un seul
chiffre pondéré par les effectifs : un modèle qui délaisse complètement la classe 2 (la plus petite
dans de nombreux cas réels) peut conserver une accuracy flatteuse. Nos données en donnent une
démonstration concrète : le KNN atteint 85,6 % d'accuracy globale alors que **41 % des observations
de la classe 2 sont mal classées** (rappel 0,587) ; une accuracy lue seule masquerait totalement ce
défaut. Si, comme le documente la source, la classe 2 est la « mauvaise » qualité, ce sont
précisément les erreurs les plus coûteuses pour un exploitant — d'où le F1 macro (qui chute à
0,848 pour ce même KNN) et le suivi par classe.

### Question 5. *Choisissez deux variables numériques et précisez leurs unités. Calculez les statistiques ci-dessous. Que révèlent notamment la moyenne et l'écart-type dans le contexte du projet ?*

**Choix justifié.** Deux variables emblématiques de la surveillance aquacole ont été retenues :
l'**oxygène dissous** (`DO_mgL`, en mg/L — unité explicite dans le fichier) et la **température**
(`Temp` — unité non précisée dans le fichier ; degrés Celsius présumés au vu de la source [1] ; nous
le signalons plutôt que de l'affirmer).

**Tableau 3 — Statistiques des deux variables (calculées en Python sur n = 4 300).**

| Statistique | Oxygène dissous (mg/L) | Température (°C présumés) |
|---|---|---|
| Moyenne | 5,300 | 25,696 |
| Écart-type | 1,833 | 9,670 |
| Médiane | 5,001 | 25,045 |
| Minimum et maximum | 0,134 – 14,970 | 0,19 – 84,25 |
| Quartiles Q1 et Q3 | 3,980 et 6,521 | 19,778 et 30,275 |

**Interprétation métier.** Pour l'oxygène dissous, la moyenne de 5,30 mg/L se situe dans la zone
généralement considérée comme soutenable pour la plupart des poissons d'élevage ; mais l'écart-type
(± 1,83 mg/L) et le minimum (0,134 mg/L) révèlent des états extrêmes : en dessous d'environ 3 mg/L,
la majorité des espèces cultivées subit un stress respiratoire aigu [3]. La moyenne masque donc des
situations critiques que le service doit précisément détecter. Pour la température, la moyenne
(25,7 °C) correspond à la zone chaude typique de nombreux élevages (par exemple tilapias) [3] ;
mais l'écart-type de 9,67 °C est **considérable** pour un bassin, et l'étendue (0,19 à 84,25 °C)
sort de tout intervalle de survie : ce sont des artefacts de la génération synthétique (plages de
« stress » volontairement étendues, cf. question 1), à ne pas interpréter comme des mesures réelles.
Retenir la moyenne seule, pour l'une comme pour l'autre variable, serait trompeur : la **dispersion**
est ici l'information essentielle.

### Question 6. *Présentez une carte thermique des corrélations entre les variables numériques et interprétez les relations remarquables.*

**Démarche.** La matrice des corrélations de **Pearson** a été calculée sur les 15 colonnes et
représentée en carte thermique annotée (triangle inférieur, `RdBu_r` centré sur 0) — Figure 4
(`04_correlation_heatmap.png`). Les coefficients de **Spearman** complètent la lecture (robustes aux
relations monotones non linéaires), et le **VIF** (facteur d'inflation de la variance) quantifie la
multicolinéarité.

**Relations remarquables entre variables explicatives** (sorties du notebook). La plus forte
liaison est **Nitrite–DBO** (Pearson +0,47 ; Spearman +0,58), suivie de **DO–Turbidité** (−0,35),
**Ammoniac–DBO** (+0,34), **Nitrite–Ammoniac** (+0,32) et **Nitrite–DO** (+0,31). Cet amas cohérent
relie les indicateurs de charge organique et de cycle de l'azote. Le VIF maximal est **1,48** (DBO),
loin du seuil d'inquiétude usuel (> 5) : la **multicolinéarité est limitée**, les coefficients d'un
modèle linéaire ne seront pas déstabilisés, et les modèles d'arbres (peu sensibles aux échelles et
aux redondances) n'en pâtissent pas.

**Relations avec la cible.** Les corrélations avec `Water_Quality` restent **modérées au maximum** :
DBO +0,41 ; Nitrite +0,39 ; Alcalinité +0,36 ; DO +0,31 ; Turbidité −0,27 ; Ammoniac +0,27 ; les
huit autres variables sont sous 0,17. Un cas mérite l'attention : **H2S**, la variable la plus
utilisée par le meilleur modèle (importance d'impureté n° 1, section Explicabilité), n'affiche qu'une
corrélation de Pearson de **+0,03** (et −0,23 en Spearman) avec la cible : sa relation avec la classe
est **non monotone**, structurée par plages — invisible pour un coefficient de corrélation. La carte
thermique prévient donc d'une conclusion erronée fréquente : les faibles corrélations ne signifient
pas l'absence de signal.

### Question 7. *Quelles variables semblent liées à la classe ? Pour une cible catégorielle, comparez les distributions par classe ou utilisez une mesure d'association adaptée. Justifiez le choix de la méthode.*

**Choix de la méthode (justification).** Les distributions étant asymétriques et de variances très
inégalées entre classes (questions 2 et 3 de l'audit ; Figure 2), une ANOVA classique serait mal
spécifiée. Deux mesures complémentaires ont été retenues : (i) le **test de Kruskal-Wallis**
(non paramétrique, compare les distributions par rangs — adapté à la composante de
**localisation**) assorti de l'epsilon carré (taille d'effet) ; (ii) l'**information mutuelle**
(estimateur k-NN), qui capte **toute** dépendance, y compris non monotone ou fondée sur la
dispersion. Les boxplots par classe (Figure 5) appuient la lecture visuelle.

**Tableau 4 — Association variable–cible** (extrait des sorties ; tableau complet dans
`results/association_variables_cible.csv`).

| Variable | H (Kruskal-Wallis) | p | epsilon² | Info. mutuelle (nats) |
|---|---|---|---|---|
| BOD (DBO) | 1 967,4 | < 1e-4 | 0,457 | 0,624 |
| Ammonia (Ammoniac) | 1 961,8 | < 1e-4 | 0,456 | 0,703 |
| H2S | 1 961,0 | < 1e-4 | 0,456 | 0,924 |
| DO (Oxygène dissous) | 1 932,1 | < 1e-4 | 0,449 | 0,588 |
| Nitrite | 1 928,9 | < 1e-4 | 0,448 | 0,482 |
| Turbidity (Turbidité) | 1 917,1 | < 1e-4 | 0,446 | 0,472 |
| Alkalinity (Alcalinité) | 156,5 | < 1e-4 | 0,036 | 0,369 |
| CO2 | 45,0 | < 1e-4 | 0,010 | 0,554 |
| pH | 7,0 | 0,030 | 0,001 | 0,575 |
| Temp (Température) | 0,67 | 0,714 | ≈ 0 | 0,476 |
| Hardness, Calcium, Plankton, Phosphorus | 0,009 – 0,60 | 0,74 – 0,996 | ≈ 0 | 0,456 – 0,585 |

**Résultat principal — un signal à deux composantes.** Six variables ont une association de
localisation massive (H ≈ 1 930–1 970 ; epsilon² ≈ 0,45 ; médianes nettement différentes, par ex.
ammoniac : 0,012 / 0,037 / 0,029 mg/L ; DBO : 1,50 / 4,05 / 2,59 mg/L) : **DBO, ammoniac, H2S,
oxygène dissous, nitrite, turbidité**. Mais les huit autres variables — à test de localisation nul
(température : H = 0,67, p = 0,71) — présentent une information mutuelle **élevée** (0,36 à
0,59 nats). La Figure 5 l'explique : pour ces variables, **c'est la largeur des distributions qui
change** — la classe 0 est concentrée sur un intervalle étroit, la classe 2 s'étale largement —
tandis que leurs moyennes restent comparables. Un test de localisation est aveugle à ce signal de
dispersion ; l'information mutuelle le capte. Ce constat, cohérent avec la génération du jeu par
**plages de valeurs par classe** [1], a deux conséquences méthodologiques suivies dans tout le
reste du travail : les modèles fondés sur des seuils sont avantagés, et **retirer ces huit variables
délétère** (démonstration expérimentale V4, section I.4).

**Conclusion partielle (I.1).** Le fichier est sain (4 300 × 15, aucun manquant, aucun doublon), la
cible est quasi équilibrée, et le signal prédictif est double : fort décalage de localisation sur
six variables « fortes », et fort contraste de dispersion sur les huit autres. La structure
suggère des frontières par intervalles plutôt que des relations linéaires.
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
---

## 10. Partie I.5 — Évaluation des modèles

### Question 16. *Présentez la matrice de confusion de chaque modèle sur le même jeu de test. Identifiez les classes les mieux reconnues et celles qui sont le plus souvent confondues. Proposez une explication métier lorsque les données le permettent.*

**Démarche.** Les cinq matrices de confusion sont calculées sur le **même jeu de test** (860
observations, classes 280/280/300) et présentées côte à côte — **Figure 8**
(`08_matrices_confusion_tous.png`) ; les fichiers CSV sont dans `results/confusion_matrices/`.

**Classes les mieux reconnues.** La **classe 0** est la mieux reconnue en précision par tous les
modèles (1,000 pour KNN, GaussianNB et l'arbre ; 0,989 pour le Random Forest) : son profil
« resserré sur des plages étroites » (I.1, question 7) la rend presque toujours identifiable.
Pour le Random Forest, la classe 1 est la mieux reconnue en rappel (0,993).

**Classes les plus confondues.** KNN et GaussianNB concentrent **toutes** leurs erreurs sur la
**classe 2 vue à tort comme 0 ou 1** (KNN : 124 erreurs sur 124 ; GaussianNB : 112 sur 112) ; la
classe 2, très dispersée (plages de « stress » étendues), partage l'espace des variables avec des
observations dont le profil local ressemble aux classes 0 et 1. Pour l'arbre et le Random Forest,
les confusions restent cantonnées aux paires **2↔0 et 2↔1** (le Random Forest : 3+3 cas 0↔2 et
2+3 cas 1↔2) ; la paire 0↔1 n'est **jamais** confondue par le Random Forest — ces deux classes
étant séparées par des plages disjointes sur plusieurs variables fortes.

**Explication métier (lorsque les données le permettent).** Si l'on retient la correspondance
documentée par la source (0 = excellente, 1 = bonne, 2 = mauvaise qualité [1]), les confusions ont
une lecture opérationnelle asymétrique : confondre « mauvaise » avec « bonne/excellente »
(**fausse alerte manquée**) expose le cheptel, tandis que l'inverse (**fausse alerte**) coûte une
vérification humaine. La concentration des erreurs sur la classe 2 signale donc que KNN et
GaussianNB seraient **inacceptables** pour un service d'alerte — 4 erreurs sur 10 dans la classe à
risque — quand le Random Forest en commet 6 sur 300 (2 %). Cette lecture métier s'appuie sur la
correspondance documentée [1] ; le fichier seul ne suffirait pas à l'établir.

### Question 17. *Calculez les métriques de chaque modèle en Python. Ajoutez une ligne par modèle testé et présentez une figure comparative avec une légende et une interprétation.*

**Tableau 10 — Métriques des cinq modèles de la baseline sur le jeu de test (860 observations)**
(`results/metrics/model_metrics.csv` ; Figure 7).

| Modèle | Accuracy | Précision macro | Rappel macro | F1 macro |
|---|---|---|---|---|
| KNN (k = 5) + StandardScaler | 85,58 % | 88,21 % | 86,22 % | 84,77 % |
| Régression logistique + StandardScaler | 81,40 % | 81,37 % | 81,90 % | 80,80 % |
| Arbre de décision (prof. 5) | 92,33 % | 92,80 % | 92,48 % | 92,41 % |
| GaussianNB (var_smoothing = 1e-9) | 86,98 % | 89,22 % | 87,56 % | 86,40 % |
| Random Forest (100 arbres) | **98,72 %** | **98,73 %** | **98,74 %** | **98,73 %** |

La **figure comparative** demandée (Figure 7, `07_comparaison_modeles.png`) présente, pour chaque
modèle, quatre barres (accuracy, précision macro, rappel macro, F1 macro) avec valeurs numériques,
légende complète et interprétation ci-dessous.

**Interprétation.** Le Random Forest domine nettement et surtout **uniformément** : ses quatre
métriques sont égales à ± 0,02 point de pourcentage près, signe d'un modèle performant sur toutes les classes (rappels :
0,989 / 0,993 / 0,980). L'arbre bridé à 5 niveaux est homogène mais plafonné (0,92). KNN et
GaussianNB affichent un F1 macro nettement inférieur à leur accuracy (0,85 et 0,86 contre 0,86 et
0,87) : le rappel de la classe 2 les pénalise — exactement le défaut que le F1 macro est conçu pour
révéler (question 4). La régression logistique ferme la marche (0,81) : résultat attendu d'un modèle
linéaire face à une structure par plages non monotones (question 6) — l'expérience V3c le confirme
en faisant grimper ce même modèle à 94,15 % en validation croisée dès que des termes d'interaction d'ordre 2 lui
permettent d'exprimer des frontières par intervalles.

**Diagnostic de généralisation complémentaire (validation croisée sur le train uniquement).**

**Tableau 11 — Validation croisée 5 folds stratifiés (entraînement uniquement)**
(`results/metrics/cross_validation.csv`).

| Modèle | F1 macro CV (moy ± std) | Accuracy CV | F1 par fold |
|---|---|---|---|
| KNN (k = 5) | 87,90 % ± 1,46 % | 88,28 % | 87,14 % ; 87,51 % ; 89,18 % ; 89,86 % ; 85,78 % |
| Régression logistique | 82,89 % ± 1,07 % | 83,34 % | 81,52 % ; 83,87 % ; 83,86 % ; 83,57 % ; 81,64 % |
| Arbre (prof. 5) | 91,97 % ± 0,66 % | 91,89 % | 91,51 % ; 91,81 % ; 91,94 % ; 93,24 % ; 91,37 % |
| GaussianNB | 89,14 % ± 1,71 % | 89,42 % | 88,15 % ; 88,97 % ; 90,71 % ; 91,28 % ; 86,58 % |
| Random Forest | **99,22 % ± 0,52 %** | **99,22 %** | 98,42 % ; 98,99 % ; 99,86 % ; 99,71 % ; 99,14 % |

**Diagnostic de sur/sous-apprentissage** (écarts entraînement–test et courbes, figures 11-12) :
l'arbre est légèrement **sous-ajusté** par construction (profondeur 5 imposée ; test 92,33 % >
train 92,06 %, et la courbe de validation montre un gain jusqu'à une profondeur de 9-11) ; le KNN
présente un surapprentissage modéré (écart 0,053) ; la régression logistique est sous-ajustée
**structurellement** (hypothèse de linéarité, pas un problème de quantité de données) ; le Random
Forest affiche un entraînement parfait (1,000) mais une CV à 0,992 ± 0,005 — un écart inférieur à
1 point et une excellente CV : ce score d'entraînement reflète la variance des arbres profonds
agrégés, **pas un surapprentissage pathologique**, comme le confirment la validation croisée
imbriquée (99,28 % ± 0,44 point) et la stabilité inter-folds.

**Résultats de la recherche expérimentale (V1 à V6).** Chaque hypothèse a été testée sur les mêmes
folds ; le Tableau 12 résume les variantes et les décisions (détails complets et gains dans
`results/experiments/experiments_v1_v4.csv`, `results/experiments/experiments_v5_v7.csv` ; visualisation Figure 16).

**Tableau 12 — Expérimentations V1–V6 (F1 macro en validation croisée, train uniquement).**

| Version | Hypothèse / modification | Modèle | F1 macro CV (moy ± std) | Gain vs baseline RF (99,22 %) | Décision |
|---|---|---|---|---|---|
| V1-a | RobustScaler au lieu de StandardScaler | KNN | 88,30 % ± 1,38 % | −10,9 points | Retenu pour la grille V5 du KNN (meilleur scaler pour KNN) |
| V1-b/c | log1p (+ Standard ou Robust) | KNN | 87,02 % / 87,35 % | −12,0 points | Rejeté (dégrade KNN) |
| V1-d | log1p avant GaussianNB | GaussianNB | 90,15 % ± 1,84 % | −9,1 points | Amélioration réelle du modèle (+1,0 point) ; ne change pas la hiérarchie |
| V1-e | log1p pour la régression logistique | LogReg | 84,00 % ± 1,15 % | −15,2 points | Idem (+1,1 points) |
| V2-a/b | Winsorisation k = 3 / k = 1,5 | KNN | 88,26 % / 86,17 % | −11,0 / −13,1 points | **Rejeté** : la winsorisation agressive dégrade (les extrêmes informent la classe 2) |
| V2-c | Winsorisation k = 3 avant RF | RF | 99,22 % ± 0,52 % | 0,0 point | Neutre — arbres insensibles aux échelles/queues |
| V2-d/e | Suppression des pH > 14 (train seul) | KNN / RF | 88,09 % / 99,22 % ± 0,30 % | — / −0,0 points point | Quasi neutre ; **aucune suppression retenue** dans le pipeline final |
| V3-a/b | Ratios Ca/dureté, Ca/alcalinité, DO×DBO | KNN / RF | 87,64 % / 99,31 % ± 0,42 % | −11,6 / **+10,0 points point** | **Rejeté** : gain dans le bruit ; la génération n'a pas introduit de dépendance exploitable |
| V3-c | Polynômes d'ordre 2 | LogReg | **94,15 % ± 0,67 %** | −5,1 points | Retenu comme **preuve de non-linéarité** (+11,0 points pour ce modèle) |
| V4-a/b | SelectKBest MI k = 6 / k = 8 | RF | 90,72 % / 93,61 % | −8,5 points / −5,6 points | **Rejeté** : la sélection détruit du signal réel |
| V4-c | RFE (8 variables) | RF | 96,62 % ± 1,09 % | −2,6 points | **Rejeté** (idem) |
| V4-d | SelectKBest k = 6 | KNN | 85,37 % ± 0,43 % | −13,9 points | **Rejeté** (idem) |
| V5 | GridSearchCV (grilles raisonnables) | KNN | 89,03 % ± 1,23 % (k=3, RobustScaler) | −10,2 points | Candidat optimisé |
| V5 | idem | LogReg | 83,12 % ± 1,20 % (C=100) | −16,1 points | Candidat optimisé |
| V5 | idem | Arbre | **98,91 % ± 0,57 %** (prof. illimitée, entropy) | −0,3 points | Candidat optimisé — confirme le sous-ajustement de la profondeur 5 |
| V5 | idem | GaussianNB | 89,78 % ± 1,84 % (var_smoothing=1e-8) | −9,4 points | Candidat optimisé |
| V5 | idem | RF | **99,28 % ± 0,44 %** (250 arbres, max_features=√) | +6,0 points % | Candidat optimisé |
| V6 | Modèles complémentaires | ExtraTrees | 96,21 % ± 0,69 % | −3,0 points | Documenté, non retenu |
| V6 | idem | GradientBoosting | 99,40 % ± 0,33 % | +18,0 points % | Documenté |
| V6 | idem | **HistGradBoosting** | **99,60 % ± 0,23 %** | **+38,0 points %** | Meilleur score CV — testé contre la baseline en V7 |
| V6 | idem | Voting (RF+ET+GB) | 99,54 % ± 0,28 % | +32,0 points % | Documenté |

**Tableau 13 — Sélection finale (V7).**

| Pipeline | F1 macro CV | Écart entraînement–CV | Test (évaluation unique) | Décision |
|---|---|---|---|---|
| **Random Forest baseline (100 arbres)** | 99,22 % ± 0,52 % | 1,000 → 0,992 (écart 0,8 pt) | accuracy 98,72 % ; F1 macro 98,73 % | **Pipeline final retenu** |
| HistGradBoosting (V6) | 99,60 % ± 0,23 % | 1,000 → 0,996 | non évalué sur le test (candidat rejeté avant l'évaluation finale) | Rejeté : gain non significatif |

**Test statistique apparié (V7).** Sur les 5 mêmes folds, HistGradBoosting surpasse la baseline RF
de +0,37 % en moyenne ([+1,01 % ; +0,58 % ; 0,00 % ; +0,14 % ; +0,14 %]), mais le test de Wilcoxon
apparié donne **p = 6,25 %** (t apparié : p = 0,114) — non significatif au seuil de 5 % ; avec 5
folds, 6,25 % est d'ailleurs la plus petite p-value atteignable, donc le test manque de puissance
pour trancher. **Décision argumentée** : conformément à la règle qui interdit de sélectionner sur un
score maximal isolé, la **baseline RF est conservée** : elle est quasi équivalente en performance,
plus simple (hyperparamètres imposés par le cahier), interprétable (`feature_importances_`, arbre
lisible), déjà évaluée selon le protocole, et son gain de complexité par rapport à HistGradBoosting
est nul en bénéfice démontré. La **validation croisée imbriquée** (5 externes × 5 internes) estime le
processus complet de réglage à **99,28 % ± 0,44 %** — cohérente avec la CV simple : pas de biais
d'optimisme mesurable.

**Robustesse et incertitude (modèle final et baseline).** Bootstrap du test (B = 1 000) : F1 macro
RF = 0,987, IC 95 % [0,979 ; 0,994], contre arbre 0,924 [0,906 ; 0,941] — intervalles disjoints,
hiérarchie robuste ; test de McNemar RF contre arbre : 58 observations correctes pour RF seul contre
3 pour l'arbre seul, **p = 4,7 × 10⁻¹²**. L'audit de quasi-doublons montre qu'aucune observation du
test n'est quasi identique à une du train (distance standardisée minimale 0,21) : les scores ne
reposent pas sur de la mémorisation. La calibration est excellente : log-loss 0,053 ; Brier OvR
0,008 ; **61,4 % des prédictions sont émises avec une confiance ≥ 0,99 et toutes sont correctes** ;
les 11 erreurs du modèle final ont une confiance moyenne de 0,63 (contre 0,96 pour les prédictions
correctes) — le modèle « sait quand il doute ». Enfin, la robustesse métrologique est quantifiée
(Tableau 18, section I.7) : le F1 macro passe de 0,987 (sans bruit) à 0,934 avec 2 % de bruit
relatif sur les mesures et 0,826 avec 5 % — un résultat qui conditionne le déploiement.

---

## 11. Partie I.6 — Vérification des métriques à partir de la matrice

### Question 18. *Choisissez l'une de vos matrices de confusion. Reproduisez ses effectifs dans un tableau dont les lignes représentent les classes réelles et les colonnes les classes prédites. Adaptez le nombre de lignes et de colonnes au nombre de classes de votre jeu de données.*

**Démarche.** La matrice choisie est celle du **modèle final retenu** (Random Forest baseline) sur
le jeu de test. Le jeu comportant trois classes, le tableau compte 3 lignes (classes réelles) et
3 colonnes (classes prédites) plus les totaux marginaux.

**Tableau 14 — Matrice de confusion du modèle final (lignes : réel, colonnes : prédit ; n = 860).**

| Réel \ Prédit | Classe 0 | Classe 1 | Classe 2 | Total |
|---|---|---|---|---|
| **Classe 0** | 277 | 0 | 3 | 280 |
| **Classe 1** | 0 | 278 | 2 | 280 |
| **Classe 2** | 3 | 3 | 294 | 300 |
| **Total** | 280 | 281 | 299 | 860 |

### Question 19. *Donnez les formules de l'accuracy, de la précision, du rappel et du F1. Calculez le nombre d'observations correctement classées, puis les métriques. Calculez la précision, le rappel et le F1 pour chaque classe avant d'en faire les moyennes macro. Si un dénominateur est nul, indiquez la convention retenue et utilisez la même pour le calcul en Python. Comparez ensuite vos résultats manuels aux résultats du code.*

**Formules (approche « un contre tous », One-vs-Rest, pour chaque classe i).** Pour chaque classe :
VP_i = n_ii (diagonale) ; FN_i = Σ_j n_ij − n_ii (ligne i hors diagonale) ; FP_i = Σ_j n_ji − n_ii
(colonne i hors diagonale) ; VN_i = N − VP_i − FP_i − FN_i.

- Accuracy = (VP + VN) / (VP + VN + FP + FN) = Σ_i n_ii / N (trace sur total)
- Précision_i = VP_i / (VP_i + FP_i)
- Rappel_i = VP_i / (VP_i + FN_i)
- F1_i = 2 × (Précision_i × Rappel_i) / (Précision_i + Rappel_i)
- Les moyennes **macro** sont les moyennes arithmétiques des trois valeurs par classe.

**Adaptation multiclasse.** En multiclasse, chaque classe est traitée comme un problème binaire
« cette classe contre toutes les autres » ; l'accuracy se calcule globalement (diagonale), tandis
que précision, rappel et F1 se calculent par classe puis se moyennent (macro). Ce choix convient à
des classes équilibrées comme ici ; la moyenne « weighted » est citée dans le notebook pour
comparaison mais la macro est la métrique principale (exigée par le protocole).

**Convention pour un dénominateur nul.** Si VP_i + FP_i = 0 (classe jamais prédite) ou
VP_i + FN_i = 0 (classe jamais présente), la métrique correspondante est **posée égale 0** — même
convention que scikit-learn avec `zero_division=0`. Cette convention a été implémentée dans une
fonction `safe_div` et **démontrée** sur un cas factice (matrice d'un modèle ne prédisant jamais la
classe 2 : précision de la classe 2 = 0/0 → 0, identique à scikit-learn).

**Calculs manuels détaillés (effectifs réels du Tableau 14).**

*Classe 0 :* VP = 277 ; FP = 3 (colonne 0 : 277+0+3) ; FN = 3 (ligne 0 : 3 prédits en 2) ; VN = 577.
- Précision = 277/(277+3) = 277/280 = **0,989286**
- Rappel = 277/(277+3) = 277/280 = **0,989286**
- F1 = 2×(0,989286×0,989286)/(0,989286+0,989286) = **0,989286**

*Classe 1 :* VP = 278 ; FP = 3 (colonne 1 : 0+278+3) ; FN = 2 ; VN = 577.
- Précision = 278/281 = **0,989324**
- Rappel = 278/280 = **0,992857**
- F1 = 2×(0,989324×0,992857)/(0,989324+0,992857) = **0,991087**

*Classe 2 :* VP = 294 ; FP = 5 (3+2) ; FN = 6 (3+3) ; VN = 555.
- Précision = 294/299 = **0,983278**
- Rappel = 294/300 = **0,980000**
- F1 = 2×(0,983278×0,98)/(0,983278+0,98) = **0,981636**

**Nombre d'observations correctement classées** = 277 + 278 + 294 = **849** sur 860, d'où
**Accuracy = 849/860 = 0,987209**.

**Moyennes macro** :
- Précision macro = (0,989286 + 0,989324 + 0,983278)/3 = **0,987296**
- Rappel macro = (0,989286 + 0,992857 + 0,980000)/3 = **0,987381**
- F1 macro = (0,989286 + 0,991087 + 0,981636)/3 = **0,987336**

**Tableau 15 — Calculs manuels par classe** (recopiés des sorties du notebook).

| Classe | VP | FP | FN | VN | Précision | Rappel | F1 |
|---|---|---|---|---|---|---|---|
| 0 | 277 | 3 | 3 | 577 | 0,989286 | 0,989286 | 0,989286 |
| 1 | 278 | 3 | 2 | 577 | 0,989324 | 0,992857 | 0,991087 |
| 2 | 294 | 5 | 6 | 555 | 0,983278 | 0,980000 | 0,981636 |

**Tableau 16 — Comparaison calcul manuel / scikit-learn** (`results/metrics/verification_manuelle_globale.csv`).

| Métrique | Calcul manuel | scikit-learn | Écart |
|---|---|---|---|
| Accuracy | 0,987209 | 0,987209 | 0,000000 |
| Précision macro | 0,987296 | 0,987296 | 0,000000 |
| Rappel macro | 0,987381 | 0,987381 | 0,000000 |
| F1 macro | 0,987336 | 0,987336 | 0,000000 |

**Comparaison.** Les quatre métriques recalculées à la main coïncident **exactement** avec les
sorties de `scikit-learn` (écart < 10⁻⁹ ; l'assertion correspondante est exécutée dans le notebook).
Note pédagogique : le F1 macro (moyenne des F1 par classe, 0,987336) diffère très légèrement du F1
calculé à partir des précisions/rappels macro (0,987338) ; scikit-learn retient la première
convention, que nous suivons. **Conclusion partielle** : les métriques rapportées dans ce rapport
sont vérifiables de bout en bout, de la matrice brute aux moyennes macro.

---

## 12. Explicabilité et importance des variables

**Méthodes.** Deux mesures complémentaires sur le modèle final (Random Forest) : (i)
`feature_importances_` — importance d'impureté (réduction moyenne de Gini) sur les 100 arbres ;
(ii) **importance de permutation** calculée sur le jeu de test (30 répétitions ; baisse de F1 macro
quand une variable est brouillée) ; (iii) la stabilité de cette dernière entre les 5 folds
(figure 15). L'arbre de décision individuel de la baseline (profondeur imposée 5) est visualisé en
figure 10.

**Tableau 17 — Importances du modèle final (extrait ; fichier complet : `results/feature_importances_rf.csv`).**

| Variable | Impureté (Gini) | Permutation sur test (baisse de F1 macro) |
|---|---|---|
| H2S | **0,185** | 0,299 |
| BOD (DBO) | 0,142 | **0,341** |
| DO (Oxygène dissous) | 0,134 | 0,332 |
| Turbidity (Turbidité) | 0,125 | 0,337 |
| Nitrite | 0,107 | 0,178 |
| Ammonia (Ammoniac) | 0,087 | 0,311 |
| 8 autres variables | 0,009 à 0,059 | −0,001 à 0,067 |

**Lecture.** Les deux mesures désignent **les mêmes six variables dominantes** — H2S, DBO, oxygène
dissous, turbidité, nitrite, ammoniac — dans un ordre différent : l'impureté place H2S en tête, la
permutation place la DBO en tête (une permutation coûte 0,30 à 0,34 point de F1 macro à chacune des
cinq premières). Les huit autres variables ont une permutation quasi nulle alors que les retirer
**dégrade** le modèle (V4) : leur contribution est collective et redondante — un résultat
caractéristique de la structure par plages générées. Le classement des variables dominantes est
**stable dans les 5 folds** (figure 15). L'arbre de décision (figure 10) est cohérent : ses
premières divisions portent sur H2S ≤ 0,02, nitrite, DBO et oxygène dissous.

**Limites explicites des importances** : une importance mesure l'utilité prédictive **dans ce modèle
et ce jeu**, jamais une causalité ni une norme métier ; l'importance d'impureté surestime les
variables à forte cardinalité et répartit le crédit entre variables corrélées ; la permutation
évalue chaque variable marginalement. Aucune importance n'est ici présentée comme un effet
biologique — surtout sur un jeu synthétique dont la cible fut construite par seuils.

---

## 13. Partie I.7 — Interprétation, limites et recommandations

### Question 20. *Quel modèle recommandez-vous au regard des métriques et des erreurs qui comptent pour votre usage ? Discutez des limites observées, par exemple le manque de données, la proximité de certaines classes, le surapprentissage ou l'absence de variables utiles.*

**Modèle recommandé : la Random Forest baseline à 100 arbres** (`n_estimators=100`,
`random_state=42`), sans standardisation. La recommandation ne repose pas sur le score seul mais
sur un faisceau de critères :

1. **Performance** : F1 macro test 98,73 %, accuracy 98,72 % ; CV 99,22 % ± 0,52 % ; CV imbriquée
   99,28 % ± 0,44 % — le meilleur ou quasi-meilleur sur toutes les métriques.
2. **Erreurs qui comptent pour l'usage** : rappel **homogène** par classe (0,989 / 0,993 / 0,980) ;
   si la classe 2 est la « mauvaise » qualité [1], le modèle ne sacrifie pas la classe à risque —
   critère décisif pour un service d'alerte (6 fausses alertes manquées sur 300, contre 41 % pour
   le KNN).
3. **Stabilité et robustesse** : écart-type de CV le plus faible des cinq modèles (0,005) ;
   intervalles bootstrap disjoints du second modèle (arbre) ; supériorité sur l'arbre confirmée par
   McNemar (p = 4,7 × 10⁻¹²) ; recalibration excellente (100 % d'exactitude sur les prédictions à
   confiance ≥ 0,99, utiles pour filtrer les alertes).
4. **Complexité et interprétabilité** : deux hyperparamètres actifs, entraînement en 0,9 s,
   importances directement disponibles ; l'alternative mieux placée en CV (HistGradBoosting,
   99,60 %) n'apporte **aucun gain statistiquement significatif** (Wilcoxon apparié p = 6,25 %) et
   coûte l'interprétabilité et la conformité au cahier — elle est écartée en connaissance de cause.
5. **Conformité** : le modèle retenu est exactement la baseline imposée par le cahier pédagogique ;
   aucune optimisation n'a été substituée aux résultats officiels.

**Limites observées (discutées sans complaisance).**
- **Origine synthétique du jeu** : la source décrit un jeu généré par plages seuils [1]. Les
  excellentes métriques mesurent la reconstruction de la règle de génération ; elles ne préjugent
  **en rien** d'une performance sur des mesures réelles.
- **Plafond irréductible** : 11 erreurs subsistent sur le test (recouvrements de plages entre
  classes 2 et 0/1) ; aucun des 24 pipelines testés ne dépasse 0,996 en CV : la limite est dans les
  données, pas dans les modèles.
- **Proximité des classes 2 et 0/1** : la classe 2 partage des plages avec les deux autres sur la
  plupart des variables ; seules les six variables fortes la séparent, et uniquement dans les
  zones où leurs plages diffèrent.
- **Sensibilité métrologique** : avec 2 % de bruit relatif, le F1 macro tombe à 0,934 ; à 5 %,
  0,826 (**Tableau 18**). Les frontières fines (H2S ≈ 0,02 mg/L) exigent des capteurs précis et
  calibrés — c'est la limite opérationnelle n° 1.
- **Absence de contexte** : ni saison, ni espèce, ni site, ni protocole de mesure ne figurent dans
  le fichier ; des variables classiques de surveillance (nitrates, salinité, chlorophylle, position
  temporelle) sont absentes, et rien ne permet d'étudier la dérive temporelle des capteurs.
- **Valeurs physiquement impossibles** (16 pH > 14 ; 100 températures > 45 °C) : artefacts de
  génération documentés, conservés dans la baseline par principe de non-suppression, et dont
  l'élimination s'est révélée quasi neutre (V2).
- **Surapprentissage** : le score d'entraînement parfait du RF est un artefact d'agrégation
  (variance), pas un défaut pathologique — la CV imbriquée l'établit ; l'arbre à profondeur imposée
  est en revanche légèrement sous-ajusté (0,92 ; l'optimisation montre 0,99 possible).

**Tableau 18 — Robustesse du modèle final à un bruit gaussien sur les mesures** (`results/robustesse_bruit.csv`).

| Bruit relatif (× écart-type) | 0 % | 1 % | 2 % | 5 % | 10 % |
|---|---|---|---|---|---|
| F1 macro sur test | 98,73 % | 96,67 % | 93,38 % | 82,55 % | 66,60 % |

**Tableau 19 — Les 11 erreurs du modèle final** (extrait ; fichier complet :
`results/erreurs_modele_final.csv`).

| Classe réelle | Classe prédite | Confiance du modèle |
|---|---|---|
| 2 | 1 | 0,73 |
| 0 | 2 | 0,57 |
| 2 | 0 | 0,70 |
| 2 | 1 | 0,67 |
| 0 | 2 | 0,54 |
| 2 | 0 | 0,51 |
| 2 | 0 | 0,52 |
| 1 | 2 | 0,57 |
| 0 | 2 | 0,51 |
| 2 | 1 | 0,83 |
| 1 | 2 | 0,77 |

Aucune erreur n'atteint la barre de confiance 0,99 : un filtre d'abstention à ce seuil serait, sur
ce jeu, compatible avec « zéro fausse alerte automatique » — au prix de soumettre 38,6 % des
prédictions à une vérification humaine.

### Question 21. *Le modèle retenu pourrait-il être intégré à un service de votre startup ? Précisez le rôle qu'il jouerait et les conditions nécessaires à son utilisation.*

**Rôle dans le service AquaSentinel.** Le modèle serait le **moteur de classification** d'une
chaîne de surveillance : capteurs mesurant les 14 paramètres → acquisition périodique →
prétraitement (validations de plages, standardisation avec les μ/σ appris à l'entraînement) →
modèle (API de prédiction) → tableau de bord (tendance, classe prédite, confiance) → alertes
(notification si classe 2 **et** confiance ≥ 0,99). Son rôle est de **prioriser l'attention de
l'exploitant** — détecter précocement un basculement vers la « mauvaise » qualité (classe 2
documentée [1]) et déclencher les vérifications et actions correctives (aération, réduction
d'alimentation, renouvellement d'eau) — en complément des alarmes de seuil simples, que l'arbre
de décision lisible (figure 10) permet aussi d'expliquer en formation. La calibration mesurée
(confiance ≥ 0,99 ⇒ zéro erreur observée sur le test) fonde le mécanisme d'alerte « haute
priorité » et la voie de repli « vérification humaine ».

**Conditions nécessaires à son utilisation — sans lesquelles l'intégration serait indue :**

1. **Validation sur données terrain** multi-sites et multi-saisons : le modèle actuel est entraîné
   sur un jeu **synthétique** ; l'affirmer prêt pour la production serait malhonnête. Le protocole
   complet de ce rapport (pipelines, CV, tests) est conçu pour être rejoué tel quel sur des données
   réelles étiquetées.
2. **Qualité métrologique** : la robustesse mesurée impose des capteurs calibrés périodiquement,
   avec un bruit relatif visé ≤ 1-2 % sur les variables fortes, et une surveillance de dérive des
   distributions d'entrée (détection de « data drift »).
3. **Surveillance continue des performances** : suivi des taux d'alerte, échantillonnage périodique
   de prédictions vérifiées par un humain, indicateurs de recalage.
4. **Réentraînement planifié** sur données réelles étiquetées, avec validation bloquée dans le
   temps (le modèle actuel servant d'amorce).
5. **Traçabilité** : chaque prédiction archivée avec la version du modèle, les mesures d'entrée, la
   confiance, et la décision humaine associée.
6. **Supervision humaine** : le modèle priorise, l'exploitant décide ; aucune action létale (vidange,
   arrêt d'alimentation) ne doit être déléguée au seul modèle.
7. **Transparence métier** : expliciter aux utilisateurs que les classes proviennent d'un étiquetage
   par seuils [1], que les seuils métier réels dépendent de l'espèce et du site, et que les
   correspondances documentées (0/1/2) doivent être re-validées sur le terrain.

**Ce que le modèle n'est pas** : un instrument de décision autonome, un certifieur de qualité
d'eau, ou un substitut aux normes de biosécurité. **Ce qu'il apporte dès aujourd'hui** : une
preuve de concept méthodologiquement défendable du moteur de classification, un protocole
d'évaluation et de sélection rigoureux et reproductible, et une quantification honnête des limites
métrologiques à lever avant tout pilote réel.

**Recommandations opérationnelles concrètes (synthèse actionnable).** Les huit points suivants
découlent directement des mesures de ce rapport ; ils constituent la feuille de route que
recommande le groupe 5, par ordre de priorité :

1. **Ne pas déployer en l'état.** Les métriques (98,72 %) valent pour le jeu synthétique ; aucune
   décision d'exploitation ne doit reposer sur le modèle actuel seul.
2. **Prioriser la métrologie avant le modèle.** La robustesse mesurée (Tableau 18) montre un F1
   macro à 0,93 dès 2 % de bruit relatif et 0,67 à 10 % : capteurs calibrés (dérive < 1-2 %),
   maintenance planifiée et contrôles croisés inter-laboratoires sont le prérequis n° 1 — plus
   déterminant que tout gain d'algorithme.
3. **Lancer une collecte terrain multi-sites et multi-saisons** sur les 14 variables (fréquence
   hebdomadaire minimale, protocole de mesure consigné : profondeur, heure, méthode au disque de
   Secchi pour la turbidité), avec étiquetage par un hydrobiologiste — le protocole complet du
   dépôt (pipelines, CV, tests) est rejouable tel quel sur ces données.
4. **Compléter le jeu de variables** : nitrates, salinité, chlorophylle, température de l'air,
   espèce et stade d'élevage, saison, historique récent du bassin — l'analyse d'erreurs (les 11
   faux plafonnés dans les recouvrements de plages) et l'absence de contexte documentée (I.7)
   identifient précisément ces manques.
5. **Conserver le filtre de confiance ≥ 0,99 pour toute alerte automatique** : sur le test, il
   correspond à zéro erreur observée ; les prédictions sous ce seuil (38,6 % du test) partent en
   vérification humaine — règle intégrée dans l'API (champ `confiance` de chaque réponse).
6. **Restreindre le rôle du modèle à la priorisation de l'attention** (rappel 0,98 sur la classe
   « mauvaise ») : il alerte l'exploitant, qui garde la décision (aération, renouvellement d'eau,
   réduction d'alimentation) ; l'arbre lisible (figure 10) sert de support de formation.
7. **Instrumenter la dérive** : suivi hebdomadaire des distributions d'entrée (détection de data
   drift), journalisation de chaque prédiction (mesures, classe, confiance, version du modèle,
   décision humaine — champs déjà prévus par l'API), et réentraînement planifié sur données réelles
   étiquetées avec validation bloquée dans le temps.
8. **Reformuler l'offre commerciale en conséquence** : AquaSentinel vend aujourd'hui une
   méthodologie et un prototype démontrable (API fonctionnelle, 33 tests, artefacts rechargeables),
   pas un produit certifié ; le pilotage terrain annoncé conditionne toute promesse de performance.

---

## 14. Conclusion générale

La Partie I — Classification du projet Smart Startup Aquatech a été menée de bout en bout :
audit du fichier attribué (dont le défaut de format Excel — 15 colonnes fusionnées en une colonne
textuelle — a été diagnostiqué, corrigé et validé cellule par cellule), analyse exploratoire
démontrant un signal à deux composantes (décalage de localisation sur six variables « fortes »,
contraste de dispersion sur les huit autres, cohérent avec la génération documentée par plages),
préparation sans fuite de données, entraînement réel des cinq modèles imposés, diagnostic complet
de généralisation, recherche expérimentale V0–V7 de 24 pipelines, vérification mathématique
manuelle exacte des métriques, explicabilité et analyse critique.

**Résultats saillants** : le modèle recommandé est la **Random Forest baseline (100 arbres)** —
accuracy 98,72 %, F1 macro 98,73 % sur le test, rappel homogène sur les trois classes, CV 99,22 % ±
0,52 %, CV imbriquée 99,28 % ± 0,44 %, calibration exploitable en production (confiance ≥ 0,99 ⇒
100 % d'exactitude observée). Les alternatives plus complexes n'apportent aucun gain
statistiquement significatif (p = 6,25 %) et ont été documentées puis écartées — décision
argumentée, conforme à l'exigence de ne pas poursuivre le score maximal. Les six variables les
plus influentes sont H2S, DBO, oxygène dissous, turbidité, nitrite et ammoniac.

**Ce que ce travail ne prétend pas** : le jeu est synthétique et la cible construite par seuils ;
aucune performance terrain n'est démontrée ; la robustesse au bruit impose une métrologie de
qualité ; l'absence de saison, d'espèce et de localisation borne l'interprétation biologique.
Ces limites, quantifiées et documentées, tracent la feuille de route du service AquaSentinel :
validation terrain, calibration, surveillance, réentraînement, traçabilité et supervision humaine.
Le livrable est donc double : un moteur de classification de preuve de concept, et un protocole
expérimental reproductible prêt à être rejoué sur les données réelles à venir.
---

## 15. Bibliographie (style IEEE)

[1] V. Veeramsetty, R. Arabelli et T. Bernatin, « Aquaculture - Water Quality Dataset », Mendeley
Data, V1, 2024. doi : 10.17632/y78ty2g293.1. [En ligne]. Disponible :
https://data.mendeley.com/datasets/y78ty2g293. Licence CC BY 4.0.

[2] A. Rahman et al., « Few-Shot Learning–Based Water Quality Classification », *Water*, vol. 18,
n° 12, art. 1523, 2026. [En ligne]. Disponible : https://www.mdpi.com/2073-4441/18/12/1523.

[3] C. E. Boyd et C. S. Tucker, *Pond Aquaculture Water Quality Management*. Boston, MA, États-Unis :
Kluwer Academic Publishers, 1998.

[4] C. E. Boyd, *Water Quality: An Introduction*, 2e éd. Cham, Suisse : Springer, 2020.

[5] FAO, *The State of World Fisheries and Aquaculture 2024 – Blue Transformation in action*. Rome,
Italie : FAO, 2024.

[6] U.S. Environmental Protection Agency, *Quality Criteria for Water* (« Gold Book »),
EPA 440/5-86-001. Washington, DC, États-Unis : U.S. EPA, 1986.

[7] F. Pedregosa et al., « Scikit-learn: Machine Learning in Python », *Journal of Machine Learning
Research*, vol. 12, pp. 2825–2830, 2011.

[8] L. Breiman, « Random Forests », *Machine Learning*, vol. 45, n° 1, pp. 5–32, 2001.

[9] T. Cover et P. Hart, « Nearest neighbor pattern classification », *IEEE Transactions on
Information Theory*, vol. 13, n° 1, pp. 21–27, 1967.

[10] D. W. Hosmer Jr., S. Lemeshow et R. X. Sturdivant, *Applied Logistic Regression*, 3e éd.
Hoboken, NJ, États-Unis : Wiley, 2013.

[11] L. Breiman, J. Friedman, R. Olshen et C. Stone, *Classification and Regression Trees*.
Monterey, CA, États-Unis : Wadsworth & Brooks, 1984.

[12] T. Hastie, R. Tibshirani et J. Friedman, *The Elements of Statistical Learning: Data Mining,
Inference, and Prediction*, 2e éd. New York, NY, États-Unis : Springer, 2009.

[13] W. H. Kruskal et W. A. Wallis, « Use of ranks in one-criterion variance analysis », *Journal of
the American Statistical Association*, vol. 47, n° 260, pp. 583–621, 1952.

[14] T. M. Cover et J. A. Thomas, *Elements of Information Theory*, 2e éd. Hoboken, NJ, États-Unis :
Wiley-Interscience, 2006.

[15] B. Efron et R. J. Tibshirani, *An Introduction to the Bootstrap*. New York, NY, États-Unis :
Chapman & Hall/CRC, 1993.

[16] F. Wilcoxon, « Individual comparisons by ranking methods », *Biometrics Bulletin*, vol. 1,
n° 6, pp. 80–83, 1945.

[17] Q. McNemar, « Note on the sampling error of the difference between correlated proportions or
percentages », *Psychometrika*, vol. 12, n° 2, pp. 153–157, 1947.

[18] M. Sokolova et G. Lapalme, « A systematic analysis of performance measures for classification
tasks », *Information Processing & Management*, vol. 45, n° 4, pp. 427–437, 2009.

[19] R. Kohavi, « A study of cross-validation and bootstrap for accuracy estimation and model
selection », *Proceedings of the 14th International Joint Conference on Artificial Intelligence
(IJCAI)*, Montréal, Canada, 1995, pp. 1137–1143.

[20] J. D. Hunter, « Matplotlib: A 2D Graphics Environment », *Computing in Science & Engineering*,
vol. 9, n° 3, pp. 90–95, 2007.

[21] M. Waskom, « seaborn: statistical data visualization for Python », *Journal of Open Source
Software*, vol. 6, n° 60, art. 3020, 2021.

[22] T. Kluyver et al., « Jupyter Notebooks – a publishing format for reproducible computational
workflows », dans *Positioning and Power in Academic Publishing: Players, Agents and Agendas*,
Amsterdam, Pays-Bas : IOS Press, 2016, pp. 87–90.

[23] G. Ke et al., « LightGBM: A highly efficient gradient boosting decision tree », *Advances in
Neural Information Processing Systems 30 (NeurIPS)*, 2017 — (base conceptuelle des histogrammes de
gradient boosting utilisée par `HistGradientBoostingClassifier`, implémentation scikit-learn [7]).

*Remarque d'honnêteté* : les références [3], [4], [5], [6] fournissent le contexte aquacole général
cité aux questions 5 et I.7 (seuils d'oxygène, toxicité de l'ammoniac, contextes d'élevage) ; aucune
de ces références ne décrit le jeu de données étudié, qui est couvert par [1] et [2].

---

## 16. Annexes

### Annexe A — Matrice de conformité aux 21 questions du cahier des charges technique

**Tableau A1 — Conformité** (chaque exigence, l'expérience menée, le résultat et le livrable).

| N° | Exigence (résumé) | Analyse / expérience menée | Résultat clé | Livrable | Statut |
|---|---|---|---|---|---|
| 1 | Source, contexte, catégorie prédite | Identification documentée (recoupement vérifié + lecture de la source) | Fichier attribué G5 = jeu Mendeley y78ty2g293.1 [1], synthétique ; cible = classe de qualité | Rapport §4 ; notebook §1-2 | Traité |
| 2 | Observations, colonnes, structure (code + sorties) | Lecture brute openpyxl, reconstruction, validation CSV | 4 300 × 15 ; 0 cellule différente sur 64 500 | Notebook §2 ; Tableau 1 | Traité |
| 3 | Variables explicatives / cible, types, rôles, distribution graphique | Définition X, y ; diagramme en barres annoté | 14 numériques continues + cible {0,1,2} ; Figure 3 ; Tableau 2 | Figure 3 ; Tableau 2 | Traité |
| 4 | Déséquilibre, prise en compte, accuracy trompeuse | Rapport des classes ; métriques macro et par classe | Rapport 1,07 (équilibré) ; démonstration KNN (0,856 d'accuracy, rappel classe 2 = 0,587) | Rapport §I.1-Q4 | Traité |
| 5 | Deux variables, unités, statistiques, interprétation | Choix DO (mg/L) et Temp (°C présumés) ; tableau calculé | Moyennes 5,30 / 25,70 ; écart-types 1,83 / 9,67 ; lecture métier | Tableau 3 | Traité |
| 6 | Carte thermique des corrélations + relations remarquables | Pearson + Spearman + VIF ; figure annotée | Max inter-variables : Nitrite–DBO +0,47 ; VIF max 1,48 ; H2S r = +0,03 malgré son rôle central | Figure 4 ; §I.1-Q6 | Traité |
| 7 | Variables liées à la classe, méthode justifiée | Kruskal-Wallis + information mutuelle + boxplots (justification : non-normalité, hétéroscédasticité) | 6 variables H ≈ 1 960 ; signal de dispersion (MI 0,36–0,59) pour les 8 autres | Tableau 4 ; Figure 5 | Traité |
| 8 | Manquants, doublons, effets, traitement | Comptages exhaustifs + audit d'incohérences | 0 / 0 / 0 ; décisions documentées (aucune suppression automatique) | Tableau 5 | Traité |
| 9 | Bibliothèques et rôles | Inventaire des versions et usages | Tableau 6 ; non-installations documentées | Tableau 6 | Traité |
| 10 | Transformations, encodage, variables retirées | Bilan des transformations ; encodage inapplicable (documenté) ; V4 testée | Aucune variable retirée (démonstration V4) | §I.2-Q10 ; Tableau 12 | Traité |
| 11 | Standardisation exigée, effet des échelles | StandardScaler dans pipelines KNN/LogReg uniquement | Effet des échelles sur distances et convergence expliqué | §I.2-Q11 | Traité |
| 12 | Dimensions des 4 ensembles, rôles de random_state et stratify | Split imposé + vérification des classes | (3440, 14) / (860, 14) ; 1120/1120/1200 et 280/280/300 | Tableau 7 | Traité |
| 13 | Tableau du pipeline, ajustements | Tableau complet avec colonne « ajusté sur quelles données » | Tout ajustement sur le train seul, dans les pipelines | Tableau 8 | Traité |
| 14 | Principe des modèles, hyperparamètres imposés/effectifs | 5 modèles entraînés réellement | Tableau 9 ; valeurs effectives détaillées | Tableau 9 | Traité |
| 15 | Transformation vs entraînement vs prédiction | Distinction + illustration du pipeline KNN | Code illustré ; anti-fuite démontré | §I.4-Q15 | Traité |
| 16 | Matrices de confusion, classes reconnues/confondues, explication métier | 5 matrices sur le même test + figure | Erreurs concentrées classe 2→{0,1} ; lecture métier appuyée sur [1] | Figure 8 ; §I.5-Q16 | Traité |
| 17 | Métriques Python, une ligne par modèle, figure comparative légendée | accuracy, précision/rappel/F1 macro + Figure 7 | Tableau 10 ; RF 98,73 % ; interprétation | Tableau 10 ; Figure 7 | Traité |
| 18 | Reproduction d'une matrice avec totaux | Tableau 3×3 + totaux marginaux | Tableau 14 (matrice du modèle final) | Tableau 14 | Traité |
| 19 | Formules, calculs manuels, convention 0/0, comparaison au code | Calculs OvR manuels + safe_div + cas factice + assert | Écart manuel/scikit-learn = 0 (Tableau 16) ; convention 0 = zero_division=0 | §I.6-Q19 ; Tableaux 15-16 | Traité |
| 20 | Modèle recommandé, limites discutées | Critères multiples (performance, erreurs métier, stabilité, robustesse, parcimonie) | RF baseline retenue ; 7 limites discutées ; Tableaux 18-19 | §I.7-Q20 | Traité |
| 21 | Intégration au service, rôle, conditions | Architecture et 7 conditions préalables | Moteur de classification + alertes filtrées par confiance ; conditions détaillées | §I.7-Q21 | Traité |

**Contradiction relevée et résolue (sans suppression silencieuse d'obligation)** : le cahier
pédagogique exige « au moins trois modèles parmi les cinq », tandis que la consigne du groupe
demandait les cinq. Les **cinq** modèles ont été entraînés : l'exigence minimale est satisfaite
avec excédent documenté. Autre point d'attention : le cahier pédagogique demande un rapport final
PDF de 25-30 pages pour le projet **complet** (trois parties) ; le présent document est le rapport
**détaillé de la Partie I**. Conformément à ce format, le PDF livré (`rapport_classification.pdf`)
compte **30 pages** : les 21 questions et leurs résultats, les 8 recommandations opérationnelles
(question 21), 8 figures clés et les annexes A et E. La présente source (`rapport_classification.md`)
conserve l'intégralité du travail — 16 figures et annexes A-E — pour la rédaction du rapport final
d'équipe.

### Annexe B — Tableau complet des expérimentations (V0 à V7)

Conformément au protocole, les colonnes « test » ne sont renseignées que pour les évaluations
autorisées : la baseline officielle V0 (évaluation imposée par le cahier pédagogique) et le pipeline
final retenu (V7) — qui est ici identique à la baseline. Les scores des variantes intermédiaires
sont des moyennes de validation croisée **sur le train uniquement**.

**Tableau B1 — Suivi expérimental** (F1 macro ; CV = 5 folds stratifiés sur X_train).

| Version | Hypothèse / modification | Modèle | F1 macro CV (moy ± std) | Écart train–CV | Accuracy test | F1 macro test | Gain vs V0 (CV) | Décision |
|---|---|---|---|---|---|---|---|---|
| V0 | Baseline officielle (cahier) | RF(100) | 99,22 % ± 0,52 % | +0,8 points | 98,72 % | 98,73 % | — | **Référence conservée** |
| V0 | Baseline officielle | KNN(5) | 87,90 % ± 1,46 % | +2,8 points | 85,58 % | 84,77 % | — | Baseline documentée |
| V0 | Baseline officielle | LogReg | 82,89 % ± 1,07 % | +0,7 points | 81,40 % | 80,80 % | — | Baseline documentée |
| V0 | Baseline officielle | Arbre prof. 5 | 91,97 % ± 0,66 % | +0,2 points | 92,33 % | 92,41 % | — | Baseline documentée |
| V0 | Baseline officielle | GaussianNB | 89,14 % ± 1,71 % | −0,1 points | 86,98 % | 86,40 % | — | Baseline documentée |
| V1a | RobustScaler | KNN(5) | 88,30 % ± 1,38 % | +3,1 points | — | — | −10,9 points | Retenu pour grille V5 KNN |
| V1b | log1p + StandardScaler | KNN(5) | 87,02 % ± 1,32 % | +3,0 points | — | — | −12,2 points | Rejeté |
| V1c | log1p + RobustScaler | KNN(5) | 87,35 % ± 1,48 % | +2,7 points | — | — | −11,9 points | Rejeté |
| V1d | log1p | GaussianNB | 90,15 % ± 1,84 % | +0,8 points | — | — | −9,1 points | Amélioration du modèle, non décisif |
| V1e | log1p + StandardScaler | LogReg | 84,00 % ± 1,15 % | +0,6 points | — | — | −15,2 points | Idem |
| V2a | Winsorisation k = 3 | KNN(5) | 88,26 % ± 1,31 % | +2,4 points | — | — | −11,0 points | Neutre, non retenu |
| V2b | Winsorisation k = 1,5 | KNN(5) | 86,17 % ± 1,13 % | +2,3 points | — | — | −13,1 points | **Rejeté** (les extrêmes informent) |
| V2c | Winsorisation k = 3 | RF(100) | 99,22 % ± 0,52 % | +0,8 points | — | — | 0,0 point | Neutre, non retenu |
| V2d | Suppression pH > 14 (train) | KNN(5) | 88,09 % ± 0,91 % | +2,3 points | — | — | −11,1 points | Neutre, non retenu |
| V2e | Suppression pH > 14 (train) | RF(100) | 99,22 % ± 0,30 % | +0,8 points | — | — | −0,0 points | Neutre, non retenu |
| V3a | Ratios chimiques + interaction | KNN(5) | 87,64 % ± 1,16 % | +2,8 points | — | — | −11,6 points | Rejeté |
| V3b | Ratios chimiques + interaction | RF(100) | 99,31 % ± 0,42 % | +0,7 points | — | — | +9,0 points % | Rejeté (bruit) |
| V3c | Polynômes d'ordre 2 | LogReg | 94,15 % ± 0,67 % | −0,4 points | — | — | −5,1 points | Preuve de non-linéarité |
| V4a | SelectKBest MI k = 6 | RF(100) | 90,72 % ± 0,23 % | +8,5 points | — | — | −8,5 points | **Rejeté** |
| V4b | SelectKBest MI k = 8 | RF(100) | 93,61 % ± 0,94 % | +5,6 points | — | — | −5,6 points | **Rejeté** |
| V4c | RFE (8 variables) | RF(100) | 96,62 % ± 1,09 % | +2,6 points | — | — | −2,6 points | **Rejeté** |
| V4d | SelectKBest MI k = 6 | KNN(5) | 85,37 % ± 0,43 % | +4,8 points | — | — | −13,9 points | **Rejeté** |
| V5 | GridSearchCV (grille 72 comb.) | KNN | 89,03 % ± 1,23 % | +1,4 points | — | — | −10,2 points | Candidat optimisé (k=3, Robust) |
| V5 | GridSearchCV (25 comb.) | LogReg | 83,12 % ± 1,20 % | +0,7 points | — | — | −16,1 points | Candidat optimisé (C=100) |
| V5 | GridSearchCV (48 comb.) | Arbre | 98,91 % ± 0,57 % | +1,1 points | — | — | −0,3 points | Candidat optimisé (prof. libre) |
| V5 | GridSearchCV (8 comb.) | GaussianNB | 89,78 % ± 1,84 % | −0,6 points | — | — | −9,4 points | Candidat optimisé (1e-8) |
| V5 | GridSearchCV (18 comb.) | RF | 99,28 % ± 0,44 % | +0,7 points | — | — | +6,0 points % | Candidat optimisé (250 arbres) |
| V6 | Modèle complémentaire | ExtraTrees(300) | 96,21 % ± 0,69 % | +3,6 points | — | — | −3,0 points | Documenté, écarté |
| V6 | Modèle complémentaire | GradientBoosting | 99,40 % ± 0,33 % | +0,6 points | — | — | +18,0 points % | Documenté |
| V6 | Modèle complémentaire | HistGradBoosting | **99,60 % ± 0,23 %** | +0,4 points | — | — | +38,0 points % | Candidat n°1 → V7 |
| V6 | Modèle complémentaire | Voting (soft) | 99,54 % ± 0,28 % | +0,5 points | — | — | +32,0 points % | Documenté |
| V7 | Test apparié vs baseline (5 folds) | HistGradBoosting | 99,60 % ± 0,23 % | — | — | — | +37,0 points % | **Rejeté** : p = 6,25 % (non significatif) |
| V7 | Validation croisée imbriquée (5×5, grille compacte RF) | RF | 99,28 % ± 0,44 % | — | — | — | — | Estimation non biaisée du protocole |
| **V7-final** | **Évaluation finale unique sur le test intact** | **RF(100) baseline** | 99,22 % ± 0,52 % | +0,008 | **98,72 %** | **98,73 %** | 0,000 | **Pipeline final retenu** |

**Synthèse des expériences rejetées et retenues** : retenus — baseline RF (pipeline final),
RobustScaler pour le KNN optimisé (V1a), log1p pour GaussianNB/LogReg (améliorations réelles mais
non décisives) ; rejetés avec résultats à l'appui — toute suppression/winsorisation d'observations
(V2), tout feature engineering chimique (V3a/b), toute sélection de variables (V4), l'adoption
d'HistGradBoosting malgré son score CV supérieur (V7, non-significativité démontrée). Aucune
optimisation ne remplace la baseline dans les résultats officiels : les tableaux 10 et 13 les
présentent séparément.

### Annexe C — Environnement, compétences mobilisées et reproductibilité

**Tableau A2 — Environnement et compétences** (audit demandé avant installation ; inventaire honnête).

| Ressource | Provenance / statut | Utilisation effective |
|---|---|---|
| Superpowers (skills officiels) | Dépôt github.com/obra/superpowers (MIT), déjà présents dans l'environnement | Méthodologie TDD/vérification mobilisée pour l'autocontrôle qualité du notebook |
| Agent Skills – Machine Learning & Data Analysis | github.com/itallstartedwithaidea/agent-skills (MIT), cloné, audité, installé avec fichier PROVENANCE | Bonnes pratiques CV stratifiée, courbes d'apprentissage, importance de permutation, traçabilité |
| Data Skills (playbooks EDA, hypothesis-testing, feature-engineering, model-training, model-evaluation, experimentation) | github.com/eduardocornelsen/data-skills (MIT), cloné, audité, installé | Structure d'audit qualité, registre d'hypothèses V0–V7, grille Go/No-Go (calibration, robustesse, comparaison de baselines) |
| Data Scientist (PhD-level) | github.com/magnus919/agent-skills (MIT), cloné, audité, installé | Rigueur statistique (tests appariés, bootstrap, puissance limitée des tests sur 5 folds) |
| Scientific writing | idem itallstartedwithaidea (MIT), installé | Normes de rédaction et de citation IEEE |
| Environnement Python 3.12 | pandas 2.2.3, numpy 2.1.3, scikit-learn 1.5.2, scipy 1.14.1, matplotlib 3.9.2, seaborn 0.13.2, statsmodels 0.14.5, openpyxl 3.1.5, nbformat 5.10.4 | Versions consignées dans `results/experiment_metadata.json` |
| Outils d'exploitation (finalisation) | fastapi 0.169.0 (starlette 1.11.2 — correctifs sécurité GHSA appliqués), uvicorn 0.58.0, pydantic 2.12.5, joblib 1.5.3, pytest 9.2.0 | API prototype (`api/`), export et rechargement des artefacts (`models/`), suite de 33 tests automatisés (`tests/`) — section E de l'annexe E |
| Non installés (décision documentée) | SHAP, Optuna, MLflow, pandera, plotly, pymdown | Soit hors besoin démontré, soit redondants avec scikit-learn/scipy ; imbalanced-learn installé mais non requis (classes équilibrées) |

**Reproductibilité** : graine 42 unique ; `train_test_split(test_size=0.2, random_state=42,
stratify=y)` ; `StratifiedKFold(5, shuffle=True, random_state=42)` partout ; notebook exécuté de
haut en bas sans erreur (61 cellules de code) ; empreintes SHA-256 des fichiers sources et tableau
de correspondance consignés ; toutes les expériences rejouables via `notebooks/classification_aquaculture.ipynb`
(exécution ≈ 11 minutes) ; les résultats cités dans ce rapport ont été recoupés avec les sorties du
notebook exécuté et les fichiers `results/`.

### Annexe D — Notes de lecture des figures complémentaires

- **Figure 11 (courbes d'apprentissage)** : cinq modèles, F1 macro d'entraînement et de validation
  selon la taille de l'échantillon (8 paliers, 5 folds) — montre la convergence rapide (le signal est
  saturé dès ~2 000 observations) et l'écart stable du RF (variance d'agrégation).
- **Figure 12 (courbes de validation)** : k = 1 à 21 pour le KNN et profondeur 1 à 15 pour l'arbre —
  situe les valeurs imposées (k = 5, profondeur 5) et motive les grilles V5.
- **Figure 13 (analyse des erreurs)** : 11 erreurs par paire de classes ; distribution de la
  confiance (erreurs ≈ 0,63 vs correctes ≈ 0,96) ; diagramme de fiabilité.
- **Figure 14 (bootstrap)** : F1 macro et IC 95 % des cinq modèles sur le test (B = 1 000).
- **Figure 15 (stabilité)** : importances de permutation par fold (boîtes à moustaches) — classement
  des six variables dominantes identique dans les 5 folds.
- **Figure 16 (synthèse)** : toutes les variantes V1–V6 par F1 macro CV, avec ligne de référence de la
  baseline officielle.

### Annexe E — Architecture technique et exploitation du modèle

Cette annexe documente la transformation du travail analytique en un projet
exploitable : architecture logicielle, artefacts persistants, interface de service et
preuves de fonctionnement. Elle ne modifie en rien le protocole scientifique des sections
précédentes ; elle en rend les résultats réutilisables.

**E.1 Architecture de bout en bout.** La chaîne complète, du capteur à la prédiction, est :

```
Données (data/raw : XLSX attribué, CSV validé)
  → Audit et reconstruction (notebook, sections 2-3 ; data/processed : jeu audité)
  → Préparation (src/aqua_ml/data.py, preprocessing.py : X, y, split stratifié, validation)
  → Entraînement (src/aqua_ml/training.py : cinq modèles V0, scaler intégré aux pipelines)
  → Évaluation (src/aqua_ml/evaluation.py : test + CV 5 plis, contrôle vs results/metrics/)
  → Export (src/aqua_ml/export.py : joblib + models/model_metadata.json)
  → Inférence (src/aqua_ml/inference.py + scripts/predict.py)
  → API (api/ : FastAPI, GET /health, /model-info, POST /predict, /predict-batch)
  → Prédiction (réponse JSON : classe, libellé, probabilités, confiance, avertissements)
```

Chaque brique ne fait qu'une chose, et une seule source de vérité existe : le paquet
`src/aqua_ml` (configuration centrale : variables dans l'ordre canonique, graine 42,
hyperparamètres V0, plages de plausibilité, libellés documentés). Le notebook, les scripts
CLI et l'API importent ce paquet ; aucun hyperparamètre n'est recopié en dur ailleurs.

**E.2 Artefacts exportés et statuts.** Onze artefacts joblib en trois familles, aux statuts explicitement distincts :

| Emplacement | Contenu | Statut |
|---|---|---|
| `models/baseline/` | Les 5 pipelines V0 (KNN+scaler, LogReg+scaler, arbre, GaussianNB, RF 100) | Référence pédagogique — évaluation officielle sur test |
| `models/optimized/` | Les 5 candidats V5 (meilleurs hyperparamètres GridSearchCV : KNN k=3 RobustScaler, LR C=100, arbre entropy libre, NB 1e-8, RF 250 sqrt) — fidélité vérifiée : CV reconstruite = CV documentée, écart < 1e-6 | Expérimental, non retenu (décision V7) — ne pas utiliser en production |
| `models/production/` | `random_forest_final.joblib` : le pipeline final retenu (V7 = baseline) | Prototype — évalué une fois sur le test intact |
| `models/model_metadata.json` | Algorithme, hyperparamètres, ordre des 14 variables, performances mesurées, avertissement scientifique, statut | Documentation de tous les artefacts |

Le chargement depuis un nouveau processus Python a été vérifié (`scripts/export_models.py`
relance un interprète isolé qui prédit depuis l'artefact, puis compare avec le modèle en
mémoire : cohérence exacte). L'API charge l'artefact **une seule fois au démarrage** et
ne réentraîne jamais pendant les requêtes.

**E.3 Vérifications d'exploitation réellement exécutées.** Toutes les preuves sont
reproductibles depuis la racine du dépôt :

- `python scripts/train.py` — entraîne les 5 modèles et affiche les métriques : identiques
  au notebook (accuracy RF 98,72 % ; matrice [[277,0,3],[0,278,2],[3,3,294]]).
- `python scripts/evaluate.py` — compare chaque métrique à `results/metrics/` et échoue
  (exit 1) si un écart dépasse 1e-6 : contrôle de non-régression.
- `python scripts/export_models.py` — export complet + rechargement en processus neuf.
- `python scripts/predict.py` — prédiction autonome sur 4 observations réelles du jeu
  (lignes 2900, 1500, 0 et 48 : classes 0, 1, 2, 2 retrouvées exactement).
- `uvicorn api.main:app` puis requêtes réelles sur `/health`, `/model-info`, `/predict`,
  `/predict-batch` : HTTP 200 ; entrées invalides (pH > 14, variable manquante, valeur
  négative, champ inconnu) rejetées en HTTP 422 sans interrompre le service.
- `python scripts/export_models.py` — entraîne aussi les 5 candidats optimisés V5 et
  vérifie leur fidélité : chaque score CV reconstruit coïncide avec la valeur documentée
  du GridSearchCV (écart < 1e-6 sur les cinq).
- `pytest tests/ -v` — **33 tests réussis** couvrant : invariants des données
  (dimensions, effectifs 1 400/1 400/1 500, 0 manquant, 0 doublon), reproduction des
  métriques de référence à 1e-6 près, rechargement des artefacts (baseline, V5, production),
  fidélité CV des candidats V5, cohérence notebook ↔ artefact ↔ API (ligne 2900 →
  classe 0 partout), rejet propre des entrées invalides et signalement des extrapolations.
- **Makefile et CI GitHub Actions** : `make test` / `make evaluate` / `make export` en
  local ; à chaque push sur `main`, la CI (`.github/workflows/ci.yml`) rejoue
  l'installation, la non-régression des métriques, les 33 tests, le chargement des
  artefacts versionnés dans un contexte neuf et les endpoints de l'API.

**E.4 Avertissement scientifique applicable à toute l'exploitation.** Les artefacts et
l'API portent l'avertissement suivant : *« Modèle entraîné sur un jeu de données
synthétique (Mendeley Data, DOI 10.17632/y78ty2g293.1, CC BY 4.0) : les métriques mesurent
la reconstruction d'une règle de génération par plages et ne prouvent aucune performance
terrain. Validation sur données réelles requise avant tout usage opérationnel. »* La
réponse de l'API rappelle cette limite (champ `note_prudence`) et signale les valeurs hors
plages observées pendant l'audit (`avertissements` : extrapolation, pas interpolation).

---

*Fin du rapport de la Partie I. Le notebook `notebooks/classification_aquaculture.ipynb`, les 16 figures de
`figures/`, les 41 fichiers de `results/`, les 11 artefacts de `models/` et les 33 tests de
`tests/` constituent les preuves expérimentales et techniques de chaque affirmation de ce
document.*
