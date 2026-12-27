# Rapport de projet appliqué — Smart Startup Aquatech

## Partie I — Classification de la qualité de l'eau en aquaculture

| | |
|---|---|
| **Module** | Digital Skills & IA — cycle d'ingénieur IAGE, filière Aquaculture et Gestion des Exploitations |
| **Groupe** | Groupe 5 — startup fictive « AquaSentinel » |
| **Année universitaire** | 2026–2027 |
| **Jeu de données attribué** | `CLASSIFICATION_Groupe5_AquacultureWaterQuality.xlsx` |
| **Livrables associés** | `classification_aquaculture.ipynb` (exécuté), `figures/` (16 figures, 300 DPI), `results/` (24 fichiers), `references/bibliographie.md`, `README.md` |

> **Avertissement d'intégrité scientifique** : tous les chiffres, tableaux et figures de ce rapport
> proviennent exclusivement de l'exécution réelle du notebook `classification_aquaculture.ipynb`
> (58 cellules de code exécutées sans erreur, graine aléatoire 42). Les interprétations distinguent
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
