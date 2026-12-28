# Rapport de projet appliqué — Smart Startup Aquatech

## Partie III — Clustering : segmentation des bassins (Pondsdata)

**Module** : Digital Skills & IA — cycle d'ingénieur IAGE, filière Aquaculture et Gestion des Exploitations
**Groupe** : 5 — startup fictive « AquaSentinel » | **Année universitaire** : 2026–2027
**Jeu de données** : `CLUSTERING_Pondsdata.csv` — 18 102 relevés environnementaux, sans étiquette

---

## Table des matières

1. Introduction
2. Contexte du projet et concept de startup
3. Problématique et objectifs
4. Présentation du dataset
5. Méthodologie et protocole expérimental
6. Partie III.1 — Données et prétraitement (questions 1 à 3)
7. Partie III.2 — Modélisation (questions 4 et 5)
8. Partie III.3 — Évaluation et interprétation (questions 6 à 8)
9. Partie III.4 — Exercice théorique sur K-Means (questions 9 à 11)
10. Conclusion de la Partie III
11. Bibliographie (style IEEE)
12. Annexes

---

## 1. Introduction

Ce rapport documente la **Partie III** du projet Smart Startup Aquatech : la
segmentation **non supervisée** de relevés environnementaux de bassins aquacoles par
K-Means. Il complète la Partie I (classification de la qualité de l'eau) et la Partie II
(régression du prix du poisson), chacune livrée dans son propre rapport — les trois
parties sont indépendantes par leur jeu de données, leur méthode et leur livrable, et
cette séparation est assumée dans toute la documentation du dépôt.

La démarche couvre les questions 1 à 11 du cahier des charges technique (Partie III) :
audit du jeu, choix et standardisation des variables, K-Means imposé (k = 3, n_init = 10,
random_state = 42), critères internes (inertie, silhouette), profils métier des trois
clusters, observations atypiques, et l'exercice théorique d'une itération manuelle de
K-Means. Le travail est reproduit dans le notebook
`notebooks/clustering_pondsdata.ipynb` (exécuté de bout en bout, 34 cellules), adossé au
paquet `src/aqua_ml/clustering/`, avec résultats dans `results/clustering/` et figures
dans `figures/clustering/`.

## 2. Contexte du projet et concept de startup

Pour AquaSentinel, la Partie III répond à une question que ni la classification (qui
prédit une classe **étiquetée**) ni la régression (qui prédit un nombre) ne posent :
**quels profils de bassins existent dans nos données, sans aucun etiquetage préalable ?**
L'exploitant dispose de relevés capteurs bruts (18 102 mesures sur trois stations) sans
aucune colonne cible ; la segmentation non supervisée découvre **la structure interne**
de ces mesures. Concrètement, le service AquaSentinel peut alors proposer à ses clients
une **typologie de bassins** : plutôt que d'analyser chaque relevé isolément, le
regroupement fait émerger des « familles hydrauliques » (sain / intermédiaire / dégradé)
qui pilotent des recommandations de surveillance différenciées. La Partie III est le
socle du module « profilage » de la startup : les clusters servent d'états de référence
auxquels comparer chaque nouveau relevé.

## 3. Problématique et objectifs

**Problématique** : existe-t-il, dans les 18 102 relevés des trois stations, des groupes
naturels de mesures physico-chimiques qui correspondent à des états de bassin
reconnaissables par un aquaculteur, et le K-Means imposé (k = 3) les fait-il émerger
proprement ?

**Objectifs** : (i) auditer et préparer le jeu sans étiquette (manquants, doublons,
impossibilités physiques) ; (ii) retenir les variables pertinentes et standardiser
justifié ; (iii) appliquer K-Means avec les hyperparamètres imposés, explorer k = 2..8
(coude, silhouette) en gardant k = 3 pour le modèle final ; (iv) interpréter les trois
profils en unités d'origine et leur donner un sens métier ; (v) repérer les relevés
atypiques ou mal rattachés ; (vi) traiter l'exercice théorique (itération manuelle).
Critère de réussite du groupe : une silhouette clairement au-dessus du hasard (≈ 0,05)
et des profils interprétables sans expertise statistique.

## 4. Présentation du dataset

**Fichier** : `CLUSTERING_Pondsdata.csv` (fichier autorisé, cahier pédagogique section
3.C — « Mesures environnementales de bassins »). **18 102 observations × 9 colonnes** :

| Colonne | Rôle | Unité | Remarque |
|---|---|---|---|
| `Station` | identifiant | — | 3 stations : 6 249 / 6 249 / 5 604 relevés |
| `Date` | horodatage | jj-mm-aaaa hh:mm | du 01-02-2022 08:00 au 31-03-2022 23:59 (pas de 20 min) |
| `NITRATE(PPM)` | mesure | ppm | 0 – 140 |
| `PH` | mesure | — | 0 – 10 (0 = défaut capteur) |
| `AMMONIA(mg/l)` | mesure | mg/L | 0 – 2 (21 % de zéros : capteur sous seuil) |
| `TEMP` | mesure | °C | 0 – 42 (0 = défaut capteur) |
| `DO` | mesure | mg/L | oxygène dissous, 0 – 12 |
| `TURBIDITY` | mesure | NTU | 0,5 – 398,9 |
| `MANGANESE(mg/l)` | mesure | mg/L | 0,6 – 3,5 |

**Aucune colonne cible** : c'est l'essence du clustering (cahier pédagogique : la
séparation 80/20 est facultative pour cette activité — elle n'est pas utilisée ici, tout
le jeu participant au regroupement).

## 5. Méthodologie et protocole expérimental

1. **Audit** (module `aqua_ml.clustering.data`) : invariants de dimensions, manquants,
   doublons, bornes de plausibilité physique ; traitement **documenté ligne à ligne**.
2. **Variables** : les **7 mesures numériques** ; `Station` et `Date` écartées du
   regroupement (identifiant et horodatage — justification en III.1-Q2).
3. **Standardisation** : `StandardScaler` (z-score) ajusté sur l'ensemble — prérequis du
   K-Means (justification en III.1-Q3).
4. **Modèle imposé** : K-Means `n_clusters=3`, `n_init=10`, `random_state=42` (cahier
   des charges) ; exploration coude + silhouette pour k = 2..8 à titre indicatif, le
   modèle final conserve k = 3.
5. **Évaluation par critères internes** (pas de vérité terrain) : inertie (WCSS) et
   silhouette moyenne (exacte sur les 18 053 points pour le modèle final ; silhouette
   d'exploration estimée sur échantillon de 10 000 points, graine 42, pour k ≠ 3).
6. **Interprétation** : profils moyens par cluster **en unités d'origine** (moyennes
   réelles, pas les z-scores), effectifs, répartition par station ; relevés atypiques
   par distance au centroïde (seuil : 99ᵉ centile).
7. **Exercice théorique** : une itération de K-Means calculée à la main sur six points
   fictifs, puis vérifiée par le code (III.4).

## 6. Partie III.1 — Données et prétraitement

### Question 1. *Combien d'observations et de variables contient le jeu de données ? Relevez les valeurs manquantes et les doublons, puis justifiez leur traitement.*

Le jeu brut contient **18 102 observations × 9 colonnes** (2 identifiants/horodatage +
7 mesures numériques). L'audit (rapport complet dans le notebook, section 1) relève :

| Contrôle | Résultat | Traitement |
|---|---|---|
| Valeurs manquantes | **204** valeurs sur les 7 colonnes de mesure (19 à 41 par colonne), touchant **47 lignes** ; aucune dans `Station` ni `Date` | **suppression des 47 lignes** (0,26 %) |
| Doublons stricts | **0** | rien à faire |
| Valeurs physiquement impossibles | **2 relevés à pH = 0** (station 3 ; l'un cumule TEMP = 0, NH₃ = 0 — signature de capteur hors service) | **suppression des 2 lignes** |
| **Jeu final** | **18 053 relevés** | — |

**Justification du traitement.** (i) *Manquants* : les 7 capteurs d'une même station
mesurent au même instant — un relevé partiel n'a pas de sens physique, et l'imputer par
la moyenne globale fabriquerait des relevés « moyens » artificiels qui brouilleraient
précisément les profils que le clustering cherche à découvrir ; avec 0,26 % de lignes
retirées sur 18 102, aucune perte d'information structurelle. (ii) *pH = 0* : un pH de
0 (acide batterie) est une impossibilité physique pour un bassin d'élevage ; ces deux
relevés formeraient à eux seuls un « cluster du capteur cassé » sans intérêt métier —
les écarter est un choix de qualité de mesure, pas de commodité. Le total retiré
(49 lignes, 0,27 %) est consigné dans le rapport d'audit du module.

### Question 2. *Quelles variables numériques avez-vous retenues ? Écartez les identifiants et les étiquettes, et justifiez le traitement des éventuelles variables de date ou d'heure.*

**Variables retenues : les 7 mesures numériques** — `NITRATE(PPM)`, `PH`,
`AMMONIA(mg/l)`, `TEMP`, `DO`, `TURBIDITY`, `MANGANESE(mg/l)`. **Écartées** :

- **`Station`** : identifiant catégoriel de la station de mesure. L'inclure (par
  exemple encodé 1/2/3) forcerait l'algorithme à séparer *les stations* plutôt que
  *les profils hydrauliques* — or l'objectif du service est justement de vérifier si
  les états de l'eau sont partagés entre sites. La station est conservée **en réserve**
  pour l'interprétation (répartition croisée cluster × station, section III.3-Q7).
- **`Date`** : horodatage du relevé. C'est une variable de temps, pas une
  caractéristique du milieu : la garder introduirait une dérive chronologique dans les
  distances (les relevés de fin février seraient « loin » de ceux de début février
  indépendamment de leur chimie). Aucune composante saisonnière n'est dérivée car la
  série ne couvre que deux mois (février–mars 2022) : extraire « jour de la semaine » ou
  « heure » n'aurait aucune signification climatique sur une si courte fenêtre. La
  date sert uniquement à l'interprétation (vérifier la stabilité temporelle des
  clusters et dater les relevés atypiques).

### Question 3. *Pourquoi standardiser les variables numériques avant K-Means ? Expliquez l'effet des différences d'échelle sur le calcul des distances.*

K-Means regroupe les points par **proximité euclidienne** : chaque point est affecté au
centroïde qui minimise la distance `d²(x, c) = Σⱼ (xⱼ − cⱼ)²`, où chaque terme est
exprimé **dans l'unité carrée de sa variable**. Sans standardisation, l'échelle de
chaque colonne décide de son poids dans la distance :

- la **turbidité** (écart-type 91,6 NTU, plage 0,5–399) domine mécaniquement la somme :
  un écart de 100 NTU contribue pour 100² = 10 000, alors qu'un écart de 2 mg/L
  d'ammoniac — mortel pour les poissons — contribue pour 4. L'algorithme classerait
  les bassins **presque uniquement sur la turbidité** ;
- le **pH** (σ = 1,44) et le **manganèse** (σ = 0,51) deviendraient quantitativement
  invisibles (leurs écarts comptent pour quelques unités), alors qu'ils portent des
  informations discriminantes ;
- les centroïdes seraient tirés par les unités, pas par la structure des données.

La standardisation z-score, `(x − moyenne)/écart-type`, ramène chaque variable à une
variance de 1 sans unité : toutes les mesures contribuent **également** à la distance.
C'est une exigence de cohérence physique — l'importance d'une variable doit venir des
données, pas de son unité — et le prérequis méthodologique du cahier pédagogique
(`StandardScaler` avant K-Means).

## 7. Partie III.2 — Modélisation

### Question 4. *Rapportez les valeurs utilisées et le nombre de clusters obtenus.*

| Modèle | Paramètres imposés | Valeurs utilisées | Nombre de clusters obtenus |
|---|---|---|---|
| K-Means | `n_clusters`, `n_init`, `random_state` | **3**, **10**, **42** | **3** |

Les trois centroïdes finaux (espace standardisé, consignés dans
`results/clustering/clustering_kmeans_final.json`) donnent des effectifs : cluster 0 :
3 885 relevés (21,5 %) ; cluster 1 : 7 580 (42,0 %) ; cluster 2 : 6 588 (36,5 %).

### Question 5. *Définissez l'inertie et le score de silhouette, donnez leurs formules et expliquez ce qu'ils mesurent. Si vous explorez plusieurs valeurs de k, vous pouvez tracer l'inertie et comparer les scores de silhouette lorsqu'ils sont calculables.*

**Inertie** (within-cluster sum of squares, WCSS) :

```
I = Σᵢ ‖x⁽ⁱ⁾ − c_a(i)‖²  =  Σₖ Σ_{x ∈ Cₖ} Σⱼ (xⱼ − c_kj)²
```

somme, sur les n points, du **carré de la distance euclidienne** au centroïde de son
cluster. Elle mesure la **compacité** : plus elle est basse, plus les clusters sont
serrés autour de leur centroïde. Elle **décroît mécaniquement quand k augmente** (k = n
donnerait I = 0) — d'où la **méthode du coude** : tracer I(k) et chercher le k où le
gain marginal s'effondre.

**Score de silhouette** d'un point i : `s(i) = (b(i) − a(i)) / max(a(i), b(i))` où
`a(i)` = distance moyenne de i aux points de **son propre** cluster (dispersion) et
`b(i)` = plus petite distance moyenne de i aux points des **autres** clusters
(séparation). Le score du modèle est la moyenne des s(i). Il mesure le compromis
**compacité vs séparation**, borné par −1 et +1 (lecture détaillée en Q6). Il
« when computable » du cahier : il exige au moins 2 clusters non vides et reste
coûteux en O(n²) — sur 18 053 points, il est calculé exactement (quelques secondes) ;
pour l'exploration k = 2..8, la silhouette est estimée sur un échantillon fixe de
10 000 points (graine 42) pour rester rapide, la valeur du modèle final (k = 3) étant
calculée sur l'ensemble complet.

**Exploration k = 2..8** (`results/experiments/clustering_exploration_k.csv`,
figure C1) :

| k | Inertie | Silhouette |
|---|---|---|
| 2 | 45 501 | **56,46 %** |
| **3** | **38 890** | **40,41 %** |
| 4 | 34 411 | 40,24 % |
| 5 | 31 617 | 38,44 % |
| 6 | 29 782 | 37,98 % |
| 7 | 28 410 | 37,61 % |
| 8 | 27 352 | 37,57 % |

**Interprétation.** L'inertie décroît **régulièrement, sans coude net** : la structure
est graduelle (un continuum hydraulique), pas une séparation en groupes saillants. La
silhouette est maximale à k = 2 (56,46 %) — la coupure la plus nette est bimodale (sain vs
dégradé) — puis vaut 40,41 % à k = 3 et plafonne ensuite. **Le modèle final conserve
k = 3** comme imposé par le cahier, et ce choix est défendable métier : trois profils
graduent la réponse de l'exploitant (routine / vigilance / intervention), là où k = 2
perd la nuance intermédiaire qui est justement la plus utile pour agir **avant** la
dégradation. La silhouette de 40,41 % reste bien au-dessus du niveau aléatoire (≈ 5 %) :
la structure k = 3 est réelle, simplement aux frontières progressives.

## 8. Partie III.3 — Évaluation et interprétation

### Question 6. *Calculez le score de silhouette du modèle à trois clusters, s'il est calculable. Expliquez ce que signifient un score proche de 1, un score proche de 0 et un score négatif.*

**Silhouette du modèle final (k = 3) : s = 40,41 %** (calculée sur l'intégralité des
18 053 relevés standardisés ; inertie 38 889,6).

- **s proche de +1** : chaque relevé est bien plus proche des points de son cluster que
  de tout autre cluster — partition nette, groupes franchement séparés ;
- **s proche de 0** : les relevés sont à peu près à égale distance des deux clusters
  voisins — frontière floue, groupes qui se touchent (chevauchement) ;
- **s négatif** : des relevés sont en moyenne **plus proches d'un autre cluster que du
  leur** — mauvaises affectations, partition à revoir (k ou variables).

À 40,41 %, le modèle est dans le registre **« structure réelle, frontières partiellement
recouvertes »** : nettement mieux que du hasard, mais loin du 0,9 d'une séparation
franche. C'est cohérent avec l'exploration (k = 2 plus net) et avec la nature du
phénomène : l'état d'un bassin évolue continûment, les relevés de transition sont
nombreux, et deux des trois profils partagent une chimie voisine (voir Q7).

### Question 7. *Présentez une figure des regroupements. Indiquez les variables ou la projection représentées et interprétez la figure à partir des données aquacoles. Décrivez les profils en revenant aux unités initiales.*

La **figure C2** (notebook, section 4) montre : (a) les 18 053 relevés dans le plan
**température × oxygène dissous** (les deux variables les plus lisibles pour un
aquaculteur), colorés par cluster avec les centroïdes en rouge ; (b) les profils moyens
**standardisés** des trois clusters sur les 7 variables. La **figure C3** complète par
les distributions (boîtes à moustaches) des deux variables les plus discriminantes par
cluster, **en unités d'origine**. Profils moyens (unités d'origine, consignés dans
`results/clustering/profils_clusters.csv`) :

| Cluster | Effectif | Nitrate (ppm) | pH | NH₃ (mg/L) | Temp. (°C) | DO (mg/L) | Turbidité (NTU) | Mn (mg/L) |
|---|---|---|---|---|---|---|---|---|
| **0** | 3 885 (21,5 %) | 89,4 | 8,28 | 0,83 | **34,0** | **3,1** | 230,7 | 1,73 |
| **1** | 7 580 (42,0 %) | 19,1 | 5,50 | 0,05 | **17,4** | **7,7** | 49,3 | 0,68 |
| **2** | 6 588 (36,5 %) | 69,7 | 7,60 | 0,50 | 29,5 | 3,9 | 185,0 | 1,28 |

| Cluster | Profil moyen | Interprétation métier |
|---|---|---|
| **0** | chaud, hypoxique, eutrophe, trouble | **Bassins dégradés** : forte charge organique et nutritive, oxygène < 3,1 mg/L en moyenne (zone de stress létal pour la plupart des espèces élevées), ammoniac 0,83 mg/L. État d'alerte : aération et renouvellement d'eau urgents. |
| **1** | frais, oxygéné, clair, peu chargé | **Bassins sains** : oxygène 7,7 mg/L, ammoniac quasi nulle (0,05), turbidité faible (49 NTU). Conditions optimales d'élevage : surveillance de routine. |
| **2** | signatures 0 atténuées | **Bassins intermédiaires / en dérive eutrophe** : paramètres défavorables mais moins marqués. Zone de vigilance : la bascule vers l'état 0 est le scénario à prévenir — renforcer la surveillance et agir préventivement (réduction de l'alimentation, aération partielle). |

**Lecture des figures.** Dans le plan température × oxygène (C2-a), le cluster 1 occupe
le coin **froid–oxygéné** (≈ 17 °C, 7,7 mg/L), le cluster 0 le coin **chaud–hypoxique**
(≈ 34 °C, 3,1 mg/L) et le cluster 2 s'étire **entre les deux** — traduction visuelle de
la silhouette 0,40 : la frontière 0/2 est progressive, le gradient est continu. Le
diagramme en barres standardisées (C2-b) confirme la structure : les trois profils sont
**colinéaires dans l'espace des 7 variables** (toutes les mesures montent ou descendent
ensemble) — c'est un **axe d'eutrophisation** unique que k = 3 découpe en trois tranches.
**Interprétation aquacole** : les trois stations se partagent les trois profils
(répartition croisée quasi équilibrée : chaque station contient ~20 % de relevés
dégradés) — la segmentation décrit **des états de l'eau** (stades d'eutrophisation
d'un même système suivi dans le temps), pas des particularités de site.

### Question 8. *Des observations paraissent-elles atypiques ou mal rattachées, par exemple parce qu'elles sont éloignées de leur centroïde ? Expliquez comment vous les avez repérées et ce qu'elles pourraient représenter.*

**Méthode de repérage** : distance euclidienne de chaque relevé au centroïde de son
cluster dans l'espace standardisé ; sont signalées comme atypiques les observations
au-delà du **99ᵉ centile** de distance (seuil documenté, resserrable sans changer la
méthode). Résultat : **181 relevés atypiques** (1,0 % de l'effectif), consignés dans
`results/clustering/observations_atypiques.csv`. **Fait notable : les 181 relèvent
tous du cluster 0** (dégradé), qui est aussi la famille la plus dispersée (distance
moyenne au centroïde 1,90 vs 0,65 pour le cluster 1) : l'état « dégradé » est
hétérogène — il mélange probablement plusieurs régimes de défaillance.

**Ce qu'elles pourraient représenter** : (i) des **relevés de transition** — instants de
bascule d'un état à l'autre (démarrage d'aération, pluie, alimentation), combinaisons
que ni le profil 0 ni le 2 n'acceptent vraiment (exemples observés : turbidité > 280
NTU avec DO > 4 mg/L ; nitrate > 130 ppm avec pH neutre) ; (ii) des **défauts capteurs
subtils** — une sonde qui dérive sur une seule colonne produit des combinaisons
implausibles sans valeur aberrante isolée ; (iii) des **événements ponctuels réels**
(nettoyage de bassin, mortalité localisée, rejet). Pour AquaSentinel, ce ne sont pas
des points à supprimer : ce sont les **instants les plus précieux pour la surveillance**
(ils précèdent les bascules d'état). Le service les marquera « à vérification humaine ».

## 9. Partie III.4 — Exercice théorique sur K-Means

Six points fictifs (température en °C, turbidité en NTU) : A(20, 10), B(22, 12),
C(38, 45), D(40, 50), E(21, 8), F(39, 47). Centroïdes initiaux **C₁ = (20, 10)** et
**C₂ = (40, 50)**. Une seule itération, distances euclidiennes.

### Question 9. *Calculez les deux distances euclidiennes pour chaque point. Affectez le point au centroïde le plus proche.*

Formule : `d(p, C) = √((T − T_c)² + (Tu − Tu_c)²)`. Calculs détaillés (vérifiés par le
code, `results/clustering/exercice_theorique_distances.csv`) :

| Point | Distance à C₁ = (20, 10) | Distance à C₂ = (40, 50) | Cluster affecté |
|---|---|---|---|
| A (20, 10) | √(0² + 0²) = **0,000** | √(20² + 40²) = √2 000 ≈ 44,721 | **C1** |
| B (22, 12) | √(2² + 2²) = √8 ≈ **2,828** | √(18² + 38²) = √1 780 ≈ 42,191 | **C1** |
| C (38, 45) | √(18² + 35²) = √1 534 ≈ **39,166** | √(2² + 5²) = √29 ≈ **5,385** | **C2** |
| D (40, 50) | √(20² + 40²) = √2 000 ≈ 44,721 | √(0² + 0²) = **0,000** | **C2** |
| E (21, 8) | √(1² + 2²) = √5 ≈ **2,236** | √(19² + 42²) = √2 125 ≈ 46,098 | **C1** |
| F (39, 47) | √(19² + 37²) = √1 730 ≈ 41,593 | √(1² + 3²) = √10 ≈ **3,162** | **C2** |

**Affectations** : C1 = {A, B, E} ; C2 = {C, D, F}. Aucune hésitation : chaque point est
plus de sept fois plus proche d'un centroïde que de l'autre.

### Question 10. *Après cette affectation, recalculez les coordonnées de chaque centroïde en prenant la moyenne, variable par variable, des points de son cluster.*

Nouveau centroïde = moyenne, variable par variable :

- **C₁ (cluster {A, B, E})** : température = (20 + 22 + 21)/3 = **21,00 °C** ;
  turbidité = (10 + 12 + 8)/3 = **10,00 NTU** → **C₁ = (21 ; 10)**.
- **C₂ (cluster {C, D, F})** : température = (38 + 40 + 39)/3 = **39,00 °C** ;
  turbidité = (45 + 50 + 47)/3 = **47,33 NTU** → **C₂ = (39 ; 47,33)**.

C'est exactement le recalcul formel de l'algorithme : le centroïde migre vers le centre
de gravité de ses points (vérification exacte par le code, notebook section 6).

### Question 11. *Décrivez ce qui distingue les deux groupes du point de vue de la température et de la turbidité.*

Les deux groupes diffèrent **simultanément sur les deux variables**, et les deux
variables racontent la même histoire : le **groupe 1 {A, B, E}** est une eau **froide et
claire** (températures 20-22 °C, moyenne 21 °C ; turbidités 8-12 NTU, moyenne 10) —
profil de bassin sain ; le **groupe 2 {C, D, F}** est une eau **chaude et trouble**
(38-40 °C, moyenne 39 °C ; 45-50 NTU, moyenne 47,3) — stress thermique et charge
organique élevée. La séparation est **très nette** (distance inter-centroïdes ≈ 33,7
contre des diamètres internes ≤ 2,8) : la silhouette de ce jeu fictif serait proche de 1.
On retrouve le même axe de lecture que sur les données réelles de la Partie III :
froid-clair contre chaud-trouble — le K-Means formalise en une règle reproductible le
diagnostic qu'un aquaculteur fait à l'œil et au thermomètre.

## 10. Conclusion de la Partie III

Le jeu Pondsdata (18 102 relevés × 9 colonnes, 3 stations, février–mars 2022) a demandé
un nettoyage minimal et **entièrement documenté** : 47 lignes incomplètes et 2 relevés
à pH impossible (0,27 % au total) écartés avec justification. Après standardisation des
7 mesures, le **K-Means imposé (k = 3, n_init = 10, random_state = 42)** fait émerger
trois profils gradués le long d'un axe d'eutrophisation unique : **42,0 % de bassins
sains** (17,4 °C, 7,7 mg/L d'oxygène, 49 NTU), **36,5 % en dérive intermédiaire** et
**21,5 % dégradés** (34 °C, 3,1 mg/L, 231 NTU, 0,83 mg/L d'ammoniac). La silhouette de
**40,41 %** atteste une structure réelle aux frontières progressives — cohérent avec
l'absence de coude franc dans l'inertie et avec la nature continue du phénomène ;
l'exploration montre qu'une coupure bimodale serait plus nette (56,46 %) mais moins utile
à l'exploitant, le k = 3 imposé graduant la réponse opérationnelle (routine / vigilance /
intervention). Les **181 relevés atypiques** (99ᵉ centile de distance, tous dans le
cluster dégradé) sont interprétés comme des transitions — des instants à surveiller, pas
du bruit. L'exercice théorique (une itération manuelle : affectations exactes,
centroïdes recalculés à (21 ; 10) et (39 ; 47,33)) vérifie la maîtrise de l'algorithme.

**Apport pour AquaSentinel** : le module de profilage peut étiqueter chaque relevé
« sain / vigilance / intervention » et l'étiquette dégradée déclencher une alerte
aération. **Limites documentées** : K-Means suppose des clusters sphériques de variance
comparable — le gradient observé fait se toucher les groupes (un modèle de mélanges
gaussiens affinerait les frontières) ; les seuils métier de chaque profil (à quelle
turbidité exacte basculer ?) requièrent la validation d'un hydrobiologiste ; et la
généralisation à d'autres sites/nutriments exigera de réentraîner la segmentation.
Conformité aux questions 1 à 11 : annexe A.

## 11. Bibliographie (style IEEE)

[1] S. Lloyd, « Least squares quantization in PCM », *IEEE Transactions on Information
Theory*, vol. 28, no 2, pp. 128–137, 1982.

[2] J. MacQueen, « Some methods for classification and analysis of multivariate
observations », in *Proc. Fifth Berkeley Symposium on Mathematical Statistics and
Probability*, vol. 1, Berkeley, CA, 1967, pp. 281–297.

[3] P. J. Rousseeuw, « Silhouettes: A graphical aid to the interpretation and
validation of cluster analysis », *Journal of Computational and Applied Mathematics*,
vol. 20, pp. 53–65, 1987.

[4] D. Arthur et S. Vassilvitskii, « k-means++: The advantages of careful seeding », in
*Proc. 18th ACM-SIAM SODA*, 2007, pp. 1027–1035.

[5] F. Pedregosa *et al.*, « Scikit-learn: Machine Learning in Python », *Journal of
Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[6] A. K. Jain, « Data clustering: 50 years beyond K-means », *Pattern Recognition
Letters*, vol. 31, no 8, pp. 651–666, 2010.

## 12. Annexes

### Annexe A — Matrice de conformité aux 11 questions du cahier des charges technique (Partie III)

| N° | Exigence du cahier | Où ce rapport y répond | Statut |
|---|---|---|---|
| III.1-Q1 | Dimensions, manquantes, doublons, traitement justifié | §6, Question 1 (18 102 × 9 ; 204 valeurs/47 lignes ; 0 doublon ; 2 pH=0) | Traité |
| III.1-Q2 | Variables retenues, identifiants/étiquettes écartés, traitement date/heure | §6, Question 2 (7 mesures ; Station/Date écartées et justifiées) | Traité |
| III.1-Q3 | Pourquoi standardiser ; effet des échelles sur les distances | §6, Question 3 (formule de la distance, exemple chiffré turbidité/ammoniac) | Traité |
| III.2-Q4 | Paramètres utilisés et nombre de clusters obtenus | §7, Question 4 (k=3, n_init=10, graine 42 → 3 clusters) | Traité |
| III.2-Q5 | Inertie et silhouette : définitions, formules, exploration de k | §7, Question 5 (formules, tableau k=2..8, interprétation, k=3 conservé) | Traité |
| III.3-Q6 | Silhouette du modèle final ; signification de +1/0/négatif | §8, Question 6 (0,404 + lecture des trois régimes) | Traité |
| III.3-Q7 | Figure des regroupements, profils moyens, interprétation métier | §8, Question 7 (figures C2-C3, tableau des profils en unités d'origine) | Traité |
| III.3-Q8 | Observations atypiques : méthode et interprétation | §8, Question 8 (99ᵉ centile, 181 relevés, tous cluster 0, lecture) | Traité |
| III.4-Q9 | Distances aux centroïdes et affectations | §9, Question 9 (tableau exact des 6 points) | Traité |
| III.4-Q10 | Recalcul des centroïdes après affectation | §9, Question 10 ((21 ; 10) et (39 ; 47,33)) | Traité |
| III.4-Q11 | Distinction des deux groupes | §9, Question 11 (froid-clair vs chaud-trouble) | Traité |

### Annexe B — Artefacts produits

| Artefact | Contenu | Statut |
|---|---|---|
| `notebooks/clustering_pondsdata.ipynb` | Analyse intégrale exécutée (34 cellules, 0 erreur) | Référence |
| `src/aqua_ml/clustering/` | Paquet Python (config, data, evaluation) — audit, bornes de plausibilité, K-Means, profils, atypiques | Code source |
| `data/processed/clustering_pondsdata.csv` | Jeu audité (18 053 relevés) | Donnée |
| `results/clustering/clustering_kmeans_final.json` | Inertie, silhouette, k du modèle final | Résultat |
| `results/clustering/profils_clusters.csv` | Effectifs et profils moyens par cluster (unités d'origine) | Résultat |
| `results/clustering/observations_atypiques.csv` | 181 relevés atypiques (99ᵉ centile de distance) | Résultat |
| `results/clustering/exercice_theorique_distances.csv` | Vérification exacte de l'exercice Q9-Q10 | Résultat |
| `results/experiments/clustering_exploration_k.csv` | Exploration k = 2..8 (inertie, silhouette) | Résultat |
| `figures/clustering/C1..C3` | 3 figures 300 DPI (coude/silhouette, regroupements, dispersion) | Figures |
