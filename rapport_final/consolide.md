# Rapport final — Smart Startup Aquatech

## Classification, régression et clustering au service d'AquaSentinel

**Module** : Digital Skills & IA — cycle d'ingénieur IAGE, filière Aquaculture et Gestion des Exploitations
**Groupe** : 5 — startup fictive « AquaSentinel » | **Année universitaire** : 2026–2027

---

## Table des matières

1. Introduction générale
2. Présentation de la startup
3. Démarche générale et jeux de données
4. Partie I — Classification de la qualité de l'eau
5. Partie II — Régression : prédiction du prix du poisson
6. Partie III — Clustering : segmentation des bassins
7. Partie IV — Innovation et déploiement
8. Conclusion générale
9. Références
10. Annexes

---

## 1. Introduction générale

Le projet **Smart Startup Aquatech** demande de construire, sur trois jeux de données
aquacoles, les trois briques d'apprentissage automatique d'une même startup fictive :
**classer** la qualité de l'eau (apprentissage supervisé à cible catégorielle),
**prédire** un prix continu (apprentissage supervisé à cible numérique) et
**regrouper** des relevés sans étiquette (apprentissage non supervisé). Ce rapport final
consolide les résultats des trois activités ; chacune est développée intégralement dans
son propre rapport détaillé et son notebook, exécutés et versionnés dans le dépôt :

| Partie | Activité | Jeu de données | Rapport détaillé (dans le dépôt) |
|---|---|---|---|
| I | Classification de la qualité de l'eau | `CLASSIFICATION_Groupe5_AquacultureWaterQuality.xlsx` (4 300 obs.) | `rapport_classification.pdf` (30 p., 21 questions) |
| II | Régression du prix du poisson | `REGRESSION_FishPrice.csv` (2 281 obs.) | `rapport_regression.pdf` (17 p., 7 questions) |
| III | Clustering des bassins | `CLUSTERING_Pondsdata.csv` (18 102 obs.) | `rapport_clustering.pdf` (17 p., 11 questions) |

Les trois activités sont **indépendantes par leur jeu de données, leur méthode et leur
livrable** ; ce rapport suit la structure imposée par le cahier des charges (contexte
startup, méthodologie, analyses par partie, résultats, interprétation, limites, déploiement)
en renvoyant aux rapports détaillés pour chaque question du cahier technique.

## 2. Présentation de la startup

**AquaSentinel** vend un service de surveillance intelligente aux exploitations
aquacoles. Le concept : instrumenter les bassins (capteurs physico-chimiques), transformer
les relevés en décisions d'exploitation (aération, renouvellement d'eau, tri des lots,
fixation des prix) et facturer un abonnement à l'exploitant. Le positionnement est
celui d'un **assistant décisionnel** — le modèle alerte et estime, l'exploitant décide.

Les trois activités du projet correspondent à trois modules du service. **Classification** :
le moteur d'alerte qualité d'eau (trois classes ; l'alerte « mauvaise qualité » déclenche
une intervention). **Régression** : le module de valorisation des lots (prix indicatif
par poisson à la pesée, homogénéisation de la facturation entre sites). **Clustering** :
le module de profilage des bassins (typologie sain / intermédiaire / dégradé, socle des
recommandations de surveillance). Le marché visé est celui des fermes piscicoles
intensives, où la mortalité liée à la qualité d'eau et la variabilité des prix sont les
deux premiers postes de perte.

## 3. Démarche générale et jeux de données

La démarche est commune aux trois parties et conforme aux cahiers pédagogique et
technique : audit des données (dimensions, manquants, doublons, valeurs impossibles),
analyse exploratoire (distributions, corrélations), préparation (standardisation
StandardScaler pour les modèles sensibles aux échelles — KNN et K-Means), modélisation
avec les hyperparamètres **imposés** (aucun optimisé : les baselines officielles sont
conservées), évaluation loyale (séparation 80/20, `random_state=42`, prévention des
fuites : tout ajustement sur le seul entraînement), et interprétation métier systématique.
Trois principes ont gouverné le travail : **reproductibilité** (notebooks exécutés de
bout en bout, paquets Python `src/aqua_ml/`, résultats versionnés), **honnêteté
statistique** (limites documentées, métriques non gonflées, avertissements sur l'origine
synthétique des jeux) et **séparation stricte des trois activités** (jeux, notebooks,
rapports, résultats et figures distincts).

## 4. Partie I — Classification de la qualité de l'eau

**Question traitée** : prédire la classe de qualité de l'eau (0, 1, 2) d'un bassin à
partir de 14 mesures physico-chimiques. **Jeu** : 4 300 observations, classes
équilibrées (1 400 / 1 400 / 1 500), jeu synthétique documenté (Mendeley Data,
DOI 10.17632/y78ty2g293.1, CC BY 4.0). **Protocole** : séparation stratifiée 80/20
(3 440 / 860, graine 42), cinq modèles imposés (KNN k=5 standardisé, régression
logistique, arbre profondeur 5, GaussianNB, Random Forest 100 arbres).

**Résultats sur le test (n = 860)** : la **Random Forest baseline domine** —
accuracy **98,72 %**, F1 macro **98,73 %**, rappel homogène par classe (98,90 % /
99,30 % / 97,98 %), matrice de confusion avec 11 erreurs seulement ; la validation croisée 5 plis
confirme (99,22 % ± 0,52 point de pourcentage) et la CV imbriquée écarte le surapprentissage. Les quatre
autres modèles s'échelonnent de 83,00 % (régression logistique) à 98,46 % (arbre) de F1 macro.
L'explicabilité (importances) identifie six variables motrices (turbidité, oxygène
dissous, nitrate, pH, température, ammoniac) ; l'analyse des erreurs montre des
recouvrements de plages entre classes, un plafond irréductible (aucun des 24 pipelines
testés ne dépasse 99,60 % de F1 macro en CV). La robustesse au bruit de mesure chute (F1 93,00 % avec 2 % de
bruit relatif) : **la précision métrologique des capteurs est le prérequis n° 1 de tout
déploiement**. Recommandation : Random Forest baseline retenue pour le moteur d'alerte
(gain des candidats optimisés non significatif, McNemar/bootstrap à l'appui), filtre de
confiance ≥ 99,00 % (zéro erreur observée sous ce seuil) pour toute alerte automatique.
Détail intégral (21 questions) : `rapport_classification.pdf`.

## 5. Partie II — Régression : prédiction du prix du poisson

**Question traitée** : estimer le prix continu `Price.TL` d'un poisson à partir de 8
caractéristiques (poids, longueur, largeur, hauteur, coût d'élevage, âge, score de
qualité, disponibilité saisonnière). **Jeu** : `REGRESSION_FishPrice.csv`, 2 281
observations, cible quasi gaussienne (moyenne 415,88 TL, écart-type 92,77 TL), 0
manquant, 0 doublon. **Protocole** : 80/20 non stratifié (1 824 / 457, graine 42),
trois modèles imposés — régression linéaire (`fit_intercept=True`), arbre de régression
(`max_depth=5`), KNN (`n_neighbors=5`, standardisé).

**Résultats sur le test** : la **régression linéaire domine sur les trois métriques
simultanément** — MAE **42,12 TL**, RMSE **52,16 TL**, R² **70,07 %** — devant l'arbre
(R² 62,33 %) et le KNN (R² 56,91 %) ; la CV 5 plis confirme (71,00 % ± 2,30 points). La cible est expliquée à 70,07 % par une relation quasi exclusivement
linéaire au **poids** (r = +0,794 ; coefficient ≈ 494 TL/kg, +1,95 TL/cm de longueur) ;
l'erreur absolue médiane (35,6 TL ≈ 8,6 % du prix) et la part de prédictions à ±10 %
(56,7 %) qualifient l'outil d'**aide à la fixation du prix** : indicatif, pas une
facture. **Recommandation** : modèle linéaire retenu pour le module de valorisation —
précision suffisante, interprétable en TL/kg pour l'exploitant, 9 paramètres seulement
(déploiement embarqué sur balance connectée possible). Limites : 30 % de variance
inexpliquée (marché, saison — absents du jeu), hétéroscédasticité modérée aux prix
élevés, jeu à remplacer par des prix réels avant usage commercial. Détail intégral
(7 questions) : `rapport_regression.pdf`.

## 6. Partie III — Clustering : segmentation des bassins

**Question traitée** : découvrir des profils homogènes dans 18 102 relevés
environnementaux de bassins **sans aucune étiquette**. **Jeu** :
`CLUSTERING_Pondsdata.csv`, 7 mesures physico-chimiques sur 3 stations (février–mars
2022) ; audit : 47 lignes incomplètes et 2 relevés à pH impossible écartés (0,27 %),
18 053 relevés conservés. **Protocole** : K-Means imposé (k = 3, n_init = 10, graine 42)
sur les 7 mesures standardisées (Station et Date écartées — identifiant et horodatage) ;
exploration coude/silhouette pour k = 2..8, k = 3 conservé pour le modèle final.

**Résultats** : silhouette **40,41 %** (inertie 38 890) — structure réelle, aux frontières
progressives : l'inertie décroît sans coude net et la silhouette la plus nette serait
bimodale (56,46 % à k = 2). Les trois profils graduents un **axe d'eutrophisation** :
**cluster 1 — 42,0 % de bassins sains** (17,4 °C, oxygène 7,7 mg/L, turbidité 49 NTU,
ammoniac 0,05) ; **cluster 2 — 36,5 % en dérive intermédiaire** (29,5 °C, 3,9 mg/L) ;
**cluster 0 — 21,5 % dégradés** (34,0 °C, oxygène 3,1 mg/L, turbidité 231 NTU, ammoniac
0,83) — la zone d'alerte aération. Les 181 relevés atypiques (99ᵉ centile de distance,
tous dans le cluster dégradé, sa famille la plus dispersée) sont interprétés comme des
**transitions** à surveiller, pas du bruit. L'exercice théorique (itération manuelle de
K-Means : affectations exactes, centroïdes recalculés (21 ; 10) et (39 ; 47,33))
confirme la maîtrise de l'algorithme. **Apport startup** : typologie « sain / vigilance /
intervention » directement exploitable pour différencier les recommandations de
surveillance. Limites : hypothèse de clusters sphériques (un modèle de mélanges
gaussiens affinerait les frontières), seuils métier à valider par un hydrobiologiste.
Détail intégral (11 questions) : `rapport_clustering.pdf`.

## 7. Partie IV — Innovation et déploiement

**Choix de la solution.** Chaque module s'appuie sur son modèle gagnant : Random Forest
100 arbres pour l'alerte qualité (F1 macro 98,73 %), régression linéaire pour le prix
(MAE 42,12 TL, 9 paramètres), typologie K-Means k = 3 pour le profilage. Ces choix
expérimentaux sont **argumentés par les métriques ET les contraintes d'usage**
(interprétabilité, coût embarqué, erreurs métier) — pas par le score seul. Comparaison
des approches : une approche **à règles explicites** (seuils d'oxygène, de pH) est
auditable mais figée — elle ne s'adapte pas aux interactions entre variables que les
modèles capturent ; une approche **fondée sur les données** apprend les seuils et leurs
interactions mais exige des données représentatives et une surveillance de dérive ;
l'**hybride** est retenu : les modèles prédisent, les règles métier encadrent (le filtre
de confiance ≥ 0,99 de la classification, le prix plancher/plafond ± 1 RMSE de la
régression, l'étiquette « intervention » du clustering déclenche l'alerte) — c'est la
formule qui sécurise l'exploitant tout en profitant de l'apprentissage.

**Architecture fonctionnelle.**

| Composant | Technologie | Justification | Limite |
|---|---|---|---|
| Capteurs / source | Sonde multiparamètre (nitrate, pH, NH₃, T°, OD, turbidité, Mn) + balance connectée | Mesures déjà présentes dans les jeux ; le module classification exige une calibration < 1-2 % | Dérive capteur = premier risque (robustesse mesurée : F1 0,93 à 2 % de bruit) |
| Prétraitement | Pipeline Python (`src/aqua_ml/`) — validation d'entrées, standardisation | Identique à l'entraînement, rejet propre des valeurs impossibles | À répliquer exactement en production (versionnage des transformations) |
| Modèles ML | RF baseline (alerte), linéaire (prix), K-Means (profilage) | Artefacts joblib rechargeables (`models/`) | Jeux synthétiques : validation terrain requise avant usage réel |
| API / service | FastAPI (prototype livré : `/health`, `/model-info`, `/predict`, `/predict-batch`) | Testable, documentée (Swagger), charge l'artefact unique | Prototype pédagogique — pas de robustesse de production (auth, charge) |
| Interface | Application mobile de l'exploitant (maquette) | Alertes poussées, prix indicatif à la pesée, état du bassin | Hors périmètre du module — livrée en maquette |

**Options de déploiement comparées** : (i) **API cloud** — centralisée, facile à mettre à
jour, mais dépendante du réseau de la ferme ; (ii) **embarqué local** (le linéaire tient
sur une balance, la RF sur un Raspberry Pi) — fonctionne hors ligne, mais mise à jour des
modèles manuelle. **Retenu : API pour la plateforme de surveillance + embarqué pour le
module prix** (9 paramètres, aucune dépendance réseau à la pesée). Contraintes anticipées :
**techniques** (dérive des données — un suivi hebdomadaire des distributions d'entrée est
prévu ; réentraînement sur données réelles étiquetées, validation bloquée dans le temps),
**financières** (coût capteurs calibrés, hébergement — un prototype démontable avant tout
investissement), **maintenance** (versionnage des artefacts et non-régression automatisée :
la CI rejoue les 59 tests et la comparaison des métriques à chaque modification).
**Limites pratiques et éthiques** : biais des jeux synthétiques (performance mesurée = 
reconstruction de la génération, pas une performance terrain), qualité capteurs
(mesures impossibles observées dans les jeux réels : pH = 0), confidentialité (les relevés
de bassins sont des données d'exploitation — l'API prototype ne stocke rien, la production
exigera consentement et agrégation), et conséquences d'une erreur : une fausse absence
d'alerte peut coûter un cheptel — d'où le filet de sécurité humain systématique.
**Démonstration** : l'API FastAPI locale (démarrable par `make api`) permet de vérifier le
trajet complet capteurs → validation → prédiction → réponse JSON avec confiance ; elle
démontre la faisabilité technique du service, pas sa validité terrain.

## 8. Conclusion générale

Le projet établit les trois briques algorithmiques d'AquaSentinel sur des protocoles
rigoureux et reproductibles. La **classification** atteint 0,987 de F1 macro (Random
Forest baseline, 21 questions traitées) et fixe le prérequis métrologique du service ;
la **régression** livre un estimateur de prix à ±42 TL (linéaire, R² 0,70, 7 questions)
directement déployable sur balance connectée ; le **clustering** fait émerger une
typologie graduée des bassins (sain 42 % / intermédiaire 36,5 % / dégradé 21,5 %,
silhouette 0,40, 11 questions dont l'exercice théorique). L'apport pour la startup est
un **démonstrateur complet et honnête** : API fonctionnelle, 59 tests automatisés,
artefacts rechargeables, CI de non-régression — et une doctrine claire : les modèles
assistent, l'exploitant décide.

**Améliorations envisagées** : collecte de données réelles multi-sites et multi-saisons
(prérequis absolu — les trois jeux sont pédagogiques/synthétiques), extension du jeu de
variables (nitrates, salinité, chlorophylle, contexte d'élevage), ré-optimisation
d'hyperparamètres sur données réelles, mélanges gaussiens pour affiner les frontières de
clusters, et la validation métier (hydrobiologiste, économiste du marché) avant toute
offre commerciale.

## 9. Références

[1] F. Pedregosa *et al.*, « Scikit-learn: Machine Learning in Python », *JMLR*, vol. 12,
pp. 2825–2830, 2011.

[2] V. Veeramsetty *et al.*, « Water quality prediction and classification in
aquaculture », *Data in Brief*, vol. 42, 108338, 2022. DOI : 10.17632/y78ty2g293.1
(jeu de classification, CC BY 4.0).

[3] S. Lloyd, « Least squares quantization in PCM », *IEEE Trans. Inf. Theory*,
vol. 28, no 2, pp. 128–137, 1982.

[4] J. MacQueen, « Some methods for classification and analysis of multivariate
observations », *Proc. 5th Berkeley Symp.*, 1967, pp. 281–297.

[5] P. J. Rousseeuw, « Silhouettes: A graphical aid to the interpretation and validation
of cluster analysis », *J. Comput. Appl. Math.*, vol. 20, pp. 53–65, 1987.

[6] L. Breiman, « Random Forests », *Machine Learning*, vol. 45, pp. 5–32, 2001.

[7] T. Hastie, R. Tibshirani et J. Friedman, *The Elements of Statistical Learning*,
2ᵉ éd., Springer, 2009.

[8] D. Arthur et S. Vassilvitskii, « k-means++: The advantages of careful seeding »,
*Proc. SODA*, 2007, pp. 1027–1035.

## 10. Annexes

### Annexe A — Conformité aux questions du cahier des charges technique

| Partie | Questions | Rapport détaillé (dépôt) | Statut |
|---|---|---|---|
| I. Classification | 21/21 | `rapport_classification.pdf` (annexe A : matrice de conformité) | Toutes traitées |
| II. Régression | 7/7 | `rapport_regression.pdf` (annexe A) | Toutes traitées |
| III. Clustering (dont exercice théorique) | 11/11 | `rapport_clustering.pdf` (annexe A) | Toutes traitées |
| IV. Innovation et déploiement | 7/7 | §7 du présent rapport | Toutes traitées |

### Annexe B — Livrables et reproductibilité

| Livrable | Emplacement (dépôt) |
|---|---|
| Notebooks exécutés (3 activités) | `notebooks/classification_aquaculture.ipynb` (150 cellules), `notebooks/regression_fishprice.ipynb` (34), `notebooks/clustering_pondsdata.ipynb` (34) |
| Paquets Python | `src/aqua_ml/` (classification), `src/aqua_ml/regression/`, `src/aqua_ml/clustering/` |
| Scripts CLI | `scripts/` (train, evaluate, export, predict — classification), modules audit/split/évaluation pour II et III |
| Résultats versionnés | `results/` (classification : 41 fichiers ; `results/regression/` : 7 ; `results/clustering/` : 5 + exploration k) |
| Figures 300 DPI | `figures/` (16, classification), `figures/regression/` (R1-R5), `figures/clustering/` (C1-C3) |
| API prototype | `api/` (FastAPI : `/health`, `/model-info`, `/predict`, `/predict-batch`) |
| Tests automatisés | `tests/` (59 tests pytest : 33 classification, 13 régression, 13 clustering — non-régression à 1e-6) |
| CI GitHub Actions | `.github/workflows/ci.yml` (tests + non-régression + chargement artefacts + API à chaque push) |
| Rapports PDF | `rapport_classification.pdf` (30 p.), `rapport_regression.pdf` (17 p.), `rapport_clustering.pdf` (17 p.), présent rapport final |
