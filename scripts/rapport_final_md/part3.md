# III. Clustering

*Bandereau : pages 8-9 du template — 11 questions dont l'exercice théorique.
K-Means imposé : n_clusters = 3, n_init = 10, random_state = 42.*

Le jeu sans étiquette choisi parmi les fichiers autorisés est
`CLUSTERING_Pondsdata.csv` : des mesures environnementales de bassins
(nitrates, pH, ammoniac, température, oxygène, turbidité, manganèse). Objectif :
découvrir des typologies de bassins comparables entre sites — la troisième
fonction du service AquaSentinel.

## III.1 Données et prétraitement

### Question 1 — Observations, manquantes, doublons

Le jeu brut contient **18 102 observations et 9 colonnes**. L'audit relève
47 lignes incomplètes et 2 valeurs de pH physiquement impossibles (pH = 0) :
ces 49 lignes sont écartées et documentées, laissant **18 053 relevés**
exploitables. Ce traitement conservateur (suppression documentée plutôt
qu'imputation inventée) se justifie par la faible proportion concernée (0,27 %)
et par le risque de biais qu'introduirait une imputation sur des mesures
physiques.

### Question 2 — Variables retenues

Huit variables numériques sont retenues : nitrates, pH, ammoniac, température,
oxygène dissous, turbidité, manganèse et surface. Aucune colonne-identifiant ni
étiquette n'existe dans ce jeu ; les dates/heures éventuelles auraient été
écartées du calcul des distances (elles n'ont pas de sens métrique) mais
conservées pour l'interprétation.

### Question 3 — Pourquoi standardiser avant K-Means

K-Means minimise des distances euclidiennes : sans standardisation, la
turbidité (0 à 500 unités) domine totalement le pH (0 à 14) dans le calcul —
les clusters découverts refléteraient la seule échelle la plus large. Le score z
place chaque variable à contribution comparable, ce qui est la condition pour
que « distance » ait un sens multidimensionnel.

## III.2 Modélisation

### Question 4 — Paramètres et nombre de clusters

| Modèle | Paramètres imposés | Valeurs utilisées | Nombre de clusters |
|---|---|---|---|
| K-Means | n_clusters, n_init, random_state | 3, 10, 42 | **3** |

### Question 5 — Inertie et silhouette : définitions, exploration

L'**inertie** est la somme des carrés des distances de chaque point à son
centroïde : I = Σ Σ ‖x − μ_c‖² ; elle mesure la compacité — plus elle est
faible, plus les clusters sont serrés — mais décroît mécaniquement quand k
augmente. Le **score de silhouette** d'un point compare sa distance moyenne à
son propre cluster (a) et la distance moyenne au cluster voisin le plus proche
(b) : s = (b − a)/max(a, b) ; il est compris entre −1 (point mal classé) et
+1 (point bien séparé), et la moyenne sur tous les points évalue la qualité
globale de la partition, k par k.

L'exploration k = 2 à 8 (figure C1 : coude de l'inertie, silhouette par k)
montre la silhouette maximale à k = 2 (56,46 %), 40,41 % à k = 3, puis un
plateau décroissant. k = 2 séparerait brutalement « sain / dégradé » ;
k = 3, imposé par le cahier et confirmé par l'analyse métier, capture un
régime **intermédiaire** que la coupure bimodale effacerait. Le modèle final
conserve donc **k = 3**.

## III.3 Évaluation et interprétation

### Question 6 — Silhouette du modèle final et significations

**Silhouette à k = 3 : s = 40,41 %** (18 053 points). Un score proche de +1
signifie des clusters denses et bien séparés ; proche de 0, des frontières
indécises (points à égale distance de deux clusters) ; négatif, des points
plus proches d'un cluster voisin que du leur — signe d'une partition erronée.
À 40,41 %, la structure est réelle et exploitable : bien au-dessus du niveau
aléatoire (≈ 0), sans être une séparation tranchée — cohérent avec des régimes
de qualité qui se dégradent progressivement et non par paliers nets.

### Question 7 — Figure des regroupements et profils

| Cluster | Effectif | Part | Profil moyen (variables clés) | Interprétation métier |
|---|---|---|---|---|
| 1 | 7 580 | 41,99 % | pH 5,5 ; nitrate 19 ; NH₃ 0,05 ; 17,4 °C ; DO 7,7 | **Eaux saines** : faible charge, oxygénation haute |
| 2 | 6 588 | 36,49 % | pH 7,6 ; nitrate 70 ; NH₃ 0,50 ; 29,5 °C ; DO 3,9 | **Charge organique élevée** : eutrophisation installée |
| 0 | 3 885 | 21,52 % | pH 8,3 ; nitrate 89 ; NH₃ 0,83 ; 34,0 °C ; DO 3,1 | **Eaux dégradées** : stress multiple, risque fort |

La figure C2 projette les regroupements sur les deux premières composantes
(ACP) : le cluster sain est compact et séparé ; les clusters intermédiaire et
dégradé partagent une frontière progressive — traduction graphique de la
silhouette de 40,41 %. En unités initiales, les trois profils racontent la
dynamique classique d'un bassin : quand la température et la charge en
nutriments montent, l'oxygène dissous chute (solubilité et consommation
bactérienne), l'ammoniac s'accumule — le cluster dégradé cumule tous les
signaux de stress.

### Question 8 — Observations atypiques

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

### Question 9 — Distances et affectations

| Point | d(A→C₁) | d(→C₂) | Cluster |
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

### Question 10 — Nouveaux centroïdes

Après affectation, chaque centroïde devient la moyenne variable par variable
des points de son cluster. C₁ reçoit {A, B, E} : température
(20+22+21)/3 = **21,00 °C** ; turbidité (10+12+8)/3 = **10,00 NTU**. C₂ reçoit
{C, D, F} : température (38+40+39)/3 = **39,00 °C** ; turbidité
(45+50+47)/3 = **47,33 NTU**.

### Question 11 — Distinction des deux groupes

Le premier groupe (C₁ : ~21 °C, ~10 NTU) réunit des eaux **froides et claires**
— turbidité faible, conditions favorables. Le second (C₂ : ~39 °C, ~47 NTU)
réunit des eaux **chaudes et troubles** — turbidité élevée, situation de
stress thermique et de charge en suspension. La séparation est nette sur les
deux axes : l'itération a isolé deux régimes de qualité sans qu'aucune étiquette
ne soit fournie, ce qui illustre précisément l'usage du clustering pour la
typologie de bassins.

# IV. Innovation et déploiement

*Bandereau : page 10 du template — 7 questions.*

## IV.1 Choix de la solution

### Question 1 — Modèle pour la startup

Le **modèle de classification (Random Forest)** sert la fonctionnalité
principale : l'alerte qualité. C'est lui qui obtient les résultats les plus
solides (F1 macro 98,73 % en test, 99,22 % ± 0,52 en CV), et son inférence
est quasi instantanée. La régression linéaire du prix (MAE 42,12 TL) et la
typologie K-Means complètent le service comme modules secondaires, la
démonstration s'appuie donc sur la classification.

### Question 2 — Approche à règles, à données, hybride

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

### Question 3 — Limites pratiques et éthiques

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
d'où la règle de confiance ≥ 0,99 avec abstention et expertise humaine
au-dessous.

## IV.2 Architecture de déploiement

### Question 4 — Schéma fonctionnel et technologies

Le trajet des données : **capteurs** immergés (température, oxygène, pH,
turbidité, ammoniac) → **passerelle IoT** qui valide les plages, horodate et
compresse → **prétraitement serveur** (mêmes transformations que le pipeline,
versionnées avec le modèle) → **modèles** (classifieur d'alerte en priorité,
estimateur de prix, typologie hebdomadaire) → **API FastAPI** exposant
prédiction et explication → **interface** tableau de bord (alertes, profils,
prix estimé).

| Composant | Technologie | Justification | Limite |
|---|---|---|---|
| Capteurs / source | sondes multiparamètres + passerelle IoT | mesure continue in situ | dérive, coût de maintenance |
| Prétraitement | pipeline Python (StandardScaler versionné) | exactitude des transformations | doit suivre la version du modèle |
| Modèle ML | scikit-learn (RF, linéaire, K-Means) | rapidité, explicabilité, CPU | réentraînement périodique requis |
| API / service | FastAPI + joblib | léger, documenté, testé | single-instance prototype |
| Interface | tableau de bord web | lecture temps réel | à développer pour la production |

### Question 5 — Options de déploiement comparées

**API sur cloud** : inférence centralisée, mises à jour faciles, mais
connectivité requise et coût récurrent. **Système embarqué en edge** :
décision locale près du bassin, même hors connexion, mais déploiement et
mises à jour sur chaque site. Pour un prototype destiné à des exploitations
de taille moyenne, **l'API cloud est retenue d'abord** : coût de démarrage
minimal, une seule instance à maintenir, itérations rapides ; l'edge devient
pertinent à l'échelle industrielle où la latence et la résilience réseau
comptent.

### Question 6 — Contraintes techniques, financières, maintenance

Techniques : calibration capteurs (poste dominant), disponibilité réseau en
zone rurale, versionnement couplé modèle-transformations. Financières :
coût d'entrée faible (API + capteurs existants), modèle économique par
abonnement par bassin, point mort dépendant du taux d'adoption. Maintenance :
monitoring de dérive des données (distribution des mesures qui change avec
les saisons), réentraînement périodique supervisé par un expert, tests de
non-régression automatisés (déjà en place dans ce dépôt : 59 tests, CI à
chaque push).

### Question 7 — Démonstration

La démonstration réalisée est une **API FastAPI fonctionnelle** : quatre
endpoints (/health, /model-info, /predict, /predict-batch), chaque prédiction
accompagnée de sa confiance et des avertissements d'extrapolation. Elle
permet de vérifier trois choses : que le pipeline exporté (joblib) reproduit
exactement les performances mesurées (ligne 2900 du jeu → classe 0,
confiance > 0,99) ; que le service répond en conditions réelles de charge
(tests d'endpoints intégrés à la CI) ; que les garanties de sécurité
d'usage (rejet des valeurs hors plage, abstention sous le seuil de
confiance) sont implémentées et testées.

# Conclusion générale

Le projet démontre la faisabilité technique des trois briques du service
AquaSentinel. La **classification** de la qualité de l'eau atteint 98,72 %
d'accuracy (Random Forest, confirmée par CV à 99,22 % ± 0,52) et suffit à
déclencher des alertes graduées ; l'**estimation de prix** par régression
linéaire (MAE 42,12 TL, R² 70,07 %) donne à l'éleveur un repère objectif de
négociation fondé presque uniquement sur le poids (≈ 493,80 TL/kg) ; la
**typologie de bassins** par K-Means (silhouette 40,41 %) sépare eaux saines,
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
