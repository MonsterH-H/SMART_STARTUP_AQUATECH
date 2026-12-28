# I. Classification (suite)

## I.5 Évaluation des modèles

### Question 16 — Matrices de confusion

La matrice du modèle retenu (Random Forest) sur le test (860 observations)
montre 11 erreurs seulement : la classe 1 (bonne) est la mieux reconnue
(rappel 99,29 %), la classe 2 (mauvaise) la moins bien (98,00 %). Les erreurs
se répartissent en confusions marginales entre classes voisines (trois
relevés 0↔2, deux 1→2, trois 2→1) : physiquement cohérent, car les plages de
mesures des classes adjacentes se recouvrent légèrement pour les variables de
charge organique. Aucun schéma d'erreur systématique n'apparaît : la forêt ne
confond jamais massivement excellente et mauvaise. Les matrices des cinq
modèles figurent en annexe B.

### Question 17 — Métriques et figure comparative

| Modèle | Accuracy | Précision macro | Rappel macro | F1 macro |
|---|---|---|---|---|
| KNN (k=5) | 0,8558 | 0,8821 | 0,8622 | 0,8477 |
| Régression logistique | 0,8140 | 0,8137 | 0,8190 | 0,8080 |
| Arbre de décision (prof. 5) | 0,9233 | 0,9280 | 0,9248 | 0,9241 |
| GaussianNB | 0,8698 | 0,8922 | 0,8756 | 0,8640 |
| **Random Forest (100)** | **0,9872** | **0,9873** | **0,9874** | **0,9873** |

La figure comparative (figure 07) représente ces quatre métriques par modèle
avec légende complète : la forêt domine sur toutes, l'arbre forme un bon second
malgré sa profondeur bridée, les modèles linéaires et de voisinage restent en
retrait sur ce jeu — l'explication tient aux seuils non linéaires qui séparent
les classes de qualité.

### Question 18 — Matrice reproduite avec totaux

| Réel \ Prédit | Classe 0 | Classe 1 | Classe 2 | Total |
|---|---|---|---|---|
| Classe 0 | 277 | 0 | 3 | 280 |
| Classe 1 | 0 | 278 | 2 | 280 |
| Classe 2 | 3 | 3 | 294 | 300 |
| **Total** | 280 | 281 | 299 | 860 |

*(matrice Random Forest, jeu de test stratifié ; reproduite depuis
results/classification/confusion_matrices/cm_random.csv)*

### Question 19 — Formules et calcul manuel

Formules : accuracy = (VP de toutes classes) / total ; précision_classe =
VP / (VP + FP) ; rappel_classe = VP / (VP + FN) ; F1_classe =
2·(précision·rappel)/(précision + rappel). Convention retenue pour un
dénominateur nul : score 0 (identique dans le code). Depuis la matrice :
849 observations correctes → accuracy = 849/860 = 98,72 %. Classe 2 :
précision = 294/299 = 98,33 %, rappel = 294/300 = 98,00 %,
F1 = 2·(98,33·98,00)/(98,33+98,00) = 98,16 %. Les moyennes macro suivent.
Le calcul manuel, reporté dans `verification_manuelle_globale.csv`, coïncide
**exactement** avec les sorties de scikit-learn (écart nul), y compris sur
les conventions de division.

## I.6 Interprétation et recommandation

### Question 20 — Modèle recommandé et limites

La **Random Forest baseline (100 arbres)** est recommandée : elle domine sur
toutes les métriques (F1 macro 98,73 %), reste stable par validation croisée
(99,22 % ± 0,52) et résiste à une recherche d'optimisation poussée — les
variantes V1-V7 (scalers, sélection de variables, GridSearchCV, modèles
complémentaires) n'ont pas dépassé la baseline de façon statistiquement
significative (test de Wilcoxon apparié, CV imbriquée : 99,28 % ± 0,44), si
bien que la version la plus simple a été retenue. Limites : (i) le jeu est
synthétique — les excellentes métriques mesurent la reconstruction des seuils
de génération, pas une performance terrain ; (ii) la proximité des classes 1
et 2 laisse quelques confusions inévitables ; (iii) la robustesse au bruit de
mesure chute (F1 93 % avec 2 % de bruit relatif) : la précision métrologique
des capteurs est le prérequis n° 1 du déploiement ; (iv) des variables
absentes du jeu (alimentation, densité, saison) expliqueraient peut-être les
erreurs restantes.

### Question 21 — Intégration au service de la startup

Oui : le modèle classifie une mesure en ~10 ms et peut alimaster directement
le service d'alerte. Il jouerait le rôle de moteur de décision entre capteurs
et notification : chaque relevé est classé, les classes 1 et 2 déclenchent
des recommandations graduées (aération, renouvellement d'eau). Conditions
d'usage : capteurs calibrés sur les plages du jeu d'entraînement (l'API
signale toute extrapolation), confiance minimale ≥ 0,99 pour une décision
automatique (au-dessous, abstention et expertise humaine), et réentraînement
périodique sur des données réelles locales. Une API FastAPI de démonstration
(quatre endpoints, tests intégrés) prouve la faisabilité technique.

# II. Régression

*Bandereau : pages 7 du template — 7 questions. Protocole : 80/20,
random_state = 42, pas de stratification (cible continue).*

Le jeu choisi parmi les fichiers autorisés est `REGRESSION_FishPrice.csv`
(2 281 poissons, 9 colonnes) : il contredit le prix de vente en livres turques
des élevages de Tilapia, une grandeur continue directement liée à la
valorisation des lots, deuxième fonction du service AquaSentinel.

## II.1 Analyse des données

### Question 1 — Cible et statistiques

La cible est **Price.TL en livres turques** (Weight en grammes servira
d'explicative, plus utile en entrée qu'en sortie pour une balance connectée).
Statistiques : minimum 118,27 TL ; maximum 769,72 TL ; moyenne 415,88 TL ;
écart-type 92,77 TL. L'écart entre moyenne et maximum reste modéré : le marché
du jeu couvre des lots de prix homogènes, avec une queue haute pour les
poissons les plus lourds.

### Question 2 — Distribution de la cible et des variables utiles

La distribution de Price.TL (figure R1) s'étale de 118 à 770 TL autour d'un
mode voisin de la moyenne (415,88 TL), avec des queues plus fines aux deux
extrémités. Les histogrammes des explicatives (classes régulières pour les
continues) montrent le poids et la longueur distribués sur toute leur plage ;
les variables catégorielles (qualité, saison) présentent des effectifs par
modalité équilibrés et sont encodées pour la modélisation.

### Question 3 — Corrélations avec la cible

| Variable | Moyenne | Écart-type | Corrélation avec la cible |
|---|---|---|---|
| Weight.g | 504,96 | 147,76 | **+0,794** |
| Length.cm | 39,82 | 10,03 | +0,234 |
| Cost.TL | 49,61 | 18,89 | +0,175 |
| Height.cm | 8,04 | 2,06 | +0,042 |
| Age.years | 9,89 | 5,52 | +0,030 |
| Quality Score | 49,57 | 28,38 | −0,019 |
| Season Availability | 0,55 | 0,26 | +0,017 |
| Width.cm | 9,90 | 3,02 | −0,009 |

Classement par valeur absolue : le **poids domine** (r = +0,79) ; la longueur
et le coût d'élevage apportent des signaux faibles ; les cinq autres variables
sont marginales (|r| ≤ 0,05). La relation positive poids-prix est
physiquement attendue mais ne dit rien de causal : le prix est construit à
partir du poids dans la plupart des marchés ; le modèle n'en tire que la
corrélation utile à l'estimation.

## II.2 Prétraitement et modélisation

### Question 4 — Transformations et effectifs

Encodage des variables catégorielles en indicatrices, standardisation pour le
KNN (dans le pipeline, ajustée sur le seul entraînement), aucune imputation
(0 manquante). Le partage 80/20 fixé à la graine 42 donne **1 824 observations
d'entraînement et 457 de test**.

### Question 5 — Principe des trois modèles et hyperparamètres imposés

- **Régression linéaire** (`fit_intercept=True`) : prix prédit comme somme
  pondérée des caractéristiques ; chaque coefficient se lit en TL par unité.
- **Arbre de régression** (`max_depth=5`) : découpe l'espace en régions à prix
  moyen constant ; capte des paliers non linéaires, mais prédit en escalier.
- **KNN régression** (`n_neighbors=5`) : prix moyen des 5 poissons les plus
  proches dans l'espace standardisé ; aucune hypothèse de forme.

## II.3 Évaluation des trois modèles

| Modèle | MAE (TL) | RMSE (TL) | R² |
|---|---|---|---|
| **Régression linéaire** | **42,12** | **52,16** | **70,07 %** |
| Arbre de régression | 46,81 | 58,52 | 62,33 % |
| KNN régression | 50,72 | 62,59 | 56,91 % |

### Question 6 — Comparaison et lecture dans l'unité de la cible

La MAE du modèle retenu se lit : « en moyenne, l'estimation du prix se trompe
de 42 TL » ; la RMSE (52 TL), sensible aux grandes erreurs, reste du même
ordre — quelques poissons chers sont mal estimés mais aucune erreur
catastrophique ne domine. Le R² de 70,07 % signifie que 70 % de la variance
des prix est expliquée par les huit caractéristiques ; les 30 % restants
relèvent de facteurs absents du jeu (marché, saison commerciale, négociation).
CV 5 plis : 71,00 % ± 2,30 — la hiérarchie est stable.

### Question 7 — Le meilleur R² suffit-il ?

Non. La recommandation croise trois métriques et des contraintes d'usage :
la linéaire gagne sur les trois simultanément (70,07 / 42,12 / 52,16), la CV
confirme (l'écart avec l'arbre, 7,7 points de R², vaut plusieurs écarts-types
de pli). Mais surtout pour une balance connectée embarquée : la linéaire est
une multiplication vectorielle (coût nul), s'extrapole de façon continue
au-delà des plages vues, et ses coefficients se lisent en TL par gramme
(≈ 0,4938 TL/g, soit ≈ 493,80 TL/kg) — un argument commercial direct. L'arbre
prédit par paliers et n'extrapole pas ; le KNN dégrade sur des poissons sans
jumeaux proches et exige de transporter le jeu complet. Le R² seul aurait
désigné le même modèle ici ; c'est la convergence des trois métriques et des
contraintes embarquées qui fonde la recommandation.
