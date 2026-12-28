# Smart Startup Aquatech — Classification, régression et clustering (Parties I, II, III)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/tests-59%2F59%20passed-brightgreen)
![CI](https://github.com/MonsterH-H/SMART_STARTUP_AQUATECH/actions/workflows/ci.yml/badge.svg)
![Licence](https://img.shields.io/badge/Licence-MIT-green)

**Groupe 5 — Module Digital Skills & IA — Cycle d'ingénieur IAGE — 2026-2027**
Startup fictive : **AquaSentinel**

Projet de Machine Learning mené de bout en bout sur **trois activités indépendantes**,
chacune avec son jeu de données, son notebook exécuté, son rapport PDF et ses tests :

- **Partie I — Classification** (qualité de l'eau, 4 300 obs.) : cinq modèles imposés,
  Random Forest retenue (F1 macro test 98,73 %), API FastAPI et artefacts joblib ;
- **Partie II — Régression** (prix du poisson FishPrice, 2 281 obs.) : trois modèles
  imposés, régression linéaire retenue (MAE 42,12 TL, R² 70,07 %) ;
- **Partie III — Clustering** (bassins Pondsdata, 18 102 obs.) : K-Means k=3 imposé,
  typologie sain/intermédiaire/dégradé (coefficient de silhouette 0,404), exercice théorique résolu.

Un **rapport final unique** (`rapport_final/rapport_final_aquatech.pdf`, 28 pages, conforme au
template institutionnel de l'école : couverture UEA, sommaire à champs Word,
pagination romaine puis arabe, bandeaux de partie) couvre les trois activités et
l'architecture de déploiement, illustrée par deux schémas (figure 10 : chaîne de décision
hybride ; figure 11 : architecture à quatre couches avec technologies justifiées) et audité par
une revue à six agents (`rapport_final/registre_revue_6agents.md`). Aucun résultat de ce dépôt n'est inventé : chaque chiffre provient de
l'exécution réelle des notebooks (graine 42) et reste vérifiable dans
`results/classification/`, `results/regression/` et `results/clustering/`.

> **Avertissement scientifique** — le jeu de données est **synthétique** (Mendeley Data,
> DOI 10.17632/y78ty2g293.1, CC BY 4.0) : les excellentes métriques (taux de bonnes prédictions
> test 98,72 %) mesurent la reconstruction d'une règle de génération par plages de seuils et
> **ne prouvent aucune performance terrain**. L'API est un **prototype expérimental**,
> pas un système validé pour des décisions d'exploitation aquacole (détails dans le
> rapport, partie IV.1 « Limites pratiques et éthiques »).

## Démarrage rapide

```bash
# 1. Cloner et installer
git clone https://github.com/MonsterH-H/SMART_STARTUP_AQUATECH.git
cd SMART_STARTUP_AQUATECH
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt

# 2. Exécuter les notebooks (Run All) — classification ≈ 11 min, II/III ≈ 1 min chacun
jupyter notebook notebooks/classification_aquaculture.ipynb   # Partie I
jupyter notebook notebooks/regression_fishprice.ipynb          # Partie II
jupyter notebook notebooks/clustering_pondsdata.ipynb          # Partie III
#    ou en lot :
jupyter nbconvert --to notebook --execute --inplace notebooks/classification_aquaculture.ipynb

# 3. Les artefacts sont déjà exportés dans models/ ; pour les régénérer :
python scripts/export_models.py

# 4. Prédiction autonome (sans notebook)
python scripts/predict.py                 # 4 observations réelles du jeu (classes 0/1/2)
python scripts/predict.py --Temp 26.0 --DO_mgL 5.5 --pH 7.9 ...   # une observation

# 5. Démarrer l'API
uvicorn api.main:app --reload             # documentation : http://127.0.0.1:8000/docs

# 6. Lancer les tests
pytest tests/ -v                          # 59 tests : classif (33), régression (13), clustering (13)
```

## Problématique et données

Peut-on prédire la **classe de qualité de l'eau** (0, 1, 2) d'un bassin d'élevage à partir
de 14 paramètres physico-chimiques ? Le fichier attribué au Groupe 5 est un export Excel
défectueux (15 colonnes fusionnées en une colonne textuelle) : il a été reconstruit et
**validé cellule par cellule** (0 différence sur 64 500) — voir le rapport, questions 1-2.

4 300 observations, 15 colonnes (14 variables explicatives + 1 cible), 0 valeur manquante,
0 doublon, classes quasi équilibrées (1 400 / 1 400 / 1 500).

| Variable | Signification | Unité |
|---|---|---|
| `Temp` | Température de l'eau | non précisée (°C présumés) |
| `Turbidity_cm` | Turbidité / transparence (disque de Secchi suggéré) | cm |
| `DO_mgL` | Oxygène dissous | mg/L |
| `BOD_mgL` | Demande biochimique en oxygène | mg/L |
| `CO2` | Dioxyde de carbone | non précisée (mg/L présumés) |
| `pH` | Potentiel hydrogène | sans unité |
| `Alkalinity_mgL` | Alcalinité totale | mg/L |
| `Hardness_mgL` | Dureté totale | mg/L |
| `Calcium_mgL` | Calcium | mg/L |
| `Ammonia_mgL` | Ammoniac | mg/L |
| `Nitrite_mgL` | Nitrite | mg/L |
| `Phosphorus_mgL` | Phosphore | mg/L |
| `H2S_mgL` | Sulfure d'hydrogène | mg/L |
| `Plankton_noL` | Plancton | nombre/L |
| `Water_Quality` | **Cible** : classe de qualité (0/1/2) | — |

## Méthodologie (résumé)

1. **Audit et reconstruction des données** : lecture brute du XLSX (openpyxl), diagnostic
   du défaut de format, reconstruction par scission, validation contre le CSV.
2. **Analyse exploratoire** : distributions, corrélations (Pearson/Spearman/VIF), test de
   Kruskal-Wallis, information mutuelle, profils moyens par classe.
3. **Préparation sans fuite** : `train_test_split(test_size=0.2, random_state=42,
   stratify=y)` ; le `StandardScaler` (imposé pour KNN et régression logistique) vit
   **dans les pipelines**, ajusté sur chaque pli d'entraînement uniquement.
4. **Baseline officielle V0** : les cinq modèles imposés (KNN k=5, régression logistique
   max_iter=1000, arbre profondeur 5, GaussianNB, Random Forest 100 arbres).
5. **Recherche expérimentale V1-V7** : scalers et transformations (V1), traitement des
   extrêmes (V2), feature engineering (V3), sélection de variables (V4), GridSearchCV
   (V5), modèles complémentaires (V6), sélection finale argumentée avec test de Wilcoxon
   apparié et CV imbriquée (V7).
6. **Évaluation rigoureuse** : métriques par classe, matrices de confusion, CV 5 plis
   stratifiés, courbes d'apprentissage et de validation, bootstrap, McNemar, robustesse au
   bruit, vérification manuelle des formules (écart exactement nul avec scikit-learn).
7. **Exploitation** : export joblib des pipelines complets, script d'inférence autonome,
   API FastAPI, suite de tests.

## Résultats principaux

Les trois activités sont **strictement séparées** : jeu de données, notebook, rapport,
résultats et tests distincts.

**Partie I — Classification de la qualité de l'eau** (jeu de 4 300 obs., documentation
`docs/classification.md`, synthèse dans le rapport officiel) :

| Indicateur | Valeur mesurée |
|---|---|
| Modèle retenu | **Random Forest baseline (100 arbres, `random_state=42`)** |
| Taux de bonnes prédictions (test, 860 obs.) | **98,72 %** |
| Score F1 macro (test) | 98,73 % |
| Rappel par classe | 98,90 % / 99,30 % / 98,00 % |
| Validation croisée 5 plis (F1 macro) | 99,22 % ± 0,52 point |
| Validation croisée imbriquée (F1 macro) | 99,28 % ± 0,44 point |
| Erreurs de test | 11, toutes à confiance < 99 % |

**Partie II — Régression du prix du poisson** (FishPrice, 2 281 obs., documentation
`docs/regression.md`, synthèse dans le rapport officiel) :

| Indicateur | Valeur mesurée |
|---|---|
| Modèle retenu | **Régression linéaire (`fit_intercept=True`)** |
| MAE test (n = 457) | **42,12 TL** (erreur médiane 35,6 TL ≈ 8,6 % du prix) |
| RMSE test | 52,16 TL (p95 des erreurs : 102,4 TL) |
| Part de variance expliquée (R² test) | 70,07 % (validation croisée 5 plis : 70,97 % ± 2,31 points) |
| Lecture métier | Prix ≈ **494 TL/kg** de poids + 1,95 TL/cm de longueur |
| Verdict | Linéaire > arbre (62,33 %) > KNN (56,91 %) sur les trois métriques |

**Partie III — Clustering des bassins** (Pondsdata, 18 102 obs. → 18 053 après audit,
documentation `docs/clustering.md`, synthèse dans le rapport officiel) :

| Indicateur | Valeur mesurée |
|---|---|
| Modèle | **K-Means (k=3, n_init=10, graine 42)**, 7 mesures standardisées |
| Coefficient de silhouette | **0,404** (structure réelle, frontières progressives ; k=2 : 0,565) |
| Inertie | 38 889,6 (espace standardisé) |
| Profils | C1 sain 42,0 % (17,4 °C, OD 7,7) ; C2 intermédiaire 36,5 % ; C0 dégradé 21,5 % (34 °C, OD 3,1) |
| Atypiques | 181 relevés (99ᵉ centile de distance, tous cluster 0) — des transitions à surveiller |
| Exercice théorique | Itération manuelle vérifiée : centroïdes (21 ; 10) et (39 ; 47,33) |

**Synthèse** : le rapport final unique (`rapport_final/rapport_final_aquatech.pdf`) — les trois parties, l'architecture
de déploiement et les limites communes.
| Vérification manuelle vs scikit-learn | écart **exactement nul** |

Le modèle retenu est celui qu'impose le cahier pédagogique — décision argumentée : le
meilleur candidat alternatif (HistGradientBoosting, CV 99,60 %) n'apporte aucun gain
statistiquement significatif (Wilcoxon apparié p = 0,0625), et la baseline est plus
parcimonieuse et interprétable. Les six variables les plus influentes : H2S, DBO, oxygène
dissous, turbidité, nitrite, ammoniac.

## Organisation du dépôt

```
SMART_STARTUP_AQUATECH/
├── data/
│   ├── raw/                                 # fichiers attribués (non modifiés)
│   │   ├── CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).xlsx
│   │   ├── REGRESSION_FishPrice.csv         # Partie II
│   │   └── CLUSTERING_Pondsdata.csv          # Partie III
│   └── processed/
│       ├── dataset_nettoyé_audit.csv        # I : reconstruction validée (0 cellule différente)
│       ├── regression_fishprice.csv         # II : jeu audité (2 281 × 9)
│       └── clustering_pondsdata.csv          # III : jeu audité (18 053 relevés)
├── notebooks/                              # un notebook exécuté par activité
│   ├── classification_aquaculture.ipynb    # I  : 150 cellules (61 code), exécutable de bout en bout
│   ├── regression_fishprice.ipynb          # II : 34 cellules — EDA, 3 modèles, résidus
│   └── clustering_pondsdata.ipynb          # III: 34 cellules — audit, K-Means, profils, exercice
├── src/aqua_ml/                            # paquets Python (source de vérité unique)
│   ├── classification/                     #   I : config, data, preprocessing, training,
│   │                                       #       evaluation, export, inference
│   ├── regression/                         #   II : config, data (audit+split), training, evaluation
│   └── clustering/                         #   III: config, data (audit+bornes), evaluation (profils, atypiques)
├── models/
│   ├── baseline/                           # 5 pipelines V0 (référence pédagogique)
│   ├── optimized/                          # 5 candidats V5 (GridSearchCV, non retenus)
│   ├── production/random_forest_final.joblib   # pipeline final (prototype)
│   └── model_metadata.json                 # documentation de chaque artefact
├── api/                                    # API FastAPI (voir api/README.md)
│   ├── main.py, schemas.py, predictor.py, dependencies.py
│   └── README.md
├── scripts/
│   ├── train.py                            # entraîne les 5 modèles (vérif. métriques)
│   ├── evaluate.py                          # évalue + contrôle non-régression (exit 1 si écart)
│   ├── export_models.py                    # export joblib + rechargement vérifié
│   └── predict.py                          # prédiction autonome (CLI, JSON, démos)
├── tests/                                  # 59 tests pytest : classif (33), régression (13), clustering (13)
│   ├── test_data.py, test_models.py, test_inference.py, test_api.py
│   └── conftest.py
├── figures/                                # visualisations classées par activité
│   ├── classification/                      # I : 16 figures en français, 300 DPI
│   ├── regression/                         # II : R1-R5 (distributions, prédictions, résidus, coefficients)
│   └── clustering/                         # III: C1-C3 (coude/silhouette, regroupements, dispersion)
├── results/                                # résultats classés par activité (41 fichiers, zéro doublon)
│   ├── classification/                     # I : métriques, matrices, diagnostics, métadonnées
│   │   └── confusion_matrices/
│   ├── regression/                         # II : métriques, CV, corrélations, évaluation finale
│   ├── clustering/                         # III: K-Means final, profils, atypiques, exercice théorique
│   └── experiments/                        # journaux d'expérimentation V0–V7, gridsearch (I),
│                                           # exploration k (III)
├── references/bibliographie.md             # références IEEE vérifiables
├── docs/                                   # documentation interne du projet
│   ├── classification.md / regression.md / clustering.md    # dossiers par activité
├── rapport_final/                          # dossier unique du rapport académique
│   ├── rapport_final_aquatech.pdf          # LIVRABLE OFFICIEL — template école, 3 activités
│   ├── rapport_final_aquatech.docx         # version modifiable du livrable officiel
│   ├── rapport_final_aquatech.md           # source éditable du rapport
│   ├── matrice_conformite.csv              # consigne × activité × preuve × statut
│   └── controle_scientifique.json          # journal des vérifications chiffre par chiffre
├── requirements.txt
├── README.md                               # ce fichier
└── LICENSE                                  # MIT (code) — données sources CC BY 4.0
```

## Utilisation des modèles exportés

```python
import sys; sys.path.insert(0, "src")
from aqua_ml.export import load_production_model
from aqua_ml.inference import predict_record

model = load_production_model()   # models/production/random_forest_final.joblib
resultat = predict_record(model, {
    "Temp": 20.08, "Turbidity_cm": 42.19, "DO_mgL": 3.51, "BOD_mgL": 1.73,
    "CO2": 7.92, "pH": 8.46, "Alkalinity_mgL": 87.23, "Hardness_mgL": 147.96,
    "Calcium_mgL": 26.49, "Ammonia_mgL": 0.012, "Nitrite_mgL": 0.006,
    "Phosphorus_mgL": 0.359, "H2S_mgL": 0.0192, "Plankton_noL": 3115,
})
print(resultat["classe_predite"], resultat["libelle"], resultat["confiance"])
```

Chaque artefact est documenté dans `models/model_metadata.json` : algorithme,
hyperparamètres, ordre exact des 14 variables d'entrée, version scikit-learn,
performances mesurées, version expérimentale d'origine et statut. Le pipeline exporté
inclut le prétraitement (scaler) lorsque le modèle en dépend — rien à recalculer.

## L'API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

| Endpoint | Méthode | Réponse |
|---|---|---|
| `/health` | GET | `{"status": "ok", "modele_charge": true, ...}` |
| `/model-info` | GET | algorithme, hyperparamètres, performances, limites |
| `/predict` | POST | classe prédite, libellé, probabilités, confiance, avertissements |
| `/predict-batch` | POST | prédictions par lot (≤ 1 000) |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"Temp":20.08,"Turbidity_cm":42.19,"DO_mgL":3.51,"BOD_mgL":1.73,"CO2":7.92,"pH":8.46,
       "Alkalinity_mgL":87.23,"Hardness_mgL":147.96,"Calcium_mgL":26.49,"Ammonia_mgL":0.012,
       "Nitrite_mgL":0.006,"Phosphorus_mgL":0.359,"H2S_mgL":0.0192,"Plankton_noL":3115}'
# → {"classe_predite":0, "libelle":"Qualité excellente", "confiance":1.0, ...}
```

Documentation interactive : http://127.0.0.1:8000/docs — détails et exemples dans
[`api/README.md`](api/README.md).

## Reproducibilité et contrôle qualité

- **Graine unique 42** partout (`random_state`, `StratifiedKFold(shuffle=True)`) ;
  fichiers sources consignés par SHA-256 dans `results/classification/experiment_metadata.json`.
- **Le notebook s'exécute intégralement** de haut en bas (61 cellules de code, 0 erreur) ;
  les chemins sont résolus relativement à la racine du dépôt (racine ou `notebooks/`).
- **Cohérence vérifiée entre tous les composants** : `python scripts/evaluate.py`
  compare chaque métrique à `results/classification/` (échoue si écart > 1e-6) ; la ligne 2900
  du jeu donne classe 0 dans le notebook, le script et l'API ; l'artefact rechargé dans
  un processus neuf reproduit exactement le modèle en mémoire.
- **59 tests pytest** : invariants des données, reproduction des métriques de référence,
  rechargement des artefacts, rejet propre des entrées invalides (422), signalement des
  extrapolations, endpoints de l'API.
- **Anti-fuite** : toutes les transformations « apprenantes » vivent dans les pipelines,
  ajustées sur le seul entraînement de chaque pli ; le test n'a participé à aucune
  décision (CV imbriquée) ; audit de quasi-doublons train/test (distance min 0,21).

## Automatisation : Makefile et intégration continue

```bash
make help        # liste des cibles
make install     # virtualenv + dépendances
make test        # suite complète (59 tests)
make evaluate    # non-régression : échoue si écart > 1e-6 vs résultats de référence
make export      # régénère les 11 artefacts + métadonnées (vérifications incluses)
make api         # démarre l'API (Swagger sur /docs)
make notebook    # réexécute le notebook complet
```

Une **CI GitHub Actions** (`.github/workflows/ci.yml`) s'exécute à chaque push
et pull request sur `main` : installation, contrôle syntaxe, non-régression des
métriques (`scripts/evaluate.py`, échec si écart > 1e-6), 59 tests pytest,
chargement des artefacts versionnés dans un contexte neuf et vérification des
endpoints de l'API — badge de statut en tête de ce README.

## Environnement

Python 3.12 — versions réellement testées (consignées dans
`results/classification/experiment_metadata.json`) : `numpy` 2.1.3, `pandas` 2.2.3,
`scikit-learn` 1.5.2, `scipy` 1.14.1, `matplotlib` 3.9.2, `seaborn` 0.13.2,
`statsmodels` 0.14.5, `openpyxl` 3.1.5, `fastapi` 0.169.0, `uvicorn` 0.58.0,
`pydantic` 2.12.5, `joblib` 1.5.3, `pytest` 9.2.0 — voir `requirements.txt`.

## Limites scientifiques

- **Jeu synthétique** : les plages de valeurs sont construites par seuils (source [1]) ;
  bornes « rondes » et valeurs impossibles (pH 14,85 ; 84,25 °C) l'attestent. Les
  métriques mesurent la reconstruction de la règle de génération, pas une performance
  terrain.
- **Absence de contexte** : ni espèce, ni site, ni saison — l'interprétation biologique
  reste générique et prudente.
- **Robustesse limitée au bruit** : F1 macro chute à 0,93 dès 2 % de bruit relatif —
  une métrologie de qualité est indispensable avant tout pilote.
- **Conditions de déploiement** (rapport, question 21) : validation terrain multi-sites
  et multi-saisons, capteurs calibrés, surveillance de dérive, réentraînement planifié,
  traçabilité des prédictions, supervision humaine. Aucune action létale ne doit être
  déléguée au modèle seul.

## Licence

Code du projet : **MIT** (voir `LICENSE`). Jeu de données source : **CC BY 4.0**
(Mendeley Data, DOI 10.17632/y78ty2g293.1) ; attribution détaillée dans
`references/bibliographie.md`.
