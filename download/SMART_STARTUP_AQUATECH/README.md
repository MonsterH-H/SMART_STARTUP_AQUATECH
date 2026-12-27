# Smart Startup Aquatech — Partie I : Classification de la qualité de l'eau

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![Licence](https://img.shields.io/badge/Licence-MIT-green)
![Statut](https://img.shields.io/badge/Statut-Termin%C3%A9%20%26%20v%C3%A9rifi%C3%A9-brightgreen)

**Groupe 5 — Module Digital Skills & IA — Cycle d'ingénieur IAGE — 2026-2027**
Startup fictive : **AquaSentinel**

Ce dépôt contient la réalisation intégrale de la **Partie I — Classification** du projet :
audit du jeu de données attribué, analyse exploratoire, préparation sans fuite de données,
cinq modèles imposés par le cahier pédagogique, validation croisée, recherche expérimentale
organisée (V0 → V7), vérification mathématique manuelle, explicabilité, interprétation
aquacole et analyse des limites. **Aucun résultat de ce dépôt n'est inventé** : chaque chiffre
provient de l'exécution du notebook (graine aléatoire 42) et est consigné dans `results/`.

## Démarrage rapide

```bash
# 1. Cloner
git clone https://github.com/MonsterH-H/SMART_STARTUP_AQUATECH.git
cd SMART_STARTUP_AQUATECH

# 2. Environnement
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt

# 3. Exécuter le notebook (Run All) — environ 11 minutes
jupyter notebook classification_aquaculture.ipynb
#    ou en lot :
jupyter nbconvert --to notebook --execute --inplace classification_aquaculture.ipynb
```

Le notebook est **auto-contenu et reproductible** : il lit `data/`, régénère les 16 figures
dans `figures/` (300 DPI, affichées dans le notebook) et réécrit les fichiers de `results/`.
Toutes les sources d'aléatoire sont fixées à 42 ; l'exécution complète depuis un clone neuf
reproduit les résultats à l'identique.

## Le jeu de données

4 300 observations, 15 colonnes (14 variables explicatives numériques + 1 cible).
Le fichier attribué étant un export Excel à colonne unique, il a été **reconstruit et
validé cellule à cellule** (0 différence sur 64 500 cellules) — voir le rapport, questions 1-2.
La source est documentée : jeu **synthétique** (Mendeley Data, DOI 10.17632/y78ty2g293.1,
CC BY 4.0).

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
| `Water_Quality` | **Cible** : classe de qualité | 0 / 1 / 2 |

## Résumé des résultats

| Indicateur | Valeur mesurée |
|---|---|
| Modèle retenu | Random Forest baseline (100 arbres, `random_state=42`) |
| Accuracy test (n = 860) | **0,9872** |
| F1 macro test | 0,9873 |
| Rappel par classe | 0,989 / 0,993 / 0,980 |
| CV 5 folds (F1 macro) | 0,9922 ± 0,0052 |
| CV imbriquée (F1 macro) | 0,9928 ± 0,0044 |
| Erreurs de test | 11, toutes à confiance < 0,99 |

Le modèle retenu est celui qu'impose le cahier pédagogique — décision argumentée : le meilleur
candidat alternatif (HistGradientBoosting) n'apporte aucun gain statistiquement significatif
(Wilcoxon apparié p = 0,0625), et la baseline est plus parcimonieuse et interprétable.
La vérification manuelle des métriques (calculs One-vs-Rest à la main, questions 18-19) donne
un écart **exactement nul** avec scikit-learn.

**Avertissement scientifique** : le jeu de données étant synthétique, les excellentes métriques
mesurent la reconstruction d'une règle de génération par plages et **ne prouvent aucune
performance terrain**. Les conditions de déploiement réel sont détaillées dans le rapport
(question 21).

## Contenu du dépôt

```
SMART_STARTUP_AQUATECH/
├── classification_aquaculture.ipynb   # Notebook exécuté de haut en bas (58 cellules de code, 0 erreur)
├── rapport_classification.md          # Rapport académique : les 21 questions dans l'ordre + annexes
├── README.md                          # Ce fichier
├── requirements.txt                   # Dépendances épinglées (versions réellement utilisées)
├── LICENSE                            # MIT (code) — données sources CC BY 4.0
├── data/                              # Fichiers attribués (non modifiés) + jeu audité reconstruit
│   ├── CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).xlsx
│   ├── CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).csv
│   └── dataset_nettoyé_audit.csv      # Reconstruction validée (4 300 × 15, 0 cellule différente)
├── figures/                           # 16 figures en français, 300 DPI
│   ├── 01_boxplots_outliers.png            ├── 09_feature_importance_rf.png
│   ├── 02_distributions_histogrammes.png   ├── 10_arbre_decision_visuel.png
│   ├── 03_distribution_classes.png         ├── 11_courbes_apprentissage.png
│   ├── 04_correlation_heatmap.png          ├── 12_courbes_validation.png
│   ├── 05_boxplots_par_classe.png          ├── 13_analyse_erreurs.png
│   ├── 06_profils_moyens_classes.png        ├── 14_intervalles_confiance_bootstrap.png
│   ├── 07_comparaison_modeles.png          ├── 15_stabilite_importances.png
│   ├── 08_matrices_confusion_tous.png      └── 16_synthese_experimentations.png
├── results/                           # Résultats numériques et métadonnées
│   ├── model_metrics.csv                    # Métriques des 5 modèles (train/test)
│   ├── cross_validation.csv                 # CV 5 folds (moyenne, écart-type, plis)
│   ├── confusion_matrices/                  # Matrices de confusion (CSV par modèle)
│   ├── experiments_v1_v4.csv / experiments_v5_v7.csv   # Journal des expérimentations V0-V7
│   ├── gridsearch_best_params.json          # Meilleurs hyperparamètres par modèle
│   ├── final_model_evaluation.json          # Évaluation finale du pipeline retenu
│   ├── verification_manuelle_{par_classe,globale}.csv # Calculs manuels (questions 18-19)
│   ├── bootstrap_intervalles.csv, robustesse_bruit.csv, erreurs_modele_final.csv,
│   │   feature_importances_rf.csv, permutation_importance_stabilite.csv,
│   │   association_variables_cible.csv, statistiques_descriptives.csv, outliers_iqr.csv,
│   │   correlations_{pearson,spearman}.csv, profils_moyens_par_classe.csv,
│   │   representation_classes_split.csv, correspondance_variables.csv,
│   │   eda_summary.json, diagnostics_summary.json
│   └── experiment_metadata.json            # Environnement, SHA-256, protocole
└── references/
    └── bibliographie.md               # Références IEEE vérifiables + provenance des skills
```

## Environnement et dépendances

- **Python 3.12** — versions réellement utilisées pendant l'exécution (consignées aussi dans
  `results/experiment_metadata.json`) : `pandas` 2.2.3, `numpy` 2.1.3, `scikit-learn` 1.5.2,
  `scipy` 1.14.1, `matplotlib` 3.9.2, `seaborn` 0.13.2, `statsmodels` 0.14.5, `openpyxl` 3.1.5,
  `jupyter`/`nbformat` 5.10.4 — voir `requirements.txt`.
- Dépendances volontairement **non installées** (décision documentée dans le rapport) : SHAP,
  Optuna, MLflow, plotly, pandera, pytest ; `imbalanced-learn` installé mais non requis
  (classes équilibrées, rapport 1,07 : 1 — SMOTE non justifié).

## Intégrité et reproductibilité

- Toutes les sources d'aléatoire sont fixées à 42 ; les fichiers sources sont consignés par
  empreintes SHA-256 dans `results/experiment_metadata.json`.
- Les 21 questions du cahier des charges technique sont traitées dans le rapport dans leur
  formulation et leur ordre (matrice de conformité en annexe A du rapport).
- La baseline officielle V0 est conservée intacte ; les résultats optimisés sont présentés
  séparément (tableaux 12-13 du rapport ; journal V0-V7 en annexe B).
- Protocole anti-fuite appliqué : toutes les transformations (standardisation, imputation)
  sont intégrées dans des pipelines ajustés **sur les seuls plis d'entraînement** ; le jeu de
  test n'a participé à aucune décision d'optimisation (validation croisée imbriquée).
- Compétences (Agent Skills) mobilisées : audit et provenance documentés dans
  `references/bibliographie.md` et l'annexe C du rapport.

## Licence

Code du projet : **MIT** (voir `LICENSE`). Le jeu de données source est distribué sous
**CC BY 4.0** (Mendeley Data, DOI 10.17632/y78ty2g293.1) ; l'attribution est détaillée dans
`references/bibliographie.md`.
