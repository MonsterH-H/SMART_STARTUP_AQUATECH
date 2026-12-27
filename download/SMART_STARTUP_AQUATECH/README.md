# Smart Startup Aquatech — Partie I : Classification de la qualité de l'eau

**Groupe 5 — Module Digital Skills & IA — Cycle d'ingénieur IAGE — 2026-2027**
Startup fictive : **AquaSentinel**

Ce dossier contient la réalisation intégrale de la **Partie I — Classification** du projet :
audit du jeu de données attribué, analyse exploratoire, préparation sans fuite de données,
cinq modèles imposés par le cahier pédagogique, validation croisée, recherche expérimentale
organisée (V0 → V7), vérification mathématique manuelle, explicabilité, interprétation
aquacole et analyse des limites. **Aucun résultat de ce dossier n'est inventé** : chaque chiffre
provient de l'exécution du notebook (graine aléatoire 42).

## Contenu du dossier

```
SMART_STARTUP_AQUATECH/
├── classification_aquaculture.ipynb   # Notebook exécuté de haut en bas (58 cellules de code, 0 erreur)
├── rapport_classification.md          # Rapport académique : les 21 questions dans l'ordre + annexes
├── README.md                          # Ce fichier
├── data/                              # Fichiers sources attribués (XLSX + CSV, non modifiés)
│   ├── CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).xlsx
│   └── CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).csv
├── figures/                           # 16 figures en français, 300 DPI
│   ├── 01_boxplots_outliers.png           ├── 09_feature_importance_rf.png
│   ├── 02_distributions_histogrammes.png  ├── 10_arbre_decision_visuel.png
│   ├── 03_distribution_classes.png        ├── 11_courbes_apprentissage.png
│   ├── 04_correlation_heatmap.png         ├── 12_courbes_validation.png
│   ├── 05_boxplots_par_classe.png          ├── 13_analyse_erreurs.png
│   ├── 06_profils_moyens_classes.png       ├── 14_intervalles_confiance_bootstrap.png
│   ├── 07_comparaison_modeles.png           ├── 15_stabilite_importances.png
│   ├── 08_matrices_confusion_tous.png      └── 16_synthese_experimentations.png
├── results/                           # Résultats numériques et métadonnées
│   ├── model_metrics.csv                  # Métriques des 5 modèles (train/test)
│   ├── cross_validation.csv               # CV 5 folds (moyenne, écart-type, plis)
│   ├── confusion_matrices/                # Matrices de confusion (CSV par modèle)
│   ├── experiments_v1_v4.csv / experiments_v5_v7.csv  # Journal des expérimentations
│   ├── gridsearch_best_params.json        # Meilleurs hyperparamètres par modèle
│   ├── final_model_evaluation.json         # Évaluation finale du pipeline retenu
│   ├── verification_manuelle_{par_classe,globale}.csv # Calculs manuels (Q18-19)
│   ├── bootstrap_intervalles.csv, robustesse_bruit.csv, erreurs_modele_final.csv,
│   │   feature_importances_rf.csv, permutation_importance_stabilite.csv,
│   │   association_variables_cible.csv, statistiques_descriptives.csv, outliers_iqr.csv,
│   │   correlations_{pearson,spearman}.csv, profils_moyens_par_classe.csv,
│   │   representation_classes_split.csv, correspondance_variables.csv,
│   │   eda_summary.json, diagnostics_summary.json
│   └── experiment_metadata.json           # Métadonnées de reproductibilité (environnement, SHA-256, protocole)
└── references/
    └── bibliographie.md               # Références IEEE vérifiables + provenance des skills
```

## Environnement et dépendances

- **Python 3.12.16**
- Bibliothèques effectivement utilisées (versions consignées dans
  `results/experiment_metadata.json`) : `pandas` 2.2.3, `numpy` 2.1.3, `scikit-learn` 1.5.2,
  `scipy` 1.14.1, `matplotlib` 3.9.2, `seaborn` 0.13.2, `statsmodels` 0.14.5, `openpyxl` 3.1.5,
  `jupyter`/`nbformat` 5.10.4.
- Dépendances volontairement **non installées** (décision documentée) : SHAP, Optuna, MLflow,
  plotly, pandera, pytest ; `imbalanced-learn` installé mais non requis (classes équilibrées,
  rapport 1,07 : 1).
- Installation : `pip install -r <liste ci-dessus>` ou
  `pip install pandas numpy scikit-learn scipy matplotlib seaborn statsmodels openpyxl jupyter nbformat`.

## Instructions d'exécution

1. Se placer à la racine du dossier : `cd SMART_STARTUP_AQUATECH`
2. Lancer le notebook : `jupyter notebook classification_aquaculture.ipynb`
   puis *Run All* — ou exécuter en lot :
   `jupyter nbconvert --to notebook --execute --inplace classification_aquaculture.ipynb`
3. Durée : environ **11 minutes** (l'optimisation GridSearchCV et la validation croisée imbriquée
   concentrent l'essentiel du temps). Figures et `results/` sont régénérés à l'identique
   (graine 42 fixée partout).

Le notebook est auto-contenu : il lit `data/`, régénère les 16 figures dans `figures/`
(300 DPI, affichées dans le notebook) et réécrit les fichiers de `results/`.

## Résumé des résultats

- **Modèle retenu** : Random Forest baseline (100 arbres, `random_state=42`), celui-là même
  qu'impose le cahier pédagogique — décision argumentée (le meilleur candidat alternatif,
  HistGradientBoosting, n'apporte aucun gain statistiquement significatif : Wilcoxon apparié
  p = 0,0625).
- **Performances (test, n = 860)** : accuracy 0,9872 ; précision macro 0,9873 ; rappel macro
  0,9874 ; F1 macro 0,9873 ; rappel homogène par classe (0,989 / 0,993 / 0,980) ;
  11 erreurs, toutes à confiance < 0,99.
- **Généralisation** : CV 5 folds 0,9922 ± 0,0052 ; CV imbriquée 0,9928 ± 0,0044 ;
  calibration excellente (100 % d'exactitude sur les prédictions à confiance ≥ 0,99).
- **Vérification manuelle** (Q18-19) : calculs One-vs-Rest à la main, écart exactement nul avec
  scikit-learn ; convention dénominateur nul = 0 (identique à `zero_division=0`), démontrée.
- **Avertissement scientifique** : le jeu de données est **synthétique** (source documentée :
  Mendeley Data, DOI 10.17632/y78ty2g293.1, CC BY 4.0) ; les excellentes métriques mesurent la
  reconstruction d'une règle de génération par plages et **ne prouvent aucune performance
  terrain**. Les conditions de déploiement réel sont détaillées dans le rapport (question 21).

## Intégrité et reproductibilité

- Toutes les sources d'aléatoire sont fixées à 42 ; les fichiers sources sont consignés par
  empreintes SHA-256 dans `results/experiment_metadata.json`.
- Les 21 questions du cahier des charges technique sont traitées dans le rapport dans leur
  formulation et leur ordre (matrice de conformité en annexe A).
- La baseline officielle V0 est conservée intacte ; les résultats optimisés sont présentés
  séparément (tableaux 12-13 du rapport ; journal V0-V7 en annexe B).
- Compétences (Agent Skills) mobilisées : audit et provenance documentés dans
  `references/bibliographie.md` et l'annexe C du rapport.
