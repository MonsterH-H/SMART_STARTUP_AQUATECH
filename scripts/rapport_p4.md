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
| 17 | Métriques Python, une ligne par modèle, figure comparative légendée | accuracy, précision/rappel/F1 macro + Figure 7 | Tableau 10 ; RF 0,9873 ; interprétation | Tableau 10 ; Figure 7 | Traité |
| 18 | Reproduction d'une matrice avec totaux | Tableau 3×3 + totaux marginaux | Tableau 14 (matrice du modèle final) | Tableau 14 | Traité |
| 19 | Formules, calculs manuels, convention 0/0, comparaison au code | Calculs OvR manuels + safe_div + cas factice + assert | Écart manuel/scikit-learn = 0 (Tableau 16) ; convention 0 = zero_division=0 | §I.6-Q19 ; Tableaux 15-16 | Traité |
| 20 | Modèle recommandé, limites discutées | Critères multiples (performance, erreurs métier, stabilité, robustesse, parcimonie) | RF baseline retenue ; 7 limites discutées ; Tableaux 18-19 | §I.7-Q20 | Traité |
| 21 | Intégration au service, rôle, conditions | Architecture et 7 conditions préalables | Moteur de classification + alertes filtrées par confiance ; conditions détaillées | §I.7-Q21 | Traité |

**Contradiction relevée et résolue (sans suppression silencieuse d'obligation)** : le cahier
pédagogique exige « au moins trois modèles parmi les cinq », tandis que la consigne du groupe
demandait les cinq. Les **cinq** modèles ont été entraînés : l'exigence minimale est satisfaite
avec excédent documenté. Autre point d'attention : le cahier pédagogique demande un rapport final
PDF de 25-30 pages pour le projet **complet** (trois parties) ; le présent document est le rapport
**détaillé de la Partie I** au format Markdown livrable demandé (`rapport_classification.md`),
prêt à être intégré au rapport final PDF de l'équipe.

### Annexe B — Tableau complet des expérimentations (V0 à V7)

Conformément au protocole, les colonnes « test » ne sont renseignées que pour les évaluations
autorisées : la baseline officielle V0 (évaluation imposée par le cahier pédagogique) et le pipeline
final retenu (V7) — qui est ici identique à la baseline. Les scores des variantes intermédiaires
sont des moyennes de validation croisée **sur le train uniquement**.

**Tableau B1 — Suivi expérimental** (F1 macro ; CV = 5 folds stratifiés sur X_train).

| Version | Hypothèse / modification | Modèle | F1 macro CV (moy ± std) | Écart train–CV | Accuracy test | F1 macro test | Gain vs V0 (CV) | Décision |
|---|---|---|---|---|---|---|---|---|
| V0 | Baseline officielle (cahier) | RF(100) | 0,9922 ± 0,0052 | +0,008 | 0,9872 | 0,9873 | — | **Référence conservée** |
| V0 | Baseline officielle | KNN(5) | 0,8790 ± 0,0146 | +0,028 | 0,8558 | 0,8477 | — | Baseline documentée |
| V0 | Baseline officielle | LogReg | 0,8289 ± 0,0107 | +0,007 | 0,8140 | 0,8080 | — | Baseline documentée |
| V0 | Baseline officielle | Arbre prof. 5 | 0,9197 ± 0,0066 | +0,002 | 0,9233 | 0,9241 | — | Baseline documentée |
| V0 | Baseline officielle | GaussianNB | 0,8914 ± 0,0171 | −0,001 | 0,8698 | 0,8640 | — | Baseline documentée |
| V1a | RobustScaler | KNN(5) | 0,8830 ± 0,0138 | +0,031 | — | — | −0,109 | Retenu pour grille V5 KNN |
| V1b | log1p + StandardScaler | KNN(5) | 0,8702 ± 0,0132 | +0,030 | — | — | −0,122 | Rejeté |
| V1c | log1p + RobustScaler | KNN(5) | 0,8735 ± 0,0148 | +0,027 | — | — | −0,119 | Rejeté |
| V1d | log1p | GaussianNB | 0,9015 ± 0,0184 | +0,008 | — | — | −0,091 | Amélioration du modèle, non décisif |
| V1e | log1p + StandardScaler | LogReg | 0,8400 ± 0,0115 | +0,006 | — | — | −0,152 | Idem |
| V2a | Winsorisation k = 3 | KNN(5) | 0,8826 ± 0,0131 | +0,024 | — | — | −0,110 | Neutre, non retenu |
| V2b | Winsorisation k = 1,5 | KNN(5) | 0,8617 ± 0,0113 | +0,023 | — | — | −0,131 | **Rejeté** (les extrêmes informent) |
| V2c | Winsorisation k = 3 | RF(100) | 0,9922 ± 0,0052 | +0,008 | — | — | 0,000 | Neutre, non retenu |
| V2d | Suppression pH > 14 (train) | KNN(5) | 0,8809 ± 0,0091 | +0,023 | — | — | −0,111 | Neutre, non retenu |
| V2e | Suppression pH > 14 (train) | RF(100) | 0,9922 ± 0,0030 | +0,008 | — | — | −0,000 | Neutre, non retenu |
| V3a | Ratios chimiques + interaction | KNN(5) | 0,8764 ± 0,0116 | +0,028 | — | — | −0,116 | Rejeté |
| V3b | Ratios chimiques + interaction | RF(100) | 0,9931 ± 0,0042 | +0,007 | — | — | +0,0009 | Rejeté (bruit) |
| V3c | Polynômes d'ordre 2 | LogReg | 0,9415 ± 0,0067 | −0,004 | — | — | −0,051 | Preuve de non-linéarité |
| V4a | SelectKBest MI k = 6 | RF(100) | 0,9072 ± 0,0023 | +0,085 | — | — | −0,085 | **Rejeté** |
| V4b | SelectKBest MI k = 8 | RF(100) | 0,9361 ± 0,0094 | +0,056 | — | — | −0,056 | **Rejeté** |
| V4c | RFE (8 variables) | RF(100) | 0,9662 ± 0,0109 | +0,026 | — | — | −0,026 | **Rejeté** |
| V4d | SelectKBest MI k = 6 | KNN(5) | 0,8537 ± 0,0043 | +0,048 | — | — | −0,139 | **Rejeté** |
| V5 | GridSearchCV (grille 72 comb.) | KNN | 0,8903 ± 0,0123 | +0,014 | — | — | −0,102 | Candidat optimisé (k=3, Robust) |
| V5 | GridSearchCV (25 comb.) | LogReg | 0,8312 ± 0,0120 | +0,007 | — | — | −0,161 | Candidat optimisé (C=100) |
| V5 | GridSearchCV (48 comb.) | Arbre | 0,9891 ± 0,0057 | +0,011 | — | — | −0,003 | Candidat optimisé (prof. libre) |
| V5 | GridSearchCV (8 comb.) | GaussianNB | 0,8978 ± 0,0184 | −0,006 | — | — | −0,094 | Candidat optimisé (1e-8) |
| V5 | GridSearchCV (18 comb.) | RF | 0,9928 ± 0,0044 | +0,007 | — | — | +0,0006 | Candidat optimisé (250 arbres) |
| V6 | Modèle complémentaire | ExtraTrees(300) | 0,9621 ± 0,0069 | +0,036 | — | — | −0,030 | Documenté, écarté |
| V6 | Modèle complémentaire | GradientBoosting | 0,9940 ± 0,0033 | +0,006 | — | — | +0,0018 | Documenté |
| V6 | Modèle complémentaire | HistGradBoosting | **0,9960 ± 0,0023** | +0,004 | — | — | +0,0038 | Candidat n°1 → V7 |
| V6 | Modèle complémentaire | Voting (soft) | 0,9954 ± 0,0028 | +0,005 | — | — | +0,0032 | Documenté |
| V7 | Test apparié vs baseline (5 folds) | HistGradBoosting | 0,9960 ± 0,0023 | — | — | — | +0,0037 | **Rejeté** : p = 0,0625 (non significatif) |
| V7 | Validation croisée imbriquée (5×5, grille compacte RF) | RF | 0,9928 ± 0,0044 | — | — | — | — | Estimation non biaisée du protocole |
| **V7-final** | **Évaluation finale unique sur le test intact** | **RF(100) baseline** | 0,9922 ± 0,0052 | +0,008 | **0,9872** | **0,9873** | 0,000 | **Pipeline final retenu** |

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
| Non installés (décision documentée) | SHAP, Optuna, MLflow, pandera, plotly, pytest, pymdown | Soit hors besoin démontré, soit redondants avec scikit-learn/scipy ; imbalanced-learn installé mais non requis (classes équilibrées) |

**Reproductibilité** : graine 42 unique ; `train_test_split(test_size=0.2, random_state=42,
stratify=y)` ; `StratifiedKFold(5, shuffle=True, random_state=42)` partout ; notebook exécuté de
haut en bas sans erreur (58 cellules de code) ; empreintes SHA-256 des fichiers sources et tableau
de correspondance consignés ; toutes les expériences rejouables via `classification_aquaculture.ipynb`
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

*Fin du rapport de la Partie I. Le notebook `classification_aquaculture.ipynb`, les 16 figures de
`figures/` et les 24 fichiers de `results/` constituent les preuves expérimentales de chaque
chiffre cité.*
