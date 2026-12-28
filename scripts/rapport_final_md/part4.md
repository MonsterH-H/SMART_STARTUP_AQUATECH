# Références bibliographiques

*(Style IEEE. Les références [1]-[2] décrivent le jeu de classification ; les
jeux de régression et de clustering sont des fichiers autorisés distribués
dans le dossier commun du module — aucune URL publique propre n'existe pour
eux, ils sont donc cités via le cahier des charges [3].)*

[1] V. Veeramsetty, R. Arabelli et T. Bernatin, « Aquaculture - Water Quality
Dataset », Mendeley Data, V1, 2024. DOI : 10.17632/y78ty2g293.1. Licence
CC BY 4.0. (Jeu attribué au Groupe 5 : 4 300 observations, 14 variables
physico-chimiques + cible de qualité en 3 classes.)

[2] A. Rahman et al., « Few-Shot Learning-Based Water Quality
Classification », *Water*, vol. 18, n° 12, art. 1523, 2026. (Utilise le même
jeu Mendeley ; documente la construction des étiquettes par seuillage et la
distribution 1 400 / 1 400 / 1 500.)

[3] Équipe pédagogique du module Digital Skills et IA, *Cahier des charges
pédagogique — Smart Startup Aquatech*, Université Abdelmalek Essaâdi, FST
Tanger, 2026. (Protocole commun 80/20, graine 42, modèles et hyperparamètres
imposés ; liste des fichiers autorisés : REGRESSION_FishPrice.csv,
CLUSTERING_Pondsdata.csv.)

[4] Équipe pédagogique du module Digital Skills et IA, *Cahier des charges
technique — Smart Startup Aquatech (template de rapport)*, Université
Abdelmalek Essaâdi, FST Tanger, 2026. (Structure des quatre parties, questions,
tableaux attendus.)

[5] F. Pedregosa *et al.*, « Scikit-learn: Machine Learning in Python »,
*Journal of Machine Learning Research*, vol. 12, pp. 2825-2830, 2011.
(Bibliothèque d'apprentissage utilisée pour les trois activités.)

[6] T. Hastie, R. Tibshirani et J. Friedman, *The Elements of Statistical
Learning*, 2ᵉ éd. New York : Springer, 2009. (Fondements des modèles
comparés : linéaires, arbres, voisinage.)

[7] L. Breiman, « Random Forests », *Machine Learning*, vol. 45, n° 1,
pp. 5-32, 2001. (Modèle retenu pour la classification.)

[8] J. MacQueen, « Some methods for classification and analysis of
multivariate observations », in *Proc. Fifth Berkeley Symposium on
Mathematical Statistics and Probability*, 1967, pp. 281-297. (K-Means.)

[9] P. J. Rousseeuw, « Silhouettes: A graphical aid to the interpretation and
validation of cluster analysis », *Journal of Computational and Applied
Mathematics*, vol. 20, pp. 53-65, 1987. (Score de silhouette.)

[10] C. E. Boyd et C. S. Tucker, *Pond Aquaculture Water Quality Management*.
Boston, MA : Kluwer Academic Publishers, 1998. (Contexte métier : seuils de
qualité d'eau en élevage.)

[11] W. H. Kruskal et W. A. Wallis, « Use of ranks in one-criterion variance
analysis », *Journal of the American Statistical Association*, vol. 47,
pp. 583-621, 1952. (Test d'association variables-classe, Question I.7.)

[12] F. Wilcoxon, « Individual comparisons by ranking methods », *Biometrics
Bulletin*, vol. 1, n° 6, pp. 80-83, 1945. (Test apparié de comparaison des
modèles optimisés, Partie I.)

# Annexes

## Annexe A — Audit du fichier source et extraits de code commentés

L'audit du fichier attribué (Question 2) : lecture brute du XLSX via openpyxl,
diagnostic du défaut de fusion (une colonne textuelle unique), scission sur le
séparateur point-virgule, puis validation exhaustive — chaque cellule
reconstruite est comparée au CSV officiel : **0 différence sur 64 500 valeurs**,
0 valeur manquante, 0 doublon. Extraits commentés (notebook complet dans le
dépôt) :

```python
# Lecture brute, sans interprétation, pour diagnostiquer le défaut de format
wb = openpyxl.load_workbook(CHEMIN_XLSX, read_only=True, data_only=True)
ws = wb.active
premiere = next(ws.iter_rows(values_only=True))
assert len(premiere) == 1  # défaut confirmé : 15 colonnes fusionnées en une

# Scission et reconstruction, puis validation cellule par cellule
reconstruit = premiere[0].split(";")
diff = (reconstruit != attendu_csv)  # 0 différence sur 64 500 valeurs
```

Le même audit existe pour la Partie III : 18 102 lignes brutes, 47 incomplètes
et 2 pH impossibles écartés — 18 053 relevés retenus, décision documentée.

## Annexe B — Matrices de confusion des cinq modèles

Matrices complètes sur le jeu de test (860 observations, classes 0/1/2) —
fichiers `results/classification/confusion_matrices/` :
`cm_knn.csv`, `cm_régression.csv`, `cm_arbre.csv`, `cm_gaussiannb.csv`,
`cm_random.csv`, plus `cm_finale_avec_totaux.csv` (matrice de la Question 18
avec totaux). La lecture croisée montre que la hiérarchie des modèles tient
complètement aux erreurs entre classes adjacentes (1↔2), jamais aux confusions
extrêmes (0↔2).

## Annexe C — Reproductibilité et preuves

Graine unique 42 dans tous les modules ; jeux consignés par SHA-256 dans
`results/classification/experiment_metadata.json` ; trois notebooks exécutables
de bout en bout (0 erreur) ; 59 tests pytest (33 classification, 13 régression,
13 clustering) ; CI GitHub Actions rejouant l'installation, la syntaxe, la
non-régression des métriques à 1e-6 près, les artefacts et l'API à chaque push.
La **matrice de conformité** (`rapport_final/matrice_conformite.csv`) croise
les 64 exigences des documents institutionnels avec les preuves matérielles :
notebooks, résultats versionnés, figures, tests et sections du présent
rapport — toutes « Conforme ».
