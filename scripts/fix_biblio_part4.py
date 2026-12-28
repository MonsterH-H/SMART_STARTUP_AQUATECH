#!/usr/bin/env python3
"""Réécrit la bibliographie IEEE de part4.md avec des entrées vérifiées.

Sources : references/bibliographie.md (Partie I, entrées vérifiées du dépôt)
et les deux documents institutionnels. Jeux II et III : fichiers autorisés du
dossier commun du module (pas de DOI public propre) — honnêteté documentaire.
"""
import re

p = "/home/z/my-project/scripts/rapport_final_md/part4.md"
s = open(p, encoding="utf-8").read()

# Couper l'ancienne section Références (entre le titre et « # Annexes »)
a = s.index("# Références bibliographiques")
b = s.index("# Annexes")
new_refs = """# Références bibliographiques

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

"""
s = s[:a] + new_refs + s[b:]
open(p, "w", encoding="utf-8").write(s)
print("références :", re.findall(r"^\[(\d+)\]", s, re.M))
