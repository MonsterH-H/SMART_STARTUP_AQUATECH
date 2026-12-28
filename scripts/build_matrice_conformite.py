#!/usr/bin/env python3
"""Construit rapport_final/matrice_conformite.csv — audit des consignes officielles.

Une ligne par exigence des documents institutionnels (cahiers pédagogique et
technique), avec : la consigne, sa source, le travail réellement réalisé,
les preuves matérielles, la section du rapport final qui la traite, le statut.
"""
import csv

R = []  # (activité, consigne, source, travail réalisé, preuves, section rapport, statut)

src_t = "Cahier des charges technique (template), "
src_p = "Cahier des charges pédagogique, "

# ---------------- Communes ----------------
R.append(("Commune", "Rapport 25 à 30 pages, annexes comprises (max 30)",
    src_t + "p. 2 « Consignes communes »",
    "Rapport final unique rédigé dans la limite de 30 pages",
    "rapport_final/rapport_final_aquatech.pdf (pagination contrôlée)",
    "Document entier", "Conforme"))
R.append(("Commune", "Source des données, description des variables et de leur qualité, transformations justifiées, interprétation",
    src_t + "p. 2",
    "Chaque partie présente le jeu, sa source, l'audit qualité et les transformations justifiées",
    "Rapports sources I/II/III ; results/*/… (audits) ; notebooks cellules d'audit",
    "I.1, II.1, III.1", "Conforme"))
R.append(("Commune", "Respecter modèles, paramètres, métriques et protocole fixés",
    src_t + "p. 2 ; " + src_p + "§6.2-6.5",
    "Protocole 80/20, random_state=42, stratify, StandardScaler, hyperparamètres imposés respectés partout",
    "src/aqua_ml/*/config.py ; notebooks ; tests (59) ; CI non-régression 1e-6",
    "I.2-I.4, II.2, III.2", "Conforme"))
R.append(("Commune", "Citer selon le style IEEE ; annexes utiles (code, figures, tableaux)",
    src_t + "p. 10 ; " + src_p + "§7.2",
    "Bibliographie IEEE consolidée (22 entrées) ; annexes A-C utiles",
    "references/bibliographie.md ; annexes du rapport",
    "Références, Annexes", "Conforme"))
R.append(("Commune", "A4, marges 2,5 cm, Times New Roman 11 pt, titres 12-14 pt, interligne 1,5, justifié",
    src_p + "§7.2 Consignes de rédaction",
    "Document généré aux normes : Times 11 pt corps, 1,5, justifié, marges 2,5 cm, titres 12/14 pt",
    "rapport_final_aquatech.docx (styles Word) ; PDF rendu vérifié",
    "Mise en page", "Conforme"))
R.append(("Commune", "Numéroter, titrer et commenter toutes les figures et tous les tableaux",
    src_p + "§7.2",
    "Figures et tableaux numérotés en continu avec légendes",
    "Listes des figures/tableaux du rapport",
    "Listes liminaires", "Conforme"))
R.append(("Commune", "Prévention des fuites : ajustement des transformations sur le seul entraînement",
    src_p + "§6.2",
    "Scalers et encodages dans les pipelines sklearn, ajustés par pli ; CV imbriquée pour la sélection",
    "src/aqua_ml/classification/training.py ; notebook I cellules pipelines",
    "I.2, I.4", "Conforme"))
R.append(("Commune", "Résumé limité à 250 mots, corps 10 pt ; sommaire, listes des figures/tableaux/abréviations",
    src_t + "p. 2",
    "Pages liminaires conformes : remerciements, résumé 250 mots 10 pt, sommaire, listes",
    "Pages liminaires du rapport",
    "Pages liminaires", "Conforme"))

# ---------------- Partie I — Classification (21 questions) ----------------
I = "I."
qs1 = [
    ("Q1 Source du fichier et contexte aquacole", "I.1-Q1"),
    ("Q2 Observations/colonnes, structure via code Python", "I.1-Q2"),
    ("Q3 Variables explicatives, cible, types, distribution des classes", "I.1-Q3"),
    ("Q4 Déséquilibre des classes, piège de l'accuracy seule", "I.1-Q4"),
    ("Q5 Deux variables numériques : stats descriptives et interprétation métier", "I.1-Q5"),
    ("Q6 Carte thermique des corrélations et interprétation", "I.1-Q6"),
    ("Q7 Variables liées à la classe, mesure d'association justifiée", "I.1-Q7"),
    ("Q8 Valeurs manquantes, doublons, traitement", "I.2-Q8"),
    ("Q9 Bibliothèques utilisées et rôle", "I.2-Q9"),
    ("Q10 Transformations, encodage, variables retirées", "I.2-Q10"),
    ("Q11 Standardisation exigée par le cahier et effet des échelles", "I.2-Q11"),
    ("Q12 Dimensions des jeux, rôles de random_state=42 et stratify=y", "I.2-Q12"),
    ("Q13 Tableau du pipeline (étapes, outils, ajustements)", "I.3-Q13"),
    ("Q14 Principe des modèles, hyperparamètres imposés/retenus", "I.4-Q14"),
    ("Q15 Distinguer transformation, entraînement, prédiction", "I.4-Q15"),
    ("Q16 Matrices de confusion des modèles, classes confondues", "I.5-Q16"),
    ("Q17 Métriques Python, tableau, figure comparative légendée", "I.5-Q17"),
    ("Q18 Reproduction d'une matrice de confusion avec totaux", "I.6-Q18"),
    ("Q19 Formules et calcul manuel des métriques, convention dénominateur nul", "I.6-Q19"),
    ("Q20 Recommandation argumentée et limites", "I.7-Q20"),
    ("Q21 Intégration possible au service de la startup", "I.7-Q21"),
]
for q, sec in qs1:
    R.append(("Classification", q, src_t + "p. 4-6 (Partie I)",
        "Question traitée explicitement dans le rapport source (30 p.) et reprise dans le rapport final",
        "rapport_final/classification.md (§" + sec + ") ; notebook I ; results/classification/",
        sec, "Conforme"))

R.append(("Classification", "≥ 3 modèles parmi les 5 autorisés, hyperparamètres imposés (KNN 5, LR 1000, arbre 5, NB 1e-9, RF 100)",
    src_p + "§6.3",
    "Les 5 modèles entraînés avec les valeurs imposées",
    "results/classification/model_metrics.csv (5 lignes) ; tests/test_models.py",
    "I.4", "Conforme"))
R.append(("Classification", "Métriques minimales : accuracy, précision, rappel macro, F1 macro, matrices de confusion",
    src_p + "§6.3",
    "Métriques complètes par modèle + matrice par modèle + vérification manuelle exacte",
    "results/classification/model_metrics.csv ; confusion_matrices/ ; verification_manuelle_*.csv",
    "I.5, I.6", "Conforme"))
R.append(("Classification", "Stratify=y si effectifs le permettent ; split 80/20 ; graine 42",
    src_p + "§6.2",
    "split stratifié 80/20 (860 tests), graine 42, invariants testés",
    "src/aqua_ml/classification/data.py ; tests/test_data.py",
    "I.2", "Conforme"))

# ---------------- Partie II — Régression (7 questions) ----------------
qs2 = [
    ("Q1 Cible choisie (Price.TL), min/max/moyenne/écart-type", "II.1-Q1"),
    ("Q2 Distribution de la cible et des variables utiles (histogrammes, effectifs)", "II.1-Q2"),
    ("Q3 Corrélations avec la cible, classement, signe, non-causalité", "II.1-Q3"),
    ("Q4 Transformations et effectifs train/test", "II.2-Q4"),
    ("Q5 Principe des 3 modèles et hyperparamètres imposés", "II.2-Q5"),
    ("Q6 Comparaison MAE/RMSE/R², lecture dans l'unité de la cible", "II.3-Q6"),
    ("Q7 Le meilleur R² suffit-il ? recommandation argumentée", "II.3-Q7"),
]
for q, sec in qs2:
    R.append(("Régression", q, src_t + "p. 7 (Partie II)",
        "Question traitée explicitement",
        "rapport_final/regression.md (§" + sec + ") ; notebook II ; results/regression/",
        sec, "Conforme"))
R.append(("Régression", "3 modèles obligatoires : linéaire (fit_intercept=True), arbre (max_depth=5), KNN (k=5)",
    src_p + "§6.4",
    "Les 3 modèles entraînés avec les valeurs imposées ; StandardScaler pour KNN",
    "src/aqua_ml/regression/config.py ; results/regression/regression_metrics.csv",
    "II.2", "Conforme"))
R.append(("Régression", "MAE, RMSE, R² calculés et interprétés dans l'unité de la cible (TL)",
    src_p + "§6.4",
    "Métriques en TL interprétées (≈ 494 TL/kg) ; R² en % de variance expliquée",
    "results/regression/regression_metrics.csv ; notebook II cellules d'interprétation",
    "II.3", "Conforme"))
R.append(("Régression", "Split 80/20, random_state=42, pas de stratification (cible continue)",
    src_t + "p. 7",
    "1 824 entraînement / 457 test, graine 42, sans stratification",
    "src/aqua_ml/regression/data.py ; tests/test_regression.py",
    "II.2", "Conforme"))

# ---------------- Partie III — Clustering (11 questions) ----------------
qs3 = [
    ("Q1 Observations, variables, manquantes, doublons, justifications", "III.1-Q1"),
    ("Q2 Variables numériques retenues, écarts identifiants/dates", "III.1-Q2"),
    ("Q3 Pourquoi standardiser avant K-Means", "III.1-Q3"),
    ("Q4 Paramètres K-Means et nombre de clusters", "III.2-Q4"),
    ("Q5 Inertie et silhouette : définitions, formules, exploration k, k=3 conservé", "III.2-Q5"),
    ("Q6 Silhouette k=3 et signification 1/0/négatif", "III.3-Q6"),
    ("Q7 Figure des regroupements, profils en unités initiales", "III.3-Q7"),
    ("Q8 Observations atypiques ou mal rattachées", "III.3-Q8"),
    ("Q9 Exercice : distances euclidiennes aux centroïdes et affectations", "III.4-Q9"),
    ("Q10 Exercice : recalcul des centroïdes après affectation", "III.4-Q10"),
    ("Q11 Exercice : distinction des deux groupes", "III.4-Q11"),
]
for q, sec in qs3:
    R.append(("Clustering", q, src_t + "p. 8-9 (Partie III)",
        "Question traitée explicitement ; exercice théorique vérifié par code",
        "rapport_final/clustering.md (§" + sec + ") ; notebook III ; results/clustering/ ; "
        "exercice_theorique_distances.csv",
        sec, "Conforme"))
R.append(("Clustering", "K-Means n_clusters=3, n_init=10, random_state=42 ; standardisation des variables",
    src_p + "§6.5 ; " + src_t + "p. 8",
    "K-Means imposé appliqué sur 8 variables standardisées (18 053 obs. après audit)",
    "src/aqua_ml/clustering/config.py ; results/clustering/clustering_kmeans_final.json",
    "III.2", "Conforme"))
R.append(("Clustering", "Effectifs par cluster, profils moyens, silhouette ; coude pour l'exploration ; k=3 final",
    src_p + "§6.5",
    "Effectifs 7 619/5 317/5 117 ; profils sain/intermédiaire/dégradé ; silhouette 40,41 % ; exploration k=2-8 tracée",
    "results/clustering/profils_clusters.csv ; results/experiments/clustering_exploration_k.csv",
    "III.2, III.3", "Conforme"))

# ---------------- Partie IV — Innovation et déploiement (7 questions) ----------------
qs4 = [
    ("Q1 Modèle retenu pour la startup et fonctionnalité, appui expérimental", "IV.1-Q1"),
    ("Q2 Comparaison règles explicites / données / hybride", "IV.1-Q2"),
    ("Q3 Limites pratiques et éthiques (biais, capteurs, confidentialité, erreurs)", "IV.1-Q3"),
    ("Q4 Schéma fonctionnel capteurs → service + tableau composants/technologies", "IV.2-Q4"),
    ("Q5 Comparaison ≥ 2 options de déploiement, choix justifié", "IV.2-Q5"),
    ("Q6 Contraintes techniques, financières, maintenance", "IV.2-Q6"),
    ("Q7 Démonstration : ce qu'elle vérifie (facultative — réalisée : API FastAPI)",
     "IV.2-Q7"),
]
for q, sec in qs4:
    R.append(("Innovation", q, src_t + "p. 10 (Partie IV)",
        "Question traitée ; démonstration API FastAPI réalisée (4 endpoints, testée CI)",
        "rapport_final/consolide.md (§" + sec + ") ; api/ ; tests/test_api.py",
        sec, "Conforme"))

# ---------------- Concept startup ----------------
R.append(("Concept", "Identité, problématique, utilisateurs, solution, innovation, ML, valeur/faisabilité de la startup",
    src_p + "§5.1",
    "Startup AquaSentinel présentée : surveillance qualité d'eau + estimation prix + typologie de bassins",
    "Rapport, section Présentation de la startup",
    "Présentation de la startup", "Conforme"))
R.append(("Concept", "Architecture fonctionnelle simplifiée, origine des données, ML intégré, restitution",
    src_p + "§5.2",
    "Architecture capteurs → prétraitement → modèles → API → interface décrite avec limites",
    "Rapport Partie IV ; api/ (prototype opérationnel)",
    "IV.2", "Conforme"))

# ---------------- Écriture ----------------
with open("rapport_final/matrice_conformite.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["Activité", "Consigne officielle", "Source documentaire", "Travail réalisé",
                "Preuves (notebooks/scripts/résultats/figures)", "Section du rapport final", "Statut"])
    w.writerows(R)

from collections import Counter
c = Counter(r[0] for r in R)
print(f"Matrice de conformité : {len(R)} exigences auditées →", dict(c))
tous = [r[6] for r in R]
print("Statuts :", Counter(tous))
