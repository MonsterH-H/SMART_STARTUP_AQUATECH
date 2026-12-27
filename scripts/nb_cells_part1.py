# -*- coding: utf-8 -*-
"""Cellules du notebook — Partie 1 : sections 1 à 5."""

CELLS_1 = []
md = lambda s: CELLS_1.append(("md", s))
code = lambda s: CELLS_1.append(("code", s))

# ==================================================================
# 1. INTRODUCTION ET OBJECTIFS
# ==================================================================
md("""# Classification de la qualité de l'eau en aquaculture
## Smart Startup Aquatech — Partie I (Groupe 5)

**Notebook : `classification_aquaculture.ipynb`** — Projet appliqué du module *Digital Skills & IA*,
cycle d'ingénieur IAGE, filière Aquaculture et Gestion des Exploitations, année universitaire 2026-2027.

### Contexte et objectif

Dans le cadre du projet **Smart Startup Aquatech**, notre équipe fondatrice de la startup fictive
« **AquaSentinel** » étudie un service intelligent de surveillance de la qualité de l'eau destiné aux
exploitations aquacoles. Ce notebook réalise **intégralement la Partie I — Classification** du cahier
des charges : à partir de 14 paramètres physico-chimiques mesurés dans l'eau, il s'agit de prédire la
**classe de qualité de l'eau** (variable `Water Quality`, modalités 0, 1 et 2).

La démarche couvre : audit et qualité des données, analyse exploratoire, préparation sans fuite
d'informations, modélisation des cinq modèles imposés par le cahier pédagogique, validation croisée,
recherche expérimentale organisée en versions (V0 à V7), évaluation finale, vérification mathématique
manuelle des métriques, explicabilité, interprétation aquacole, et analyse critique des limites.

### Sources et intégrité scientifique

- **Données** : `CLASSIFICATION_Groupe5_AquacultureWaterQuality.xlsx` (fichier attribué au Groupe 5),
  identique au jeu de données public « Aquaculture - Water Quality Dataset » publié sur Mendeley Data
  par V. Veeramsetty, R. Arabelli et T. Bernatin (2024, V1, DOI : 10.17632/y78ty2g293.1, licence CC BY 4.0).
  Ce jeu de données est **synthétique** : les valeurs ont été générées « à partir des valeurs seuils de
  chaque variable pour les plages acceptable, souhaitable et de stress pour la croissance des poissons
  en bassin » (description officielle du dépôt). Selon cette même source, les classes 0, 1 et 2
  correspondent respectivement à une qualité **excellente**, **bonne** et **mauvaise** de l'eau.
- **Exigences** : cahier des charges pédagogique (protocole expérimental, modèles et hyperparamètres
  imposés) et cahier des charges technique (21 questions de la Partie I).

> **Règle d'intégrité appliquée dans tout le notebook** : aucun résultat n'est inventé. Tous les
> chiffres, graphiques et tableaux proviennent de l'exécution réelle des cellules ci-dessous.
> Les interprétations distinguent explicitement faits observés, hypothèses et connaissances externes.""")

md("""### Organisation du notebook

| Section | Contenu |
|---|---|
| 1 | Introduction et objectifs |
| 2 | Chargement des données (dont reconstruction du fichier Excel) |
| 3 | Audit et qualité des données |
| 4 | Analyse exploratoire (EDA) |
| 5 | Préparation des données |
| 6 | Protocole expérimental (versions V0 à V7, protection contre les fuites) |
| 7 | Modélisation : baseline officielle des 5 modèles imposés |
| 8 | Validation croisée et diagnostic de généralisation |
| 9 | Expérimentations (V1-V4), optimisation GridSearchCV (V5), modèles complémentaires (V6) |
| 10 | Évaluation finale, sélection du pipeline (V7), analyse des erreurs et robustesse |
| 11 | Vérification mathématique manuelle des métriques |
| 12 | Explicabilité (importances, arbre, stabilité) |
| 13 | Interprétation aquacole |
| 14 | Limites, éthique et conditions de déploiement |
| 15 | Conclusion |

**Environnement d'exécution** : Python 3.12, pandas 2.2, numpy 2.1, scikit-learn 1.5, matplotlib 3.9,
seaborn 0.13, scipy 1.14, statsmodels 0.14, openpyxl 3.1, jupyter/nbformat. Toutes les sources
d'aléatoire sont fixées à `random_state = 42` ; l'exécution complète dure environ 10 à 12 minutes.""")

md("""### 1.1 Configuration générale

**Objectif de la cellule suivante** : importer l'ensemble des bibliothèques, fixer la graine aléatoire
globale (`np.random.seed(42)`) pour la reproductibilité, définir le style des figures (français, 300 DPI)
et les chemins des répertoires du projet (`data/`, `figures/`, `results/`).""")

code("""%matplotlib inline

import os, json, time, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# Reproductibilité globale
np.random.seed(42)

# Répertoires du projet (le notebook s'exécute depuis SMART_STARTUP_AQUATECH/)
BASE = os.getcwd()
DATA_DIR = os.path.join(BASE, "data")
FIG = os.path.join(BASE, "figures")
RES = os.path.join(BASE, "results")
os.makedirs(os.path.join(RES, "confusion_matrices"), exist_ok=True)

# Style des figures : français, haute résolution, lisibilité académique
sns.set_theme(style="whitegrid", palette="colorblind")
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300, "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10, "savefig.bbox": "tight",
    "axes.unicode_minus": False,
})

# Versions effectivement utilisées (traçabilité)
print("Python :", os.sys.version.split()[0])
for lib in [np, pd, matplotlib, sns]:
    print(f"{lib.__name__:12s}:", lib.__version__)
import sklearn, scipy
print(f"{'sklearn':12s}:", sklearn.__version__)
print(f"{'scipy':12s}:", scipy.__version__)
print("Répertoires data/figures/results :", DATA_DIR, FIG, RES, sep="\\n  ")""")

md("""La configuration est en place. Nous pouvons charger les données.""")

# ==================================================================
# 2. CHARGEMENT DES DONNÉES
# ==================================================================
md("""## 2. Chargement des données

### 2.1 Inspection brute du fichier Excel attribué

**Objectif** : ouvrir le fichier `.xlsx` attribué au Groupe 5 avec `openpyxl` **sans** interprétation
automatique, afin de détecter un piège de format classique : toutes les valeurs réunies dans une
**colonne textuelle unique** séparée par des virgules, ce qui masque les 15 colonnes réelles.""")

code("""import openpyxl

XLSX_PATH = os.path.join(DATA_DIR, "CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).xlsx")
CSV_PATH = os.path.join(DATA_DIR, "CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).csv")

wb = openpyxl.load_workbook(XLSX_PATH, read_only=True)
print("Feuilles du classeur :", wb.sheetnames)
ws = wb[wb.sheetnames[0]]
print(f"Dimensions de la feuille '{wb.sheetnames[0]}' : {ws.max_row} lignes x {ws.max_column} colonne(s)")

rows = []
for r in ws.iter_rows(values_only=True):
    if r[0] is not None:
        rows.append(r[0])
wb.close()
print(f"Nombre de lignes lues (en-tête compris) : {len(rows)}")
print("\\nAperçu des 3 premières lignes brutes :")
for i in range(3):
    print(f"  L{i+1} : {str(rows[i])[:120]}{'...' if len(str(rows[i])) > 120 else ''}")""")

md("""**Constat d'audit** : le classeur contient une feuille unique `in` de **4 301 lignes × 1 colonne**.
La ligne 1 contient la liste des noms de variables séparés par des virgules et chaque ligne suivante
contient une observation complète sous forme de texte. Le séparateur est bien la **virgule** `,`.
Il faut donc **reconstruire les 15 colonnes** avant toute analyse.

### 2.2 Reconstruction des colonnes et validation

**Objectif** : scinder chaque ligne sur les virgules, reconstruire le tableau, puis **valider** la
reconstruction en la comparant cellule par cellule avec le fichier CSV (fourni lui aussi).""")

code("""# Reconstruction : scission des lignes sur la virgule
header = rows[0].split(",")
data_rows = [r.split(",") for r in rows[1:]]
df_xlsx = pd.DataFrame(data_rows, columns=header)
df_xlsx_num = df_xlsx.apply(pd.to_numeric, errors="coerce")
print("Tableau reconstruit depuis le XLSX :", df_xlsx_num.shape)
print("Valeurs non convertibles en numérique :", int(df_xlsx_num.isna().sum().sum()))

# Chargement du CSV
df_csv = pd.read_csv(CSV_PATH)
print("Tableau chargé depuis le CSV        :", df_csv.shape)

# Validation croisée XLSX reconstruit vs CSV
meme_entete = list(df_xlsx.columns) == list(df_csv.columns)
n_diff = int((df_xlsx_num.values != df_csv.values).sum())
print(f"\\nMêmes en-têtes : {meme_entete}")
print(f"Cellules différentes XLSX vs CSV    : {n_diff} (sur {df_csv.size})")
print(f"Concordance totale : {meme_entete and n_diff == 0 and len(df_xlsx) == len(df_csv)}")""")

md("""**Validation réussie** : le XLSX reconstruit contient exactement les mêmes 4 300 observations,
15 colonnes et 64 500 valeurs que le CSV (0 cellule différente). La suite de l'analyse utilise le CSV
directement (lecture fiable des types numériques), la reconstruction du XLSX ayant démontré que les
deux fichiers portent les mêmes données.

### 2.3 Nettoyage des noms de colonnes

**Objectif** : renommer les variables en identifiants robustes pour le code (suppression du caractère
parasite « accent grave » à la fin du nom d'origine `pH`, des espaces en fin de nom, des parenthèses),
**sans perdre leur signification ni leurs unités**, qui restent documentées dans la table de
correspondance ci-dessous.""")

code("""df = df_csv.copy()
rename_map = {
    "Temp": "Temp",
    "Turbidity (cm)": "Turbidity_cm",
    "DO(mg/L)": "DO_mgL",
    "BOD (mg/L)": "BOD_mgL",
    "CO2": "CO2",
    "pH`": "pH",
    "Alkalinity (mg L-1 )": "Alkalinity_mgL",
    "Hardness (mg L-1 )": "Hardness_mgL",
    "Calcium (mg L-1 )": "Calcium_mgL",
    "Ammonia (mg L-1 )": "Ammonia_mgL",
    "Nitrite (mg L-1 )": "Nitrite_mgL",
    "Phosphorus (mg L-1 )": "Phosphorus_mgL",
    "H2S (mg L-1 )": "H2S_mgL",
    "Plankton (No. L-1)": "Plankton_noL",
    "Water Quality": "Water_Quality",
}
df = df.rename(columns=rename_map)
features = [c for c in df.columns if c != "Water_Quality"]

correspondance = pd.DataFrame({
    "nom_original": list(rename_map.keys()),
    "nom_nettoye": list(rename_map.values()),
    "signification": [
        "Température de l'eau (unité non précisée dans le fichier ; °C présumés d'après la source)",
        "Turbidité / transparence mesurée en cm (l'unité cm suggère une lecture au disque de Secchi)",
        "Oxygène dissous (mg/L)",
        "Demande biochimique en oxygène (mg/L)",
        "Dioxyde de carbone dissous (unité non précisée ; mg/L présumés)",
        "Potentiel hydrogène (sans unité)",
        "Alcalinité totale (mg/L)",
        "Dureté totale (mg/L)",
        "Calcium (mg/L)",
        "Ammoniac (mg/L)",
        "Nitrite (mg/L)",
        "Phosphore (mg/L)",
        "Sulfure d'hydrogène (mg/L)",
        "Plancton (nombre d'organismes par litre)",
        "Cible : classe de qualité de l'eau (0, 1, 2)",
    ],
})
correspondance""")

md("""La correspondance est conservée dans `results/` et reprise dans le rapport. Les unités indiquées
entre parenthèses dans le fichier d'origine sont **conservées telles quelles** ; lorsque l'unité n'est
pas précisée (Temp, CO2), nous le signalons explicitement plutôt que de l'inventer.""")

code("""correspondance.to_csv(os.path.join(RES, "correspondance_variables.csv"), index=False)
print("Table de correspondance sauvegardée dans results/correspondance_variables.csv")""")

# ==================================================================
# 3. AUDIT ET QUALITÉ
# ==================================================================
md("""## 3. Audit et qualité des données

### 3.1 Structure, types et aperçu

**Objectif** : vérifier les dimensions, les types effectifs après conversion, et afficher les premières
et dernières observations pour contrôler visuellement la cohérence du fichier.""")

code("""print("Dimensions du jeu de données :", df.shape)
print(f"Nombre d'observations : {len(df)} ; nombre de variables : {df.shape[1]} "
      f"(14 explicatives + 1 cible)")
print("\\nTypes des colonnes :")
print(df.dtypes.to_string())
df.head(3)""")

md("""**Objectif de la cellule suivante** : afficher les dernières lignes du tableau pour contrôler
la cohérence de la fin de fichier.""")

code("""# Dernières observations (contrôle de fin de fichier)
df.tail(3)""")

md("""### 3.2 Valeurs manquantes, doublons, colonnes constantes

**Objectif** : recenser précisément les valeurs manquantes (par colonne), les doublons exacts, les
doublons portant uniquement sur les variables explicatives X (mêmes mesures), et les colonnes
constantes. Ces contrôles conditionnent les décisions de préparation (section 5).""")

code("""manquants = df.isna().sum()
print("Valeurs manquantes par colonne :")
print(manquants.to_string())
print(f"\\nTotal de valeurs manquantes : {int(manquants.sum())} "
      f"({100 * manquants.sum() / df.size:.3f} % des cellules)")

dup_exact = int(df.duplicated().sum())
dup_X = int(df[features].duplicated().sum())
print(f"\\nDoublons exacts (toutes colonnes)     : {dup_exact}")
print(f"Doublons sur X uniquement (mêmes mesures) : {dup_X}")

# X identiques mais cibles différentes = incohérences d'étiquetage potentielles
grp = df[df[features].duplicated(keep=False)]
n_conflits = 0
if len(grp) > 0:
    n_conflits = int((grp.groupby(features, dropna=False)["Water_Quality"].nunique() > 1).sum())
print(f"Groupes de mesures X identiques avec cibles DIFFÉRENTES : {n_conflits}")

constantes = [c for c in df.columns if df[c].nunique() == 1]
print(f"Colonnes constantes : {constantes if constantes else 'aucune'}")""")

md("""**Résultat d'audit** : le jeu de données est **complet** (0 valeur manquante), **sans doublon**
(0 doublon exact, 0 doublon sur X, aucune mesure X identique étiquetée différemment) et **sans colonne
constante**. Aucun traitement d'imputation ne sera donc nécessaire — nous le documentons comme une
décision (et non comme un oubli). Ce jeu est remarquablement propre, ce qui est cohérent avec une
génération synthétique contrôlée plutôt qu'avec des mesures terrain brutes.

### 3.3 Statistiques descriptives complètes

**Objectif** : produire pour chaque variable numérique les statistiques demandées par le cahier des
charges (moyenne, écart-type, médiane, minimum, maximum, quartiles Q1 et Q3) et l'asymétrie.""")

code("""desc = df.describe().T
desc["mediane"] = df.median(numeric_only=True)
desc["Q1"] = df.quantile(0.25)
desc["Q3"] = df.quantile(0.75)
desc["asymetrie"] = df.skew(numeric_only=True)
stats_table = desc[["mean", "std", "mediane", "min", "max", "Q1", "Q3", "asymetrie"]].round(3)
stats_table.columns = ["moyenne", "ecart_type", "mediane", "min", "max", "Q1", "Q3", "asymetrie"]
stats_table.to_csv(os.path.join(RES, "statistiques_descriptives.csv"))
stats_table""")

md("""**Lectures claires** :
- les plages s'étendent largement au-delà des valeurs usuelles d'un bassin d'élevage (température
  jusqu'à 84,25 ; pH de 0,004 à 14,851) ;
- plusieurs variables sont fortement asymétriques à droite (Ammoniac : asymétrie = 5,60 ; H2S = 3,23 ;
  Température = 2,54 ; DBO = 2,21) ;
- certaines bornes maximales frôlent des seuils « ronds » (Ammoniac < 1,0 ; Nitrite < 5,0 ; Phosphore
  < 5,0 ; H2S < 0,1 ; CO2 < 15 ; DBO < 15), signature typique d'une **génération par plages encadrées**,
  cohérente avec l'origine synthétique documentée de la source ;
- la cible `Water_Quality` prend bien les modalités {0, 1, 2} annoncées.

### 3.4 Valeurs atypiques selon IQR et plausibilité physique

**Objectif** : quantifier les points hors bornes de Tukey (Q1 - 1,5×IQR ; Q3 + 1,5×IQR) par variable,
puis croiser ce critère **statistique** avec un critère de **plausibilité physique et biologique**
(pH hors de l'échelle, températures létales, concentrations négatives…). Aucune observation n'est
supprimée à ce stade : la baseline doit travailler sur les données telles quelles (décision documentée).""")

code("""iqr_table = []
for c in features:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
    iqr_table.append({"variable": c, "borne_inferieure": round(lo, 3), "borne_superieure": round(hi, 3),
                      "n_outliers": n_out, "part_outliers_pct": round(100 * n_out / len(df), 2)})
iqr_df = pd.DataFrame(iqr_table)
iqr_df.to_csv(os.path.join(RES, "outliers_iqr.csv"), index=False)
iqr_df""")

md("""**Objectif de la cellule suivante** : recenser les valeurs **physiquement impossibles ou
biologiquement létales** (critère distinct de l'IQR purement statistique).""")

code("""# Contrôles de plausibilité physique (connaissances générales vérifiables, cf. rapport)
controles = {
    "pH hors de l'échelle [0 ; 14] (impossibilité chimique)": int(((df["pH"] < 0) | (df["pH"] > 14)).sum()),
    "pH en dehors de [3 ; 10] (jamais observé durablement en bassin)": int(((df["pH"] < 3) | (df["pH"] > 10)).sum()),
    "Température > 45 °C (létale pour la quasi-totalité des espèces élevées)": int((df["Temp"] > 45).sum()),
    "Température < 5 °C (stress majeur pour la plupart des élevages chauds)": int((df["Temp"] < 5).sum()),
    "Oxygène dissous < 1 mg/L (hypoxie sévère)": int((df["DO_mgL"] < 1).sum()),
    "Oxygène dissous > 15 mg/L (sursaturation extrême)": int((df["DO_mgL"] > 15).sum()),
    "Concentrations négatives (toutes variables)": int((df[features] < 0).any(axis=1).sum()),
    "Ammoniac > 1 mg/L": int((df["Ammonia_mgL"] > 1).sum()),
    "H2S > 0,1 mg/L": int((df["H2S_mgL"] > 0.1).sum()),
}
for k, v in controles.items():
    print(f"  {k:62s}: {v}")""")

md("""**Interprétation de l'audit des anomalies** (distinction exigée par le protocole) :
- **Valeurs statistiquement extrêmes** : chaque variable compte entre 0 % et 4,5 % de points hors
  bornes IQR. Ce sont majoritairement des valeurs **cohérentes avec la logique de génération** de la
  source (plages « de stress » étendues), et non des erreurs de saisie : les effectifs sont trop
  réguliers et les bornes trop nettes pour des fautes de frappe.
- **Valeurs physiquement impossibles ou biologiquement létales** : 16 observations ont un pH > 14
  (impossibilité chimique pratique en bassin) et 100 observations dépassent 45 °C (léthal pour
  quasiment tout poisson d'élevage ; certaines atteignent 84,25 °C). Nous les qualifions
  d'**artefacts de génération synthétique** : la description officielle du jeu de données confirme
  qu'il a été construit à partir de plages seuils, y compris des plages de stress.
- **Valeurs inhabituelles mais plausibles** : oxygène dissous très bas (0,134 mg/L) ou turbidités
  élevées peuvent exister transitoirement dans un bassin réel ; elles sont conservées.

**Décision** : conformément au protocole, **aucune observation n'est supprimée automatiquement** dans
la baseline. L'effet de deux stratégies de traitement des extrêmes (winsorisation ; suppression des
pH impossibles dans le train seul) est testé **comme expériences V2** en section 9, et comparé
honnêtement à la baseline.""")

code("""# Granularité des valeurs (indices supplémentaires d'une génération encadrée)
granularite = pd.DataFrame({
    "variable": features,
    "n_valeurs_uniques": [df[c].nunique() for c in features],
    "valeur_la_plus_frequente": [f"{df[c].value_counts().index[0]:.3g} ({df[c].value_counts().iloc[0]} fois)"
                                  for c in features],
})
granularite""")

md("""Deux variables sont fortement discrétisées : **H2S** (263 valeurs uniques seulement ; la valeur
0,019 mg/L revient 423 fois et 0,020 mg/L 378 fois) et **Ammoniac** (369 valeurs uniques). Pour la
classe 0, H2S est quasi constant autour de 0,02 mg/L. Ces répétitions massives sont des artefacts de
la génération et devront être gardées à l'esprit lors de l'interprétation des importances (section 12).""")

# ==================================================================
# 4. ANALYSE EXPLORATOIRE
# ==================================================================
md("""## 4. Analyse exploratoire des données (EDA)

### 4.1 Distribution de la cible `Water Quality`

**Objectif** : compter les effectifs et les parts de chaque classe (0, 1, 2), vérifier l'équilibre,
et produire la **figure 3** (répartition des classes). Conformément aux règles d'intégrité, les
modalités 0/1/2 ne sont jamais renommées automatiquement : la correspondance documentée par la
source (0 = excellente, 1 = bonne, 2 = mauvaise) est citée mais reste distincte de ce que les
données démontrent seules.""")

code("""counts = df["Water_Quality"].value_counts().sort_index()
pcts = 100 * counts / len(df)
dist_table = pd.DataFrame({"classe": counts.index, "effectif": counts.values,
                            "part_pct": pcts.round(2).values})
print(dist_table.to_string(index=False))
print("Valeurs uniques de la cible :", sorted(df["Water_Quality"].unique()))

fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar([f"Classe {k}" for k in counts.index], counts.values,
              color=["#2a9d8f", "#e9c46a", "#d1495b"], edgecolor="black", linewidth=0.8)
for b, n, p in zip(bars, counts.values, pcts.values):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 15,
            f"n = {n}\\n({p:.2f} %)", ha="center", va="bottom", fontsize=10)
ax.set_xlabel("Classe de qualité de l'eau (Water Quality)")
ax.set_ylabel("Effectif (observations)")
ax.set_title("Répartition des 4300 observations selon la classe de qualité de l'eau")
ax.set_ylim(0, max(counts.values) * 1.22)
fig.savefig(os.path.join(FIG, "03_distribution_classes.png"))
plt.show()""")

md("""**Résultat** : classes 0 et 1 — 1 400 observations chacune (32,56 %) ; classe 2 — 1 500
observations (34,88 %). Le rapport entre la classe majoritaire et la classe minoritaire est de
1,07 : le jeu de données est **quasi parfaitement équilibré**, ce qui est cohérent avec la
description officielle de la source (1 400 excellentes / 1 400 bonnes / 1 500 mauvaises). Un
déséquilibre significatif ne sera donc pas observé ici ; nous verrons en section 9 pourquoi il
n'en reste pas moins indispensable de surveiller les métriques par classe.""")

md("""### 4.2 Boîtes à moustaches et valeurs atypiques (figure 1)

**Objectif** : visualiser chaque variable par une boîte à moustaches avec bornes de Tukey, pour
localiser les queues de distribution et les points atypiques.""")

code("""fig, axes = plt.subplots(4, 4, figsize=(16, 13))
for i, c in enumerate(features):
    ax = axes[i // 4][i % 4]
    ax.boxplot(df[c].dropna(), patch_artist=True, widths=0.55,
               boxprops=dict(facecolor="#8ecae6", edgecolor="black"),
               medianprops=dict(color="#d62828", linewidth=1.6),
               flierprops=dict(marker="o", markersize=3, markerfacecolor="#d1495b",
                               markeredgecolor="none", alpha=0.6))
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr_ = q3 - q1
    n_out = int(((df[c] < q1 - 1.5 * iqr_) | (df[c] > q3 + 1.5 * iqr_)).sum())
    ax.set_title(f"{c}\\n{100 * n_out / len(df):.2f} % de points hors bornes IQR", fontsize=9)
    ax.set_ylabel("Valeur")
for j in range(len(features), 16):
    axes[j // 4][j % 4].axis("off")
fig.suptitle("Boîtes à moustaches des 14 variables explicatives et valeurs atypiques (bornes IQR, k=1,5)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(FIG, "01_boxplots_outliers.png"))
plt.show()""")

md("""### 4.3 Histogrammes et densités (figure 2)

**Objectif** : étudier la forme des distributions (asymétrie, multimodalité, queues épaisses) à l'aide
d'histogrammes, de courbes de densité, et du positionnement moyenne/médiane.""")

code("""fig, axes = plt.subplots(4, 4, figsize=(16, 13))
for i, c in enumerate(features):
    ax = axes[i // 4][i % 4]
    ax.hist(df[c], bins=40, density=True, color="#8ecae6", edgecolor="black", linewidth=0.3, alpha=0.8)
    df[c].plot.kde(ax=ax, color="#d62828", linewidth=1.5)
    ax.axvline(df[c].mean(), color="#1d3557", linestyle="--", linewidth=1.2,
               label=f"moyenne = {df[c].mean():.2f}")
    ax.axvline(df[c].median(), color="#457b9d", linestyle=":", linewidth=1.4,
               label=f"médiane = {df[c].median():.2f}")
    ax.set_title(f"{c}\\nasymétrie = {df[c].skew():.2f}", fontsize=9)
    ax.set_xlabel("Valeur")
    ax.set_ylabel("Densité")
    if i == 0:
        ax.legend(fontsize=8)
for j in range(len(features), 16):
    axes[j // 4][j % 4].axis("off")
fig.suptitle("Histogrammes et estimations de densité des 14 variables explicatives (n = 4300)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(FIG, "02_distributions_histogrammes.png"))
plt.show()""")

md("""**Lecture des formes** : Ammoniac, H2S, DBO et Température sont unimodales et fortement
asymétriques à droite ; Turbidity, Nitrite et Phosphore présentent des allures bimodales ou aplaties ;
Plankton et CO2 sont proches d'une loi normale. Ces formes justifient le choix des méthodes
d'association non paramétriques (section 4.6) plutôt que de supposer la normalité.""")

md("""### 4.4 Statistiques de deux variables numériques emblématiques (question 5 du cahier)

**Objectif** : présenter le tableau statistique détaillé demandé pour **deux** variables choisies —
l'**oxygène dissous** (DO, mg/L) et la **température** (unité non précisée dans le fichier ; °C
présumés d'après la source). Ce choix se porte sur les deux paramètres les plus classiquement
surveillés en aquaculture.""")

code("""deux_vars = ["DO_mgL", "Temp"]
q5 = pd.DataFrame(index=["Moyenne", "Écart-type", "Médiane", "Minimum et maximum",
                         "Quartile Q1", "Quartile Q3"])
q5["DO (mg/L)"] = [f"{df['DO_mgL'].mean():.3f}", f"{df['DO_mgL'].std():.3f}",
                   f"{df['DO_mgL'].median():.3f}",
                   f"{df['DO_mgL'].min():.3f} à {df['DO_mgL'].max():.3f}",
                   f"{df['DO_mgL'].quantile(0.25):.3f}", f"{df['DO_mgL'].quantile(0.75):.3f}"]
q5["Température (°C présumés)"] = [f"{df['Temp'].mean():.3f}", f"{df['Temp'].std():.3f}",
                                   f"{df['Temp'].median():.3f}",
                                   f"{df['Temp'].min():.3f} à {df['Temp'].max():.3f}",
                                   f"{df['Temp'].quantile(0.25):.3f}", f"{df['Temp'].quantile(0.75):.3f}"]
q5""")

md("""**Interprétation métier (question 5)** :
- **Oxygène dissous** : moyenne = 5,300 mg/L, écart-type = 1,833 mg/L, médiane = 5,001 mg/L. La
  moyenne masque une forte hétérogénéité (min 0,134 ; max 14,970) : l'écart-type (± 1,83) traduit
  des situations très diverses, d'une hypoxie sévère à une sursaturation. En aquaculture, l'oxygène
  dissous est le paramètre vital par excellence : en dessous d'environ 3 mg/L, la plupart des poissons
  d'élevage entrent en stress respiratoire aigu [2, 3]. La moyenne légèrement supérieure à la médiane
  signale une asymétrie à droite.
- **Température** : moyenne = 25,696 (°C présumés), écart-type = 9,670 — très large pour un bassin
  d'élevage réel. Le minimum (0,19) et le maximum (84,25) sortent de tout intervalle de survie des
  espèces courantes : c'est un artefact de génération à garder en tête ; la **moyenne** de 25,7 °C
  correspond toutefois à la zone thermique typique de nombreux élevages chauds (tilapia, carpe) [2].
- L'écart-type élevé de ces deux variables reflète la construction du jeu (plages « de stress »
  volontairement étendues) : c'est précisément ce qui rend la classe 2 identifiable.""")

md("""### 4.5 Corrélations (figure 4)

**Objectif** : construire la carte thermique annotée des corrélations de Pearson entre toutes les
variables numériques, compléter par Spearman (robuste aux relations monotones non linéaires) et
identifier les relations les plus fortes, y compris avec la cible (ordinale — interprétation
limitée).""")

code("""corr_p = df.corr(method="pearson")
corr_s = df.corr(method="spearman")
corr_p.to_csv(os.path.join(RES, "correlations_pearson.csv"))
corr_s.to_csv(os.path.join(RES, "correlations_spearman.csv"))

fig, ax = plt.subplots(figsize=(13.5, 11))
mask = np.triu(np.ones_like(corr_p, dtype=bool), k=1)
sns.heatmap(corr_p, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, square=True, linewidths=0.5,
            cbar_kws={"label": "Coefficient de corrélation de Pearson", "shrink": 0.8},
            annot_kws={"size": 8}, ax=ax)
ax.set_title("Carte thermique des corrélations de Pearson entre les variables numériques\\n"
             "(triangle inférieur ; la cible Water_Quality est ordinale : interprétation limitée)", fontsize=12)
fig.savefig(os.path.join(FIG, "04_correlation_heatmap.png"))
plt.show()""")

md("""**Objectif de la cellule suivante** : classer les paires de variables par corrélation absolue
et examiner séparément les liaisons avec la cible (Pearson et Spearman).""")

code("""pairs = []
cols = corr_p.columns
for i in range(len(cols)):
    for j in range(i):
        pairs.append((cols[i], cols[j], corr_p.iloc[i, j], corr_s.iloc[i, j]))
pairs_df = pd.DataFrame(pairs, columns=["var1", "var2", "pearson", "spearman"])
pairs_df["abs_p"] = pairs_df["pearson"].abs()
pairs_entre_features = pairs_df[(pairs_df.var1 != "Water_Quality") & (pairs_df.var2 != "Water_Quality")]
print("=== 8 corrélations les plus fortes ENTRE variables explicatives ===")
print(pairs_entre_features.sort_values("abs_p", ascending=False).head(8).round(3).to_string(index=False))
print("\\n=== Corrélations avec la cible (Pearson / Spearman) ===")
avec_cible = pairs_df[(pairs_df.var1 == "Water_Quality") | (pairs_df.var2 == "Water_Quality")]
print(avec_cible.reindex(avec_cible["pearson"].abs().sort_values(ascending=False).index)
      .head(14).round(3).to_string(index=False))

# Facteur d'inflation de la variance (VIF) — contrôle de la multicolinéarité
from numpy.linalg import inv as _inv
_vif = np.diag(_inv(np.corrcoef(df[features].values, rowvar=False)))
print("\\n=== VIF par variable (multicolinéarité ; inquiétude usuelle au-delà de 5) ===")
for c, v in sorted(zip(features, _vif), key=lambda kv: -kv[1]):
    print(f"  {c:18s} VIF = {v:.2f}")""")

md("""**Analyse des corrélations** :
- Les liaisons **entre variables explicatives restent modérées** : la plus forte est
  Nitrite–DBO (Pearson +0,47 ; Spearman +0,58), suivie de DO–Turbidité (−0,35), Ammoniac–DBO (+0,34),
  Nitrite–Ammoniac (+0,32) et Nitrite–DO (+0,31). Cet amas de liaisons entre indicateurs de charge
  organique et d'azote est chimiquement cohérent. La multicolinéarité reste **limitée** : le VIF
  maximum calculé est de 1,48 (DBO), très loin du seuil usuel d'inquiétude (> 5) — les coefficients
  des modèles linéaires ne seront pas gravement déstabilisés, et les arbres y sont peu sensibles.
- Les corrélations **avec la cible** sont modérées pour les six variables fortes (DBO +0,41 ;
  Nitrite +0,39 ; Alcalinité +0,36 ; DO +0,31 ; Turbidité −0,27 ; Ammoniac +0,27) et quasi nulles pour
  les huit autres (|r| ≤ 0,17). Cas emblématique : **H2S**, variable la plus utilisée par le Random
  Forest (importance d'impureté n° 1), n'a qu'une corrélation de Pearson de +0,03 (et même −0,23 en
  Spearman) avec la cible : sa relation avec la classe est **non monotone**, faite de plages, et
  échappe donc entièrement à une corrélation linéaire.
- Ces corrélations, bien réelles, restent toutefois **insuffisantes pour séparer linéairement les
  classes** : la régression logistique plafonne à 0,81 d'accuracy alors que les modèles par seuils
  atteignent 0,99 — la frontière de décision est structurée par intervalles et interactions, pas par
  un simple gradient monotone.""")

md("""### 4.6 Comparaison des distributions par classe (figure 5) et association variable-cible

**Objectif** : (1) comparer visuellement la distribution de chaque variable selon la classe ;
(2) quantifier l'association entre chaque variable et la cible par deux mesures complémentaires
justifiées : le test non paramétrique de **Kruskal-Wallis** (les distributions étant non normales et
hétéroscédastiques, ce test de comparaison de distributions par rangs est plus approprié qu'une
ANOVA classique) et l'**information mutuelle** (capte toute dépendance, y compris non monotone).""")

code("""fig, axes = plt.subplots(4, 4, figsize=(17, 13.5))
for i, c in enumerate(features):
    ax = axes[i // 4][i % 4]
    data_by_class = [df.loc[df.Water_Quality == k, c] for k in [0, 1, 2]]
    bp = ax.boxplot(data_by_class, patch_artist=True, widths=0.6, tick_labels=["0", "1", "2"],
                    boxprops=dict(edgecolor="black"),
                    medianprops=dict(color="black", linewidth=1.5),
                    flierprops=dict(marker="o", markersize=2.5, alpha=0.5))
    for patch, col in zip(bp["boxes"], ["#2a9d8f", "#e9c46a", "#d1495b"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    med = [np.median(g) for g in data_by_class]
    ax.set_title(f"{c}\\nmédianes par classe : {med[0]:.2f} / {med[1]:.2f} / {med[2]:.2f}", fontsize=9)
    ax.set_xlabel("Classe")
    ax.set_ylabel("Valeur")
for j in range(len(features), 16):
    axes[j // 4][j % 4].axis("off")
fig.suptitle("Distribution des 14 variables selon la classe de qualité de l'eau (0, 1, 2)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(FIG, "05_boxplots_par_classe.png"))
plt.show()""")

md("""**Objectif de la cellule suivante** : quantifier l'association entre chaque variable et la
cible à l'aide de deux mesures complémentaires — test de Kruskal-Wallis (comparaison de
distributions par rangs, adapté aux distributions non normales et hétéroscédastiques observées)
et information mutuelle (capte toute dépendance, y compris non monotone).""")

code("""from scipy import stats
from sklearn.feature_selection import mutual_info_classif

kw_results = []
for c in features:
    grp = [df.loc[df.Water_Quality == k, c].values for k in [0, 1, 2]]
    H, p = stats.kruskal(*grp)
    eps2 = (H - 3 + 1) / (len(df) - 3)   # epsilon carré approché (taille d'effet)
    kw_results.append({"variable": c, "H_KW": H, "p_value": p, "epsilon2": eps2})
kw_df = pd.DataFrame(kw_results)
kw_df["mutual_info_nats"] = mutual_info_classif(df[features], df["Water_Quality"],
                                                discrete_features=False, random_state=42)
kw_df = kw_df.sort_values("H_KW", ascending=False).round(4)
kw_df.to_csv(os.path.join(RES, "association_variables_cible.csv"), index=False)
kw_df""")

md("""**Résultat remarquable — un signal à deux composantes** :
- Six variables montrent une **différence de localisation très forte** entre classes (Kruskal-Wallis
  H ≈ 1 930 à 1 970, p < 1e-4, epsilon² ≈ 0,45) : **DBO, Ammoniac, H2S, Oxygène dissous, Nitrite,
  Turbidité**. Pour ces variables, les médianes par classe diffèrent nettement (ex. Ammoniac :
  0,012 / 0,037 / 0,029 mg/L ; DBO : 1,50 / 4,05 / 2,59 mg/L).
- Les huit autres variables (Température, Dureté, Calcium, Plancton, Phosphore, CO2, pH, Alcalinité)
  ont un test de Kruskal-Wallis **non significatif ou faible** (Température : H = 0,67, p = 0,71)
  ALORS QUE leur information mutuelle est élevée (≈ 0,36 à 0,59 nats). L'explication est visible sur
  la figure 5 : pour ces variables, **c'est la largeur des distributions qui diffère** — la classe 0
  est concentrée sur un intervalle étroit, la classe 2 s'étale largement — et non la moyenne. Un test
  de localisation (Kruskal-Wallis) ne capte pas ce signal de **dispersion**, l'information mutuelle oui.
  C'est la signature attendue d'une génération par **plages de valeurs par classe** (plages
  « souhaitables » étroites contre plages « de stress » larges), telle que décrite par la source.

**Justification du choix des méthodes (question 7)** : les distributions étant asymétriques et
hétéroscédastiques (figure 2), une ANOVA classique serait mal spécifiée ; le test de Kruskal-Wallis
comparant les rangs est le choix robuste pour la composante de localisation, et l'information mutuelle
apporte la mesure de dépendance générale. Cette complémentarité est ici démontrée nécessaire.""")

md("""### 4.7 Profils moyens normalisés des classes (figure 6)

**Objectif** : représenter le « profil type » de chaque classe : moyennes par variable centrées-réduites
sur l'ensemble du jeu (score z), sous forme de courbes et de tableau.""")

code("""means_all = df[features].mean()
stds_all = df[features].std()
profils = df.groupby("Water_Quality")[features].mean()
profils_norm = (profils - means_all) / stds_all
profils.to_csv(os.path.join(RES, "profils_moyens_par_classe.csv"))

fig, axes = plt.subplots(1, 2, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
colors_cls = {0: "#2a9d8f", 1: "#e9c46a", 2: "#d1495b"}
ax = axes[0]
for k in sorted(profils_norm.index):
    ax.plot(range(len(features)), profils_norm.loc[k].values, marker="o",
            color=colors_cls[k], label=f"Classe {k}", linewidth=2)
ax.set_xticks(range(len(features)))
ax.set_xticklabels(features, rotation=45, ha="right")
ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
ax.set_ylabel("Moyenne de la classe (score z global)")
ax.set_ylim(-1.65, 1.45)
ax.set_title("Profils moyens des classes (variables centrées-réduites)")
ax2 = axes[1]
sns.heatmap(profils_norm, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            cbar_kws={"label": "Écart à la moyenne globale (z)"}, ax=ax2,
            annot_kws={"size": 8}, linewidths=0.6)
ax2.set_yticklabels([f"Classe {k}" for k in profils_norm.index], rotation=0)
ax2.set_ylabel("Classe de qualité de l'eau")
ax2.set_title("Tableau des moyennes centrées-réduites par classe")
ax2.set_xlabel("Variable")
fig.suptitle("Profils moyens des classes de qualité de l'eau (unités originales dans les tableaux du rapport)", fontsize=12)
_handles, _labels = ax.get_legend_handles_labels()
fig.legend(_handles, _labels, loc="lower center", bbox_to_anchor=(0.27, 0.005),
           ncol=3, title="Classe", frameon=True)
fig.tight_layout(rect=[0, 0.07, 1, 0.94])
fig.savefig(os.path.join(FIG, "06_profils_moyens_classes.png"))
plt.show()

profils.round(3)""")

md("""**Caractérisation des classes (observations, sans excéder les données)** :
- **Classe 0** : turbidité nettement au-dessus de la moyenne (+0,74 z, médiane 54,4 contre 30,2 pour
  la classe 2), DBO et ammoniac très bas (z = −0,71 et −0,29 ; ammoniac médian 0,012 mg/L contre
  0,029 pour la classe 2), oxygène dissous bas en moyenne (4,01 mg/L, z = −0,71) — profil « d'eau
  claire et peu chargée en matière organique » selon les six variables fortes. À noter : l'oxygène
  moyen de cette classe est *inférieur* à celui de la classe 1, ce qui contredit l'intuition « plus
  d'oxygène = meilleure qualité » ; nous le documentons comme une caractéristique de la construction
  du jeu, sans l'interpréter biologiquement.
- **Classe 1** : oxygène dissous élevé (+0,63 z), DBO et nitrite intermédiaires-élevés (z +0,39 et
  +0,41) — profil distinct, globalement le plus « oxygéné ».
- **Classe 2** : DBO et ammoniac modérément élevés (z +0,30 et +0,35), et surtout toutes les
  variables « faibles » (température, dureté, calcium, plancton, pH, CO2) très dispersées (écarts-type
  deux à trois fois supérieurs) — profil « de stress » étalé, conforme à la description de la source.""")

md("""### 4.8 Audit de la construction de la cible

**Objectif** : vérifier si la cible est directement reconstructible à partir des variables (indice de
« fuite de cible » ou de construction par seuils). Trois expériences : (1) pouvoir classant d'un
arbre entraîné sur une SEULE variable ; (2) arbres peu profonds sur les 14 variables ; (3)
extraction des règles d'un arbre de profondeur 3.""")

code("""from sklearn.tree import DecisionTreeClassifier, export_text

print("Pouvoir classant d'un arbre sur UNE SEULE variable (chance = 33,3 %) :")
print(f"{'variable':18s} {'stump prof=1':>14s} {'arbre prof=4':>14s}")
for c in features:
    X1 = df[[c]].values
    a1 = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X1, df.Water_Quality).score(X1, df.Water_Quality)
    a4 = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X1, df.Water_Quality).score(X1, df.Water_Quality)
    print(f"{c:18s} {a1:14.3f} {a4:14.3f}")

print("\\nArbres sur les 14 variables (ajustement sur l'ensemble du jeu) :")
for depth in [2, 3, 4, 5]:
    t = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(df[features], df.Water_Quality)
    print(f"  profondeur {depth}: accuracy = {t.score(df[features], df.Water_Quality):.4f}, "
          f"{t.get_n_leaves()} feuilles")

t3 = DecisionTreeClassifier(max_depth=3, random_state=42).fit(df[features], df.Water_Quality)
print("\\nRègles de l'arbre de profondeur 3 :")
print(export_text(t3, feature_names=features, decimals=2))""")

md("""**Conclusions de l'audit de cible** :
1. **Aucune variable ne détermine seule la classe** (meilleur arbre mono-variable : H2S, 82,5 % ;
   toutes les autres ≈ 70 %) et **aucune dérivation directe de la cible n'existe dans X** : il n'y a
   pas de fuite au sens strict (aucune colonne n'est un substitut mathématique de la cible, aucun
   doublon X ne porte deux étiquettes différentes).
2. Un arbre de profondeur 3 atteint déjà 89,3 % et un arbre de profondeur 5 atteint 92,2 % sur
   l'ensemble du jeu : la cible est **largement reconstruisable par des règles de seuils** sur
   Nitrite, H2S, DBO, Oxygène dissous, Turbidité et Ammoniac. C'est la confirmation empirique d'une
   **construction par seuils/plages** décrite par la source (WQI et plages acceptable/souhaitable/stress).
3. Conséquence méthodologique pour la suite : des performances très élevées sont attendues des modèles
   fondés sur des arbres ; elles devront être interprétées comme une **reconstruction de la règle de
   génération**, et non comme une preuve de validité biologique.""")

# ==================================================================
# 5. PRÉPARATION DES DONNÉES
# ==================================================================
md("""## 5. Préparation des données

### 5.1 Définition de X et de y, variables exclues

**Objectif** : définir les entrées et la sortie du problème, et justifier les exclusions éventuelles.

- **X** : les 14 variables physico-chimiques (toutes numériques, aucune valeur manquante).
- **y** : `Water_Quality` (0, 1, 2), laissée en encodage entier d'origine.
- **Variables exclues** : **aucune**. Il n'existe ni identifiant, ni date, ni localisation, ni variable
  dérivée de la cible dans le fichier ; l'audit de la section 4.8 n'a détecté aucune fuite. Retirer une
  variable ne serait justifié que par une démonstration expérimentale — la version V4 (section 9) teste
  précisément les sélections de variables et les rejette.""")

code("""X = df[features]
y = df["Water_Quality"]
print(f"X : {X.shape} — 14 variables explicatives numériques")
print(f"y : {y.shape} — cible Water_Quality ∈ {{{sorted(y.unique())}}}")""")

md("""### 5.2 Séparation entraînement/test (protocole imposé)

**Objectif** : appliquer exactement la séparation imposée par le cahier pédagogique —
`train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` — puis **vérifier la
représentation des classes** dans les deux ensembles. Le jeu de test (20 %) est ensuite **réservé** :
il ne participe à aucune décision d'optimisation et ne sert qu'aux évaluations prévues par le protocole.""")

code("""from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

rep = pd.DataFrame({
    "ensemble": ["Train", "Test"],
    "effectif": [len(X_train), len(X_test)],
    "classe_0": [int((y_train == 0).sum()), int((y_test == 0).sum())],
    "classe_1": [int((y_train == 1).sum()), int((y_test == 1).sum())],
    "classe_2": [int((y_train == 2).sum()), int((y_test == 2).sum())],
})
rep["part_classe_2_pct"] = (100 * rep["classe_2"] / rep["effectif"]).round(2)
rep.to_csv(os.path.join(RES, "representation_classes_split.csv"), index=False)
print(f"X_train : {X_train.shape}   X_test : {X_test.shape}")
print(f"y_train : {y_train.shape}   y_test : {y_test.shape}")
rep""")

md("""La stratification est **vérifiée** : le train (3 440 observations) contient 1 120 / 1 120 / 1 200
exemples des classes 0/1/2 et le test (860) en contient 280 / 280 / 300 — soit exactement 80 % des
effectifs de chaque classe dans le train. Les effectifs par classe (≥ 1 400) autorisent largement la
stratification, exigée par le cahier pédagogique.

### 5.3 Transformations et prévention des fuites

**Objectif** : définir le plan de transformation **par modèle**, sous forme de pipelines Scikit-learn.
Le principe directeur anti-fuite : **toute transformation apprise (ici, StandardScaler) est ajustée
uniquement sur les données d'entraînement** à l'intérieur du pipeline — jamais sur le jeu complet —
et appliquée en l'état aux données de test et de validation croisée.

| Modèle | Standardisation | Justification |
|---|---|---|
| KNN (k=5) | **Oui** (imposée par le cahier) | le calcul de distance est sensible aux échelles : sans standardisation, les variables de grande amplitude (Plankton, dureté, alcalinité) domineraient la distance |
| Régression logistique | **Oui** (imposée par le cahier) | la convergence de l'optimisation et l'interprétation des coefficients exige des échelles comparables |
| Arbre de décision | Non | les arbres partitionnent par seuils par variable : invariants aux transformations monotones des échelles |
| GaussianNB | Non | le modèle estime moyenne et variance par variable : un changement d'échelle change les paramètres mais pas les prédictions |
| Random Forest | Non | agrégation d'arbres : invariants aux échelles |""")

code("""from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

MODELES_BASELINE = {
    "KNN (k=5)": Pipeline([("scaler", StandardScaler()),
                           ("knn", KNeighborsClassifier(n_neighbors=5))]),
    "Régression logistique": Pipeline([("scaler", StandardScaler()),
                                       ("lr", LogisticRegression(max_iter=1000, random_state=42))]),
    "Arbre de décision (prof=5)": DecisionTreeClassifier(max_depth=5, random_state=42),
    "GaussianNB": GaussianNB(var_smoothing=1e-9),
    "Random Forest (100 arbres)": RandomForestClassifier(n_estimators=100, random_state=42),
}
for nom, modele in MODELES_BASELINE.items():
    print(f"{nom:32s}: {modele}")""")

md("""**Encodage** : aucune variable catégorielle ne figure dans X (les 14 colonnes sont numériques) ;
la cible est déjà encodée en entiers 0/1/2. Aucun encodage supplémentaire n'est nécessaire — ce point
répond explicitement à la question 10 du cahier technique (rôle de l'encodage) : il est documenté comme
non applicable ici plutôt que rempli par une opération artificielle. La standardisation (question 11)
ne s'applique qu'aux deux modèles à base de distance/gradient, comme l'exige le cahier pédagogique.""")
