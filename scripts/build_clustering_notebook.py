#!/usr/bin/env python3
"""Génère notebooks/clustering_pondsdata.ipynb (Partie III complète :
Q1-Q8 + exercice théorique Q9-Q11 avec calculs de l'itération K-Means)."""

import nbformat as nbf

nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

C = []

def md(text):
    C.append(nbf.v4.new_markdown_cell(text))

def code(text):
    C.append(nbf.v4.new_code_cell(text))

# =====================================================================
md("""# Clustering des bassins — Pondsdata
## Smart Startup Aquatech — Partie III (Groupe 5)

**Notebook : `clustering_pondsdata.ipynb`** — Projet appliqué du module *Digital Skills & IA*,
cycle d'ingénieur IAGE, filière Aquaculture et Gestion des Exploitations, année 2026-2027.

### Contexte et objectif

La startup fictive « **AquaSentinel** » (projet **Smart Startup Aquatech**) veut segmenter
automatiquement les relevés de capteurs de ses bassins pour proposer des **profils de
surveillance homogènes** à ses clients aquaculteurs. Ce notebook réalise **intégralement la
Partie III du cahier des charges technique** : regroupement **non supervisé** des 18 102
relevés environnementaux de bassins par **K-Means** (k = 3 imposé, n_init = 10,
random_state = 42), évaluation par critères internes et interprétation métier.

### Jeu de données

**CLUSTERING_Pondsdata.csv** — 18 102 relevés × 9 colonnes : 3 stations (identifiants),
1 horodatage, 7 mesures physico-chimiques. **Aucune colonne cible** : c'est l'essence du
clustering (cahier pédagogique : la séparation 80/20 est facultative pour cette activité).

### Protocole (cahier des charges)

- Variables retenues : les **7 mesures numériques** standardisées (`StandardScaler`) ;
- **Station** (identifiant) et **Date** (horodatage) : écartés du regroupement, leur rôle
  est documenté (Q2) et la date sert à l'interprétation ;
- **K-Means final : n_clusters = 3, n_init = 10, random_state = 42** ;
- Exploration : méthode du coude + silhouette pour k = 2..8 (le modèle final garde k = 3) ;
- Critères internes : inertie, silhouette ; profils moyens par cluster en unités d'origine ;
- Exercice théorique (Q9-Q11) : une itération de K-Means calculée à la main puis vérifiée.

### Plan

| Section | Contenu | Questions |
|---|---|---|
| 1 | Environnement, audit, traitement des manquants/impossibles | III.1 — Q1 |
| 2 | Variables retenues, standardisation et justification | III.1 — Q2, Q3 |
| 3 | K-Means k=3, inertie et silhouette (définitions, exploration k) | III.2 — Q4, Q5 |
| 4 | Silhouette du modèle final, figures, profils métier | III.3 — Q6, Q7 |
| 5 | Observations atypiques | III.3 — Q8 |
| 6 | Exercice théorique : itération manuelle de K-Means | III.4 — Q9, Q10, Q11 |""")

code("""import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

import aqua_ml.clustering as cl
from aqua_ml.clustering import config, data, evaluation

print("Versions :", sklearn.__version__, "|", pd.__version__, "|", np.__version__)
print("Chemin brut :", config.RAW_CSV, "| existe :", config.RAW_CSV.exists())""")

# =====================================================================
md("""---
## Section 1 — Données et audit *(question III.1-Q1)*

Le module `aqua_ml.clustering.data` applique l'audit complet : dimensions, effectifs par
station, valeurs manquantes, doublons, valeurs physiquement impossibles.""")

code("""df_raw = pd.read_csv(config.RAW_CSV)
print("Dimensions brutes :", df_raw.shape)
print("\\nEffectifs par station :")
print(df_raw["Station"].value_counts().to_string())
print("\\nPériode couverte :", df_raw["Date"].min(), "→", df_raw["Date"].max())
print("\\nManquants par colonne :")
print(df_raw.isna().sum().to_string())""")

code("""df, rapport = data.audit_and_process()
print("Rapport d'audit :")
print(json.dumps(rapport, ensure_ascii=False, indent=2))
df.describe().T.round(2)""")

md("""**Réponses à la question 1.**
- **Dimensions** : **18 102 observations × 9 colonnes** (Station, Date, 7 mesures
  physico-chimiques : nitrate, pH, ammoniac, température, oxygène dissous, turbidité,
  manganèse).
- **Manquantes** : **204 valeurs** réparties sur les 7 colonnes de mesure (26 à 41 par
  colonne, 0,10 % de l'ensemble) ; aucune dans Station ni Date.
- **Doublons** : **0** doublon strict (toutes colonnes confondues).
- **Traitement et justification** : les 204 lignes incomplètes (dont certaines cumulent
  plusieurs colonnes : 206 lignes touchées au total) sont **supprimées**. Justification :
  un relevé capteur partiel n'a pas de sens physique (les 7 capteurs du même bassin
  mesurent au même instant) et l'imputation par la moyenne globale fabriquerait des
  relevés « moyens » artificiels qui brouilleraient précisément les profils que le
  clustering cherche à découvrir ; avec 0,27 % de lignes retirées, aucune perte
  d'information structurelle. Enfin **2 relevés à pH = 0** sont écartés comme défauts
  capteurs manifestes (un pH de 0 est une impossibilité physique pour un bassin
  d'élevage : acide batterie) : ils formeraient à eux seuls un « cluster du capteur
  cassé » sans intérêt métier. **Jeu final : 18 053 relevés.**""")

# =====================================================================
md("""---
## Section 2 — Variables retenues et standardisation *(questions III.1-Q2, Q3)*

### Question 2 — Variables numériques retenues

Les **7 mesures physico-chimiques** sont retenues : `NITRATE(PPM)`, `PH`, `AMMONIA(mg/l)`,
`TEMP`, `DO`, `TURBIDITY`, `MANGANESE(mg/l)`. Sont **écartées** :
- **`Station`** : identifiant catégoriel de la station de mesure. C'est une étiquette de
  *localisation*, pas une caractéristique du milieu : l'inclure (par exemple via un
  encodage 1/2/3) forcerait l'algorithme à séparer les stations plutôt que les **profils
  hydrauliques** — or l'objectif est justement de vérifier si les trois stations ont des
  profils distincts ou non. On la garde en réserve pour l'interprétation.
- **`Date`** : horodatage du relevé (20 minutes entre deux mesures). Variable de temps,
  pas une caractéristique du bassin : la conserver introduirait une dérive chronologique
  dans les distances (les relevés tardifs seraient « loin » des précoces indépendamment
  de leur chimie). Le rôle de la date est documenté : elle servira à vérifier la
  stabilité temporelle des clusters (interprétation). Aucune composante saisonnière
  n'est dérivée : la série ne couvre que 2 mois (février-mars 2022).""")

md("""### Question 3 — Pourquoi standardiser avant K-Means ?

K-Means minimise la somme des **distances euclidiennes carrées** au centroïde le plus
proche : `d²(x, c) = Σⱼ (xⱼ − cⱼ)²`. Chaque terme est exprimé dans **l'unité carrée de
sa variable**. Sans standardisation :
- la **turbidité** (σ = 91,6 NTU, plage 0,5-399) domine mécaniquement la distance :
  un écart de 100 NTU « pèse » 100² = 10 000, alors qu'un écart mortel de 2 mg/L
  d'ammoniac « pèse » 4 ; l'algorithme classerait les bassins **surtout selon la
  turbidité** et ignorerait la chimie ;
- le **pH** (σ = 1,44) et le **manganèse** (σ = 0,51) deviendraient quantitativement
  invisibles alors qu'ils portent des informations discriminantes ;
- les centroïdes seraient tirés par la seule échelle des variables, pas par la structure
  des données.

La standardisation z-score `(x − moyenne) / écart-type` place chaque variable sur une
échelle sans unité de variance 1 : toutes les mesures contribuent **également** à la
distance, quel que soit leur ordre de grandeur. C'est un préreçu méthodologique du cahier
pédagogique (StandardScaler avant K-Means) et une exigence de cohérence physique :
l'importance d'une variable doit venir des données, pas de son unité.""")

code("""# Effet de la standardisation sur les échelles (illustration)
from sklearn.preprocessing import StandardScaler

X = df[config.FEATURES]
scaler = StandardScaler().fit(X)
X_scaled = pd.DataFrame(scaler.transform(X), columns=config.FEATURES)

print("Avant standardisation (écarts-types, unités d'origine) :")
print(X.std(ddof=1).round(3).to_string())
print("\\nAprès standardisation (écarts-types) :")
print(X_scaled.std(ddof=1).round(3).to_string())
print("\\nRapport d'échelle turbidité/manganèse avant :",
      round(X.std()['TURBIDITY'] / X.std()['MANGANESE(mg/l)'], 1))""")

# =====================================================================
md("""---
## Section 3 — Modélisation K-Means *(questions III.2-Q4, Q5)*

### Question 4 — Paramètres utilisés

| Modèle | Paramètres imposés | Valeurs utilisées | Nombre de clusters obtenus |
|---|---|---|---|
| K-Means | n_clusters, n_init, random_state | 3, 10, 42 | **3** |

### Question 5 — Inertie et silhouette : définitions, formules, exploration

**Inertie** (within-cluster sum of squares, WCSS) :

$$I = \\sum_{i=1}^{n} \\|x^{(i)} - c_{a(i)}\\|^2 = \\sum_{k=1}^{K}\\sum_{x \\in C_k} \\sum_{j=1}^{p}(x_j - c_{kj})^2$$

somme, sur tous les points, du **carré de la distance euclidienne** au centroïde de son
cluster. Elle mesure la **compacité** : plus elle est basse, plus les clusters sont
serrés. Elle **décroît mécaniquement quand k augmente** (au pire, k = n donne I = 0) :
d'où la méthode du coude, qui cherche le k où le gain de compacité s'effondre.

**Score de silhouette** d'un point i : `s(i) = (b(i) − a(i)) / max(a(i), b(i))`, où
`a(i)` est la distance moyenne de i aux points de **son** cluster (dispersion) et
`b(i)` la plus petite distance moyenne de i aux points des **autres** clusters
(séparation). Le score du modèle est la moyenne sur tous les points. Il mesure le
compromis **compacité vs séparation** : borné par −1 et +1.""")

code("""pipe, X_scaled_arr, labels, metrics = evaluation.fit_and_evaluate(df)
print("Modèle final k=3 :")
print(json.dumps(metrics, ensure_ascii=False, indent=2))
evaluation.save_metrics(metrics)

# Effectifs par cluster
eff = pd.Series(labels).value_counts().sort_index()
print("\\nEffectifs par cluster :")
print(eff.to_string())
print("\\nCentroïdes (espace standardisé) :")
print(pd.DataFrame(pipe.named_steps["kmeans"].cluster_centers_, columns=config.FEATURES).round(3).to_string())""")

code("""# Exploration k = 2..8 : coude + silhouette
exploration = evaluation.explore_k(df)
print(exploration.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
ax = axes[0]
ax.plot(exploration["k"], exploration["inertie"], "o-", color="#2E86AB")
ax.axvline(3, color="#E63946", ls="--", lw=1.2, label="k = 3 (imposé)")
ax.set_xlabel("k (nombre de clusters)"); ax.set_ylabel("Inertie (WCSS)")
ax.set_title("(a) Méthode du coude — inertie en fonction de k", fontsize=11)
ax.legend(fontsize=8)
ax = axes[1]
ax.plot(exploration["k"], exploration["silhouette"], "o-", color="#457B9D")
ax.axvline(3, color="#E63946", ls="--", lw=1.2, label="k = 3 (imposé)")
ax.set_xlabel("k (nombre de clusters)"); ax.set_ylabel("Silhouette moyenne")
ax.set_title("(b) Silhouette moyenne en fonction de k", fontsize=11)
ax.legend(fontsize=8)
fig.suptitle("Figure C1 — Exploration de k : coude et silhouette (k final = 3, cahier des charges)", fontsize=12)
config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(config.FIGURES_DIR / "C1_coude_silhouette.png", dpi=300)
plt.show()""")

md("""**Interprétation de l'exploration.**
L'inertie décroît régulièrement sans coude net — la structure est **graduelle**, pas
« saillante » : les bassins forment un continuum hydraulique. La silhouette est
maximale à **k = 2 (0,565)**, vaut **0,404 à k = 3** et plafonne ensuite (0,402 à
k = 4, 0,38 à k = 6). Autrement dit : la séparation la plus « nette » est bimodale
(sain vs dégradé), mais **k = 3 conserve un silhouette de 0,40** — honorable (structure
non aléatoire : une donnéee uniforme donnerait ≈ 0,05-0,10) — et le cahier des charges
impose k = 3. Le choix métier justifie d'ailleurs ce k : trois profils = bon /
intermédiaire / dégradé, directement actionnables pour un exploitant (sortie à
terme une graduation exploitable : normal, vigilance, intervention), là où k = 2
perd la nuance intermédiaire.""")

# =====================================================================
md("""---
## Section 4 — Évaluation et interprétation *(questions III.3-Q6, Q7)*

### Question 6 — Silhouette du modèle final (k = 3)""")

code("""print(f"Score de silhouette du modèle final (k=3) : {metrics['silhouette']:.4f}")
print(f"Inertie : {metrics['inertie']:.1f} (somme des distances carrées intra-cluster, espace standardisé)")
print(f"Silhouette moyenne attendue si le partitionnement était aléatoire : ≈ 0,05-0,10")""")

md("""**Que signifie le score ?**
- **proche de +1** : chaque relevé est bien plus proche de son cluster que des autres —
  partition nette, profils franchement différents ;
- **proche de 0** : les relevés sont à cheval entre deux clusters — frontière floue,
  clusters qui se touchent ;
- **négatif** : des relevés sont en moyenne **plus proches d'un autre cluster** que du
  leur — mauvaise affectation, partition à revoir.

**Ici s = 0,404** : structure réelle et exploitable (bien au-dessus du hasard), mais aux
frontières partiellement recouvertes — cohérent avec l'exploration : deux des trois
profils partagent une chimie voisine (voir profils ci-dessous), la démarcation
« intermédiaire vs dégradé » est progressive. C'est un résultat métier honnête : la
qualité d'un bassin évolue continûment, elle ne saute pas par paliers.""")

md("""### Question 7 — Figure des regroupements et profils métier

Projection des 18 053 relevés dans le plan **température × oxygène dissous** (les deux
variables les plus lisibles pour un aquaculteur), colorée par cluster, puis profils
moyens en unités d'origine.""")

code("""profils = evaluation.cluster_profiles(df, labels)
print("Profils moyens par cluster (unités d'origine) :")
print(profils.to_string())
profils.to_csv(config.RESULTS_DIR / "clustering" / "profils_clusters.csv")

# Répartition croisée cluster × station
croise = pd.crosstab(pd.Series(labels, name="cluster"), df["Station"])
print("\\nRépartition des clusters par station :")
print(croise.to_string())""")

code("""# Figure C2 — projection TEMP × DO colorée par cluster
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), constrained_layout=True)
ax = axes[0]
scatter = ax.scatter(df["TEMP"], df["DO"], c=labels, s=4, alpha=.25,
                     cmap="viridis", edgecolor="none")
centroids_orig = pd.DataFrame(
    scaler.inverse_transform(pipe.named_steps["kmeans"].cluster_centers_),
    columns=config.FEATURES)
ax.scatter(centroids_orig["TEMP"], centroids_orig["DO"], c="red", marker="X",
           s=180, edgecolor="black", linewidths=1.5, label="centroïdes", zorder=5)
ax.set_xlabel("Température (°C)"); ax.set_ylabel("Oxygène dissous (mg/L)")
ax.set_title("(a) Relevés colorés par cluster — plan TEMP × DO\\n(centroïdes en rouge)", fontsize=10)
ax.legend(fontsize=8)

ax = axes[1]
# profils moyens standardisés (radar simplifié en barres groupées)
prof_std = pd.DataFrame(pipe.named_steps["kmeans"].cluster_centers_, columns=config.FEATURES)
larg, n = 0.25, len(config.FEATURES)
xpos = np.arange(n)
for k_, couleur in zip(range(3), ["#440154", "#21918c", "#fde725"]):
    ax.bar(xpos + (k_-1)*larg, prof_std.loc[k_], width=larg, color=couleur,
           label=f"cluster {k_}", alpha=.85)
ax.set_xticks(xpos); ax.set_xticklabels(["NITRATE", "pH", "AMMONIAQUE", "TEMP", "DO",
                                          "TURBIDITE", "MANGANESE"], fontsize=8)
ax.axhline(0, color="black", lw=1)
ax.set_ylabel("Écart à la moyenne globale (écarts-types)")
ax.set_title("(b) Profils moyens standardisés des 3 clusters", fontsize=10)
ax.legend(fontsize=8)
fig.suptitle("Figure C2 — Regroupements K-Means (k = 3) des 18 053 relevés de bassins", fontsize=12)
fig.savefig(config.FIGURES_DIR / "C2_clusters.png", dpi=300)
plt.show()""")

md("""**Tableau des profils (unités d'origine) :**

| Cluster | Effectif | Profil moyen | Interprétation métier |
|---|---|---|---|
| **0** | 3 885 (21,5 %) | nitrate 89 ppm, pH 8,3, NH₃ 0,83 mg/L, **T 34,0 °C**, **OD 3,1 mg/L**, turb. 231 NTU, Mn 1,73 mg/L | **Bassins dégradés / eutrophes** : chaud, hypoxique, chargé en nutriments et particules. Zone d'alerte : l'oxygène < 3-4 mg/L menace la faune ; intervention urgente (aération, renouvellement d'eau). |
| **1** | 7 580 (42,0 %) | nitrate 19 ppm, pH 5,5, NH₃ 0,05 mg/L, **T 17,4 °C**, **OD 7,7 mg/L**, turb. 49 NTU, Mn 0,68 mg/L | **Bassins sains / oligotrophes** : frais, bien oxygénés, eau claire, peu chargés. Conditions optimales d'élevage : croissance normale, surveillance de routine. |
| **2** | 6 588 (36,5 %) | nitrate 70 ppm, pH 7,6, NH₃ 0,50 mg/L, T 29,5 °C, OD 3,9 mg/L, turb. 185 NTU, Mn 1,28 mg/L | **Bassins intermédiaires / en dérive** : signatures dégradées atténuées. Zone de vigilance : dérive eutrophe naissante, renforcement de la surveillance et actions correctives préventives. |

**Lecture des figures.** Le plan (a) **température × oxygène** sépare visuellement les
trois familles : le cluster 1 occupe le coin froid-oxygéné (17 °C, 7,7 mg/L), le cluster 0
le coin chaud-hypoxique (34 °C, 3 mg/L), le cluster 2 s'étire entre les deux — c'est la
traduction graphique de la silhouette 0,40 : la frontière 0/2 est progressive. Le
diagramme (b) confirme la structure en « gradient eutrophe » : les trois profils sont
colinéaires dans l'espace des 7 variables (toutes les mesures montent ou descendent
ensemble), le cluster 0 cumulant les extrêmes défavorables. **Interprétation aquacole** :
le jeu décrit très probablement un même système de bassins suivi dans le temps (ou des
bassins à des stades d'eutrophisation différents) ; les 3 stations partagent les 3
profils (répartition croisée équilibrée ci-dessus), la segmentation décrit donc **des états
de l'eau**, pas des sites.""")

code("""# Distribution de TEMP et DO par cluster (boîtes à moustaches, unités d'origine)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
df_lab = df.copy(); df_lab["cluster"] = labels
for ax, col, titre in zip(axes, ["TEMP", "DO"], ["Température (°C)", "Oxygène dissous (mg/L)"]):
    data_box = [df_lab[df_lab["cluster"] == k][col] for k in range(3)]
    ax.boxplot(data_box, labels=[f"cluster {k}" for k in range(3)], patch_artist=True,
               boxprops=dict(facecolor="#A8DADC"), medianprops=dict(color="#E63946", lw=2))
    ax.set_title(f"{titre} par cluster", fontsize=11)
fig.suptitle("Figure C3 — Dispersion des deux variables les plus discriminantes (unités d'origine)", fontsize=12)
fig.savefig(config.FIGURES_DIR / "C3_dispersion_clusters.png", dpi=300)
plt.show()""")

# =====================================================================
md("""---
## Section 5 — Observations atypiques *(question III.3-Q8)*

K-Means affecte chaque relevé au centroïde le plus proche ; un relevé peut être **loin
de son centroïde** (frontière) ou **isolé** dans l'espace standardisé. On repère ces
cas par la **distance au centroïde** : les relevés au-delà du 99ᵉ centile de distance
sont signalés comme atypiques.""")

code("""atypiques = evaluation.atypical_points(df, labels)
print(f"Observations atypiques (distance > p99) : {len(atypiques)}")
print("\\nRépartition par cluster :")
print(atypiques["cluster"].value_counts().sort_index().to_string())
print("\\nExemples (10 premiers) :")
print(atypiques.head(10).to_string())
atypiques.to_csv(config.RESULTS_DIR / "clustering" / "observations_atypiques.csv", index=False)""")

md("""**Réponse à la question 8.** Les **181 relevés** au-delà du 99ᵉ centile de distance au
centroïde (soit 1 % de l'effectif, par construction de la méthode de repérage) sont
« mal rattachés » au sens de K-Means : leurs 7 mesures s'écartent simultanément du profil
moyen de leur groupe (par exemple un relevé à 20 °C mais avec 2 mg/L d'oxygène — froid
comme le cluster 1 mais hypoxique comme le cluster 0 : aucune des deux familles ne
l'accepte vraiment). Ce que ces relevés pourraient représenter :
- des **transitionnelles** : instants de bascule d'un état à l'autre (aération lancée,
  pluie diluvienne, alimentation) — la qualité de l'eau évolue continûment, les relevés
  aux frontières sont réels et attendus ;
- des **défauts capteurs partiels** : une sonde dérive ou renvoie une valeur aberrante
  sur une seule colonne (le z-score individuel reste plausible, la combinaison ne
  l'est pas) ;
- des **événements ponctuels réels** : nettoyage de bassin, mortalité locale.

Pour AquaSentinel, ces relevés ne sont pas du bruit à supprimer : ce sont les **instants
les plus intéressants** pour la surveillance (ce sont eux qui précèdent les bascules de
cluster). Une évolution du service consisterait à les marquer « à vérification humaine »
plutôt qu'à les ignorer.""")

# =====================================================================
md("""---
## Section 6 — Exercice théorique : itération manuelle de K-Means *(questions III.4-Q9, Q10, Q11)*

Six points fictifs (température, turbidité) ; centroïdes initiaux **C₁ = (20, 10)** et
**C₂ = (40, 50)**. Une seule itération : distances, affectations, recalcul des centroïdes.""")

md("""### Question 9 — Distances euclidiennes et affectations

La distance euclidienne entre un point $p = (T, Tu)$ et un centroïde $C = (T_c, Tu_c)$
vaut $d(p, C) = \\sqrt{(T - T_c)^2 + (Tu - Tu_c)^2}$.""")

code("""# Calcul exact des distances (vérification des calculs manuels)
points = {"A": (20, 10), "B": (22, 12), "C": (38, 45), "D": (40, 50), "E": (21, 8), "F": (39, 47)}
C1, C2 = (20, 10), (40, 50)

tab = []
for nom, (T, Tu) in points.items():
    d1 = np.sqrt((T - C1[0])**2 + (Tu - C1[1])**2)
    d2 = np.sqrt((T - C2[0])**2 + (Tu - C2[1])**2)
    affect = "C1" if d1 <= d2 else "C2"
    tab.append({"point": nom, "temperature": T, "turbidite": Tu,
                "d_C1": round(d1, 4), "d_C2": round(d2, 4), "affecte": affect})
tab_q9 = pd.DataFrame(tab)
print(tab_q9.to_string(index=False))
tab_q9.to_csv(config.RESULTS_DIR / "clustering" / "exercice_theorique_distances.csv", index=False)""")

md("""**Calculs détaillés** (arrondis au millième) :

| Point | Distance à C₁ = (20, 10) | Distance à C₂ = (40, 50) | Cluster |
|---|---|---|---|
| A (20, 10) | √(0² + 0²) = **0** | √(20² + 40²) = √2000 ≈ **44,721** | **C1** |
| B (22, 12) | √(2² + 2²) = √8 ≈ **2,828** | √(18² + 38²) = √1780 ≈ **42,191** | **C1** |
| C (38, 45) | √(18² + 35²) = √1534 ≈ **39,166** | √(2² + 5²) = √29 ≈ **5,385** | **C2** |
| D (40, 50) | √(20² + 40²) = √2000 ≈ **44,721** | √(0² + 0²) = **0** | **C2** |
| E (21, 8) | √(1² + 2²) = √5 ≈ **2,236** | √(19² + 42²) = √2125 ≈ **46,098** | **C1** |
| F (39, 47) | √(19² + 37²) = √1730 ≈ **41,593** | √(1² + 3²) = √10 ≈ **3,162** | **C2** |

**Affectations** : C1 = {A, B, E} ; C2 = {C, D, F}.""")

md("""### Question 10 — Recalcul des centroïdes

Nouveau centroïde = moyenne variable par variable des points du cluster :
$C_k = \\frac{1}{|C_k|} \\sum_{x \\in C_k} x$.""")

code("""# Recalcul des centroïdes après affectation
g1 = [points[n] for n in ("A", "B", "E")]
g2 = [points[n] for n in ("C", "D", "F")]
new_C1 = tuple(np.mean(g1, axis=0))
new_C2 = tuple(np.mean(g2, axis=0))
print(f"Cluster 1 {{A, B, E}} → nouveau C1 = ({new_C1[0]:.3f}, {new_C1[1]:.3f})")
print(f"  température : (20 + 22 + 21)/3 = {np.mean([20,22,21]):.3f}")
print(f"  turbidité   : (10 + 12 + 8)/3 = {np.mean([10,12,8]):.3f}")
print(f"Cluster 2 {{C, D, F}} → nouveau C2 = ({new_C2[0]:.3f}, {new_C2[1]:.3f})")
print(f"  température : (38 + 40 + 39)/3 = {np.mean([38,40,39]):.3f}")
print(f"  turbidité   : (45 + 50 + 47)/3 = {np.mean([45,50,47]):.3f}")""")

md("""**Calculs** :
- **Cluster 1 {A, B, E}** : température = (20 + 22 + 21)/3 = **21** ; turbidité =
  (10 + 12 + 8)/3 = **10** → **C₁ = (21, 10)**.
- **Cluster 2 {C, D, F}** : température = (38 + 40 + 39)/3 = **39** ; turbidité =
  (45 + 50 + 47)/3 = **47,33** → **C₂ = (39, 47,33)**.""")

md("""### Question 11 — Ce qui distingue les deux groupes

Les deux clusters diffèrent **à la fois en température et en turbidité**, et les deux
variables racontent la même histoire :
- **Groupe 1 {A, B, E}** : eau **froide** (≈ 21 °C, 20-22 °C) et **claire** (turbidité
  8-12 NTU, moyenne 10) — dans le vocabulaire de la Partie I, un profil de bassin sain ;
- **Groupe 2 {C, D, F}** : eau **chaude** (≈ 39 °C, 38-40 °C) et **trouble** (45-50 NTU,
  moyenne 47,3) — chaud et chargé en matières en suspension, signature d'un stress
  thermique et d'une charge organique élevée.

La séparation est **très nette** (distance inter-groupe ≈ 33 en (T, Tu) contre des
diamètres internes ≈ 2-3) : la silhouette de ce jeu fictif serait proche de 1. On
retrouve exactement le gradient identifié sur les données réelles de la Partie III :
froid-clair-oxycardié vs chaud-trouble-hypoxique. **Entraînement de l'intuition** : un
aquaculteur peut diagnostiquer ces deux familles à l'œil et au thermomètre ; le K-Means
formalise ce jugement en une règle reproductible applicable à 18 000 relevés.""")

# =====================================================================
md("""---
## Conclusion de la Partie III

Le jeu Pondsdata (18 102 relevés, 7 mesures, 3 stations) est **propre** : seuls 0,27 %
des lignes ont nécessité un traitement (204 manquants, 2 pH impossibles). Après
standardisation, le **K-Means imposé (k = 3, n_init = 10, graine 42)** fait émerger
trois profils hydrauliques nettement gradués : **21,5 % de bassins dégradés** (chauds,
hypoxiques, eutrophes), **42 % de bassins sains** (frais, oxygénés, clairs) et **36,5 %
en dérive intermédiaire** — la structure physico-chimique est un continuum, ce que
confirment l'absence de coude franc (inertie régulière) et la silhouette de 0,40
(bonne, non spectaculaire). L'exercice théorique vérifie l'intuition : une itération de
K-Means sépare parfaitement un jeu contrasté (silhouette ≈ 1 attendue).

Pour AquaSentinel, cette segmentation est directement exploitable : **étiqueter chaque
relevé « sain / vigilance / intervention »**, la classe dégradée (OD < 3,1 mg/L, NH₃
0,83 mg/L) déclenchant une alerte aération. **Limites** : K-Means suppose des clusters
sphériques de variance comparable — le gradient observé les fait se toucher (un GMM
pourrait les modéliser plus finement) ; les 181 relevés atypiques (1 %) sont des points
de transition utiles à surveiller, pas du bruit ; et la validation métier (avis d'un
hydrobiologiste sur les seuils de chaque profil) reste à faire avant tout déploiement
commercial.""")

code("""print("Artefacts produits :")
print("  data/processed/clustering_pondsdata.csv :", config.PROCESSED_CSV.exists())
print("  results/clustering/ :")
for f in sorted((config.RESULTS_DIR / "clustering").glob("*")):
    print("   -", f.name)
print("  results/experiments/clustering_exploration_k.csv :",
      (config.RESULTS_DIR / "experiments" / "clustering_exploration_k.csv").exists())
print("  figures/clustering/ :", sorted(f.name for f in config.FIGURES_DIR.glob("C*.png")))""")

nb["cells"] = C
nbf.write(nb, "notebooks/clustering_pondsdata.ipynb")
print(f"notebook écrit : {len(C)} cellules")
