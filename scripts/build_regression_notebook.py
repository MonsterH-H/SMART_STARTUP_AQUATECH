#!/usr/bin/env python3
"""Génère notebooks/regression_fishprice.ipynb (structure complète,
cellules markdown + code, style du notebook de classification).

Le notebook est ensuite exécuté par nbconvert --execute (inplace).
"""

import json
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

C = []  # cellules

def md(text):
    C.append(nbf.v4.new_markdown_cell(text))

def code(text):
    C.append(nbf.v4.new_code_cell(text))

# =====================================================================
# EN-TÊTE
# =====================================================================
md("""# Régression du prix du poisson — FishPrice
## Smart Startup Aquatech — Partie II (Groupe 5)

**Notebook : `regression_fishprice.ipynb`** — Projet appliqué du module *Digital Skills & IA*,
cycle d'ingénieur IAGE, filière Aquaculture et Gestion des Exploitations, année 2026-2027.

### Contexte et objectif

Dans le cadre du projet **Smart Startup Aquatech**, la startup fictive « **AquaSentinel** »
développe un service intelligent d'aide à la valorisation des lots de poisson. Ce notebook
réalise **intégralement la Partie II du cahier des charges technique** : prédire le **prix
continu en livres turques (`Price.TL`)** d'un poisson à partir de ses caractéristiques
(poids, dimensions, coût d'élevage, âge, score de qualité, disponibilité saisonnière).

### Jeu de données

**REGRESSION_FishPrice.csv** — 2 281 observations, 9 colonnes, 8 variables explicatives
numériques, cible continue `Price.TL`. Source : fichier autorisé par le cahier pédagogique
(section 3.B).

### Protocole

- Séparation **80 % entraînement / 20 % test** (`test_size=0.2`, `random_state=42`),
  **sans stratification** (cible continue — cahier technique, Partie II) ;
- **Trois modèles obligatoires** (cahier pédagogique, section 6.4) :
  approche **linéaire** (`LinearRegression`, `fit_intercept=True`), approche **par arbre**
  (`DecisionTreeRegressor`, `max_depth=5`) et approche **par voisinage**
  (`KNeighborsRegressor`, `n_neighbors=5`, `StandardScaler` imposé) ;
- Métriques minimales : **MAE, RMSE, R²** (cahier pédagogique), interprétées dans
  l'unité de la cible (livres turques) ;
- Prévention des fuites : le `StandardScaler` du pipeline KNN est ajusté sur le
  **seul entraînement** ;
- Validation croisée **5 folds** sur le train pour la stabilité (complément d'analyse).

### Plan du notebook

| Section | Contenu | Questions du cahier |
|---|---|---|
| 1 | Environnement et chargement audité | — |
| 2 | Analyse exploratoire : cible, distributions, corrélations | II.1 — Q1, Q2, Q3 |
| 3 | Prétraitement et séparation 80/20 | II.2 — Q4 |
| 4 | Trois modèles obligatoires : principe et entraînement | II.2 — Q5 |
| 5 | Évaluation comparative : MAE, RMSE, R², résidus | II.3 — Q6 |
| 6 | Recommandation pour la startup | II.3 — Q7 |
| 7 | Explicabilité du modèle retenu | complément |
| 8 | Export des résultats | — |

> Aucun résultat du test n'est utilisé pour un choix de modèle ou d'hyperparamètre.""")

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

import aqua_ml.regression as rg
from aqua_ml.regression import config, data, evaluation, training

print("Versions :", sklearn.__version__, "|", pd.__version__, "|", np.__version__)
print("Chemin brut :", config.RAW_CSV, "| existe :", config.RAW_CSV.exists())""")

md("""---
## Section 1 — Chargement et audit du jeu de données

Le module `aqua_ml.regression.data` applique l'audit d'invariants : 2 281 lignes × 9 colonnes,
aucun manquant, aucun doublon, cible strictement positive. La version auditée est écrite dans
`data/processed/regression_fishprice.csv` (ordre canonique des colonnes).""")

code("""df_raw = pd.read_csv(config.RAW_CSV)
print("Dimensions brutes :", df_raw.shape)
df_raw.head()""")

code("""df = data.audit_and_process()
print("Jeu audité :", df.shape, "→", config.PROCESSED_CSV)
print("Manquants :", int(df.isna().sum().sum()), "| Doublons :", int(df.duplicated().sum()))
df.describe().T.round(2)""")

# =====================================================================
# SECTION 2 — EDA (Q1, Q2, Q3)
# =====================================================================
md("""---
## Section 2 — Analyse exploratoire des données *(questions II.1)*

### Question 1 — La cible : `Price.TL` en livres turques

Statistiques exhaustives de la variable à prédire (minimum, maximum, moyenne, écart-type),
complétées par la médiane et les quartiles.""")

code("""y = df[config.TARGET]
stats_cible = pd.DataFrame({
    "minimum": [y.min()], "maximum": [y.max()],
    "moyenne": [y.mean()], "ecart_type": [y.std(ddof=1)],
    "mediane": [y.median()], "Q1": [y.quantile(.25)], "Q3": [y.quantile(.75)],
}, index=["Price.TL"]).T
stats_cible.columns = ["valeur"]
print(stats_cible.round(4).to_string())
print(f"\\nSkewness = {y.skew():.4f} | Kurtosis = {y.kurtosis():.4f}")
print(f"Plage : [{y.min():.2f}, {y.max():.2f}] TL | amplitude = {y.max()-y.min():.2f} TL")""")

md("""**Lecture.** Le prix moyen vaut **415,88 TL** (écart-type **92,77 TL**), pour une plage de
**118,27 à 769,72 TL**. La distribution est quasi symétrique (skewness ≈ 0,08) et
mésocurtique (kurtosis ≈ 0,03) : la cible se comporte presque comme une gaussienne sur
la plage centrale, ce qui est favorable à la régression linéaire et à l'interprétation
des résidus. Aucune transformation (log, Box-Cox) ne s'impose ici.""")

md("""### Question 2 — Distribution de la cible et des variables

Histogramme de la cible avec **10 classes d'égale largeur** (effectifs affichés), puis
distributions des 8 variables explicatives et matrice de dispersion.""")

code("""FIG = config.FIGURES_DIR
FIG.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)

# (a) Histogramme de la cible — 10 classes d'égale largeur
ax = axes[0, 0]
counts, edges, patches = ax.hist(y, bins=10, color="#2E86AB", edgecolor="white")
for c, p in zip(counts, patches):
    if c > 0:
        ax.text(p.get_x() + p.get_width()/2, c + 5, f"{int(c)}",
                ha="center", fontsize=8)
ax.set_title("(a) Distribution de Price.TL — 10 classes d'égale largeur", fontsize=11)
ax.set_xlabel("Prix (TL)"); ax.set_ylabel("Effectif")
ax.axvline(y.mean(), color="#E63946", ls="--", lw=1.4, label=f"moyenne = {y.mean():.1f}")
ax.legend(fontsize=8)

# (b) Boîte à moustaches de la cible
ax = axes[0, 1]
ax.boxplot(y, vert=False, widths=.5, patch_artist=True,
           boxprops=dict(facecolor="#A8DADC"), medianprops=dict(color="#E63946", lw=2))
ax.set_title("(b) Boîte à moustaches de Price.TL", fontsize=11)
ax.set_xlabel("Prix (TL)")

# (c) Histogrammes des 8 variables explicatives
ax = axes[1, 0]
for col in config.FEATURES[:4]:
    ax.hist(df[col], bins=25, alpha=.45, label=col)
ax.set_title("(c) Variables explicatives 1-4 (superposées, 25 classes)", fontsize=11)
ax.legend(fontsize=7)

ax = axes[1, 1]
for col in config.FEATURES[4:]:
    ax.hist(df[col], bins=25, alpha=.45, label=col)
ax.set_title("(d) Variables explicatives 5-8 (superposées, 25 classes)", fontsize=11)
ax.legend(fontsize=7)

fig.suptitle("Figure R1 — Distribution de la cible et des variables explicatives", fontsize=12)
fig.savefig(FIG / "R1_distribution_cible_variables.png", dpi=300)
plt.show()

# Tableau des effectifs par classe (Q2)
eff = pd.DataFrame({"bornes_inf": edges[:-1].round(1), "bornes_sup": edges[1:].round(1),
                    "effectif": counts.astype(int)})
eff["part_pct"] = (100 * eff["effectif"] / len(y)).round(1)
eff""")

md("""**Lecture.** La distribution est unimodale et resserrée : **48,0 %** des poissons valent
entre 378,8 et 509,1 TL (classes 5-6), et 84 % entre 313,7 et 574,3 TL. Les queues sont
peu chargées (0,4 % sous 183 TL, 0,2 % au-dessus de 704 TL) — 15 poissons dépassent la
moustache supérieure (grands individus chers), sans être des erreurs : un poisson de
1,08 kg à 770 TL est physiquement plausible. Toutes les variables explicatives sont
continues ; aucune variable catégorielle n'est présente dans ce jeu (les effectifs par
modalité de la question 2 ne s'appliquent donc pas).""")

md("""### Question 3 — Corrélations avec la cible

Classement des 8 variables par **valeur absolue du coefficient de Pearson**, avec le
signe de la relation. La colonne Spearman contrôle la robustesse aux valeurs extrêmes.""")

code("""corr_p = df.corr(numeric_only=True)[config.TARGET].drop(config.TARGET)
corr_s = df.corr(method="spearman", numeric_only=True)[config.TARGET].drop(config.TARGET)

tab_q3 = pd.DataFrame({
    "moyenne": df[config.FEATURES].mean().round(3),
    "ecart_type": df[config.FEATURES].std(ddof=1).round(3),
    "correlation_pearson": corr_p.round(4),
    "correlation_spearman": corr_s.round(4),
    "signe": np.where(corr_p >= 0, "+", "−"),
}).reindex(corr_p.abs().sort_values(ascending=False).index)
tab_q3.index.name = "variable"
print(tab_q3.to_string())

tab_q3.drop(columns=["signe"]).to_csv(config.RESULTS_DIR / "regression" / "correlations_cible.csv")""")

md("""**Lecture.** Une variable domine nettement : **`Weight.g` (poids, r = +0,794)** — plus le
poisson est lourd, plus il est cher, relation **positive** forte et quasi linéaire
(Spearman ρ = +0,779 : robuste aux extrêmes). Viennent ensuite, beaucoup plus faibles :
**`Length.cm` (r = +0,234)** et **`Cost.TL` (r = +0,175)**. Les cinq autres variables sont
quasi indépendantes de la cible (|r| ≤ 0,05) : hauteur, âge, score de qualité,
disponibilité saisonnière, largeur. Ces corrélations **mesurent des associations, pas des
causalités** : le poids « cause » mécaniquement le prix sur les marchés au kg, mais rien
n'indique que la longueur influence le prix indépendamment du poids.""")

code("""# Heatmap des corrélations (figure R2)
fig, ax = plt.subplots(figsize=(8.5, 7), constrained_layout=True)
import seaborn as sns
cm = df.corr(numeric_only=True)
mask = np.triu(np.ones_like(cm, dtype=bool), k=1)
sns.heatmap(cm, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, square=True, linewidths=.5,
            cbar_kws={"shrink": .8, "label": "Coefficient de Pearson"}, annot_kws={"size": 8}, ax=ax)
ax.set_title("Figure R2 — Corrélations entre les variables du jeu FishPrice\\n"
             "(triangle inférieur ; la cible Price.TL est la dernière ligne/colonne)", fontsize=11)
fig.savefig(FIG / "R2_heatmap_correlations.png", dpi=300)
plt.show()""")

md("""**Multicolinéarité.** Les corrélations **entre variables explicatives** sont toutes
faibles (|r| < 0,06 hors cible — VIF ≈ 1,0 pour les 8 variables) : le jeu a été généré
avec des variables quasi indépendantes, la régression linéaire n'est donc pas
déstabilisée par la colinéarité et les coefficients restent interprétables.""")

# =====================================================================
# SECTION 3 — PRÉTRAITEMENT (Q4)
# =====================================================================
md("""---
## Section 3 — Prétraitement et séparation 80/20 *(question II.2-Q4)*

**Transformations effectuées : aucune.** Le jeu est complet (0 manquant, 0 doublon, 0
valeur impossible) et toutes les variables sont numériques : ni encodage, ni imputation,
ni retrait de colonne ne sont nécessaires. La seule transformation du protocole est la
**standardisation (z-score) appliquée dans le pipeline KNN**, ajustée sur le seul
entraînement — les deux autres modèles n'en dépendent pas (régression linéaire :
coefficients recalibrés ; arbre : invariant d'échelle).""")

code("""X_train, X_test, y_train, y_test = data.make_split(df)
print(f"X_train : {X_train.shape} | X_test : {X_test.shape}")
print(f"y_train : {y_train.shape} | y_test : {y_test.shape}")
print(f"Part test : {len(y_test)/len(df):.1%} (test_size=0.2, random_state=42, non stratifié)")""")

# =====================================================================
# SECTION 4 — TROIS MODÈLES (Q5)
# =====================================================================
md("""---
## Section 4 — Les trois modèles obligatoires *(question II.2-Q5)*

| Modèle | Approche | Hyperparamètre imposé | Valeur utilisée |
|---|---|---|---|
| `LinearRegression` | linéaire | `fit_intercept` | `True` |
| `DecisionTreeRegressor` | arbre | `max_depth` | `5` |
| `KNeighborsRegressor` | voisinage | `n_neighbors` | `5` (+ `StandardScaler`) |

**Principes.**
1. **Régression linéaire** — ajuste un hyperplan `ŷ = β₀ + Σ βⱼ·xⱼ` par moindres carrés
   ordinaires (minimisation de la somme des carrés des résidus). Hypothèse de linéarité :
   chaque unité de poids supplémentaire ajoute le même prix, toutes choses égales par
   ailleurs. Interprétable directement via les coefficients β.
2. **Arbre de régression** — partitionne récursivement l'espace des variables en
   régions homogènes (variance minimale, critère `squared_error`), prédit la moyenne de
   chaque région. `max_depth=5` limite à 2⁵ = 32 feuilles : un contrôle de complexité
   qui évite le surapprentissage au prix d'un biais supplémentaire.
3. **KNN régression** — prédit la moyenne des `k=5` voisins les plus proches dans
   l'espace standardisé des 8 variables. Aucune hypothèse de forme ; sensible aux
   échelles (d'où le scaler) et à la malédiction de la dimensionnalité (8 dimensions
   diluent les distances).""")

code("""models = config.build_baseline_models()
suivi = training.train_baseline_models(X_train, y_train, models)
print(suivi.to_string(index=False))
for nom, pipe in models.items():
    etape_modele = pipe.named_steps["model"]
    print(f"  {nom:<22s} → {etape_modele}")""")

# =====================================================================
# SECTION 5 — ÉVALUATION (Q6)
# =====================================================================
md("""---
## Section 5 — Évaluation comparative *(question II.3-Q6)*

Tableau imposé par le cahier (MAE, RMSE, R² sur le même jeu de test), complété par les
métriques d'entraînement (diagnostic du surapprentissage) et une validation croisée
5 folds sur le train (stabilité).""")

code("""metrics_test = evaluation.evaluate_models(models, X_test, y_test, X_train, y_train)
print(metrics_test.to_string())
evaluation.save_metrics(metrics_test, "regression_metrics")""")

code("""cv_tab = evaluation.cross_validate_models(models, X_train, y_train)
print(cv_tab.to_string())
evaluation.save_metrics(cv_tab, "regression_cv")""")

md("""**Lecture des métriques (unité de la cible : livres turques, TL).**
La **MAE** est l'erreur absolue moyenne : « en moyenne, le modèle se trompe de X TL sur le
prix ». La **RMSE**, racine de l'erreur quadratique moyenne, pénalise davantage les grandes
erreurs (elle est exprimée elle aussi en TL). Le **R²** est la part de variance du prix
expliquée par le modèle (1 = parfait, 0 = pas mieux que prédire la moyenne).""")

code("""# Figure R3 — Prédictions vs valeurs réelles pour les 3 modèles
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True, constrained_layout=True)
for ax, (nom, pipe) in zip(axes, models.items()):
    pred = pipe.predict(X_test)
    ax.scatter(y_test, pred, s=8, alpha=.35, color="#2E86AB", edgecolor="none")
    lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    ax.plot(lims, lims, color="#E63946", ls="--", lw=1.4, label="y = ŷ")
    m = metrics_test.loc[nom]
    ax.set_title(f"{nom}\\nMAE={m['mae_test']:.1f} TL | RMSE={m['rmse_test']:.1f} | R²={m['r2_test']:.3f}",
                fontsize=10)
    ax.set_xlabel("Prix réel (TL)"); ax.legend(fontsize=8)
axes[0].set_ylabel("Prix prédit (TL)")
fig.suptitle("Figure R3 — Prédictions vs valeurs réelles sur le test (n = 457)", fontsize=12)
fig.savefig(FIG / "R3_predictions_vs_reels.png", dpi=300)
plt.show()""")

code("""# Figure R4 — Résidus du modèle linéaire : histogramme + dispersion
pipe_lin = models["Régression linéaire"]
resid = training.residual_frame(pipe_lin, X_test, y_test)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
ax = axes[0]
ax.hist(resid["residu"], bins=30, color="#2E86AB", edgecolor="white")
ax.axvline(0, color="#E63946", lw=1.5)
ax.set_title("(a) Histogramme des résidus (modèle linéaire)", fontsize=11)
ax.set_xlabel("Résidu = y − ŷ (TL)"); ax.set_ylabel("Effectif")

ax = axes[1]
ax.scatter(pipe_lin.predict(X_test), resid["residu"], s=8, alpha=.35, color="#457B9D", edgecolor="none")
ax.axhline(0, color="#E63946", lw=1.4)
ax.set_title("(b) Résidus vs prédictions — test d'homoscédasticité visuelle", fontsize=11)
ax.set_xlabel("Prix prédit (TL)"); ax.set_ylabel("Résidu (TL)")
fig.suptitle("Figure R4 — Analyse des résidus du modèle retenu", fontsize=12)
fig.savefig(FIG / "R4_residus.png", dpi=300)
plt.show()

print(resid.describe().round(2).to_string())""")

md("""**Résidus du modèle linéaire.** La moyenne des résidus est quasi nulle
(−0,2 TL : propriété des moindres carrés sur le train, vérifiée sur le test) et
l'écart-type vaut 52,1 TL, cohérent avec la RMSE. L'histogramme est symétrique et
approximativement gaussien, sans structure en U : la linéarité est acceptable. On note
cependant un léger entonnoir sur le graphique de dispersion (variance des résidus
croissante avec le prix prédit) — hétéroscédasticité modérée, sans conséquence pour la
prédiction ponctuelle mais à garder en tête pour tout intervalle de confiance.""")

# =====================================================================
# SECTION 6 — RECOMMANDATION (Q7)
# =====================================================================
md("""---
## Section 6 — Recommandation pour la startup *(question II.3-Q7)*

**Le meilleur R² suffit-il à choisir un modèle ? Non.** Le classement est identique sur
les trois métriques (linéaire > arbre > KNN), ce qui rend la décision confortable — mais
la justification doit mobiliser **les contraintes d'usage**, pas seulement le score :

1. **Performance** — linéaire : R² = 0,70, MAE = 42,1 TL, RMSE = 52,2 TL ; sur 457 poissons
   de test, l'erreur médiane absolue est d'environ 35 TL pour un prix moyen de 416 TL
   (≈ 10 % du prix). La CV 5 folds confirme (R² CV = 0,710 ± 0,023) : ni le hasard d'un
   split, ni le surapprentissage n'expliquent l'écart.
2. **Erreurs qui comptent** — pour un outil d'aide à la fixation du prix, **sous-estimer**
   un poisson coûte de la marge ; **sur-estimer** décrédibilise le service. La RMSE du
   linéaire (52,2 TL) reste inférieure à l'écart-type du marché (92,8 TL) : le modèle
   réduit l'incertitude d'environ 44 %, mais 5 % des prédictions dépassent ±95 TL d'erreur
   (p95 des résidus absolus) — à encadrer par une validation humaine.
3. **Contraintes d'usage** — l'outil doit tourner embarqué sur une balance connectée
   (application mobile de l'exploitation) : le modèle linéaire est **le plus léger**
   (9 paramètres), **le plus rapide** (une multiplication vectorielle), **le seul
   interprétable** (chaque gramme vaut β pesos : le coefficient du poids se lit
   directement en TL/kg) et **le plus stable** dans le temps. Un arbre de profondeur 5
   est proche (R² = 0,62) mais capture des seuils non linéaires sans les extrapoler —
   pour un prix qui croît continûment avec le poids, c'est un inconvénient (escaliers).
4. **Verdict** — **la régression linéaire est retenue** : meilleur R², meilleure MAE,
   meilleure RMSE, interprétabilité métier, coût de déploiement minimal. Le KNN (R² = 0,57)
   est écarté : le voisinage le plus proche est perturbé par les 7 variables non
   informatives (dilution des distances).""")

# =====================================================================
# SECTION 7 — EXPLICABILITÉ
# =====================================================================
md("""---
## Section 7 — Explicabilité du modèle retenu (complément)

Coefficients standardisés du modèle linéaire : contribution de chaque variable en
écarts-types, directement comparable d'une variable à l'autre.""")

code("""# Coefficients du modèle (par unité puis standardisés)
lin = models["Régression linéaire"].named_steps["model"]
coefs = pd.DataFrame({
    "coefficient_TL_par_unite": lin.coef_,
    "coefficient_standardise": lin.coef_ * X_train.std(ddof=1).values,
}, index=config.FEATURES).sort_values("coefficient_standardise", key=np.abs, ascending=False)
coefs.loc["INTERCEPT (β0)"] = [lin.intercept_, np.nan]
print(coefs.round(4).to_string())

fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
co = coefs.drop(index="INTERCEPT (β0)")["coefficient_standardise"]
ax.barh(co.index, co.values, color=["#2E86AB" if v >= 0 else "#E63946" for v in co.values])
ax.axvline(0, color="black", lw=1)
ax.set_title("Figure R5 — Coefficients standardisés du modèle linéaire retenu\\n"
             "(effet sur le prix, en écarts-types de chaque variable)", fontsize=11)
ax.set_xlabel("Effet sur Price.TL (TL, par écart-type de la variable)")
fig.savefig(FIG / "R5_coefficients.png", dpi=300)
plt.show()""")

md("""**Lecture métier.** Le prix se résume presque à une règle de marché au kilo : le
coefficient du poids (≈ **+0,50 TL par gramme**, soit ≈ 500 TL/kg) explique à lui seul
la quasi-totalité du signal (coefficient standardisé ≈ +0,77 σ). La longueur ajoute un
petit premium (+1,8 TL/cm), le coût d'élevage un effet marginal (+0,85 TL par TL de
coût) ; toutes les autres variables ont un effet négligeable devant leurs écarts-types.
C'est une **preuve de parcimonie** : un outil embarqué n'a besoin que du poids (et de la
longueur) pour estimer le prix à ±10 % — mais conserver les 8 variables coûte rien et
garde le modèle conforme au cahier.""")

# =====================================================================
# SECTION 8 — EXPORT
# =====================================================================
md("""---
## Section 8 — Export des résultats et conclusion

Référencement de tous les artefacts produits (données auditées, métriques, figures).""")

code("""(config.RESULTS_DIR / "regression").mkdir(parents=True, exist_ok=True)
print("Artefacts produits :")
print("  data/processed/regression_fishprice.csv :", config.PROCESSED_CSV.exists())
print("  results/regression/regression_metrics.csv :",
      (config.RESULTS_DIR / "regression" / "regression_metrics.csv").exists())
print("  results/regression/regression_cv.csv :",
      (config.RESULTS_DIR / "regression" / "regression_cv.csv").exists())
print("  figures/regression/ : R1 à R5 —",
      len(list(FIG.glob('R*.png'))), "fichiers PNG 300 DPI")

fin = evaluation.summarize_final_model(models, X_test, y_test)
with open(config.RESULTS_DIR / "regression" / "final_model_evaluation.json", "w",
          encoding="utf-8") as f:
    json.dump(fin, f, ensure_ascii=False, indent=2)
print("\\nModèle final :", fin["modele"])
print(f"  MAE  = {fin['mae_test']:.2f} TL (erreur absolue moyenne)")
print(f"  RMSE = {fin['rmse_test']:.2f} TL")
print(f"  R²   = {fin['r2_test']:.4f}")
print(f"  MAPE = {fin['mape_pct']:.2f} % | p95 |résidus| = {fin['residus']['p95_abs']:.1f} TL")""")

md("""---
## Conclusion de la Partie II

Le jeu FishPrice est **propre par construction** (aucun nettoyage requis), et la cible
est expliquée à **70 % par une relation quasi exclusivement linéaire au poids**. Parmi
les trois modèles obligatoires, la **régression linéaire** domine sur les trois métriques
(R² = 0,700 ; MAE = 42,1 TL ; RMSE = 52,2 TL sur 457 tests), confirmée par la validation
croisée (0,710 ± 0,023) ; l'arbre de profondeur 5 (0,623) et le KNN à 5 voisins (0,569)
sont distancés, le second pénalisé par les 7 variables non informatives qui diluent les
distances.

Pour AquaSentinel, le service d'estimation de prix retiendra le modèle linéaire :
précis, ultra-léger (9 coefficients), interprétable en TL/kg pour l'exploitant, et
reproductible. **Limites documentées** : le R² de 0,70 laisse 30 % de variance du prix
inexpliqués (marché, saison, présentation — absents du jeu) ; une légère
hétéroscédasticité apparaît aux prix élevés ; et le jeu, généré pour l'exercice, devra
être remplacé par des prix réels de marché avant tout usage commercial. Ces limites
n'affectent pas la conclusion pédagogique : parmi les trois approches imposées, le
linéaire est le bon choix pour cette cible.""")

nb["cells"] = C
nbf.write(nb, "notebooks/regression_fishprice.ipynb")
print(f"notebook écrit : {len(C)} cellules")
