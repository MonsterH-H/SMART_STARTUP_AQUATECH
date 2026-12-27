"""
EDA complète + figures 01 à 06 (français, 300 DPI) + analyses d'association.
Projet Smart Startup Aquatech - Groupe 5 - Partie I Classification.
"""
import pandas as pd
import numpy as np
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.tree import DecisionTreeClassifier, export_text

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
sns.set_theme(style="whitegrid", palette="colorblind")
plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "savefig.bbox": "tight",
    "axes.unicode_minus": False,
})

BASE = "/home/z/my-project/download/SMART_STARTUP_AQUATECH"
FIG = os.path.join(BASE, "figures")
RES = os.path.join(BASE, "results")
DATA = "/home/z/my-project/scripts/outputs/data_audit.csv"

LABEL_FR = {
    "Temp": "Température\n(°C, présumée)",
    "Turbidity_cm": "Turbidité (cm)",
    "DO_mgL": "Oxygène dissous\n(mg/L)",
    "BOD_mgL": "DBO5 (mg/L)",
    "CO2": "CO2 (mg/L, présumé)",
    "pH": "pH",
    "Alkalinity_mgL": "Alcalinité (mg/L)",
    "Hardness_mgL": "Dureté (mg/L)",
    "Calcium_mgL": "Calcium (mg/L)",
    "Ammonia_mgL": "Ammoniac (mg/L)",
    "Nitrite_mgL": "Nitrite (mg/L)",
    "Phosphorus_mgL": "Phosphore (mg/L)",
    "H2S_mgL": "H2S (mg/L)",
    "Plankton_noL": "Plancton (nb/L)",
    "Water_Quality": "Classe de qualité",
}

df = pd.read_csv(DATA)
features = [c for c in df.columns if c != "Water_Quality"]
y = df["Water_Quality"]
OUT = {}

# ==================================================================
# 1) Distribution des classes (figure 03)
# ==================================================================
counts = y.value_counts().sort_index()
pcts = 100 * counts / len(y)
print("=== Distribution des classes ===")
for k in counts.index:
    print(f"  Classe {k}: {counts[k]} obs. ({pcts[k]:.2f} %)")

fig, ax = plt.subplots(figsize=(7, 4.5))
bars = ax.bar([f"Classe {k}" for k in counts.index], counts.values,
              color=["#2a9d8f", "#e9c46a", "#d1495b"], edgecolor="black", linewidth=0.8)
for b, n, p in zip(bars, counts.values, pcts.values):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 15,
            f"n = {n}\n({p:.2f} %)", ha="center", va="bottom", fontsize=10)
ax.set_xlabel("Classe de qualité de l'eau (Water Quality)")
ax.set_ylabel("Effectif (observations)")
ax.set_title("Répartition des 4300 observations selon la classe de qualité de l'eau")
ax.set_ylim(0, max(counts.values) * 1.22)
fig.savefig(os.path.join(FIG, "03_distribution_classes.png"))
plt.close(fig)
print("Figure 03 enregistrée.")

# ==================================================================
# 2) Boxplots pour outliers (figure 01)
# ==================================================================
n = len(features)
ncols, nrows = 4, 4
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 13))
for i, c in enumerate(features):
    ax = axes[i // ncols][i % ncols]
    bp = ax.boxplot(df[c].dropna(), patch_artist=True, widths=0.55,
                    boxprops=dict(facecolor="#8ecae6", edgecolor="black"),
                    medianprops=dict(color="#d62828", linewidth=1.6),
                    flierprops=dict(marker="o", markersize=3, markerfacecolor="#d1495b",
                                    markeredgecolor="none", alpha=0.6))
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
    ax.set_title(f"{LABEL_FR[c]}\n{100*n_out/len(df):.2f} % de points hors bornes IQR", fontsize=9)
    ax.set_ylabel("Valeur")
for j in range(n, nrows * ncols):
    axes[j // ncols][j % ncols].axis("off")
fig.suptitle("Boîtes à moustaches des 14 variables explicatives et valeurs atypiques (bornes IQR, k=1,5)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(FIG, "01_boxplots_outliers.png"))
plt.close(fig)
print("Figure 01 enregistrée.")

# ==================================================================
# 3) Histogrammes + densités (figure 02)
# ==================================================================
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 13))
for i, c in enumerate(features):
    ax = axes[i // ncols][i % ncols]
    ax.hist(df[c], bins=40, density=True, color="#8ecae6", edgecolor="black", linewidth=0.3, alpha=0.8)
    df[c].plot.kde(ax=ax, color="#d62828", linewidth=1.5)
    ax.axvline(df[c].mean(), color="#1d3557", linestyle="--", linewidth=1.2, label=f"moyenne = {df[c].mean():.2f}")
    ax.axvline(df[c].median(), color="#457b9d", linestyle=":", linewidth=1.4, label=f"médiane = {df[c].median():.2f}")
    ax.set_title(f"{LABEL_FR[c]}\nasymétrie (skew) = {df[c].skew():.2f}", fontsize=9)
    ax.set_xlabel("Valeur")
    ax.set_ylabel("Densité")
    if i == 0:
        ax.legend(fontsize=8)
for j in range(n, nrows * ncols):
    axes[j // ncols][j % ncols].axis("off")
fig.suptitle("Histogrammes et estimations de densité des 14 variables explicatives (n = 4300)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(FIG, "02_distributions_histogrammes.png"))
plt.close(fig)
print("Figure 02 enregistrée.")

# ==================================================================
# 4) Carte thermique des corrélations (figure 04)
# ==================================================================
corr_p = df.corr(method="pearson")
corr_s = df.corr(method="spearman")

mask = np.triu(np.ones_like(corr_p, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(13.5, 11))
sns.heatmap(corr_p, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, square=True, linewidths=0.5,
            cbar_kws={"label": "Coefficient de corrélation de Pearson", "shrink": 0.8},
            annot_kws={"size": 8}, ax=ax)
ax.set_title("Carte thermique des corrélations de Pearson entre les variables numériques\n(triangle inférieur ; la cible Water_Quality est ordinale : interprétation limitée)", fontsize=12)
fig.savefig(os.path.join(FIG, "04_correlation_heatmap.png"))
plt.close(fig)
print("Figure 04 enregistrée.")

# Paires les plus corrélées
pairs = []
cols = corr_p.columns
for i in range(len(cols)):
    for j in range(i):
        pairs.append((cols[i], cols[j], corr_p.iloc[i, j], corr_s.iloc[i, j]))
pairs_df = pd.DataFrame(pairs, columns=["var1", "var2", "pearson", "spearman"]).reindex(
    pairs_df := pd.DataFrame(pairs, columns=["var1", "var2", "pearson", "spearman"]).abs().sort_values("pearson", ascending=False).index
) if False else pd.DataFrame(pairs, columns=["var1", "var2", "pearson", "spearman"])
pairs_df["abs_p"] = pairs_df["pearson"].abs()
pairs_df = pairs_df.sort_values("abs_p", ascending=False)
print("\n=== 12 corrélations les plus fortes (features) ===")
feat_pairs = pairs_df[(pairs_df.var1 != "Water_Quality") & (pairs_df.var2 != "Water_Quality")]
print(feat_pairs.head(12).to_string(index=False))
print("\n=== Corrélations avec la cible (Pearson / Spearman) ===")
target_corr = pairs_df[(pairs_df.var1 == "Water_Quality") | (pairs_df.var2 == "Water_Quality")]
print(target_corr.head(15).to_string(index=False))

# ==================================================================
# 5) Boxplots par classe (figure 05)
# ==================================================================
fig, axes = plt.subplots(nrows, ncols, figsize=(17, 13.5))
for i, c in enumerate(features):
    ax = axes[i // ncols][i % ncols]
    data_by_class = [df.loc[y == k, c] for k in sorted(y.unique())]
    bp = ax.boxplot(data_by_class, patch_artist=True, widths=0.6,
                    tick_labels=[f"{k}" for k in sorted(y.unique())],
                    boxprops=dict(edgecolor="black"),
                    medianprops=dict(color="black", linewidth=1.5),
                    flierprops=dict(marker="o", markersize=2.5, alpha=0.5))
    for patch, col in zip(bp["boxes"], ["#2a9d8f", "#e9c46a", "#d1495b"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    grp = [df.loc[df.Water_Quality == k, c] for k in sorted(df.Water_Quality.unique())]
    med = [np.median(g) for g in grp]
    ax.set_title(f"{LABEL_FR[c]}\nmédianes par classe : {med[0]:.2f} / {med[1]:.2f} / {med[2]:.2f}", fontsize=9)
    ax.set_xlabel("Classe")
    ax.set_ylabel("Valeur")
for j in range(n, nrows * ncols):
    axes[j // ncols][j % ncols].axis("off")
fig.suptitle("Distribution des 14 variables selon la classe de qualité de l'eau (0, 1, 2)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(FIG, "05_boxplots_par_classe.png"))
plt.close(fig)
print("Figure 05 enregistrée.")

# ==================================================================
# 6) Profils moyens normalisés (figure 06)
# ==================================================================
means_all = df[features].mean()
stds_all = df[features].std()
profils = df.groupby("Water_Quality")[features].mean()
profils_norm = (profils - means_all) / stds_all  # z-score basé sur l'ensemble du dataset

short = {c: c.replace("_mgL", "").replace("_noL", "").replace("_cm", "") for c in features}
fig, axes = plt.subplots(1, 2, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
colors_cls = {0: "#2a9d8f", 1: "#e9c46a", 2: "#d1495b"}
ax = axes[0]
for k in sorted(profils_norm.index):
    ax.plot(range(len(features)), profils_norm.loc[k].values, marker="o",
            color=colors_cls[k], label=f"Classe {k}", linewidth=2)
ax.set_xticks(range(len(features)))
ax.set_xticklabels([short[c] for c in features], rotation=45, ha="right")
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
fig.suptitle("Profils moyens des classes de qualité de l'eau (les unités originales sont rapportées dans les tableaux du rapport)", fontsize=12)
_handles, _labels = ax.get_legend_handles_labels()
fig.legend(_handles, _labels, loc="lower center", bbox_to_anchor=(0.27, 0.005),
           ncol=3, title="Classe", frameon=True)
fig.tight_layout(rect=[0, 0.07, 1, 0.94])
fig.savefig(os.path.join(FIG, "06_profils_moyens_classes.png"))
plt.close(fig)
print("Figure 06 enregistrée.")

# ==================================================================
# 7) Associations feature -> cible : Kruskal-Wallis + MI
# ==================================================================
kw_results = []
for c in features:
    grp = [df.loc[y == k, c].values for k in sorted(y.unique())]
    H, p = stats.kruskal(*grp)
    # eta-squared approx pour Kruskal-Wallis (epsilon carré)
    n_tot = len(df)
    eta2 = (H - len(grp) + 1) / (n_tot - len(grp))
    kw_results.append({"variable": c, "H_KW": H, "p_value": p, "epsilon2": eta2})
kw_df = pd.DataFrame(kw_results)
mi = mutual_info_classif(df[features], y, discrete_features=False, random_state=42)
kw_df["mutual_info"] = mi
kw_df = kw_df.sort_values("H_KW", ascending=False)
print("\n=== Association variable -> classe (Kruskal-Wallis + information mutuelle) ===")
print(kw_df.round(4).to_string(index=False))

# ==================================================================
# 8) Audit de construction de la cible : arbres peu profonds
# ==================================================================
print("\n=== Audit de construction de la cible (sur l'ensemble du dataset) ===")
for depth in [2, 3, 4, 5]:
    t = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(df[features], y)
    acc = t.score(df[features], y)
    print(f"  Arbre profondeur {depth}: accuracy = {acc:.4f}, feuilles = {t.get_n_leaves()}")

t3 = DecisionTreeClassifier(max_depth=3, random_state=42).fit(df[features], y)
rules = export_text(t3, feature_names=features, decimals=2)
print("\nRègles de l'arbre de profondeur 3 (extractible du dataset) :\n")
print(rules)

# Sauvegardes résultats
kw_df.to_csv(os.path.join(RES, "association_variables_cible.csv"), index=False)
profils.to_csv(os.path.join(RES, "profils_moyens_par_classe.csv"))
corr_p.to_csv(os.path.join(RES, "correlations_pearson.csv"))
corr_s.to_csv(os.path.join(RES, "correlations_spearman.csv"))
with open(os.path.join(RES, "eda_summary.json"), "w", encoding="utf-8") as f:
    json.dump({
        "class_counts": {str(k): int(v) for k, v in counts.items()},
        "class_pcts": {str(k): float(pcts[k]) for k in counts.index},
        "top_correlations": feat_pairs.head(12).to_dict("records"),
        "target_corr": target_corr.to_dict("records"),
        "association": kw_df.round(6).to_dict("records"),
    }, f, indent=2, ensure_ascii=False)
print("\nSauvegardes EDA effectuées dans results/.")
