#!/usr/bin/env python3
"""Audit profond des jeux REGRESSION_FishPrice et CLUSTERING_Pondsdata.
Produit toutes les statistiques nécessaires pour les rapports II et III."""

import pandas as pd
import numpy as np

pd.set_option("display.width", 200)

FP = "/home/z/my-project/upload/REGRESSION_FishPrice (2).csv"
PD_ = "/home/z/my-project/upload/CLUSTERING_Pondsdata (1).csv"

print("=" * 70)
print("PARTIE A — REGRESSION_FishPrice")
print("=" * 70)
df = pd.read_csv(FP)
print("Dimensions :", df.shape)
print("\nDtypes :\n", df.dtypes)
print("\nManquants :\n", df.isna().sum())
print("\nDoublons complets :", df.duplicated().sum())
print("\nDescribe :\n", df.describe().T.round(3))

# cible Price.TL : stats exactes
y = df["Price.TL"]
print("\nCIBLE Price.TL :")
print(f"  min={y.min():.4f} max={y.max():.4f} moy={y.mean():.4f} std={y.std(ddof=1):.4f}")
print(f"  médiane={y.median():.4f} skew={y.skew():.4f} kurtosis={y.kurtosis():.4f}")

# corrélations avec la cible
print("\nCorrélations Pearson avec Price.TL (triées par |r|) :")
corr = df.corr(numeric_only=True)["Price.TL"].drop("Price.TL")
for name, r in corr.reindex(corr.abs().sort_values(ascending=False).index).items():
    print(f"  {name:<20s} r={r:+.4f}  (|r|={abs(r):.4f})")
print("\nCorrélations Spearman :")
corr_s = df.corr(method="spearman", numeric_only=True)["Price.TL"].drop("Price.TL")
for name, r in corr_s.reindex(corr_s.abs().sort_values(ascending=False).index).items():
    print(f"  {name:<20s} rho={r:+.4f}")

# histogramme de la cible : classes d'amplitude fixe
print("\nHistogramme Price.TL (10 classes d'égale largeur) :")
counts, edges = np.histogram(y, bins=10)
for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
    print(f"  [{lo:8.1f}, {hi:8.1f}) : {c:5d}  ({100*c/len(y):.1f} %)")

# corrélations entre variables explicatives (multicolinéarité)
print("\nCorrélations fortes entre variables explicatives (|r| > 0.5) :")
X = df.drop(columns=["Price.TL"])
cm = X.corr(numeric_only=True)
pairs = []
for i in cm.columns:
    for j in cm.columns:
        if i < j and abs(cm.loc[i, j]) > 0.5:
            pairs.append((i, j, cm.loc[i, j]))
for i, j, r in sorted(pairs, key=lambda t: -abs(t[2])):
    print(f"  {i} ↔ {j} : r={r:+.3f}")

# valeurs atypiques / impossibles
print("\nValeurs remarquables :")
for col in df.columns:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
    print(f"  {col:<20s} hors-moustaches(1.5×IQR) : {n_out:4d} | négatifs : {int((df[col] < 0).sum())} | nuls : {int((df[col] == 0).sum())}")

print("\nVIF rapide (multicolinéarité) :")
try:
    from sklearn.linear_model import LinearRegression
    for col in X.columns:
        others = [c for c in X.columns if c != col]
        r2 = LinearRegression().fit(X[others], X[col]).score(X[others], X[col])
        vif = 1 / (1 - r2) if r2 < 1 else float("inf")
        print(f"  {col:<20s} VIF = {vif:8.2f}")
except Exception as e:
    print("  (VIF indisponible :", e, ")")

print()
print("=" * 70)
print("PARTIE B — CLUSTERING_Pondsdata")
print("=" * 70)
df2 = pd.read_csv(PD_)
print("Dimensions :", df2.shape)
print("\nDtypes :\n", df2.dtypes)
print("\nManquants :\n", df2.isna().sum())
print("\nDoublons complets :", df2.duplicated().sum())
print("\nStations :", df2["Station"].unique(), "-> effectifs :\n", df2["Station"].value_counts())
print("\nDate : plage =", df2["Date"].min(), "→", df2["Date"].max())
print("Format date (3 exemples) :", df2["Date"].head(3).tolist())
print("\nDescribe (numériques) :\n", df2.describe().T.round(3))

num_cols = ["NITRATE(PPM)", "PH", "AMMONIA(mg/l)", "TEMP", "DO", "TURBIDITY", "MANGANESE(mg/l)"]
print("\nValeurs remarquables par variable numérique :")
for col in num_cols:
    q1, q3 = df2[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((df2[col] < q1 - 1.5 * iqr) | (df2[col] > q3 + 1.5 * iqr)).sum())
    print(f"  {col:<18s} min={df2[col].min():8.2f} max={df2[col].max():8.2f} "
          f"moy={df2[col].mean():7.3f} std={df2[col].std(ddof=1):7.3f} | hors-moust. : {n_out}")

# corrélation entre variables (redondance pour KMeans)
print("\nCorrélations entre variables numériques (|r| > 0.4) :")
cm2 = df2[num_cols].corr()
seen = set()
for i in num_cols:
    for j in num_cols:
        if i < j and abs(cm2.loc[i, j]) > 0.4:
            print(f"  {i} ↔ {j} : r={cm2.loc[i, j]:+.3f}")

# AMMONIA souvent 0 ?
print("\nAMMONIA : zeros =", int((df2["AMMONIA(mg/l)"] == 0).sum()),
      f"({100*(df2['AMMONIA(mg/l)'] == 0).mean():.1f} %)")
print("TURBIDITY : zeros =", int((df2["TURBIDITY"] == 0).sum()))
print("NITRATE : zeros =", int((df2["NITRATE(PPM)"] == 0).sum()))
