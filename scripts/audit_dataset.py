"""
Audit complet du dataset Aquaculture Water Quality (Groupe 5).
- Reconstruction du XLSX (colonne unique -> 15 colonnes) et validation vs CSV
- Nettoyage des noms de colonnes (mapping conservé)
- Manquants, doublons, constantes, types
- Distribution des classes
- IQR outliers + plausibilité physique
- Sauvegarde du jeu audité
"""
import pandas as pd
import numpy as np
import json
import os

UPLOAD = "/home/z/my-project/upload"
OUT = "/home/z/my-project/scripts/outputs"
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------
# 1) Reconstruction du XLSX (1 colonne textuelle -> 15 colonnes)
# ------------------------------------------------------------------
import openpyxl
xlsx_path = os.path.join(UPLOAD, "CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).xlsx")
wb = openpyxl.load_workbook(xlsx_path, read_only=True)
ws = wb["in"]
rows = []
for r in ws.iter_rows(values_only=True):
    if r[0] is None:
        continue
    rows.append(r[0])
wb.close()

header = rows[0].split(",")
data_rows = [r.split(",") for r in rows[1:]]
df_xlsx = pd.DataFrame(data_rows, columns=header)
print("XLSX reconstruit :", df_xlsx.shape)

# ------------------------------------------------------------------
# 2) Lecture du CSV
# ------------------------------------------------------------------
csv_path = os.path.join(UPLOAD, "CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).csv")
df_csv = pd.read_csv(csv_path)
print("CSV             :", df_csv.shape)

# ------------------------------------------------------------------
# 3) Validation de la cohérence XLSX vs CSV
# ------------------------------------------------------------------
same_header = list(df_xlsx.columns) == list(df_csv.columns)
print("Mêmes en-têtes XLSX/CSV :", same_header)
df_xlsx_num = df_xlsx.apply(pd.to_numeric, errors="coerce")
diff = (df_xlsx_num.values != df_csv.values).sum()
print("Nombre de cellules différentes XLSX vs CSV :", int(diff))
print("Nombres de lignes identiques : ", len(df_xlsx) == len(df_csv))

# ------------------------------------------------------------------
# 4) Nettoyage des noms de colonnes
# ------------------------------------------------------------------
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
df = df_csv.rename(columns=rename_map).copy()
feature_cols = [c for c in df.columns if c != "Water_Quality"]
print("\nMapping des noms conservé dans results. Colonnes finales :")
for k, v in rename_map.items():
    print(f"  {k!r:30s} -> {v}")

# ------------------------------------------------------------------
# 5) Types, manquants, doublons, constantes
# ------------------------------------------------------------------
print("\nDimensions :", df.shape)
print("Types :\n", df.dtypes.to_string())
print("\nValeurs manquantes par colonne :\n", df.isna().sum().to_string())
print("Total manquants :", int(df.isna().sum().sum()))

dup_exact = df.duplicated().sum()
print("\nDoublons exacts (toutes colonnes) :", int(dup_exact))
dup_features = df[feature_cols].duplicated().sum()
print("Doublons sur X uniquement (mêmes mesures) :", int(dup_features))

# Doublons X avec cible différente (incohérences potentielles)
dup_mask = df[feature_cols].duplicated(keep=False)
df_dupall = df[dup_mask].sort_values(feature_cols)
conflict_groups = 0
conflict_rows = 0
if dup_mask.sum() > 0:
    grouped = df_dupall.groupby(feature_cols, dropna=False)["Water_Quality"].nunique()
    conflict_groups = int((grouped > 1).sum())
    conflict_rows = int(df_dupall.groupby(feature_cols, dropna=False).filter(lambda g: g["Water_Quality"].nunique() > 1).shape[0])
print("Groupes de mesures X identiques avec cibles DIFFÉRENTES :", conflict_groups, f"(lignes concernées: {conflict_rows})")

const_cols = [c for c in df.columns if df[c].nunique() == 1]
print("Colonnes constantes :", const_cols)

# ------------------------------------------------------------------
# 6) Distribution de la cible
# ------------------------------------------------------------------
print("\nDistribution de Water_Quality :")
dist = df["Water_Quality"].value_counts().sort_index()
for cls, n in dist.items():
    print(f"  classe {cls}: {n} ({100*n/len(df):.2f} %)")
print("Valeurs uniques de la cible :", sorted(df["Water_Quality"].unique()))

# ------------------------------------------------------------------
# 7) Statistiques descriptives
# ------------------------------------------------------------------
desc = df.describe().T
desc["skew"] = df.skew(numeric_only=True)
print("\nStatistiques descriptives :\n", desc.round(3).to_string())

# ------------------------------------------------------------------
# 8) IQR outliers
# ------------------------------------------------------------------
print("\nOutliers IQR (méthode Tukey, k=1.5) :")
iqr_summary = {}
for c in feature_cols:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
    iqr_summary[c] = {"Q1": q1, "Q3": q3, "borne_inf": lo, "borne_sup": hi, "n_outliers": n_out}
    print(f"  {c:16s} [{lo:10.3f}, {hi:10.3f}] -> {n_out:4d} outliers ({100*n_out/len(df):.2f} %)")

# ------------------------------------------------------------------
# 9) Plausibilité physique (connaissances générales, à distinguer des données)
# ------------------------------------------------------------------
print("\nContrôles de plausibilité physique :")
checks = {
    "pH hors [0,14]": ((df["pH"] < 0) | (df["pH"] > 14)).sum(),
    "pH hors [3,10] (eau naturelle)": ((df["pH"] < 3) | (df["pH"] > 10)).sum(),
    "Temp < 0 °C": (df["Temp"] < 0).sum(),
    "Temp > 45 °C": (df["Temp"] > 45).sum(),
    "DO < 0": (df["DO_mgL"] < 0).sum(),
    "DO > 20 mg/L": (df["DO_mgL"] > 20).sum(),
    "DO == 0": (df["DO_mgL"] == 0).sum(),
    "Concentrations négatives (toutes)": int((df[feature_cols] < 0).any(axis=1).sum()),
    "Ammonia > 10 mg/L": (df["Ammonia_mgL"] > 10).sum(),
    "H2S > 5 mg/L": (df["H2S_mgL"] > 5).sum(),
}
for k, v in checks.items():
    print(f"  {k:40s}: {v}")

print("\nValeurs min/max par variable :")
for c in feature_cols:
    print(f"  {c:16s} min={df[c].min():10.3f}  max={df[c].max():10.3f}")

# ------------------------------------------------------------------
# 10) Sauvegarde du jeu audité
# ------------------------------------------------------------------
df.to_csv(os.path.join(OUT, "data_audit.csv"), index=False)
meta = {
    "n_rows": int(df.shape[0]),
    "n_cols": int(df.shape[1]),
    "n_features": len(feature_cols),
    "rename_map": rename_map,
    "missing_total": int(df.isna().sum().sum()),
    "duplicates_exact": int(dup_exact),
    "duplicates_X_only": int(dup_features),
    "conflict_groups": conflict_groups,
    "class_distribution": {str(k): int(v) for k, v in dist.items()},
    "iqr_summary": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in iqr_summary.items()},
}
with open(os.path.join(OUT, "audit_meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print("\nSauvegardé :", os.path.join(OUT, "data_audit.csv"))
