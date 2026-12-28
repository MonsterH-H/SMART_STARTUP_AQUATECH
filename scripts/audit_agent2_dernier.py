"""Contre-expertise Agent 2 — dernier lot de vérifications."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

ROOT = "/home/z/my-project/download/SMART_STARTUP_AQUATECH"

print("=" * 78)
print("U. LIGNE 2900 — d'où viennent 'Temp 26,0, DO 5,5' ?")
print("=" * 78)
df = pd.read_csv(f"{ROOT}/data/processed/dataset_nettoyé_audit.csv")
hits = df[(abs(df["Temp"] - 26.0) < 0.05) & (abs(df["DO_mgL"] - 5.5) < 0.05)]
print(f"lignes avec Temp≈26,0 ET DO≈5,5 : {len(hits)}")
for i in hits.index[:5]:
    print(f"  index {i}: Temp={df.loc[i,'Temp']}, DO={df.loc[i,'DO_mgL']}")
print("\nvoisins de l'index 2900 (2895..2905) :")
print(df.loc[2895:2905, ["Temp", "DO_mgL", "Water_Quality"]].to_string())

print()
print("=" * 78)
print("V. TURBIDITÉ (clustering) — plage réelle vs '0 à 500 unités'")
print("=" * 78)
cl = pd.read_csv(f"{ROOT}/data/processed/clustering_pondsdata.csv")
print(f"TURBIDITY: min={cl['TURBIDITY'].min()}, max={cl['TURBIDITY'].max()}")
print(f"TEMP: min={cl['TEMP'].min()}, max={cl['TEMP'].max()}")
print(f"DO: min={cl['DO'].min()}, max={cl['DO'].max()}")
print(f"pH: min={cl['PH'].min()}, max={cl['PH'].max()}")

print()
print("=" * 78)
print("W. RÉSIDUS RÉGRESSION — structure ?")
print("=" * 78)
r = pd.read_csv(f"{ROOT}/data/raw/REGRESSION_FishPrice.csv")
FEATURES = ["Weight.g", "Length.cm", "Width.cm", "Height.cm", "Cost.TL",
            "Age.years", "Quality Score", "Season Availability"]
X_tr, X_te, y_tr, y_te = train_test_split(r[FEATURES], r["Price.TL"],
                                          test_size=0.2, random_state=42)
m = LinearRegression().fit(X_tr, y_tr)
pred = m.predict(X_te)
resid = y_te.values - pred
print(f"corr(resid, pred) = {np.corrcoef(resid, pred)[0,1]:.3f}")
print(f"corr(|resid|, y_test) = {np.corrcoef(np.abs(resid), y_te.values)[0,1]:.3f}")
q = pd.qcut(y_te.values, 4, labels=["Q1", "Q2", "Q3", "Q4"])
dfr = pd.DataFrame({"y": y_te.values, "resid": resid, "quart": q})
print(dfr.groupby("quart", observed=True)["resid"].agg(["mean", "std", "count"]).round(2))
print("b signe : part de résidus > 0 =", round((resid > 0).mean(), 3))

print()
print("=" * 78)
print("X. API — rejet ou avertissement pour valeurs hors plage ?")
print("=" * 78)
schemas = open(f"{ROOT}/api/schemas.py", encoding="utf-8").read()
print("--- schemas.py (extraits validation) ---")
for line in schemas.splitlines():
    if any(k in line.lower() for k in ["ge=", "le=", "validator", "plage", "rejet", "range"]):
        print(" ", line.strip()[:110])
prep = open(f"{ROOT}/src/aqua_ml/classification/preprocessing.py", encoding="utf-8").read()
print("--- preprocessing.py : range_warnings ---")
import re
mm = re.search(r"def range_warnings.*?(?=\ndef |\Z)", prep, flags=re.S)
print(mm.group(0)[:1500] if mm else "fonction non trouvée")

print()
print("=" * 78)
print("Y. RÉPARTITION classes test (280/280/300) et liens 0,99")
print("=" * 78)
diag = json.load(open(f"{ROOT}/results/classification/diagnostics_summary.json"))
print(f"part des prédictions avec confiance >= 0,99 : {diag['part_confiance_099']:.4f}")
print(f"exactitude si confiance >= 0,99 : {diag['exactitude_si_confiance_099']}")
print(f"log_loss = {diag['log_loss']:.4f}, brier_ovr = {diag['brier_multiclass_ovr']:.4f}")

print()
print("=" * 78)
print("Z. Matrice de conformité — incohérences internes")
print("=" * 78)
mat = pd.read_csv(f"{ROOT}/rapport_final/matrice_conformite.csv", sep=",", encoding="utf-8-sig")
for i, row in mat.iterrows():
    s = str(row.get("Statut", ""))
    if "Conforme" not in s:
        print(f"ligne {i+2} : Statut = {s!r}")
bib = open(f"{ROOT}/references/bibliographie.md", encoding="utf-8").read()
print(f"entrées bibliographie.md = {len(re.findall(chr(94)+r'\[\d+\]', bib, flags=re.M))} (matrice dit 22)")
