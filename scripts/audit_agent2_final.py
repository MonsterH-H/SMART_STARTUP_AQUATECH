"""Contre-expertise Agent 2 — vérifications finales (ligne 2900, XLSX, figure 3,
encodage régression, intercepte, endpoints API)."""
import json
import numpy as np
import pandas as pd

ROOT = "/home/z/my-project/download/SMART_STARTUP_AQUATECH"

print("=" * 78)
print("O. LIGNE 2900 — valeurs réelles et prédiction du modèle production")
print("=" * 78)
df = pd.read_csv(f"{ROOT}/data/processed/dataset_nettoyé_audit.csv")
for idx in (2899, 2900, 2901):
    r = df.iloc[idx]
    print(f"iloc[{idx}]: Temp={r['Temp']:.2f} DO={r['DO_mgL']:.2f} "
          f"BOD={r['BOD_mgL']:.2f} pH={r['pH']:.2f} WQ={r['Water_Quality']}")
# le modèle joblib
import joblib
model = joblib.load(f"{ROOT}/models/production/random_forest_final.joblib")
print(f"type artefact: {type(model).__name__}; steps: "
      f"{getattr(model, 'steps', 'aucun (modèle brut)')}")
X = df.iloc[[2900]].drop(columns=["Water_Quality"])
proba = model.predict_proba(X)[0]
pred = model.predict(X)[0]
print(f"prédiction iloc[2900] = {pred}, confiance = {proba.max():.4f}")

print()
print("=" * 78)
print("P. XLSX — séparateur des lignes de données (2e ligne)")
print("=" * 78)
import openpyxl
wb = openpyxl.load_workbook(f"{ROOT}/data/raw/CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).xlsx",
                            read_only=True, data_only=True)
rows = wb.active.iter_rows(values_only=True)
h = next(rows)
d1 = next(rows)
print(f"header: {str(h[0])[:80]}")
print(f"donnée: {str(d1[0])[:80]}")
print(f"présence ';' dans la 1re ligne de données: {';' in str(d1[0])}")
print(f"présence ',' dans la 1re ligne de données: {',' in str(d1[0])}")
# comment le code réel parse-t-il ?
import inspect
import sys
sys.path.insert(0, f"{ROOT}/src")
from aqua_ml.classification import data as cdata
src = inspect.getsource(cdata)
for line in src.splitlines():
    if "split" in line or ";" in line or '","' in line:
        print("SRC:", line.strip()[:100])

print()
print("=" * 78)
print("Q. RÉGRESSION — y a-t-il un encodage en indicatrices ? variables catégorielles ?")
print("=" * 78)
r = pd.read_csv(f"{ROOT}/data/raw/REGRESSION_FishPrice.csv")
for c in ["Quality Score", "Season Availability", "Age.years"]:
    print(f"{c}: {r[c].nunique()} valeurs uniques sur {len(r)} ; ex: {r[c].head(3).tolist()}")
from aqua_ml.regression import data as rdata
rsrc = inspect.getsource(rdata)
enc = [l.strip()[:90] for l in rsrc.splitlines()
       if "get_dummies" in l or "OneHot" in l or "indicatrice" in l.lower()]
print(f"encodage trouvé dans regression/data.py: {enc if enc else 'AUCUN'}")

print()
print("=" * 78)
print("R. INTERCEPTE de la régression linéaire (contexte 493,8 TL/kg)")
print("=" * 78)
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
FEATURES = ["Weight.g", "Length.cm", "Width.cm", "Height.cm", "Cost.TL",
            "Age.years", "Quality Score", "Season Availability"]
X_tr, X_te, y_tr, y_te = train_test_split(r[FEATURES], r["Price.TL"],
                                          test_size=0.2, random_state=42)
m = LinearRegression().fit(X_tr, y_tr)
print(f"intercept = {m.intercept_:.2f} TL ; coef Weight = {m.coef_[0]:.4f} TL/g")
# poisson moyen
xmean = r[FEATURES].mean()
pred_mean = m.predict(pd.DataFrame([xmean], columns=FEATURES))[0]
print(f"prédiction au point moyen = {pred_mean:.2f} TL pour {xmean['Weight.g']:.1f} g "
      f"-> {pred_mean/(xmean['Weight.g']/1000):.0f} TL/kg (prix moyen implicite)")
print(f"coefficient marginal = {m.coef_[0]*1000:.1f} TL/kg")
print("=> le rapport présente 493,80 TL/kg comme « repère de négociation » (prix au kg)")

print()
print("=" * 78)
print("S. API — chemins des endpoints")
print("=" * 78)
api = open(f"{ROOT}/api/main.py", encoding="utf-8").read()
import re
for mt in re.findall(r'@app\.(get|post)\(\s*"([^"]+)"', api):
    print(mt)

print()
print("=" * 78)
print("T. WILCOXON — folds appariés RF vs HGB")
print("=" * 78)
cv = pd.read_csv(f"{ROOT}/results/classification/cross_validation.csv")
rf_folds = json.loads(cv[cv.modele == "Random Forest (100 arbres)"].f1_par_fold.iloc[0])
print(f"RF folds:  {rf_folds}")
exp = pd.read_csv(f"{ROOT}/results/experiments/experiments_v5_v7.csv")
hgb = exp[(exp.version == "V7")].iloc[0]
print(f"HGB CV moy = {hgb.f1_macro_cv_moy:.6f} (rapportées identiques aux folds V6)")
print("V7-final (ligne 13): f1_macro_cv_moy = 0.995971 = HGB, mais accuracy_test = 0.987209 = RF baseline")
print("final_model_evaluation.json: cv_imbriquee = 0.9928034 = V5-RandomForest CV (experiments_v5_v7.csv ligne 7)")
from scipy.stats import wilcoxon
rfm = 0.9922314691317539
# folds HGB inconnus individuellement; HGB > RF sur les 5 folds si p=0.0625 (minimum possible à n=5)
print("p=0.0625 est la plus petite p-value bilatérale possible pour Wilcoxon apparié sur 5 plis")
print("=> toutes les différences étaient vraisemblablement du même signe (HGB > RF partout)")
