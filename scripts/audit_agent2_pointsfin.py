"""Contre-expertise Agent 2 — derniers points : stations, résidus vs prédit,
model_metadata, purge doc, citations."""
import json
import re
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

ROOT = "/home/z/my-project/download/SMART_STARTUP_AQUATECH"

print("=" * 78)
print("AA. CLUSTERING — structure stations / temps")
print("=" * 78)
cl = pd.read_csv(f"{ROOT}/data/processed/clustering_pondsdata.csv")
print(f"stations uniques : {cl['Station'].nunique()} -> {cl['Station'].unique().tolist()}")
print(f"période : {cl['Date'].min()} -> {cl['Date'].max()}")
print(f"nb de relevés par station : {cl['Station'].value_counts().to_dict()}")
atyp = pd.read_csv(f"{ROOT}/results/clustering/observations_atypiques.csv")
print(f"stations des 181 atypiques : {atyp['Station'].value_counts().to_dict()}")
print(f"période des atypiques : {atyp['Date'].min()} -> {atyp['Date'].max()}")

print()
print("=" * 78)
print("AB. RÉSIDUS vs PRÉDICTIONS (test 457) — structure ?")
print("=" * 78)
r = pd.read_csv(f"{ROOT}/data/raw/REGRESSION_FishPrice.csv")
FEATURES = ["Weight.g", "Length.cm", "Width.cm", "Height.cm", "Cost.TL",
            "Age.years", "Quality Score", "Season Availability"]
X_tr, X_te, y_tr, y_te = train_test_split(r[FEATURES], r["Price.TL"],
                                          test_size=0.2, random_state=42)
m = LinearRegression().fit(X_tr, y_tr)
pred = m.predict(X_te)
resid = y_te.values - pred
print(f"corr(resid, pred) = {np.corrcoef(resid, pred)[0,1]:.4f}")
qp = pd.qcut(pred, 4, labels=["P1", "P2", "P3", "P4"])
dfr = pd.DataFrame({"pred": pred, "resid": resid, "q": qp})
print(dfr.groupby("q", observed=True)["resid"].agg(["mean", "std", "count"]).round(2))
print(f"moyenne resid globale = {resid.mean():.2f} TL")
top = np.argsort(y_te.values)[-45:]  # 10% les plus chers
print(f"moyenne resid sur les 10 % les plus chers = {resid[top].mean():.1f} TL "
      f"(sous-estimation moyenne)")
bot = np.argsort(y_te.values)[:45]
print(f"moyenne resid sur les 10 % les moins chers = {resid[bot].mean():.1f} TL")

print()
print("=" * 78)
print("AC. model_metadata.json (avertissement, temps d'inférence ?)")
print("=" * 78)
meta = json.load(open(f"{ROOT}/models/model_metadata.json"))
print(json.dumps(meta, ensure_ascii=False, indent=1)[:2500])
print("contient 'milliseconde' ou timing ?",
      any(k in json.dumps(meta).lower() for k in ["ms", "milliseconde", "latence", "temps"]))

print()
print("=" * 78)
print("AD. Citation '[0]' dans la section Références du rapport")
print("=" * 78)
md = open(f"{ROOT}/rapport_final/rapport_final_aquatech.md", encoding="utf-8").read()
refs = md.split("# Références bibliographiques")[1]
for i, line in enumerate(refs.splitlines()):
    if re.search(r"\[0\]", line):
        print(f"ligne: {line[:120]}")
# plus large : crochets dans tout le corps
body = md.split("# Références bibliographiques")[0]
print("crochets [n] dans le corps :",
      sorted(set(re.findall(r"\[(\d+)\]", body))))
print("\noccurrences 'surface' dans le rapport :")
for i, line in enumerate(md.splitlines(), 1):
    if "surface" in line.lower():
        print(f"  L{i}: {line.strip()[:100]}")

print()
print("=" * 78)
print("AE. docs/purge_2026-12.md (contexte données)")
print("=" * 78)
try:
    purge = open(f"{ROOT}/docs/purge_2026-12.md", encoding="utf-8").read()
    print(purge[:1800])
except FileNotFoundError:
    print("absent")
