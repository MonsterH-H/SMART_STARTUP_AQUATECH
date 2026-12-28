"""Contre-expertise Agent 2 — complément : données brutes, revendications résiduelles."""
import json
import numpy as np
import pandas as pd

ROOT = "/home/z/my-project/download/SMART_STARTUP_AQUATECH"

print("=" * 78)
print("H. CLASSIFICATION — données brutes : NaN, doublons, ligne 2900, XLSX")
print("=" * 78)
df = pd.read_csv(f"{ROOT}/data/processed/dataset_nettoyé_audit.csv")
print(f"shape = {df.shape}")
print(f"NaN totaux = {int(df.isna().sum().sum())}")
print(f"doublons stricts = {int(df.duplicated().sum())}")

# Ligne 2900 (rapport I.4 : « température 26,0, DO 5,5... », classe 0)
row = df.iloc[2900]
print(f"\nligne 2900 : Temp={row['Temp']}, DO_mgL={row['DO_mgL']}, "
      f"BOD={row['BOD_mgL']}, NH3={row['Ammonia_mgL']}, pH={row['pH']}, "
      f"Water_Quality={row['Water_Quality']}")

# Séparateur réel du XLSX (rapport annexe A : points-virgules ; metadata : virgules)
import openpyxl
wb = openpyxl.load_workbook(f"{ROOT}/data/raw/CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).xlsx",
                            read_only=True, data_only=True)
ws = wb.active
first = next(ws.iter_rows(values_only=True))
print(f"\nXLSX première ligne : {len(first)} colonne(s) ; extrait : {str(first[0])[:120]}")
sep = ";" if ";" in str(first[0]) else ("," if "," in str(first[0]) else "?")
print(f"séparateur détecté : {sep!r}")
print(f"rapport annexe A dit 'points-virgules' ; experiment_metadata.json dit 'virgules'")

print()
print("=" * 78)
print("I. ERREURS DU MODÈLE FINAL — décomposition 0<->2 vs 1<->2")
print("=" * 78)
err = pd.read_csv(f"{ROOT}/results/classification/erreurs_modele_final.csv")
print(err.to_string())
if {"vrai", "pred"}.issubset(err.columns):
    e02 = ((err.vrai == 0) & (err.pred == 2)).sum()
    e20 = ((err.vrai == 2) & (err.pred == 0)).sum()
    e12 = ((err.vrai == 1) & (err.pred == 2)).sum()
    e21 = ((err.vrai == 2) & (err.pred == 1)).sum()
    print(f"0->2 = {e02} ; 2->0 = {e20} ; total 0<->2 = {e02+e20}")
    print(f"1->2 = {e12} ; 2->1 = {e21} ; total 1<->2 = {e12+e21}")
    print(f"total erreurs = {len(err)}")

print()
print("=" * 78)
print("J. RÉGRESSION — NaN, prix moyen par kg implicite")
print("=" * 78)
r = pd.read_csv(f"{ROOT}/data/raw/REGRESSION_FishPrice.csv")
print(f"shape = {r.shape}, NaN = {int(r.isna().sum().sum())}, doublons = {int(r.duplicated().sum())}")
px_kg_moyen = r["Price.TL"].mean() / (r["Weight.g"].mean() / 1000)
print(f"prix moyen / poids moyen = {r['Price.TL'].mean():.2f} TL / {r['Weight.g'].mean():.1f} g "
      f"-> {px_kg_moyen:.0f} TL/kg (vs coefficient marginal 493,8 TL/kg cité comme prix au kg)")
# répartition marginale : part de la variance de prix expliquée par le poids seul
Xw = r[["Weight.g"]]
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
X_tr, X_te, y_tr, y_te = train_test_split(Xw, r["Price.TL"], test_size=0.2, random_state=42)
m = LinearRegression().fit(X_tr, y_tr)
print(f"R² poids seul (test) = {m.score(X_te, y_te):.4f}")

print()
print("=" * 78)
print("K. RÉSUMÉ — nombre de mots (matrice de conformité annonce 199)")
print("=" * 78)
md = open(f"{ROOT}/rapport_final/rapport_final_aquatech.md", encoding="utf-8").read()
import re
resume = md.split("# Résumé")[1].split("# Sommaire")[0]
words = re.findall(r"\S+", resume)
print(f"mots du résumé (md) = {len(words)}")

print()
print("=" * 78)
print("L. GREP — valeurs attendues absentes du rapport ?")
print("=" * 78)
for pat in ["38 889", "38889", "38 890", "98,90", "99,30", "98,93", "40,41",
            "silhouette 40", "SHA-256", "surface", "7 619", "7619"]:
    n = len(re.findall(re.escape(pat), md))
    print(f"'{pat}' : {n} occurrence(s) dans le md")

print()
print("=" * 78)
print("M. BIBLIOGRAPHIE — entrées dans references/bibliographie.md")
print("=" * 78)
bib = open(f"{ROOT}/references/bibliographie.md", encoding="utf-8").read()
print(f"lignes bibliographie.md = {len(bib.splitlines())}")
entrees = re.findall(r"^\[\d+\]", bib, flags=re.M)
print(f"entrées [n] = {len(entrees)}")
# le rapport cite [1]-[12]
cites = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", md.split("# Références")[1])))
print(f"références numérotées du rapport = {cites}")

print()
print("=" * 78)
print("N. SHA-256 dans le dépôt (annexe C : « jeux consignés par SHA-256 »)")
print("=" * 78)
import subprocess
out = subprocess.run(["grep", "-rn", "-i", "sha", ROOT, "--include=*.md",
                      "--include=*.json", "--include=*.yml", "--include=*.py"],
                     capture_output=True, text=True).stdout
for line in out.splitlines():
    if ".git" in line:
        continue
    print(line[:160])
