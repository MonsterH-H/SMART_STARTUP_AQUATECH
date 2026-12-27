"""Vérification de l'hypothèse de structure par intervalles + granularité des valeurs."""
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("/home/z/my-project/scripts/outputs/data_audit.csv")
features = [c for c in df.columns if c != "Water_Quality"]
y = df["Water_Quality"]

print("=== 1) Granularité : nombre de valeurs uniques et valeurs les plus fréquentes ===")
for c in features:
    vc = df[c].value_counts()
    top3 = ", ".join(f"{v:.3g}×{n}" for v, n in vc.head(3).items())
    print(f"  {c:16s} unique={df[c].nunique():4d}  top3: {top3}")

print("\n=== 2) Moyennes et écart-types par classe (structure intervalle vs décalage) ===")
g = df.groupby("Water_Quality")
for c in features:
    m = g[c].mean().values
    s = g[c].std().values
    q05 = g[c].quantile(0.05).values
    q95 = g[c].quantile(0.95).values
    print(f"  {c:16s} " + " | ".join(
        f"C{k}: m={m[k]:8.2f} s={s[k]:7.2f} [q05={q05[k]:8.2f}, q95={q95[k]:8.2f}]"
        for k in range(3)))

print("\n=== 3) Pouvoir classant d'un arbre SUR UNE SEULE variable (stump d=1 et arbre d=4) ===")
print("(chance = 33,3 % ; un stump ne capte que la part monotone, un arbre profond capte les intervalles)")
for c in features:
    X = df[[c]].values
    a1 = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X, y).score(X, y)
    a4 = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X, y).score(X, y)
    print(f"  {c:16s} stump d=1 : {a1:.3f}   arbre d=4 (une seule variable) : {a4:.3f}")
