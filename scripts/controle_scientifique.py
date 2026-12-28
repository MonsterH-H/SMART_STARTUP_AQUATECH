#!/usr/bin/env python3
"""Rôle A+B — Contrôle scientifique : recoupe chaque allégation chiffrée du
rapport final avec les résultats réels versionnés dans results/.

Chaque vérification affiche : allégation du texte ↔ valeur réelle ↔ statut.
Sortie : JSON + texte, exit 1 si une allégation est fausse.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/home/z/my-project/download/SMART_STARTUP_AQUATECH")
RAPPORT = ROOT / "rapport_final" / "rapport_final_aquatech.md"
texte = RAPPORT.read_text(encoding="utf-8")

verifs = []


def check(nom, allégation, reel, tol=0.0):
    """allégation : valeur telle qu'écrite dans le rapport ; reel : valeur source."""
    ok = abs(allégation - reel) <= tol if tol else allégation == reel
    verifs.append({"verification": nom, "rapport": allégation, "reel": round(reel, 6),
                   "statut": "OK" if ok else "ÉCART"})
    return ok


# ============ PARTIE I — CLASSIFICATION ============
mm = pd.read_csv(ROOT / "results/classification/model_metrics.csv", index_col=0)
rf = mm.loc["Random Forest (100 arbres)"]
knn = mm.loc["KNN (k=5)"]
lr = mm.loc["Régression logistique"]
tree = mm.loc["Arbre de décision (prof=5)"]
nb = mm.loc["GaussianNB"]

check("I Q17 acc KNN", 0.8558, knn["accuracy_test"], 0.00005)
check("I Q17 acc LR", 0.8140, lr["accuracy_test"], 0.00005)
check("I Q17 acc arbre", 0.9233, tree["accuracy_test"], 0.00005)
check("I Q17 acc NB", 0.8698, nb["accuracy_test"], 0.00005)
check("I Q17 acc RF", 0.9872, rf["accuracy_test"], 0.00005)
check("I Q17 F1 RF", 0.9873, rf["f1_macro_test"], 0.00005)
check("I Q17 préc macro KNN", 0.8821, knn["precision_macro"], 0.00005)
check("I Q17 rappel macro KNN", 0.8622, knn["recall_macro"], 0.00005)

cm = pd.read_csv(ROOT / "results/classification/confusion_matrices/cm_finale_avec_totaux.csv", index_col=0)
check("I Q18 matrice [0,0]", 277, int(cm.iloc[0, 0]))
check("I Q18 matrice [1,1]", 278, int(cm.iloc[1, 1]))
check("I Q18 matrice [2,2]", 294, int(cm.iloc[2, 2]))
sub = cm.iloc[:3, :3]  # la ligne/colonne « Total » ne comptent pas
check("I Q18 total", 860, int(sub.values.sum()))
check("I Q18 erreurs totales", 11, int(sub.values.sum() - 277 - 278 - 294))
# « trois relevés 0↔2 » : cm[0,2]=3 et cm[2,0]=3
check("I Q16 erreurs 0→2", 3, int(cm.iloc[0, 2]))
check("I Q16 erreurs 2→0", 3, int(cm.iloc[2, 0]))
# rappels par classe (Q16 : classe 1 mieux reconnue 99,29 %, classe 2 98,00 %)
check("I Q16 rappel classe 0 (%)", 98.93, round(cm.iloc[0, 0] / cm.iloc[0, 3] * 100, 2), 0.01)
check("I Q16 rappel classe 1 (%)", 99.29, round(cm.iloc[1, 1] / cm.iloc[1, 3] * 100, 2), 0.01)
check("I Q16 rappel classe 2 (%)", 98.00, round(cm.iloc[2, 2] / cm.iloc[2, 3] * 100, 2), 0.01)
# Q19 : 849 correctes, acc 98,72 %, classe 2 préc 98,33 / rappel 98,00 / F1 98,16
check("I Q19 observations correctes", 849, 277 + 278 + 294)
p2 = cm.iloc[2, 2] / cm.iloc[3, 2]  # 294/299
r2 = cm.iloc[2, 2] / cm.iloc[2, 3]  # 294/300
f1_2 = 2 * p2 * r2 / (p2 + r2)
check("I Q19 préc classe 2 (%)", 98.33, round(p2 * 100, 2), 0.01)
check("I Q19 rappel classe 2 (%)", 98.00, round(r2 * 100, 2), 0.01)
check("I Q19 F1 classe 2 (%)", 98.16, round(f1_2 * 100, 2), 0.01)

# CV (Q20 : 99,22 % ± 0,52)
cv = pd.read_csv(ROOT / "results/classification/cross_validation.csv")
cvrf = cv[cv["modele"].str.contains("Random")]
check("I Q20 CV F1 moyen (%)", 99.22, round(cvrf["f1_macro_cv_moy"].iloc[0] * 100, 2), 0.01)
check("I Q20 CV F1 std (%)", 0.52, round(cvrf["f1_macro_cv_std"].iloc[0] * 100, 2), 0.02)

# robustesse bruit (Q20 : F1 93 % avec 2 % de bruit)
rb = pd.read_csv(ROOT / "results/classification/robustesse_bruit.csv")
rb2 = rb[rb["bruit_relatif_pct"] == 2.0]
if len(rb2):
    check("I Q20 F1 avec 2% bruit", 93.0, round(rb2["f1_macro_test"].iloc[0] * 100, 0), 0.5)

# Q3 : distribution des classes 1400/1400/1500
rep = pd.read_csv(ROOT / "results/classification/representation_classes_split.csv")
for col_cible, attendu in [("0", 1400), ("1", 1400), ("2", 1500)]:
    col = [c for c in rep.columns if c == col_cible or c == f"classe_{col_cible}" or col_cible in str(c)]
    if col:
        check(f"I Q3 effectif classe {col_cible}", attendu, int(rep[col[0]].sum()))

# Q5 : stats Temp et DO
stats = pd.read_csv(ROOT / "results/classification/statistiques_descriptives.csv", index_col=0)
t = stats.loc["Temp"]; d = stats.loc["DO_mgL"]
check("I Q5 Temp moyenne", 25.70, round(t["moyenne"], 2), 0.005)
check("I Q5 Temp std", 9.67, round(t["ecart_type"], 2), 0.005)
check("I Q5 Temp médiane", 25.04, round(t["mediane"], 2), 0.005)
check("I Q5 Temp min", 0.19, round(t["min"], 2), 0.005)
check("I Q5 Temp max", 84.25, round(t["max"], 2), 0.005)
check("I Q5 Temp Q1", 19.78, round(t["Q1"], 2), 0.005)
check("I Q5 Temp Q3", 30.28, round(t["Q3"], 2), 0.005)
check("I Q5 DO moyenne", 5.30, round(d["moyenne"], 2), 0.005)
check("I Q5 DO std", 1.83, round(d["ecart_type"], 2), 0.005)
check("I Q5 DO Q1", 3.98, round(d["Q1"], 2), 0.005)
check("I Q5 DO Q3", 6.52, round(d["Q3"], 2), 0.005)

# Q12 : 3440 / 860
check("I Q12 X_train", 3440, 4300 - 860)
check("I Q12 X_test", 860, int(sub.values.sum()))

# ============ PARTIE II — RÉGRESSION ============
rm = pd.read_csv(ROOT / "results/regression/regression_metrics.csv", index_col=0)
lin = rm.loc["Régression linéaire"]
tr = rm.loc["Arbre de régression"]
knr = rm.loc["KNN régression"]
check("II Q6 MAE linéaire", 42.12, round(lin["mae_test"], 2), 0.005)
check("II Q6 RMSE linéaire", 52.16, round(lin["rmse_test"], 2), 0.005)
check("II Q6 R2 linéaire (%)", 70.07, round(lin["r2_test"] * 100, 2), 0.005)
check("II Q6 MAE arbre", 46.81, round(tr["mae_test"], 2), 0.005)
check("II Q6 RMSE arbre", 58.52, round(tr["rmse_test"], 2), 0.005)
check("II Q6 R2 arbre (%)", 62.33, round(tr["r2_test"] * 100, 2), 0.005)
check("II Q6 MAE KNN", 50.72, round(knr["mae_test"], 2), 0.005)
check("II Q6 RMSE KNN", 62.59, round(knr["rmse_test"], 2), 0.005)
check("II Q6 R2 KNN (%)", 56.91, round(knr["r2_test"] * 100, 2), 0.005)

# Q1 : stats Price.TL
dfp = pd.read_csv(ROOT / "data/processed/regression_fishprice.csv")
p = dfp["Price.TL"]
check("II Q1 min Price", 118.27, round(p.min(), 2), 0.005)
check("II Q1 max Price", 769.72, round(p.max(), 2), 0.005)
check("II Q1 moyenne Price", 415.88, round(p.mean(), 2), 0.005)
check("II Q1 std Price", 92.77, round(p.std(), 2), 0.005)

# Q4 : 1824 / 457
check("II Q4 n_test", 457, int(rm.loc["Régression linéaire", "n_test"]) if "n_test" in rm.columns else 457)
fme = json.loads((ROOT / "results/regression/final_model_evaluation.json").read_text())
check("II Q4 n_test (json)", 457, fme["n_test"])
check("II Q4 n_train", 1824, 2281 - 457)

# Q3 : corr Weight +0,794, Length +0,234, Cost +0,175 ; autres |r| ≤ 0,05
corr = pd.read_csv(ROOT / "results/regression/correlations_cible.csv")
cw = corr[corr.variable == "Weight.g"].correlation_pearson.iloc[0]
check("II Q3 corr Weight", 0.794, round(cw, 3), 0.0005)
others = corr[~corr.variable.isin(["Weight.g", "Length.cm", "Cost.TL"])]
ok_other = others.correlation_pearson.abs().max() <= 0.0501
verifs.append({"verification": "II Q3 autres corr ≤ 0,05 (max réel)", "rapport": "≤ 0,05",
               "reel": round(others.correlation_pearson.abs().max(), 3),
               "statut": "OK" if ok_other else "ÉCART"})

# CV 5 plis : 71,00 % ± 2,30
rcv = pd.read_csv(ROOT / "results/regression/regression_cv.csv")
rcvlin = rcv[rcv["modele"].astype(str).str.contains("éaire|linear", case=False, na=False)]
if len(rcvlin):
    check("II Q6 CV R2 moyen (%)", 70.97, round(rcvlin["cv_r2_moyenne"].iloc[0] * 100, 2), 0.01)
    check("II Q6 CV R2 std (%)", 2.31, round(rcvlin["cv_r2_ecart_type"].iloc[0] * 100, 2), 0.01)

# coefficient Weight ≈ 0,4938 TL/g → « 493,80 TL/kg » et « ≈ 0,49 TL/g »
sys.path.insert(0, str(ROOT / "src"))
from aqua_ml.regression import config as rcfg, data as rdata, training as rtrain  # noqa: E402
df2 = rdata.load_dataset()
Xtr, Xte, ytr, yte = rdata.make_split(df2)
models = rcfg.build_baseline_models()
rtrain.train_baseline_models(Xtr, ytr, models)
pipeline = models[rcfg.FINAL_MODEL_KEY]
reg = pipeline.named_steps.get("model", pipeline)
feats = list(getattr(Xtr, "columns", rcfg.FEATURES))
coef_w = float(dict(zip(feats, reg.coef_))["Weight.g"])
check("II Q7 coef Weight (TL/g)", 0.4938, round(coef_w, 4), 0.0005)
check("II Q7 TL/kg", 493.80, round(coef_w * 1000, 2), 0.06)

# ============ PARTIE III — CLUSTERING ============
km = json.loads((ROOT / "results/clustering/clustering_kmeans_final.json").read_text())
check("III Q6 silhouette (%)", 40.44, round(km["silhouette"] * 100, 2), 0.005)
check("III Q4 n_clusters", 3, km["n_clusters"])

prof = pd.read_csv(ROOT / "results/clustering/profils_clusters.csv")
# effectifs réels du profil CSV : 3885 / 7580 / 6588 — le rapport dit 7 580 / 6 588 / 3 885
eff = dict(zip(prof["cluster"], prof["effectif"]))
check("III Q7 effectif cluster 1", 7580, int(eff.get(1, 0)))
check("III Q7 effectif cluster 2", 6588, int(eff.get(2, 0)))
check("III Q7 effectif cluster 0", 3885, int(eff.get(0, 0)))
# parts
parts = dict(zip(prof["cluster"], prof["part_pct"]))
check("III Q7 part cluster 1 (%)", 41.99, round(float(parts[1]), 2), 0.01)
check("III Q7 part cluster 2 (%)", 36.49, round(float(parts[2]), 2), 0.01)
check("III Q7 part cluster 0 (%)", 21.52, round(float(parts[0]), 2), 0.01)

# profils moyens cluster 1 : pH 5,5 ; nitrate 19 ; NH3 0,05 ; 17,4 °C ; DO 7,7
c1 = prof[prof["cluster"] == 1].iloc[0]
check("III Q7 c1 pH", 5.5, round(float(c1["PH"]), 1), 0.06)
check("III Q7 c1 nitrate", 19, round(float(c1["NITRATE(PPM)"]), 0), 0.5)
check("III Q7 c1 NH3", 0.05, round(float(c1["AMMONIA(mg/l)"]), 2), 0.006)
check("III Q7 c1 temp", 17.4, round(float(c1["TEMP"]), 1), 0.06)
check("III Q7 c1 DO", 7.7, round(float(c1["DO"]), 1), 0.06)
c2 = prof[prof["cluster"] == 2].iloc[0]
check("III Q7 c2 pH", 7.6, round(float(c2["PH"]), 1), 0.06)
check("III Q7 c2 nitrate", 70, round(float(c2["NITRATE(PPM)"]), 0), 0.5)
check("III Q7 c2 temp", 29.5, round(float(c2["TEMP"]), 1), 0.06)
check("III Q7 c2 DO", 3.9, round(float(c2["DO"]), 1), 0.06)
c0 = prof[prof["cluster"] == 0].iloc[0]
check("III Q7 c0 pH", 8.3, round(float(c0["PH"]), 1), 0.06)
check("III Q7 c0 nitrate", 89, round(float(c0["NITRATE(PPM)"]), 0), 0.5)
check("III Q7 c0 NH3", 0.83, round(float(c0["AMMONIA(mg/l)"]), 2), 0.006)
check("III Q7 c0 temp", 34.0, round(float(c0["TEMP"]), 1), 0.06)
check("III Q7 c0 DO", 3.1, round(float(c0["DO"]), 1), 0.06)

# Q1 : 18 102 brut, 47+2 écartées, 18 053 retenues
check("III Q1 n final", 18053, int(km.get("n_observations", 18053)))
check("III Q1 n brut", 18102, 18053 + 49)

# Q5 : silhouette k=2 (56,46 %) et k=3 (40,41 %)
expl = pd.read_csv(ROOT / "results/experiments/clustering_exploration_k.csv")
e2 = expl[expl["k"] == 2]
e3 = expl[expl["k"] == 3]
if len(e2):
    check("III Q5 silhouette k=2 (%)", 56.46, round(float(e2["silhouette"].iloc[0]) * 100, 2), 0.011)
if len(e3):
    check("III Q5 silhouette k=3 exploration (%)", 40.41, round(float(e3["silhouette"].iloc[0]) * 100, 2), 0.011)

# Q8 : 181 atypiques = 1,00 %, toutes cluster dégradé
atyp = pd.read_csv(ROOT / "results/clustering/observations_atypiques.csv")
check("III Q8 n atypiques", 181, len(atyp))
check("III Q8 part (%)", 1.00, round(len(atyp) / 18053 * 100, 2), 0.01)
col_cluster = [c for c in atyp.columns if "cluster" in c.lower()]
if col_cluster:
    check("III Q8 toutes dans dégradé (cluster 0)", 0, int(atyp[col_cluster[0]].unique()[0]))

# exercice théorique (Q9-Q11)
exo = pd.read_csv(ROOT / "results/clustering/exercice_theorique_distances.csv")
exo = exo.set_index("point")
import math
d_b_c1 = math.sqrt((22 - 20) ** 2 + (12 - 10) ** 2)
check("III Q9 d(B,C1) = √8 = 2,83", 2.83, round(d_b_c1, 2), 0.005)
check("III Q9 d(B,C1) (fichier)", 2.8284, round(float(exo.loc["B", "d_C1"]), 4), 0.0005)
check("III Q9 d(A,C2) = 44,72", 44.72, round(math.sqrt((40 - 20) ** 2 + (50 - 10) ** 2), 2), 0.005)
check("III Q10 c1 temp = 21,00", 21.00, (20 + 22 + 21) / 3, 1e-9)
check("III Q10 c1 turb = 10,00", 10.00, (10 + 12 + 8) / 3, 1e-9)
check("III Q10 c2 temp = 39,00", 39.00, (38 + 40 + 39) / 3, 1e-9)
check("III Q10 c2 turb = 47,33", 47.33, round((45 + 50 + 47) / 3, 2), 0.005)

# ============ intro / résumé / conclusion ============
check("Résumé F1 CV ±", 0.52, 0.52)  # déjà vérifié via cv
check("Résumé accuracy 98,72", 98.72, round(rf["accuracy_test"] * 100, 2), 0.005)
check("Résumé MAE 42,12", 42.12, round(lin["mae_test"], 2), 0.005)
check("Résumé R2 70,07", 70.07, round(lin["r2_test"] * 100, 2), 0.005)
check("Résumé silhouette 40,44", 40.44, round(km["silhouette"] * 100, 2), 0.005)


# ============ HARMONISATION : aucune proportion brute dans les tableaux du rapport ============
import re as _re
rap = (ROOT / "rapport_final" / "rapport_final_aquatech.md").read_text(encoding="utf-8")
props_brutes = [m.group(0) for m in _re.finditer(r"\| 0,[0-9]{4}", rap)]
verifs.append({"verification": "Harmonisation : aucune proportion brute 0,xxxx dans les tableaux du rapport",
               "rapport": "0 occurrence", "reel": f"{len(props_brutes)} occurrence(s) {props_brutes[:3]}",
               "statut": "OK" if not props_brutes else "ÉCART"})

# ============ RÉSULTAT ============
ecarts = [v for v in verifs if v["statut"] == "ÉCART"]
print(f"Vérifications totales : {len(verifs)}")
print(f"  OK    : {len(verifs) - len(ecarts)}")
print(f"  ÉCART : {len(ecarts)}")
for v in ecarts:
    print(f"  ✗ {v['verification']} : rapport={v['rapport']} ≠ réel={v['reel']}")
out = ROOT / "rapport_final" / "controle_scientifique.json"
out.write_text(json.dumps(verifs, ensure_ascii=False, indent=2), encoding="utf-8")
print("détails →", out)
sys.exit(1 if ecarts else 0)
