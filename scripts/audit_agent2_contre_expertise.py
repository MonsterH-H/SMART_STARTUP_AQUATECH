"""Contre-expertise Agent 2 : vérification par recalcul des chiffres du rapport
SMART_STARTUP_AQUATECH/rapport_final/rapport_final_aquatech.md contre les
fichiers sources (lecture seule, aucune modification des sources).
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = "/home/z/my-project/download/SMART_STARTUP_AQUATECH"
R = f"{ROOT}/results"

print("=" * 78)
print("A. CLASSIFICATION — recalculs depuis la matrice de confusion RF")
print("=" * 78)
cm = np.array([[277, 0, 3], [0, 278, 2], [3, 3, 294]])
total = cm.sum()
diag = np.trace(cm)
acc = diag / total
prec = np.diag(cm) / cm.sum(axis=0)
rec = np.diag(cm) / cm.sum(axis=1)
f1c = 2 * prec * rec / (prec + rec)
print(f"accuracy = {acc:.6f}  ({acc*100:.2f} %)   rapport: 98,72 %")
print(f"precision macro = {prec.mean():.6f} ({prec.mean()*100:.2f} %) rapport: 98,73 %")
print(f"recall macro = {rec.mean():.6f} ({rec.mean()*100:.2f} %)  rapport: 98,74 %")
print(f"f1 macro = {f1c.mean():.6f} ({f1c.mean()*100:.2f} %)  rapport: 98,73 %")
print(f"rappels par classe = {np.round(rec*100,2)}  rapport: 98,90 / 99,30 / 98,00")
print(f"erreurs = {total-diag}")

print()
print("Exactitude test scikit (model_metrics.csv) accuracy_test = 0.9872093023")
print("  -> 98.7209 % arrondi 98,72 % : OK")

print()
print("=" * 78)
print("B. BOOTSTRAP — vérification des valeurs du rapport")
print("=" * 78)
boot = pd.read_csv(f"{R}/classification/bootstrap_intervalles.csv")
rf = boot[boot.modele == "Random Forest (100 arbres)"].iloc[0]
print(f"RF f1 bootstrap moyen = {rf.f1_macro_moy_bootstrap*100:.2f} %")
print(f"IC95 = [{rf.ic95_basse*100:.2f} ; {rf.ic95_haute*100:.2f}] %")
print("Rapport (Discussion, ligne ~844) : « F1 macro entre 97,91 % et 99,42 % »")
exp = pd.read_csv(f"{R}/classification/experiment_metadata.json") if False else json.load(open(f"{R}/classification/experiment_metadata.json"))
print("experiment_metadata bootstrap IC:", exp["protocole"]["tests_statistiques"]["bootstrap_test_B1000_F1_macro_RF"]["ic95"])

print()
print("=" * 78)
print("C. RÉGRESSION — recalcul complet depuis data/raw")
print("=" * 78)
df = pd.read_csv(f"{ROOT}/data/processed/regression_fishprice.csv")
print(f"n = {len(df)} (rapport: 2 281 poissons)")
y = df["Price.TL"]
print(f"min={y.min():.2f} max={y.max():.2f} mean={y.mean():.2f} std={y.std(ddof=1):.2f}")
print("rapport: min 118,27 ; max 769,72 ; moyenne 415,88 ; écart-type 92,77")
print(f"médiane = {y.median():.2f}")

FEATURES = ["Weight.g", "Length.cm", "Width.cm", "Height.cm", "Cost.TL",
            "Age.years", "Quality Score", "Season Availability"]
X = df[FEATURES]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"split: train={len(X_tr)} test={len(X_te)} (rapport: 1824/457)")

pipe = LinearRegression(fit_intercept=True)
pipe.fit(X_tr, y_tr)
pred = pipe.predict(X_te)
resid = y_te.values - pred
mae = np.abs(resid).mean()
rmse = np.sqrt((resid ** 2).mean())
r2 = 1 - (resid ** 2).sum() / ((y_te - y_te.mean()) ** 2).sum()
mape = (np.abs(resid) / y_te.values).mean() * 100
med_abs = np.median(np.abs(resid))
p95_abs = np.percentile(np.abs(resid), 95)
print(f"MAE = {mae:.2f} (rapport 42,12) ; RMSE = {rmse:.2f} (rapport 52,16) ; R2 = {r2:.4f} ({r2*100:.2f} %, rapport 70,07 %)")
print(f"MAPE = {mape:.2f} % (rapport: 10,66 %) ; erreur médiane absolue = {med_abs:.1f} TL (rapport 35,6) ; p95_abs = {p95_abs:.1f} TL (rapport 102,4)")
print(f"moyenne résidus = {resid.mean():.3f} (final_model_evaluation.json: 0.851)")

coef_w = pipe.coef_[0]
print(f"coefficient Weight.g = {coef_w:.4f} TL/g -> {coef_w*1000:.1f} TL/kg (rapport: 0,4938 TL/g soit 493,80 TL/kg)")
# comparaison: prix/kg direct
print(f"corrélation poids-prix (Pearson) = {np.corrcoef(df['Weight.g'], y)[0,1]:.4f} (rapport +0,794)")

# CV 5 plis
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv = cross_validate(LinearRegression(), X_tr, y_tr, cv=kf, scoring="r2")
print(f"CV R2 moyen = {cv['test_score'].mean():.6f} ± {cv['test_score'].std():.6f}")
print(f"  -> {cv['test_score'].mean()*100:.2f} % ± {cv['test_score'].std()*100:.2f} pts (rapport: 70,97 % ± 2,31 pts)")

print()
print("=" * 78)
print("D. CLUSTERING — vérification effectifs / parts / inertie")
print("=" * 78)
prof = pd.read_csv(f"{R}/clustering/profils_clusters.csv")
print(prof.to_string(index=False))
tot = prof.effectif.sum()
print(f"total = {tot} (rapport: 18 053)")
for _, r in prof.iterrows():
    print(f"cluster {r.cluster}: effectif {r.effectif} part {r.effectif/tot*100:.2f} % (csv: {r.part_pct} %)")
print("Rapport tableau III.3 : 7580 (41,99) / 6588 (36,49) / 3885 (21,52)")
print("Rapport lignes 652-653 : « les clusters intermédiaire et dégradé partagent une frontière progressive »")
print("Attention mapping: cluster 1 = sain (7580), 2 = intermédiaire (6588), 0 = dégradé (3885)")

# distances moyennes centroïde (compacté vs séparé)
print(f"distances moyennes: sain {prof[prof.cluster==1].distance_moyenne_centroide.values}, interm {prof[prof.cluster==2].distance_moyenne_centroide.values}, dégradé {prof[prof.cluster==0].distance_moyenne_centroide.values}")
print("Rapport: « le cluster sain est compact et séparé » — comparer 0,652 vs 1,702/1,895")

km = json.load(open(f"{R}/clustering/clustering_kmeans_final.json"))
expl = pd.read_csv(f"{R}/experiments/clustering_exploration_k.csv")
print(f"\ninertie finale = {km['inertie']:.1f} (rapport n'utilise pas de valeur ?)")
print(f"silhouette finale = {km['silhouette']:.4f} (rapport: 0,404)")
print(f"exploration k=2 silhouette = {expl[expl.k==2].silhouette.values[0]:.4f} (rapport: 0,56)")
print(f"exploration k=3 silhouette = {expl[expl.k==3].silhouette.values[0]:.6f} (rapport texte: 0,4041)")
print(f"exploration k=4 silhouette = {expl[expl.k==4].silhouette.values[0]:.4f}")

print()
print("=" * 78)
print("E. ATYPIQUES CLUSTERING")
print("=" * 78)
atyp = pd.read_csv(f"{R}/clustering/observations_atypiques.csv")
print(f"n atypiques = {len(atyp)} (rapport: 181, soit 1,00 %)")
print(f"part = {len(atyp)/18053*100:.3f} %")
print(f"clusters représentés: {sorted(atyp.cluster.unique())}")
print("Rapport: « toutes dans le cluster dégradé » (cluster 0)")
print(f"Vérif: {atyp.cluster.value_counts().to_dict()}")

print()
print("=" * 78)
print("F. EXERCICE THÉORIQUE K-MEANS")
print("=" * 78)
pts = {"A": (20,10), "B": (22,12), "C": (38,45), "D": (40,50), "E": (21,8), "F": (39,47)}
c1, c2 = np.array([20,10]), np.array([40,50])
for name, p in pts.items():
    p = np.array(p)
    d1, d2 = np.linalg.norm(p-c1), np.linalg.norm(p-c2)
    print(f"{name}: d1={d1:.2f} d2={d2:.2f} -> {'C1' if d1<d2 else 'C2'}")
new_c1 = np.mean([pts['A'], pts['B'], pts['E']], axis=0)
new_c2 = np.mean([pts['C'], pts['D'], pts['F']], axis=0)
print(f"nouveau C1 = {new_c1} (rapport: 21,00 °C / 10,00 NTU)")
print(f"nouveau C2 = {new_c2} (rapport: 39,00 °C / 47,33 NTU)")

print()
print("=" * 78)
print("G. EFFECTIFS BRUTS / DOUBLONS / MANQUANTS (sources)")
print("=" * 78)
raw_cl = pd.read_csv(f"{ROOT}/data/raw/CLUSTERING_Pondsdata.csv")
print(f"raw clustering: {raw_cl.shape}")
proc_cl = pd.read_csv(f"{ROOT}/data/processed/clustering_pondsdata.csv")
print(f"processed clustering: {proc_cl.shape} (rapport: 18 053)")
FEATS_CL = ["NITRATE(PPM)","PH","AMMONIA(mg/l)","TEMP","DO","TURBIDITY","MANGANESE(mg/l)"]
na = raw_cl[FEATS_CL].isna().any(axis=1).sum()
print(f"lignes avec au moins 1 manquant: {na}")
print(f"manquants par colonne: {raw_cl[FEATS_CL].isna().sum().to_dict()}")
print(f"lignes totales avec NaN (toutes colonnes): {raw_cl.isna().any(axis=1).sum()}")
print(f"doublons stricts: {raw_cl.duplicated().sum()}")
ph0 = (raw_cl['PH'] == 0).sum()
print(f"pH=0: {ph0}")
print(f"bornes: TEMP hors [10,45]: {((raw_cl['TEMP']<10)|(raw_cl['TEMP']>45)).sum()}, DO<0: {(raw_cl['DO']<0).sum()}")
# reproduction de l'audit data.py
d = raw_cl.drop_duplicates()
d = d.dropna(subset=FEATS_CL)
bounds = {"PH":(4.0,10.0),"TEMP":(10.0,45.0),"DO":(0.0,20.0),"NITRATE(PPM)":(0.0,200.0),"AMMONIA(mg/l)":(0.0,5.0),"TURBIDITY":(0.0,1000.0),"MANGANESE(mg/l)":(0.0,10.0)}
removed = {}
for col,(lo,hi) in bounds.items():
    m = (d[col]<lo)|(d[col]>hi)
    if m.any():
        removed[col]=int(m.sum()); d=d[~m]
print(f"après audit complet: {len(d)} lignes (rapport: 18 053)")
print(f"supprimés par borne: {removed}")
print(f"total supprimés: {raw_cl.shape[0]-len(d)} ({(raw_cl.shape[0]-len(d))/raw_cl.shape[0]*100:.2f} %) (rapport: 49 lignes, 0,27 %)")
