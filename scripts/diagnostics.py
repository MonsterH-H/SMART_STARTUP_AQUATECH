"""
Diagnostics approfondis + figures 09-16 :
- 09 : importances RF (impureté) + permutation (test, 30 répétitions)
- 10 : arbre de décision visuel (profondeur imposée 5)
- 11 : courbes d'apprentissage (5 modèles)
- 12 : courbes de validation (k du KNN, profondeur de l'arbre)
- 13 : analyse des erreurs du modèle final + calibration des probabilités
- 14 : intervalles de confiance bootstrap (5 modèles baseline évalués sur test)
- 15 : stabilité des importances de permutation entre folds
- 16 : synthèse de toutes les expérimentations
Plus : audit des quasi-doublons train/test, robustesse au bruit, test de McNemar.
"""
import pandas as pd
import numpy as np
import os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (train_test_split, StratifiedKFold, learning_curve,
                                      validation_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (f1_score, accuracy_score, confusion_matrix,
                              log_loss, brier_score_loss)
from scipy import stats as scistats

np.random.seed(42)
sns.set_theme(style="whitegrid", palette="colorblind")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "font.size": 10,
                     "axes.titlesize": 11, "axes.labelsize": 10,
                     "savefig.bbox": "tight", "axes.unicode_minus": False})

BASE = "/home/z/my-project/download/SMART_STARTUP_AQUATECH"
FIG = os.path.join(BASE, "figures")
RES = os.path.join(BASE, "results")

df = pd.read_csv("/home/z/my-project/scripts/outputs/data_audit.csv")
features = [c for c in df.columns if c != "Water_Quality"]
X = df[features]; y = df["Water_Quality"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

SHORT = {c: c.replace("_mgL", "").replace("_noL", "").replace("_cm", "") for c in features}

# Modèle final retenu : RF(100) baseline
rf_final = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
y_pred_final = rf_final.predict(X_test)
proba_final = rf_final.predict_proba(X_test)
dt_vis = DecisionTreeClassifier(max_depth=5, random_state=42).fit(X_train, y_train)

# ==================================================================
# Figure 09 : importances RF (impureté + permutation sur le test)
# ==================================================================
imp_imp = pd.Series(rf_final.feature_importances_, index=features).sort_values(ascending=False)
perm = permutation_importance(rf_final, X_test, y_test, n_repeats=30,
                              random_state=42, scoring="f1_macro", n_jobs=-1)
perm_mean = pd.Series(perm.importances_mean, index=features)
perm_order_features = perm_mean.sort_values(ascending=False).index
perm_pos = [features.index(c) for c in perm_order_features]

fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
ax = axes[0]
imp_imp.plot.barh(ax=ax, color="#2a9d8f", edgecolor="black", linewidth=0.5)
ax.invert_yaxis()
ax.set_xlabel("Importance (impureté, moyenne des 100 arbres)")
ax.set_title("Importances d'impureté (Gini) du Random Forest final")
ax.set_ylabel("")
ax = axes[1]
ax.boxplot(perm.importances[perm_pos].T, vert=False,
           tick_labels=[SHORT[c] for c in perm_order_features],
           patch_artist=True, boxprops=dict(facecolor="#8ecae6"),
           medianprops=dict(color="#d62828"))
ax.axvline(0, color="gray", linewidth=0.8)
ax.set_xlabel("Baisse de F1 macro quand la variable est permutée (test, 30 répétitions)")
ax.set_title("Importance de permutation calculée sur le jeu de test")
fig.suptitle("Explicabilité du Random Forest final : deux mesures complémentaires d'importance des variables", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(FIG, "09_feature_importance_rf.png"))
plt.close(fig)
pd.DataFrame({"impurete": imp_imp, "permutation_moy": perm_mean,
              "permutation_std": perm.importances_std}).to_csv(
    os.path.join(RES, "feature_importances_rf.csv"))
print("Figure 09 enregistrée.")

# ==================================================================
# Figure 10 : arbre de décision (profondeur imposée 5)
# ==================================================================
fig, ax = plt.subplots(figsize=(22, 12))
plot_tree(dt_vis, feature_names=features, class_names=["Classe 0", "Classe 1", "Classe 2"],
          filled=True, rounded=True, fontsize=7, impurity=True, ax=ax)
ax.set_title("Arbre de décision de la baseline (max_depth = 5, criterion = gini, random_state = 42) — entraîné sur 3 440 observations", fontsize=13)
fig.savefig(os.path.join(FIG, "10_arbre_decision_visuel.png"))
plt.close(fig)
print("Figure 10 enregistrée.")

# ==================================================================
# Figure 11 : courbes d'apprentissage
# ==================================================================
models_lc = {
    "Random Forest (100)": RandomForestClassifier(100, random_state=42),
    "Arbre (prof=5)": DecisionTreeClassifier(max_depth=5, random_state=42),
    "KNN (k=5)+Std": Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(5))]),
    "GaussianNB": GaussianNB(var_smoothing=1e-9),
    "Régression logistique": Pipeline([("scaler", StandardScaler()),
                                        ("lr", __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression(max_iter=1000, random_state=42))]),
}
fig, axes = plt.subplots(1, 5, figsize=(21, 4.3))
sizes = np.linspace(0.1, 1.0, 8)
for ax, (name, model) in zip(axes, models_lc.items()):
    ts, tr_scores, va_scores = learning_curve(model, X_train, y_train, train_sizes=sizes,
                                              cv=SKF, scoring="f1_macro", n_jobs=-1,
                                              shuffle=True, random_state=42)
    ax.plot(ts, tr_scores.mean(axis=1), "o-", color="#d62828", label="Entraînement")
    ax.plot(ts, va_scores.mean(axis=1), "s-", color="#1d3557", label="Validation croisée")
    ax.fill_between(ts, va_scores.mean(axis=1) - va_scores.std(axis=1),
                    va_scores.mean(axis=1) + va_scores.std(axis=1), alpha=0.15, color="#1d3557")
    ax.set_title(name, fontsize=10)
    ax.set_xlabel("Taille de l'échantillon d'entraînement")
    ax.set_ylabel("F1 macro")
    ax.set_ylim(0.55, 1.03)
    ax.legend(fontsize=8, loc="lower right")
fig.suptitle("Courbes d'apprentissage : évolution du F1 macro selon la taille du jeu d'entraînement (5 folds stratifiés)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(os.path.join(FIG, "11_courbes_apprentissage.png"))
plt.close(fig)
print("Figure 11 enregistrée.")

# ==================================================================
# Figure 12 : courbes de validation (k du KNN, profondeur de l'arbre)
# ==================================================================
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
ax = axes[0]
ks = list(range(1, 22, 2))
tr_k, va_k = validation_curve(Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())]),
                              X_train, y_train, param_name="knn__n_neighbors", param_range=ks,
                              cv=SKF, scoring="f1_macro", n_jobs=-1)
ax.plot(ks, tr_k.mean(axis=1), "o-", color="#d62828", label="Entraînement")
ax.plot(ks, va_k.mean(axis=1), "s-", color="#1d3557", label="Validation croisée")
ax.fill_between(ks, va_k.mean(axis=1)-va_k.std(axis=1), va_k.mean(axis=1)+va_k.std(axis=1),
                alpha=0.15, color="#1d3557")
ax.axvline(5, color="gray", linestyle=":", label="k = 5 imposé")
ax.set_xlabel("Nombre de voisins k"); ax.set_ylabel("F1 macro")
ax.set_title("Validation croisée : choix de k (KNN + StandardScaler)")
ax.legend(fontsize=8)
ax = axes[1]
depths = list(range(1, 16))
tr_d, va_d = validation_curve(DecisionTreeClassifier(random_state=42),
                              X_train, y_train, param_name="max_depth", param_range=depths,
                              cv=SKF, scoring="f1_macro", n_jobs=-1)
ax.plot(depths, tr_d.mean(axis=1), "o-", color="#d62828", label="Entraînement")
ax.plot(depths, va_d.mean(axis=1), "s-", color="#1d3557", label="Validation croisée")
ax.fill_between(depths, va_d.mean(axis=1)-va_d.std(axis=1), va_d.mean(axis=1)+va_d.std(axis=1),
                alpha=0.15, color="#1d3557")
ax.axvline(5, color="gray", linestyle=":", label="profondeur 5 imposée")
ax.set_xlabel("Profondeur maximale de l'arbre"); ax.set_ylabel("F1 macro")
ax.set_title("Validation croisée : profondeur de l'arbre de décision")
ax.legend(fontsize=8)
fig.suptitle("Courbes de validation : diagnostic de sous-apprentissage et de sur-apprentissage", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.9])
fig.savefig(os.path.join(FIG, "12_courbes_validation.png"))
plt.close(fig)
print("Figure 12 enregistrée.")

# ==================================================================
# Figure 13 : analyse des erreurs + calibration (modèle final RF)
# ==================================================================
err_mask = y_pred_final != y_test
err_df = X_test[err_mask].copy()
err_df["classe_reelle"] = y_test[err_mask]
err_df["classe_predite"] = y_pred_final[err_mask]
err_df["proba_max"] = proba_final[err_mask].max(axis=1)
err_df.to_csv(os.path.join(RES, "erreurs_modele_final.csv"), index=False)

pairs_err = pd.DataFrame({"vraie": y_test[err_mask], "predite": y_pred_final[err_mask]}) \
    .groupby(["vraie", "predite"]).size().reset_index(name="n")

fig = plt.figure(figsize=(15, 4.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1.15])
ax = fig.add_subplot(gs[0])
labels = [f"{int(r.vraie)}→{int(r.predite)}" for _, r in pairs_err.iterrows()]
ax.bar(labels, pairs_err["n"].values, color="#d1495b", edgecolor="black")
for i, n in enumerate(pairs_err["n"].values):
    ax.text(i, n + 0.06, str(int(n)), ha="center")
ax.set_xlabel("Erreur : classe réelle → classe prédite")
ax.set_ylabel("Nombre d'observations")
ax.set_title(f"Erreurs du modèle final sur le test (n = {int(err_mask.sum())} / 860)")
ax.set_ylim(0, max(pairs_err["n"]) + 1.2)
ax = fig.add_subplot(gs[1])
maxp = proba_final.max(axis=1)
bins = np.linspace(0.33, 1.0, 15)
ax.hist(maxp[~err_mask], bins=bins, alpha=0.65, color="#2a9d8f", label="Prédictions correctes", density=True)
ax.hist(maxp[err_mask], bins=bins, alpha=0.65, color="#d1495b", label="Erreurs", density=True)
ax.set_xlabel("Confiance du modèle (probabilité maximale prédite)")
ax.set_ylabel("Densité")
ax.set_title("Incertitude : confiance des prédictions selon leur correction")
ax.legend(fontsize=8)
ax = fig.add_subplot(gs[2])
# Diagramme de fiabilité macro (confiance vs exactitude par quantile)
n_bins = 10
quantiles = np.quantile(maxp, np.linspace(0, 1, n_bins + 1))
quantiles[-1] += 1e-9
accs, confs = [], []
for i in range(n_bins):
    m = (maxp >= quantiles[i]) & (maxp < quantiles[i + 1])
    if m.sum() > 0:
        accs.append((~err_mask[m]).mean())
        confs.append(maxp[m].mean())
ax.plot([0, 1], [0, 1], "--", color="gray", label="Calibration parfaite")
ax.plot(confs, accs, "o-", color="#1d3557", label="Modèle final (RF)")
ax.set_xlabel("Confiance moyenne prédite")
ax.set_ylabel("Proportion de prédictions correctes")
ax.set_title("Diagramme de fiabilité (10 quantiles de confiance)")
ax.legend(fontsize=8)
fig.suptitle("Analyse des erreurs et de l'incertitude du modèle final (Random Forest baseline)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.9])
fig.savefig(os.path.join(FIG, "13_analyse_erreurs.png"))
plt.close(fig)
print("Figure 13 enregistrée.")

# Mesures de calibration et incertitude
ll = log_loss(y_test, proba_final)
oh = np.eye(3)[y_test.values]
brier_multiclass = np.mean([brier_score_loss(oh[:, k], proba_final[:, k]) for k in range(3)])
acc_conf = (~err_mask)[(maxp >= 0.99)].mean() if (maxp >= 0.99).any() else np.nan
print(f"Log-loss = {ll:.4f} | Brier multiclasse (moyenne OvR) = {brier_multiclass:.4f}")
print(f"Part des prédictions avec confiance >= 0,99 : {(maxp>=0.99).mean():.3f} ; exactitude sur celles-ci : {acc_conf:.4f}")

# ==================================================================
# Figure 14 : intervalles de confiance bootstrap (5 baseline, test)
# ==================================================================
from sklearn.linear_model import LogisticRegression
base_models = {
    "KNN (k=5)": Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(5))]),
    "Régression logistique": Pipeline([("scaler", StandardScaler()),
                                        ("lr", LogisticRegression(max_iter=1000, random_state=42))]),
    "Arbre (prof=5)": DecisionTreeClassifier(max_depth=5, random_state=42),
    "GaussianNB": GaussianNB(var_smoothing=1e-9),
    "Random Forest (100)": RandomForestClassifier(100, random_state=42),
}
preds_test = {}
for name, m in base_models.items():
    m.fit(X_train, y_train)
    preds_test[name] = m.predict(X_test)

rng = np.random.default_rng(42)
B = 1000
boot = {name: [] for name in base_models}
idx_all = np.arange(len(y_test))
for b in range(B):
    idx = rng.choice(idx_all, size=len(y_test), replace=True)
    yt = y_test.values[idx]
    for name, yp in preds_test.items():
        if len(np.unique(yt)) < 3:
            continue
        boot[name].append(f1_score(yt, yp[idx], average="macro"))
boot_stats = {name: (np.mean(v), np.percentile(v, 2.5), np.percentile(v, 97.5))
              for name, v in boot.items()}

fig, ax = plt.subplots(figsize=(10, 4.8))
names = list(boot_stats)
means = [boot_stats[n][0] for n in names]
lo = [boot_stats[n][1] for n in names]
hi = [boot_stats[n][2] for n in names]
colors = ["#8ecae6"] * 4 + ["#d1495b"]
bars = ax.bar(names, means, color=colors, edgecolor="black", linewidth=0.7)
ax.errorbar(names, means, yerr=[np.array(means) - np.array(lo), np.array(hi) - np.array(means)],
            fmt="none", ecolor="black", capsize=5, linewidth=1.2)
for b, m_, lo_, hi_ in zip(bars, means, lo, hi):
    ax.text(b.get_x() + b.get_width() / 2, hi_ + 0.006,
            f"{m_:.3f}\n[{lo_:.3f} ; {hi_:.3f}]", ha="center", fontsize=8)
ax.set_ylabel("F1 macro (bootstrap du jeu de test, B = 1000)")
ax.set_ylim(0.75, 1.04)
ax.set_title("F1 macro sur le test et intervalles de confiance à 95 % (bootstrap des prédictions)")
plt.xticks(fontsize=9)
fig.savefig(os.path.join(FIG, "14_intervalles_confiance_bootstrap.png"))
plt.close(fig)
print("Figure 14 enregistrée.")
pd.DataFrame({"modele": names, "f1_macro_moy_bootstrap": means,
              "ic95_basse": lo, "ic95_haute": hi}).to_csv(
    os.path.join(RES, "bootstrap_intervalles.csv"), index=False)

# ==================================================================
# Figure 15 : stabilité des importances de permutation entre folds
# ==================================================================
perm_folds = []
for k, (tr_idx, va_idx) in enumerate(SKF.split(X_train, y_train)):
    rf_k = RandomForestClassifier(100, random_state=42).fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
    pk = permutation_importance(rf_k, X_train.iloc[va_idx], y_train.iloc[va_idx],
                                n_repeats=10, random_state=42, scoring="f1_macro", n_jobs=-1)
    for i, c in enumerate(features):
        perm_folds.append({"fold": k + 1, "variable": c, "importance": pk.importances_mean[i]})
perm_df = pd.DataFrame(perm_folds)
order = perm_df.groupby("variable")["importance"].median().sort_values(ascending=False).index

fig, ax = plt.subplots(figsize=(10, 5.2))
sns.boxplot(data=perm_df, y="variable", x="importance", order=order, ax=ax,
            color="#8ecae6", medianprops=dict(color="#d62828"))
ax.axvline(0, color="gray", linewidth=0.8)
ax.set_yticklabels([SHORT[c] for c in order])
ax.set_xlabel("Baisse de F1 macro sur le fold de validation (moyenne de 10 permutations)")
ax.set_ylabel("")
ax.set_title("Stabilité des importances de permutation du Random Forest entre les 5 folds")
fig.savefig(os.path.join(FIG, "15_stabilite_importances.png"))
plt.close(fig)
perm_df.to_csv(os.path.join(RES, "permutation_importance_stabilite.csv"), index=False)
print("Figure 15 enregistrée.")

# ==================================================================
# Audit complémentaire : quasi-doublons train/test
# ==================================================================
from sklearn.preprocessing import StandardScaler as SS
sc = SS().fit(X_train)
Xtr_s, Xte_s = sc.transform(X_train), sc.transform(X_test)
dmins = ((Xte_s[:, None, :] - Xtr_s[None, :, :]) ** 2).sum(axis=2).min(axis=1) ** 0.5
q = np.quantile(dmins, [0.05, 0.25, 0.5, 0.75, 0.95])
print("\nDistances euclidiennes standardisées test -> train le plus proche :")
print(f"  min={dmins.min():.4f}  q05={q[0]:.3f}  médiane={q[2]:.3f}  max={dmins.max():.3f}")
print(f"  part des points de test à distance < 0,1 d'un point du train : {(dmins < 0.1).mean():.4f}")

# ==================================================================
# Robustesse aux petites perturbations des mesures
# ==================================================================
stds = X_train.std().values
robust_rows = []
for pct in [0.0, 0.01, 0.02, 0.05, 0.10]:
    rngn = np.random.default_rng(42)
    Xn = X_test.values + rngn.normal(0, pct * stds, size=X_test.shape)
    f1n = f1_score(y_test, rf_final.predict(Xn), average="macro")
    robust_rows.append({"bruit_relatif": pct, "f1_macro_test": f1n})
    print(f"  Bruit gaussien {pct*100:.0f} % de l'écart-type -> F1 macro test = {f1n:.4f}")
pd.DataFrame(robust_rows).to_csv(os.path.join(RES, "robustesse_bruit.csv"), index=False)

# ==================================================================
# Test de McNemar : RF final vs arbre (2e meilleure baseline)
# ==================================================================
dt_pred = preds_test["Arbre (prof=5)"]
ok_rf = (y_pred_final == y_test); ok_dt = (dt_pred == y_test.values)
b01 = int((ok_rf & ~ok_dt).sum()); b10 = int((~ok_rf & ok_dt).sum())
stat_m, p_m = None, None
if b01 + b10 > 0:
    from statsmodels.stats.contingency_tables import mcnemar
    res_m = mcnemar([[int((ok_rf & ok_dt).sum()), b01], [b10, int((~ok_rf & ~ok_dt).sum())]], exact=False, correction=True)
    stat_m, p_m = res_m.statistic, res_m.pvalue
print(f"McNemar RF vs arbre : RF seul correct {b01}, arbre seul correct {b10} -> p = {p_m:.2e}")

# ==================================================================
# Figure 16 : synthèse des expérimentations
# ==================================================================
exp14 = pd.read_csv(os.path.join(RES, "experiments_v1_v4.csv"))
exp57 = pd.read_csv(os.path.join(RES, "experiments_v5_v7.csv"))
all_exp = pd.concat([exp14, exp57], ignore_index=True)
all_exp["etiquette"] = all_exp["version"].astype(str) + " · " + all_exp["modele"].astype(str)
all_exp = all_exp.sort_values("f1_macro_cv_moy", ascending=True)

fig, ax = plt.subplots(figsize=(11, 8.5))
colors16 = {"V0": "#d1495b", "V7": "#d1495b", "V7-final": "#d1495b"}
cols = [colors16.get(v, "#8ecae6") for v in all_exp["version"]]
ax.barh(all_exp["etiquette"], all_exp["f1_macro_cv_moy"],
        xerr=all_exp["f1_macro_cv_std"], color=cols, edgecolor="black", linewidth=0.5,
        error_kw=dict(ecolor="black", capsize=3))
ax.axvline(f1_base_folds_mean := 0.9922, color="#d1495b", linestyle="--", linewidth=1.3,
           label="Baseline officielle RF(100) : 0,9922")
ax.set_xlabel("F1 macro en validation croisée (moyenne ± écart-type, 5 folds stratifiés)")
ax.set_title("Synthèse des expérimentations V0 à V7 : toutes les variantes testées\n(rouge : baseline officielle et pipeline final retenus)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=True)
ax.tick_params(axis="y", labelsize=8)
fig.savefig(os.path.join(FIG, "16_synthese_experimentations.png"))
plt.close(fig)
print("Figure 16 enregistrée.")

# Sauvegarde d'agrégats utiles au rapport
diag = {
    "log_loss": float(ll), "brier_multiclass_ovr": float(brier_multiclass),
    "part_confiance_099": float((maxp >= 0.99).mean()),
    "exactitude_si_confiance_099": float(acc_conf),
    "n_erreurs_test": int(err_mask.sum()),
    "distances_test_train_min": float(dmins.min()),
    "part_test_proche_train_d0_1": float((dmins < 0.1).mean()),
    "mcnemar_rf_vs_dt": {"rf_seul_correct": b01, "dt_seul_correct": b10, "p_value": float(p_m)},
    "robustesse_bruit": robust_rows,
}
with open(os.path.join(RES, "diagnostics_summary.json"), "w", encoding="utf-8") as f:
    json.dump(diag, f, indent=2, ensure_ascii=False)
print("Diagnostics sauvegardés.")
