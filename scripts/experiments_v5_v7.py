"""
V5 : optimisation GridSearchCV (f1_macro, StratifiedKFold(5, shuffle, rs42), train uniquement)
V6 : modèles complémentaires (ExtraTrees, GradientBoosting, HistGB, Voting)
V7 : sélection finale + comparaison appariée vs baseline + CV imbriquée + test unique.
Sorties : results/experiments_v5_v7.csv, results/gridsearch_best_params.json,
          results/final_model_evaluation.json
"""
import pandas as pd
import numpy as np
import os, time, json
from sklearn.model_selection import (train_test_split, StratifiedKFold, GridSearchCV,
                                     cross_val_score, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                               GradientBoostingClassifier, HistGradientBoostingClassifier,
                               VotingClassifier)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from scipy import stats as scistats

np.random.seed(42)
BASE = "/home/z/my-project/download/SMART_STARTUP_AQUATECH"
RES = os.path.join(BASE, "results")

df = pd.read_csv("/home/z/my-project/scripts/outputs/data_audit.csv")
features = [c for c in df.columns if c != "Water_Quality"]
X = df[features]; y = df["Water_Quality"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rows, best_params, gs_results = [], {}, {}

def f1_train_of(model):
    from sklearn.metrics import f1_score as f1s
    ytr_pred = model.predict(X_train)
    return f1s(y_train, ytr_pred, average="macro")

def add_row(version, hypothesis, model_name, f1_cv_m, f1_cv_s, acc_cv=None, acc_cv_s=None,
            f1_train=None, test_eval=None, gain=None, decision=""):
    rows.append({"version": version, "hypothese": hypothesis, "modele": model_name,
                 "f1_macro_cv_moy": f1_cv_m, "f1_macro_cv_std": f1_cv_s,
                 "accuracy_cv_moy": acc_cv, "accuracy_cv_std": acc_cv_s,
                 "f1_macro_train": f1_train,
                 "ecart_train_cv": (f1_train - f1_cv_m) if (f1_train is not None and f1_cv_m is not None) else None,
                 "accuracy_test": test_eval[0] if test_eval else None,
                 "f1_macro_test": test_eval[1] if test_eval else None,
                 "gain_f1_cv_vs_baseline": gain, "decision": decision})

# ---- Baseline RF sur les folds (référence pour la comparaison appariée) ----
rf_base = RandomForestClassifier(n_estimators=100, random_state=42)
f1_base_folds = cross_val_score(rf_base, X_train, y_train, cv=SKF, scoring="f1_macro", n_jobs=-1)
acc_base_folds = cross_val_score(rf_base, X_train, y_train, cv=SKF, scoring="accuracy", n_jobs=-1)
add_row("V0", "Baseline officielle RF(100) — évaluation test imposée par le protocole", "RF(100)",
        f1_base_folds.mean(), f1_base_folds.std(), acc_base_folds.mean(), acc_base_folds.std(),
        None, test_eval=(0.9872, 0.9873), gain=0.0, decision="Baseline conservée (référence)")
print(f"Baseline RF : CV F1 macro = {f1_base_folds.mean():.4f} ± {f1_base_folds.std():.4f}")
print(f"folds : {np.round(f1_base_folds, 4)}\n")

# ======================= V5 : GridSearchCV =======================================
def run_gs(name, pipe, grid, note=""):
    t0 = time.time()
    gs = GridSearchCV(pipe, grid, cv=SKF, scoring="f1_macro", n_jobs=-1, refit=True)
    gs.fit(X_train, y_train)
    gs_results[name] = {
        "best_cv_f1_macro": float(gs.cv_results_["mean_test_score"][gs.best_index_]),
        "std_cv_f1_macro": float(gs.cv_results_["std_test_score"][gs.best_index_]),
        "n_combinaisons": int(len(gs.cv_results_["mean_test_score"])),
        "duree_s": round(time.time() - t0, 1),
        "best_params": {k: (str(v)) for k, v in gs.best_params_.items()},
        "note": note}
    print(f"  GS {name:12s}: F1 CV = {gs_results[name]['best_cv_f1_macro']:.4f} ± "
          f"{gs_results[name]['std_cv_f1_macro']:.4f} | {gs.best_params_} | {gs_results[name]['duree_s']}s")
    return gs.best_estimator_

print("=== V5 : GridSearchCV (train uniquement, 5 folds stratifiés, scoring=f1_macro) ===")

knn_opt = run_gs("KNN",
    Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())]),
    {"scaler": [StandardScaler(), RobustScaler()],
     "model__n_neighbors": [3, 5, 7, 9, 11, 13, 15, 17, 21],
     "model__weights": ["uniform", "distance"],
     "model__metric": ["euclidean", "manhattan"]},
    note="grille : 2 scalers x 9 k x 2 pondérations x 2 métriques")

lr_opt = run_gs("LogReg",
    Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000, random_state=42))]),
    {"model__C": [0.01, 0.1, 1, 10, 100], "model__penalty": ["l2"]},
    note="grille : 5 valeurs de C, pénalité l2")

dt_opt = run_gs("DecisionTree",
    DecisionTreeClassifier(random_state=42),
    {"max_depth": [3, 5, 7, 9, 11, None], "min_samples_leaf": [1, 5, 10, 20],
     "criterion": ["gini", "entropy"]},
    note="grille : 6 profondeurs x 4 min_samples_leaf x 2 critères")

nb_opt = run_gs("GaussianNB", GaussianNB(),
    {"var_smoothing": list(np.logspace(-11, -4, 8))},
    note="grille : 8 valeurs de var_smoothing (1e-11 à 1e-4)")

rf_opt = run_gs("RandomForest", RandomForestClassifier(random_state=42),
    {"n_estimators": [100, 250], "max_features": ["sqrt", "log2", None],
     "min_samples_leaf": [1, 2, 5]},
    note="grille : 2 x 3 x 3 = 18 combinaisons")

for name, model in [("KNN", knn_opt), ("LogReg", lr_opt), ("DecisionTree", dt_opt),
                    ("GaussianNB", nb_opt), ("RandomForest", rf_opt)]:
    add_row(f"V5-{name}", f"Optimisation GridSearchCV du modèle {name} (train uniquement)",
            f"{name} optimisé", gs_results[name]["best_cv_f1_macro"], gs_results[name]["std_cv_f1_macro"],
            None, None, f1_train_of(model), None,
            gain=gs_results[name]["best_cv_f1_macro"] - f1_base_folds.mean(),
            decision="à comparer à la baseline (voir V7)")

# ======================= V6 : modèles complémentaires ============================
print("\n=== V6 : modèles complémentaires (validation croisée, train uniquement) ===")
complements = {
    "ExtraTrees(300)": ExtraTreesClassifier(n_estimators=300, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
    "HistGradBoosting": HistGradientBoostingClassifier(random_state=42),
    "Voting (RF+ET+GB, soft)": VotingClassifier(
        estimators=[("rf", RandomForestClassifier(100, random_state=42)),
                     ("et", ExtraTreesClassifier(100, random_state=42)),
                     ("gb", GradientBoostingClassifier(random_state=42))],
        voting="soft"),
}
comp_scores = {}
for name, model in complements.items():
    t0 = time.time()
    f1_folds = cross_val_score(model, X_train, y_train, cv=SKF, scoring="f1_macro", n_jobs=-1)
    acc_folds = cross_val_score(model, X_train, y_train, cv=SKF, scoring="accuracy", n_jobs=-1)
    model.fit(X_train, y_train)
    comp_scores[name] = {"f1_cv_moy": float(f1_folds.mean()), "f1_cv_std": float(f1_folds.std()),
                         "acc_cv_moy": float(acc_folds.mean()), "duree_s": round(time.time() - t0, 1)}
    add_row(f"V6", f"Modèle complémentaire {name} (au-delà des 5 modèles imposés)", name,
            f1_folds.mean(), f1_folds.std(), acc_folds.mean(), acc_folds.std(),
            f1_train_of(model), None, gain=f1_folds.mean() - f1_base_folds.mean(),
            decision="à comparer (voir V7)")
    print(f"  {name:28s}: F1 CV = {f1_folds.mean():.4f} ± {f1_folds.std():.4f} ({comp_scores[name]['duree_s']}s)")

# ======================= V7 : sélection finale ===================================
print("\n=== V7 : sélection finale ===")

# Meilleur pipeline candidat par CV : comparer toutes les versions
all_cv = {("RF(100)", "V0"): (f1_base_folds.mean(), f1_base_folds.std())}
for name in ["KNN", "LogReg", "DecisionTree", "GaussianNB", "RandomForest"]:
    all_cv[(f"{name} optimisé", f"V5-{name}")] = (gs_results[name]["best_cv_f1_macro"],
                                                   gs_results[name]["std_cv_f1_macro"])
for name, sc in comp_scores.items():
    all_cv[(name, "V6")] = (sc["f1_cv_moy"], sc["f1_cv_std"])

ranking = sorted(all_cv.items(), key=lambda kv: -kv[1][0])
print("Classement par F1 macro CV :")
for (name, ver), (m, s) in ranking:
    print(f"  {name:28s} [{ver:15s}] : {m:.4f} ± {s:.4f}")

# Le candidat nº1 est-il meilleur que la baseline RF de façon APPARIÉE ?
best_name, best_ver = ranking[0][0]
print(f"\nCandidat nº1 : {best_name} ({best_ver})")
if best_name == "RF(100)":
    print("La baseline RF reste le meilleur pipeline selon la CV. Aucune adoption d'un pipeline optimisé nécessaire.")
    final_model = rf_base
    final_name = "RandomForest(100) — baseline officielle"
    paired_f1_best = f1_base_folds
else:
    # reconstruire le pipeline du candidat avec ses meilleurs hyperparamètres
    cand = {"KNN": knn_opt, "LogReg": lr_opt, "DecisionTree": dt_opt,
            "GaussianNB": nb_opt, "RandomForest": rf_opt}.get(best_name)
    if cand is None:
        cand = complements[best_name]
    paired_f1_best = cross_val_score(cand, X_train, y_train, cv=SKF, scoring="f1_macro", n_jobs=-1)
    diff = paired_f1_best - f1_base_folds
    stat, p_w = scistats.wilcoxon(paired_f1_best, f1_base_folds)
    t_stat, p_t = scistats.ttest_rel(paired_f1_best, f1_base_folds)
    print(f"Différence appariée par fold : {np.round(diff, 4)}")
    print(f"Test de Wilcoxon apparié : stat={stat:.3f}, p={p_w:.4f} | t apparié : p={p_t:.4f}")
    if p_w < 0.05 and diff.mean() > 0:
        final_model = cand
        final_name = f"{best_name} optimisé"
        decision = f"Retenu : gain CV apparié significatif (+{diff.mean():.4f}, p={p_w:.4f})"
    else:
        final_model = rf_base
        final_name = "RandomForest(100) — baseline officielle"
        decision = f"Refusé : gain non significatif (p={p_w:.4f}) — la baseline est retenue (parcimonie)"
    print("Décision :", decision)
    add_row("V7", f"Comparaison appariée {best_name} vs baseline RF sur les 5 mêmes folds", best_name,
            paired_f1_best.mean(), paired_f1_best.std(), None, None, None, None,
            gain=paired_f1_best.mean() - f1_base_folds.mean(), decision=decision)

# ---- Validation croisée imbriquée (grille compacte RF pour raisons de coût) ----
print("\nCV imbriquée (5 externe x 5 interne, grille RF compacte) — estimation non biaisée du protocole complet :")
t0 = time.time()
outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
nested_scores = []
compact_grid = {"n_estimators": [100, 250], "max_features": ["sqrt", None], "min_samples_leaf": [1]}
for k, (tr_idx, te_idx) in enumerate(outer.split(X_train, y_train)):
    gs_n = GridSearchCV(RandomForestClassifier(random_state=42), compact_grid,
                        cv=inner, scoring="f1_macro", n_jobs=-1)
    gs_n.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
    sc = f1_score(y_train.iloc[te_idx], gs_n.best_estimator_.predict(X_train.iloc[te_idx]), average="macro")
    nested_scores.append(sc)
    print(f"  fold {k+1}: params={gs_n.best_params_} -> F1 macro = {sc:.4f}")
nested_scores = np.array(nested_scores)
print(f"CV imbriquée : F1 macro = {nested_scores.mean():.4f} ± {nested_scores.std():.4f} ({time.time()-t0:.0f}s)")

# ---- Évaluation FINALE UNIQUE du pipeline sélectionné sur le test intact ----
print(f"\nÉvaluation finale sur le test (n=860) du pipeline sélectionné : {final_name}")
final_model.fit(X_train, y_train)
y_pred_final = final_model.predict(X_test)
acc_f = accuracy_score(y_test, y_pred_final)
prec_f = precision_score(y_test, y_pred_final, average="macro")
rec_f = recall_score(y_test, y_pred_final, average="macro")
f1_f = f1_score(y_test, y_pred_final, average="macro")
cm_final = confusion_matrix(y_test, y_pred_final, labels=[0, 1, 2])
print(f"  Accuracy={acc_f:.4f}  Précision macro={prec_f:.4f}  Rappel macro={rec_f:.4f}  F1 macro={f1_f:.4f}")
print("  Matrice de confusion :\n", cm_final)
add_row("V7-final", f"Évaluation finale unique sur le test intact du pipeline sélectionné : {final_name}",
        final_name, paired_f1_best.mean(), paired_f1_best.std(), None, None,
        f1_train_of(final_model), test_eval=(acc_f, f1_f), gain=None,
        decision="Pipeline final retenu")

# Écart entraînement-test du pipeline final
ytr_pred = final_model.predict(X_train)
acc_tr_f = accuracy_score(y_train, ytr_pred)
f1_tr_f = f1_score(y_train, ytr_pred, average="macro")
print(f"  (train : acc={acc_tr_f:.4f}, F1 macro={f1_tr_f:.4f} ; écart acc train-test={acc_tr_f-acc_f:.4f})")

# ======================= Sauvegardes =============================================
exp_df = pd.DataFrame(rows)
exp_df.to_csv(os.path.join(RES, "experiments_v5_v7.csv"), index=False)
with open(os.path.join(RES, "gridsearch_best_params.json"), "w", encoding="utf-8") as f:
    json.dump(gs_results, f, indent=2, ensure_ascii=False)
final_eval = {
    "pipeline_final": final_name,
    "hyperparametres": {k: str(v) for k, v in final_model.get_params(deep=False).items()} if not isinstance(final_model, Pipeline) else "voir notebook",
    "accuracy_test": float(acc_f), "precision_macro_test": float(prec_f),
    "recall_macro_test": float(rec_f), "f1_macro_test": float(f1_f),
    "accuracy_train": float(acc_tr_f), "f1_macro_train": float(f1_tr_f),
    "matrice_confusion_test": cm_final.tolist(),
    "cv_imbriquee_f1_macro_moy": float(nested_scores.mean()),
    "cv_imbriquee_f1_macro_std": float(nested_scores.std()),
    "f1_base_folds": f1_base_folds.round(5).tolist(),
    "f1_final_folds": paired_f1_best.round(5).tolist(),
}
with open(os.path.join(RES, "final_model_evaluation.json"), "w", encoding="utf-8") as f:
    json.dump(final_eval, f, indent=2, ensure_ascii=False)

# Sauvegarder le modèle final pour les diagnostics
pd.to_pickle({"final_model": final_model, "final_name": final_name,
              "y_pred_final": y_pred_final, "cm_final": cm_final},
             "/home/z/my-project/scripts/outputs/final_model.pkl")
print("\nSauvegardes effectuées : experiments_v5_v7.csv, gridsearch_best_params.json, final_model_evaluation.json")
