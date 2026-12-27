"""
V0 — BASELINE OFFICIELLE (conforme au cahier pédagogique).
5 modèles imposés, protocole 80/20 stratifié, random_state=42.
Sorties : model_metrics.csv, cross_validation.csv, matrices de confusion,
figures 07 et 08, métadonnées.
"""
import pandas as pd
import numpy as np
import json, os, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)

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
X = df[features]
y = df["Water_Quality"]

# ------------------------------------------------------------------
# Séparation stratifiée imposée
# ------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(f"X_train: {X_train.shape}  X_test: {X_test.shape}")
print(f"y_train: {y_train.shape}  y_test: {y_test.shape}")
print("Répartition y_train :", dict(y_train.value_counts().sort_index()))
print("Répartition y_test  :", dict(y_test.value_counts().sort_index()))

# ------------------------------------------------------------------
# Modèles de la baseline (hyperparamètres imposés par le cahier)
# ------------------------------------------------------------------
models = {
    "KNN (k=5)": Pipeline([("scaler", StandardScaler()),
                           ("knn", KNeighborsClassifier(n_neighbors=5))]),
    "Régression logistique": Pipeline([("scaler", StandardScaler()),
                                       ("lr", LogisticRegression(max_iter=1000, random_state=42))]),
    "Arbre de décision (prof=5)": DecisionTreeClassifier(max_depth=5, random_state=42),
    "GaussianNB": GaussianNB(var_smoothing=1e-9),
    "Random Forest (100 arbres)": RandomForestClassifier(n_estimators=100, random_state=42),
}

SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows_metrics, rows_cv, cms = [], [], {}
t_start = time.time()

for name, model in models.items():
    t0 = time.time()
    model.fit(X_train, y_train)
    y_pred_train = model.predict(X_train)
    y_pred = model.predict(X_test)
    acc_tr = accuracy_score(y_train, y_pred_train)
    f1_tr = f1_score(y_train, y_pred_train, average="macro")

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro")
    rec = recall_score(y_test, y_pred, average="macro")
    f1m = f1_score(y_test, y_pred, average="macro")
    rows_metrics.append({"modele": name, "accuracy_test": acc, "precision_macro": prec,
                         "recall_macro": rec, "f1_macro": f1m,
                         "accuracy_train": acc_tr, "f1_macro_train": f1_tr,
                         "ecart_acc_train_test": acc_tr - acc,
                         "temps_fit_s": time.time() - t0})

    # Validation croisée sur l'entraînement uniquement
    cvres = cross_validate(model, X_train, y_train, cv=SKF,
                           scoring=["accuracy", "f1_macro"], n_jobs=-1, return_train_score=False)
    rows_cv.append({"modele": name,
                    "f1_macro_cv_moy": cvres["test_f1_macro"].mean(),
                    "f1_macro_cv_std": cvres["test_f1_macro"].std(),
                    "accuracy_cv_moy": cvres["test_accuracy"].mean(),
                    "accuracy_cv_std": cvres["test_accuracy"].std(),
                    "f1_folds": np.round(cvres["test_f1_macro"], 4).tolist()})

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    cms[name] = cm
    np.savetxt(os.path.join(RES, "confusion_matrices", f"cm_{name.split(' ')[0].lower()}.csv"),
               cm, fmt="%d", delimiter=",")
    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred, target_names=["Classe 0", "Classe 1", "Classe 2"], digits=4))

metrics_df = pd.DataFrame(rows_metrics)
cv_df = pd.DataFrame(rows_cv)
metrics_df.to_csv(os.path.join(RES, "model_metrics.csv"), index=False)
cv_df.drop(columns=["f1_folds"]).to_csv(os.path.join(RES, "cross_validation.csv"), index=False)
print("\n=== Métriques baseline (test) ===")
print(metrics_df.round(4).to_string(index=False))
print("\n=== Validation croisée (5 folds, entraînement) ===")
print(cv_df.round(4).to_string(index=False))

# ==================================================================
# Figure 07 : comparaison des modèles
# ==================================================================
fig, ax = plt.subplots(figsize=(11, 5.5))
mm = metrics_df.set_index("modele")[["accuracy_test", "precision_macro", "recall_macro", "f1_macro"]]
x = np.arange(len(mm))
w = 0.2
for i, (col, lab) in enumerate(zip(mm.columns, ["Accuracy", "Précision macro", "Rappel macro", "F1 macro"])):
    bars = ax.bar(x + (i - 1.5) * w, mm[col], w, label=lab)
    for b, v in zip(bars, mm[col]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=7, rotation=90)
ax.set_xticks(x)
ax.set_xticklabels([m.replace(" (", "\n(") for m in mm.index], fontsize=9)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score sur le jeu de test")
ax.set_title("Comparaison des cinq modèles de la baseline sur le jeu de test (n = 860)")
ax.legend(ncol=4, loc="lower center")
fig.savefig(os.path.join(FIG, "07_comparaison_modeles.png"))
plt.close(fig)
print("Figure 07 enregistrée.")

# ==================================================================
# Figure 08 : matrices de confusion (5 modèles)
# ==================================================================
fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
for ax, (name, cm) in zip(axes, cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["0", "1", "2"], yticklabels=["0", "1", "2"], annot_kws={"size": 9})
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(name, fontsize=9.5)
fig.suptitle("Matrices de confusion des cinq modèles de la baseline sur le jeu de test (lignes : réel, colonnes : prédit)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(FIG, "08_matrices_confusion_tous.png"))
plt.close(fig)
print("Figure 08 enregistrée.")

# Métadonnées
meta = {
    "version": "V0",
    "protocole": {"test_size": 0.2, "random_state": 42, "stratify": True,
                  "cv": "StratifiedKFold(5, shuffle=True, random_state=42) sur X_train uniquement"},
    "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    "modeles": {name: str(m) for name, m in models.items()},
    "duree_totale_s": round(time.time() - t_start, 2),
}
with open(os.path.join(RES, "experiment_metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)
print("Métadonnées V0 sauvegardées.")

# Sauvegarde des prédictions pour analyses ultérieures
pd.to_pickle({"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test,
              "cms": cms, "metrics": metrics_df, "cv": cv_df},
             "/home/z/my-project/scripts/outputs/baseline_v0.pkl")
print("Objets baseline sauvegardés (baseline_v0.pkl).")
