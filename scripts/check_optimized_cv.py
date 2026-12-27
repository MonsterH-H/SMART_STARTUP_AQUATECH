#!/usr/bin/env python3
"""Vérifie que les pipelines optimisés V5 (meilleurs hyperparamètres GridSearchCV)
reproduisent exactement les scores CV documentés dans
results/experiments/gridsearch_best_params.json (mêmes données, même SKF, graine 42).
Si oui, l'export dans models/optimized/ est fidèle au protocole V5."""

import json
import sys

sys.path.insert(0, "/home/z/my-project/download/SMART_STARTUP_AQUATECH/src")

from aqua_ml import config
from aqua_ml.data import load_dataset, make_split
from aqua_ml.evaluation import cross_validate_models
from aqua_ml.training import train_baseline_models

OPT = {
    "KNN": ("KNN optimisé (V5)", "scaler+KNN k=3 uniform euclidien RobustScaler"),
    "LogReg": ("Régression logistique optimisée (V5)", "scaler+LR C=100 l2"),
    "DecisionTree": ("Arbre de décision optimisé (V5)", "entropy prof=None min_leaf=1"),
    "GaussianNB": ("GaussianNB optimisé (V5)", "var_smoothing=1e-8"),
    "RandomForest": ("Random Forest optimisée (V5)", "250 arbres sqrt min_leaf=1"),
}

doc = json.load(open(
    "/home/z/my-project/download/SMART_STARTUP_AQUATECH/results/experiments/gridsearch_best_params.json",
    encoding="utf-8"))

df = load_dataset()
X_train, X_test, y_train, y_test = make_split(df)

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RS = config.RANDOM_STATE
optimized = {
    "KNN optimisé (V5)": Pipeline([
        ("scaler", RobustScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=3, weights="uniform", metric="euclidean")),
    ]),
    "Régression logistique optimisée (V5)": Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, C=100, penalty="l2", random_state=RS)),
    ]),
    "Arbre de décision optimisé (V5)": DecisionTreeClassifier(
        criterion="entropy", max_depth=None, min_samples_leaf=1, random_state=RS),
    "GaussianNB optimisé (V5)": GaussianNB(var_smoothing=1e-8),
    "Random Forest optimisée (V5)": RandomForestClassifier(
        n_estimators=250, max_features="sqrt", min_samples_leaf=1, random_state=RS),
}

train_baseline_models(X_train, y_train, optimized)
cv = cross_validate_models(optimized, X_train, y_train)
cv = cv.set_index("modele")

print(f"{'modèle':<38s} {'CV mesuré':>12s} {'CV documenté':>14s} {'écart':>10s}")
ok = True
for key, (name, _desc) in OPT.items():
    measured = float(cv.loc[name, "cv_f1_macro_moyenne"])
    documented = float(doc[key]["best_cv_f1_macro"])
    diff = abs(measured - documented)
    status = "OK" if diff < 1e-6 else "ÉCART"
    if diff >= 1e-6:
        ok = False
    print(f"{name:<38s} {measured:>12.6f} {documented:>14.6f} {diff:>10.2e}  {status}")

print("\n=> fidélité V5 confirmée" if ok else "\n=> ÉCARTS À INVESTIGUER")
sys.exit(0 if ok else 1)
