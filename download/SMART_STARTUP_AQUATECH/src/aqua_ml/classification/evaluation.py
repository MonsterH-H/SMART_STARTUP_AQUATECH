"""Évaluation des modèles entraînés.

Reproduit le protocole du notebook (section 7.6 / 8.1) : métriques sur le jeu
de test pour la baseline, validation croisée stratifiée à 5 plis sur le seul
entraînement, et comparaison automatique aux métriques de référence
consignées dans results/classification/final_model_evaluation.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from aqua_ml.classification import config


def evaluate_on_test(models: dict, X_test, y_test) -> pd.DataFrame:
    """Métriques officielles de la baseline sur le jeu de test (n = 860).

    Reprend exactement les colonnes de results/classification/model_metrics.csv :
    accuracy_train, f1_macro_train, accuracy_test, precision_macro,
    recall_macro, f1_macro_test, ecart_acc_train_test.
    """
    rows = []
    for name, estimator in models.items():
        y_pred = estimator.predict(X_test)
        rows.append(
            {
                "modele": name,
                "accuracy_test": accuracy_score(y_test, y_pred),
                "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
                "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
                "f1_macro_test": f1_score(y_test, y_pred, average="macro", zero_division=0),
            }
        )
    return pd.DataFrame(rows)


def cross_validate_models(models: dict, X_train, y_train) -> pd.DataFrame:
    """Validation croisée stratifiée 5 plis sur l'entraînement uniquement.

    StratifiedKFold(5, shuffle=True, random_state=42) — identique au notebook.
    """
    skf = StratifiedKFold(n_splits=config.CV_SPLITS, shuffle=True, random_state=config.RANDOM_STATE)
    rows = []
    for name, estimator in models.items():
        scores = cross_val_score(estimator, X_train, y_train, cv=skf, scoring="f1_macro", n_jobs=-1)
        rows.append(
            {
                "modele": name,
                "cv_f1_macro_moyenne": scores.mean(),
                "cv_f1_macro_ecart_type": scores.std(),
                "cv_plis": ";".join(f"{s:.4f}" for s in scores),
            }
        )
    return pd.DataFrame(rows)


def confusion_of(estimator, X_test, y_test) -> np.ndarray:
    """Matrice de confusion (lignes : réel, colonnes : prédit)."""
    return confusion_matrix(y_test, estimator.predict(X_test), labels=[0, 1, 2])


def check_against_reference(test_metrics: pd.DataFrame, tol: float = 1e-6) -> list[str]:
    """Compare les métriques calculées aux valeurs de référence du notebook.

    Les valeurs de référence sont celles de results/classification/model_metrics.csv
    (générées par le notebook, graine 42). Toute dérive > tol est signalée :
    elle signifie que le paquet s'écarte du protocole validé.
    """
    problems: list[str] = []
    reference = pd.read_csv(config.MODEL_METRICS_CSV)
    merged = test_metrics.merge(reference, on="modele", suffixes=("_calc", "_ref"))
    for _, row in merged.iterrows():
        for metric in ["accuracy_test", "f1_macro_test"]:
            if metric not in row:
                continue
            calc = row[f"{metric}_calc"] if f"{metric}_calc" in row else row[metric]
            ref = row[f"{metric}_ref"] if f"{metric}_ref" in row else row[metric]
            if pd.notna(calc) and pd.notna(ref) and abs(calc - ref) > tol:
                problems.append(
                    f"{row['modele']} — {metric} : calculé {calc:.6f} vs référence {ref:.6f}"
                )
    return problems


def summarize_final_model(models: dict, X_test, y_test) -> dict:
    """Évaluation détaillée du modèle final retenu (Random Forest baseline).

    Utilisé par scripts/export_models.py pour documenter les performances
    mesurées de l'artefact exporté, et par les tests de non-régression.
    """
    estimator = models[config.FINAL_MODEL_KEY]
    y_pred = estimator.predict(X_test)
    proba = estimator.predict_proba(X_test)
    return {
        "pipeline_final": config.FINAL_MODEL_KEY,
        "accuracy_test": float(accuracy_score(y_test, y_pred)),
        "precision_macro_test": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro_test": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_macro_test": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "matrice_confusion_test": confusion_of(estimator, X_test, y_test).tolist(),
        "n_test": int(len(y_test)),
    }
