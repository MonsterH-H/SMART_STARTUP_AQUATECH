"""Évaluation des régresseurs (Partie II) : MAE, RMSE, R², CV, résidus."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate

from aqua_ml.regression import config


def evaluate_models(models: dict, X_test, y_test, X_train=None, y_train=None) -> pd.DataFrame:
    """MAE, RMSE, R² sur le test (+ train pour diagnostiquer le surapprentissage).

    Returns
    -------
    DataFrame une ligne par modèle : modele, mae_test, rmse_test, r2_test,
    mae_train, rmse_train, r2_train.
    """
    rows = []
    for name, pipe in models.items():
        pred_test = pipe.predict(X_test)
        row = {
            "modele": name,
            "mae_test": mean_absolute_error(y_test, pred_test),
            "rmse_test": float(np.sqrt(mean_squared_error(y_test, pred_test))),
            "r2_test": r2_score(y_test, pred_test),
        }
        if X_train is not None and y_train is not None:
            pred_train = pipe.predict(X_train)
            row.update({
                "mae_train": mean_absolute_error(y_train, pred_train),
                "rmse_train": float(np.sqrt(mean_squared_error(y_train, pred_train))),
                "r2_train": r2_score(y_train, pred_train),
            })
        rows.append(row)
    return pd.DataFrame(rows).set_index("modele").round(6)


def cross_validate_models(models: dict, X_train, y_train, k: int = 5) -> pd.DataFrame:
    """CV K-Fold (k=5, graine 42) sur le train : R², MAE négatif, RMSE négatif.

    Le R² de cross_val_score (scoring='r2') et MAE/RMSE via 'neg_' sont
    moyennés sur les k plis ; l'écart-type donne la stabilité.
    """
    kf = KFold(n_splits=k, shuffle=True, random_state=config.RANDOM_STATE)
    rows = []
    for name, pipe in models.items():
        cv = cross_validate(
            pipe, X_train, y_train, cv=kf,
            scoring=("r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"),
        )
        rows.append({
            "modele": name,
            "cv_r2_moyenne": cv["test_r2"].mean(),
            "cv_r2_ecart_type": cv["test_r2"].std(),
            "cv_mae_moyenne": -cv["test_neg_mean_absolute_error"].mean(),
            "cv_rmse_moyenne": -cv["test_neg_root_mean_squared_error"].mean(),
        })
    return pd.DataFrame(rows).set_index("modele").round(6)


def summarize_final_model(models: dict, X_test, y_test, key: str | None = None) -> dict:
    """Évaluation détaillée du modèle final retenu (question II.3-6/7)."""
    key = key or config.FINAL_MODEL_KEY
    pipe = models[key]
    pred = pipe.predict(X_test)
    resid = y_test.values - pred
    return {
        "modele": key,
        "n_test": int(len(y_test)),
        "mae_test": mean_absolute_error(y_test, pred),
        "rmse_test": float(np.sqrt(mean_squared_error(y_test, pred))),
        "r2_test": r2_score(y_test, pred),
        "mape_pct": float(np.mean(np.abs(resid / y_test.values)) * 100),
        "residus": {
            "moyenne": float(np.mean(resid)),
            "ecart_type": float(np.std(resid, ddof=1)),
            "min": float(resid.min()),
            "max": float(resid.max()),
            "p95_abs": float(np.percentile(np.abs(resid), 95)),
            "part_abs_sous_5pct_cible": float(
                (np.abs(resid) <= 0.05 * y_test.values).mean()
            ),
        },
    }


def save_metrics(metrics: pd.DataFrame, name: str) -> None:
    """Écrit un tableau de métriques dans results/regression/ (CSV + JSON)."""
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(config.METRICS_DIR / f"{name}.csv")
    with open(config.METRICS_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(json.loads(metrics.to_json()), f, ensure_ascii=False, indent=2)


def check_against_reference(metrics: pd.DataFrame, reference_name: str,
                            tolerance: float = 1e-6) -> list[str]:
    """Compare les métriques recalculées au fichier de référence ; tout écart
    supérieur à la tolérance est signalé (liste non vide = dérive)."""
    ref = pd.read_csv(config.METRICS_DIR / f"{reference_name}.csv", index_col=0)
    errors = []
    for model in metrics.index:
        for col in ("mae_test", "rmse_test", "r2_test"):
            if col in ref.columns and col in metrics.columns:
                if abs(metrics.loc[model, col] - ref.loc[model, col]) > tolerance:
                    errors.append(
                        f"{model}.{col} : {metrics.loc[model, col]} ≠ "
                        f"{ref.loc[model, col]} (référence)"
                    )
    return errors
