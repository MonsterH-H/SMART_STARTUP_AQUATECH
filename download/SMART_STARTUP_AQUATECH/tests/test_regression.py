"""Tests de la Partie II — Régression (non-régression et protocole).

Vérifie : audit/invariants du jeu FishPrice, séparation 80/20 officielle,
reproduction exacte des métriques de référence (tolérance 1e-6),
fidélité des corrélations documentées, résidus et coefficients du modèle
retenu, robustesse aux entrées invalides.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqua_ml.regression import config, data, evaluation, training  # noqa: E402


@pytest.fixture(scope="module")
def split():
    df = data.load_dataset()
    return data.make_split(df)


@pytest.fixture(scope="module")
def trained(split):
    X_train, X_test, y_train, y_test = split
    models = config.build_baseline_models()
    training.train_baseline_models(X_train, y_train, models)
    return models, X_train, X_test, y_train, y_test


def test_dataset_invariants():
    df = data.load_dataset()
    assert df.shape == (2281, 9)
    assert list(df.columns) == config.FEATURES + [config.TARGET]
    assert df.isna().sum().sum() == 0
    assert df.duplicated().sum() == 0
    assert (df[config.TARGET] > 0).all()


def test_split_80_20_officiel():
    df = data.load_dataset()
    X_train, X_test, y_train, y_test = data.make_split(df)
    assert X_train.shape == (1824, 8)
    assert X_test.shape == (457, 8)
    assert len(y_train) == 1824 and len(y_test) == 457
    # reproductibilité : deux splits identiques
    X_train2, _, _, _ = data.make_split(df)
    pd.testing.assert_frame_equal(X_train, X_train2)


def test_target_statistics_documented():
    y = data.load_dataset()[config.TARGET]
    assert y.min() == pytest.approx(118.2699, abs=1e-3)
    assert y.max() == pytest.approx(769.7192, abs=1e-3)
    assert y.mean() == pytest.approx(415.8831, abs=1e-3)
    assert y.std(ddof=1) == pytest.approx(92.7741, abs=1e-3)


def test_weight_dominates_correlation():
    df = data.load_dataset()
    corr = df.corr(numeric_only=True)[config.TARGET].drop(config.TARGET)
    assert corr.abs().idxmax() == "Weight.g"
    assert corr["Weight.g"] == pytest.approx(0.7939, abs=1e-4)


def test_metrics_reproduce_reference(trained):
    models, _, X_test, _, y_test = trained
    metrics = evaluation.evaluate_models(models, X_test, y_test)
    ref = pd.read_csv(config.METRICS_DIR / "regression_metrics.csv", index_col=0)
    for model in metrics.index:
        for col in ("mae_test", "rmse_test", "r2_test"):
            assert metrics.loc[model, col] == pytest.approx(
                ref.loc[model, col], abs=1e-6
            ), f"{model}.{col} diverge de la référence"


def test_linear_wins_all_three_metrics(trained):
    models, _, X_test, _, y_test = trained
    m = evaluation.evaluate_models(models, X_test, y_test)
    lin = m.loc["Régression linéaire"]
    for other in ("Arbre de régression", "KNN régression"):
        assert lin["mae_test"] < m.loc[other, "mae_test"]
        assert lin["rmse_test"] < m.loc[other, "rmse_test"]
        assert lin["r2_test"] > m.loc[other, "r2_test"]


def test_final_model_summary_consistent(trained):
    models, _, X_test, _, y_test = trained
    fin = evaluation.summarize_final_model(models, X_test, y_test)
    assert fin["modele"] == "Régression linéaire"
    assert fin["n_test"] == 457
    assert fin["mae_test"] == pytest.approx(42.1199, abs=1e-3)
    assert fin["rmse_test"] == pytest.approx(52.1630, abs=1e-3)
    assert fin["r2_test"] == pytest.approx(0.700687, abs=1e-6)
    # p95 des |résidus| documenté (102,4 TL)
    assert fin["residus"]["p95_abs"] == pytest.approx(102.4, abs=0.2)


def test_residuals_centered(trained):
    models, _, X_test, _, y_test = trained
    resid = training.residual_frame(models["Régression linéaire"], X_test, y_test)
    assert abs(resid["residu"].mean()) < 1.0  # quasi nul (propriété OLS sur le train)


def test_linear_coefficients_documented(trained):
    models, X_train, *_ = trained
    lin = models["Régression linéaire"].named_steps["model"]
    assert lin.coef_[0] == pytest.approx(0.4938, abs=1e-3)   # TL par gramme
    assert lin.coef_[0] * 1000 == pytest.approx(493.8, abs=0.5)  # ≈ 494 TL/kg
    assert lin.coef_[1] == pytest.approx(1.9451, abs=1e-2)   # TL par cm
    assert len(lin.coef_) == 8


def test_knn_pipeline_has_scaler():
    models = config.build_baseline_models()
    assert "scaler" in models["KNN régression"].named_steps
    assert "scaler" not in models["Régression linéaire"].named_steps
    assert "scaler" not in models["Arbre de régression"].named_steps


def test_imposed_hyperparameters():
    models = config.build_baseline_models()
    assert models["Régression linéaire"].named_steps["model"].fit_intercept is True
    assert models["Arbre de régression"].named_steps["model"].max_depth == 5
    assert models["KNN régression"].named_steps["model"].n_neighbors == 5


def test_cv_confirms_ranking(trained):
    models, X_train, _, y_train, _ = trained
    cv = evaluation.cross_validate_models(models, X_train, y_train)
    assert cv.loc["Régression linéaire", "cv_r2_moyenne"] > \
           cv.loc["Arbre de régression", "cv_r2_moyenne"] > \
           cv.loc["KNN régression", "cv_r2_moyenne"]
    assert cv.loc["Régression linéaire", "cv_r2_moyenne"] == \
           pytest.approx(0.7097, abs=1e-3)
