"""Tests des modèles : entraînement, métriques de référence, artefacts exportés.

Vérifie que le paquet reproduit exactement les résultats du notebook
(comparaison à 1e-6 avec results/classification/) et que les artefacts joblib se
rechargent correctement depuis un nouveau processus.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqua_ml import config  # noqa: E402
from aqua_ml.data import load_dataset, make_split  # noqa: E402
from aqua_ml.evaluation import (  # noqa: E402
    check_against_reference,
    confusion_of,
    cross_validate_models,
    evaluate_on_test,
    summarize_final_model,
)
from aqua_ml.training import train_baseline_models  # noqa: E402


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Entraîne la baseline une seule fois pour tout le module."""
    df = load_dataset()
    X_train, X_test, y_train, y_test = make_split(df)
    models = config.build_baseline_models()
    train_baseline_models(X_train, y_train, models)
    return models, X_train, X_test, y_train, y_test


def test_baseline_metrics_match_reference(trained):
    models, _, X_test, _, y_test = trained
    metrics = evaluate_on_test(models, X_test, y_test)
    problems = check_against_reference(metrics, tol=1e-6)
    assert problems == [], "Dérive vs results/classification/ : " + " ; ".join(problems)


def test_final_model_confusion_matrix(trained):
    models, _, X_test, _, y_test = trained
    cm = confusion_of(models[config.FINAL_MODEL_KEY], X_test, y_test)
    assert cm.tolist() == [[277, 0, 3], [0, 278, 2], [3, 3, 294]]


def test_final_model_summary(trained):
    models, _, X_test, _, y_test = trained
    s = summarize_final_model(models, X_test, y_test)
    assert s["accuracy_test"] == pytest.approx(0.987209, abs=1e-6)
    assert s["f1_macro_test"] == pytest.approx(0.987336, abs=1e-6)
    assert s["n_test"] == 860


def test_cross_validation_reproducible(trained):
    models, X_train, _, y_train, _ = trained
    cv = cross_validate_models(models, X_train, y_train)
    rf = cv[cv["modele"] == config.FINAL_MODEL_KEY].iloc[0]
    assert rf["cv_f1_macro_moyenne"] == pytest.approx(0.9922, abs=5e-3)


def test_exported_artifacts_exist_and_load():
    root = Path(__file__).resolve().parents[1]
    prod = root / "models" / "production" / "random_forest_final.joblib"
    assert prod.exists(), "Artefact production manquant — exécutez scripts/export_models.py"
    model = joblib.load(prod)
    assert hasattr(model, "predict") and hasattr(model, "predict_proba")
    # Les métadonnées documentent l'artefact
    meta = (root / "models" / "model_metadata.json").read_text(encoding="utf-8")
    assert "RandomForestClassifier" in meta
    assert config.FEATURES[0] in meta


def test_exported_final_model_predicts_reference_class():
    """L'artefact rechargé reproduit la prédiction du notebook (ligne 2900 → 0)."""
    root = Path(__file__).resolve().parents[1]
    model = joblib.load(root / "models" / "production" / "random_forest_final.joblib")
    df = load_dataset()
    row = df.iloc[2900]
    X = df.iloc[[2900]][config.FEATURES]
    pred = model.predict(X)
    proba = model.predict_proba(X)[0]
    assert int(pred[0]) == 0
    assert float(proba.max()) == pytest.approx(1.0, abs=1e-9)


def test_baseline_artifacts_all_exist():
    root = Path(__file__).resolve().parents[1]
    expected = [
        "knn_k_5.joblib",
        "regression_logistique.joblib",
        "arbre_de_decision_prof_5.joblib",
        "gaussiannb.joblib",
        "random_forest_100_arbres.joblib",
    ]
    for name in expected:
        assert (root / "models" / "baseline" / name).exists(), f"baseline/{name} manquant"


def test_optimized_artifacts_exist_and_match_documented_cv():
    """Les 5 candidats optimisés V5 sont exportés et leurs scores CV consignés
    dans les métadonnées coïncident avec les valeurs documentées du GridSearchCV
    (tolérance 1e-6) ; leur statut interdit explicitement la production."""
    root = Path(__file__).resolve().parents[1]
    expected = [
        "knn_optimise_v5.joblib",
        "regression_logistique_optimisee_v5.joblib",
        "arbre_de_decision_optimise_v5.joblib",
        "gaussiannb_optimise_v5.joblib",
        "random_forest_optimisee_v5.joblib",
    ]
    for name in expected:
        path = root / "models" / "optimized" / name
        assert path.exists(), f"optimized/{name} manquant"
        model = joblib.load(path)
        assert hasattr(model, "predict")

    doc = json.loads(
        (root / "results" / "experiments" / "gridsearch_best_params.json").read_text(encoding="utf-8")
    )
    meta = json.loads((root / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    couples = [
        ("KNN optimisé (V5)", "KNN"),
        ("Régression logistique optimisée (V5)", "LogReg"),
        ("Arbre de décision optimisé (V5)", "DecisionTree"),
        ("GaussianNB optimisé (V5)", "GaussianNB"),
        ("Random Forest optimisée (V5)", "RandomForest"),
    ]
    for name_v5, key in couples:
        entry = meta["modeles"]["optimized"][name_v5]
        assert "non retenu" in entry["statut"], "le statut V5 doit interdire la production"
        measured = entry["cv_5_folds_f1_macro"]["moyenne"]
        documented = float(doc[key]["best_cv_f1_macro"])
        assert abs(measured - documented) < 1e-6, f"{name_v5} : {measured} ≠ {documented}"


def test_optimized_rf_reproducible_cv():
    """La RF optimisée V5 (250 arbres) entraînée à la demande reproduit son
    score CV documenté (0,9928) — traçabilité artefact ↔ protocole."""
    df = load_dataset()
    X_tr, _, y_tr, _ = make_split(df)
    opt = config.build_optimized_models()
    train_baseline_models(X_tr, y_tr, opt)
    cv = cross_validate_models(opt, X_tr, y_tr)
    rf = cv[cv["modele"] == "Random Forest optimisée (V5)"].iloc[0]
    assert rf["cv_f1_macro_moyenne"] == pytest.approx(0.992803, abs=1e-6)
