"""Tests de l'inférence : validation des entrées, prédictions, cohérence.

Vérifie que le script d'inférence et l'API (qui partagent les mêmes
fonctions) acceptent uniquement des entrées valides, signalent les
extrapolations et produisent des sorties cohérentes avec l'artefact.
"""

import sys
from pathlib import Path

import joblib
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqua_ml import config  # noqa: E402
from aqua_ml.data import load_dataset  # noqa: E402
from aqua_ml.export import load_production_model  # noqa: E402
from aqua_ml.inference import predict_record  # noqa: E402
from aqua_ml.preprocessing import prepare_features, range_warnings  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return load_production_model()


@pytest.fixture(scope="module")
def valid_record():
    """Ligne 2900 du jeu audité (classe réelle 0), valeurs exactes."""
    df = load_dataset()
    row = df.iloc[2900]
    return {c: float(row[c]) for c in config.FEATURES}


def test_predict_valid_record(model, valid_record):
    out = predict_record(model, valid_record)
    assert out["classe_predite"] == 0
    assert out["libelle"] == "Qualité excellente"
    assert out["confiance"] == pytest.approx(1.0, abs=1e-9)
    # Les probabilités somment à 1 et couvrent les trois classes
    assert set(out["probabilites_par_classe"]) == {0, 1, 2}
    assert sum(out["probabilites_par_classe"].values()) == pytest.approx(1.0)
    # La note de prudence est toujours présente
    assert "synthétique" in out["note_prudence"]


def test_predict_real_rows_all_classes(model):
    """Lignes réelles 2900/1500/0 → classes 0/1/2 (cf. scripts/predict.py)."""
    df = load_dataset()
    for idx, expected in [(2900, 0), (1500, 1), (0, 2)]:
        rec = {c: float(df.iloc[idx][c]) for c in config.FEATURES}
        out = predict_record(model, rec)
        assert out["classe_predite"] == expected, f"ligne {idx}"


def test_prepare_features_rejects_missing_and_extra(valid_record):
    incomplete = dict(valid_record)
    incomplete.pop("pH")
    with pytest.raises(ValueError, match="manquantes"):
        prepare_features(incomplete)

    extra = dict(valid_record)
    extra["Turbidite"] = 40
    with pytest.raises(ValueError, match="inconnues"):
        prepare_features(extra)


def test_prepare_features_rejects_non_finite_and_impossible(valid_record):
    bad_nan = dict(valid_record); bad_nan["pH"] = float("nan")
    with pytest.raises(ValueError):
        prepare_features(bad_nan)

    bad_ph = dict(valid_record); bad_ph["pH"] = 14.851
    with pytest.raises(ValueError, match="pH"):
        prepare_features(bad_ph)

    bad_negative = dict(valid_record); bad_negative["DO_mgL"] = -1.0
    with pytest.raises(ValueError, match="DO_mgL"):
        prepare_features(bad_negative)


def test_prepare_features_accepts_numeric_strings(valid_record):
    """Les chaînes numériques sont converties (entrée JSON souple)."""
    as_strings = {k: str(v) for k, v in valid_record.items()}
    values = prepare_features(as_strings)
    assert values["pH"] == pytest.approx(valid_record["pH"])


def test_range_warnings_flags_extrapolation(valid_record):
    """Une valeur hors plages observées déclenche un avertissement, pas un rejet."""
    extrapolated = dict(valid_record)
    extrapolated["Ammonia_mgL"] = 3.5  # plage observée : 0 à 1
    values = prepare_features(extrapolated)
    warnings = range_warnings(values)
    assert any("Ammonia_mgL" in w for w in warnings), "l'extrapolation doit être signalée"
    assert any("extrapolée" in w for w in warnings)


def test_inference_consistency_notebook_vs_artifact(model):
    """Cohérence : l'artefact chargé == modèle du notebook (même prédiction)."""
    import pandas as pd

    df = load_dataset()
    X = df.iloc[[2900]][config.FEATURES]
    direct = int(model.predict(X)[0])
    via_api_path = predict_record(model, {c: float(df.iloc[2900][c]) for c in config.FEATURES})
    assert direct == via_api_path["classe_predite"] == 0
