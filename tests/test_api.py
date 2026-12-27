"""Tests de l'API FastAPI : endpoints, validation, réponses structurées.

Utilise le TestClient (serveur en mémoire) : l'artefact est réellement
chargé depuis models/production/, aucune prédiction n'est simulée.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from aqua_ml.data import load_dataset  # noqa: E402
from api.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def real_row_2900():
    df = load_dataset()
    return {c: float(df.iloc[2900][c]) for c in df.columns if c != "Water_Quality"}


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["modele_charge"] is True
    assert "random_forest_final.joblib" in body["artefact"]


def test_model_info_complete(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    info = r.json()
    assert info["algorithme"] == "RandomForestClassifier"
    assert len(info["variables_entree"]) == 14
    assert info["hyperparametres"]["n_estimators"] == 100
    assert info["performances_test"]["accuracy_test"] == pytest.approx(0.987209, abs=1e-6)
    assert "synthétique" in info["avertissement_scientifique"]


def test_predict_real_observation(client, real_row_2900):
    r = client.post("/predict", json=real_row_2900)
    assert r.status_code == 200
    body = r.json()
    assert body["classe_predite"] == 0
    assert body["libelle"] == "Qualité excellente"
    assert sum(body["probabilites_par_classe"].values()) == pytest.approx(1.0)
    assert "synthétique" in body["note_prudence"]


def test_predict_batch_real_rows(client):
    df = load_dataset()
    observations = []
    for idx in (2900, 1500, 0):
        observations.append({c: float(df.iloc[idx][c]) for c in df.columns if c != "Water_Quality"})
    r = client.post("/predict-batch", json={"observations": observations})
    assert r.status_code == 200
    body = r.json()
    assert body["n_observations"] == 3
    assert [p["classe_predite"] for p in body["predictions"]] == [0, 1, 2]


def test_predict_rejects_missing_variable(client, real_row_2900):
    bad = dict(real_row_2900); bad.pop("pH")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_rejects_impossible_ph(client, real_row_2900):
    bad = dict(real_row_2900); bad["pH"] = 14.851
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_rejects_negative_concentration(client, real_row_2900):
    bad = dict(real_row_2900); bad["DO_mgL"] = -5.0
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_rejects_unknown_field(client, real_row_2900):
    bad = dict(real_row_2900); bad["variable_inconnue"] = 1
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_rejects_non_numeric(client, real_row_2900):
    bad = dict(real_row_2900); bad["Temp"] = "chaud"
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_flags_extrapolation_not_reject(client, real_row_2900):
    """Hors plages observées → 200 avec avertissement (pas de rejet)."""
    extrapolated = dict(real_row_2900)
    extrapolated["Ammonia_mgL"] = 3.5
    r = client.post("/predict", json=extrapolated)
    assert r.status_code == 200
    assert len(r.json()["avertissements"]) >= 1


def test_batch_rejects_empty_list(client):
    r = client.post("/predict-batch", json={"observations": []})
    assert r.status_code == 422


def test_openapi_documentation_served(client):
    r = client.get("/openapi.json")
    assert r.status_code == 200
    spec = r.json()
    assert "/predict" in spec["paths"]
    assert "/health" in spec["paths"]
    assert spec["info"]["title"].startswith("AquaSentinel")
