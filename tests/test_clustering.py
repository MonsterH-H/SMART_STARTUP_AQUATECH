"""Tests de la Partie III — Clustering (non-régression et protocole).

Vérifie : audit/invariants du jeu Pondsdata, traitement documenté des
manquants et impossibilités, standardisation, K-Means imposé (k=3,
n_init=10, graine 42), reproduction exacte de l'inertie et de la
silhouette de référence, effectifs et profils des clusters, relevés
atypiques, et l'exercice théorique (distances et centroïdes exacts).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqua_ml.clustering import config, data, evaluation  # noqa: E402


@pytest.fixture(scope="module")
def dataset():
    return data.load_dataset()


@pytest.fixture(scope="module")
def fitted(dataset):
    return evaluation.fit_and_evaluate(dataset)


def test_raw_dimensions():
    raw = pd.read_csv(config.RAW_CSV)
    assert raw.shape == (18102, 9)
    assert list(raw["Station"].unique()) == ["station1", "station2", "station3"]


def test_audit_report_documented():
    df, rapport = data.audit_and_process()
    assert rapport["n_initial"] == 18102
    assert rapport["doublons"] == 0
    assert rapport["manquants_total"] == 204
    assert rapport["impossibles_par_colonne"] == {"PH": 2}
    assert rapport["n_final"] == 18053
    assert rapport["part_supprimee_pct"] == pytest.approx(0.271, abs=1e-3)


def test_processed_invariants(dataset):
    assert dataset.shape[0] == 18053
    assert dataset[config.FEATURES].isna().sum().sum() == 0
    assert (dataset["PH"] >= 4.0).all()
    assert (dataset["TEMP"] >= 10.0).all()


def test_features_exclude_station_and_date():
    assert "Station" not in config.FEATURES
    assert "Date" not in config.FEATURES
    assert len(config.FEATURES) == 7


def test_kmeans_imposed_hyperparameters():
    pipe = config.build_kmeans()
    km = pipe.named_steps["kmeans"]
    assert km.n_clusters == 3
    assert km.n_init == 10
    assert km.random_state == 42
    assert "scaler" in pipe.named_steps


def test_metrics_reproduce_reference(fitted):
    _, _, _, metrics = fitted
    ref = json.loads(
        (config.METRICS_DIR / "clustering_kmeans_final.json").read_text(encoding="utf-8")
    )
    assert metrics["n_clusters"] == 3 == ref["n_clusters"]
    assert metrics["inertie"] == pytest.approx(ref["inertie"], abs=1e-6)
    assert metrics["silhouette"] == pytest.approx(ref["silhouette"], abs=1e-6)
    assert metrics["silhouette"] == pytest.approx(0.4044, abs=1e-4)


def test_cluster_effectifs_documented(fitted, dataset):
    _, _, labels, _ = fitted
    eff = pd.Series(labels).value_counts().sort_index()
    assert [int(eff[k]) for k in range(3)] == [3885, 7580, 6588]
    assert eff.sum() == len(dataset) == 18053


def test_profiles_reproduce_reference(fitted, dataset):
    _, _, labels, _ = fitted
    prof = evaluation.cluster_profiles(dataset, labels)
    ref = pd.read_csv(config.METRICS_DIR / "profils_clusters.csv", index_col=0)
    for k in range(3):
        for col in ("TEMP", "DO", "TURBIDITY"):
            assert prof.loc[k, col] == pytest.approx(ref.loc[k, col], abs=1e-3)


def test_profiles_aquaculture_sense(fitted, dataset):
    """Le cluster sain est froid-oxygéné, le dégradé chaud-hypoxique."""
    _, _, labels, _ = fitted
    prof = evaluation.cluster_profiles(dataset, labels)
    sain = prof.loc[prof["DO"].idxmax()]
    degrade = prof.loc[prof["DO"].idxmin()]
    assert sain["TEMP"] < degrade["TEMP"]
    assert sain["DO"] > degrade["DO"]
    assert sain["AMMONIA(mg/l)"] < degrade["AMMONIA(mg/l)"]
    assert sain["TURBIDITY"] < degrade["TURBIDITY"]


def test_atypical_points_reproducible(dataset):
    _, _, labels, _ = evaluation.fit_and_evaluate(dataset)
    atyp = evaluation.atypical_points(dataset, labels)
    assert len(atyp) == 181
    assert (atyp["cluster"] == 0).all()


def test_exploration_k_consistent(dataset):
    ex = pd.read_csv(config.RESULTS_DIR / "experiments" / "clustering_exploration_k.csv")
    assert list(ex["k"]) == list(range(2, 9))
    # inertie strictement décroissante
    assert (ex["inertie"].diff().dropna() < 0).all()
    # silhouette k=2 maximale, k=3 = valeur documentée
    assert ex["silhouette"].idxmax() == 0
    assert ex.loc[ex["k"] == 3, "silhouette"].iloc[0] == pytest.approx(0.4041, abs=1e-3)


def test_exercice_theorique_distances():
    """Q9 : distances exactes de l'itération manuelle (vérifiées par code ;
    le CSV consigne les valeurs arrondies au millième — tolérance 1e-3)."""
    ref = pd.read_csv(config.METRICS_DIR / "exercice_theorique_distances.csv")
    assert list(ref["point"]) == list("ABCDEF")
    assert ref.loc[ref["point"] == "A", "d_C1"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert ref.loc[ref["point"] == "B", "d_C1"].iloc[0] == pytest.approx(np.sqrt(8), abs=1e-3)
    assert ref.loc[ref["point"] == "E", "d_C1"].iloc[0] == pytest.approx(np.sqrt(5), abs=1e-3)
    assert ref.loc[ref["point"] == "F", "d_C2"].iloc[0] == pytest.approx(np.sqrt(10), abs=1e-3)
    assert list(ref["affecte"]) == ["C1", "C1", "C2", "C2", "C1", "C2"]


def test_exercice_theorique_centroids():
    """Q10 : centroïdes recalculés (21 ; 10) et (39 ; 47,33)."""
    points = {"A": (20, 10), "B": (22, 12), "E": (21, 8)}
    g1 = np.mean([points[k] for k in ("A", "B", "E")], axis=0)
    g2 = np.mean([(38, 45), (40, 50), (39, 47)], axis=0)
    assert g1[0] == 21 and g1[1] == 10
    assert g2[0] == 39 and g2[1] == pytest.approx(47.333, abs=1e-3)


def test_kmeans_reproducible(dataset):
    """Deux fits identiques → mêmes labels (graine 42)."""
    _, _, lab1, m1 = evaluation.fit_and_evaluate(dataset)
    _, _, lab2, m2 = evaluation.fit_and_evaluate(dataset)
    assert (lab1 == lab2).all()
    assert m1["inertie"] == m2["inertie"]
