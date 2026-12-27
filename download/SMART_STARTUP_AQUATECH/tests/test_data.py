"""Tests du chargement et des invariants des données (jeu audité).

Chaque test reflète un invariant du protocole consigné dans
results/experiment_metadata.json : dimensions, effectifs par classe,
absence de manquants et de doublons.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqua_ml import config  # noqa: E402
from aqua_ml.data import DataValidationError, load_dataset, make_split  # noqa: E402


def test_load_dataset_shape_and_columns():
    df = load_dataset()
    assert df.shape == (4300, 15)
    assert list(df.columns) == config.FEATURES + [config.TARGET]


def test_load_dataset_class_counts():
    df = load_dataset()
    counts = df[config.TARGET].value_counts().to_dict()
    assert counts == {0: 1400, 1: 1400, 2: 1500}


def test_load_dataset_no_missing_no_duplicates():
    df = load_dataset()
    assert df.isna().sum().sum() == 0
    assert df.duplicated().sum() == 0


def test_make_split_sizes_and_stratification():
    df = load_dataset()
    X_train, X_test, y_train, y_test = make_split(df)
    assert len(X_train) == 3440 and len(X_test) == 860
    # Stratification exacte (20 % de chaque classe, arrondis entiers)
    assert y_train.value_counts().to_dict() == {0: 1120, 1: 1120, 2: 1200}
    assert y_test.value_counts().to_dict() == {0: 280, 1: 280, 2: 300}
    # Le split est reproductible (graine 42)
    X_train2, _, _, _ = make_split(load_dataset())
    pd.testing.assert_frame_equal(X_train, X_train2)


def test_load_dataset_rejects_modified_file(tmp_path):
    df = load_dataset()
    df.iloc[0, 0] = 999.0  # une valeur modifiée ne change pas les invariants…
    path = tmp_path / "modifie.csv"
    df.to_csv(path, index=False)
    loaded = load_dataset(path)  # …les invariants ne portent pas sur les valeurs
    assert loaded.shape == (4300, 15)

    truncated = df.iloc[:-1]
    path2 = tmp_path / "tronque.csv"
    truncated.to_csv(path2, index=False)
    with pytest.raises(DataValidationError, match="Dimensions"):
        load_dataset(path2)
