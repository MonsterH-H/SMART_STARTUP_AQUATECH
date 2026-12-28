"""Entraînement des modèles de la baseline officielle V0.

Reproduit fidèlement le protocole du notebook (section 7) : les cinq modèles
imposés par le cahier pédagogique sont ajustés sur (X_train, y_train), le
scaler intégré aux pipelines KNN et régression logistique étant ajusté sur le
seul entraînement. Aucune information du test n'entre dans l'apprentissage.
"""

from __future__ import annotations

import time

import pandas as pd

from aqua_ml.classification import config
from aqua_ml.classification.data import make_split


def train_baseline_models(X_train, y_train, models: dict | None = None) -> pd.DataFrame:
    """Entraîne les cinq modèles de la baseline et retourne un tableau de suivi.

    Returns
    -------
    pd.DataFrame
        Une ligne par modèle : nom, durée d'entraînement (s), nombre de
        paramètres du pipeline, et référence vers l'estimateur ajusté dans la
        colonne ``estimator`` (retirée avant tout export CSV).
    """
    models = config.build_baseline_models() if models is None else models
    rows = []
    for name, estimator in models.items():
        start = time.perf_counter()
        estimator.fit(X_train, y_train)
        duration = time.perf_counter() - start
        rows.append(
            {
                "modele": name,
                "duree_entrainement_s": round(duration, 3),
                "estimator": estimator,
            }
        )
    return pd.DataFrame(rows)


def run_training() -> dict:
    """Point d'entrée complet : chargement, split, entraînement des 5 modèles.

    Utilisé par scripts/train.py et par les tests. Retourne un dictionnaire
    avec les données et les estimateurs ajustés, prêt pour l'évaluation.
    """
    from aqua_ml.data import load_dataset

    df = load_dataset()
    X_train, X_test, y_train, y_test = make_split(df)
    models = config.build_baseline_models()
    tracking = train_baseline_models(X_train, y_train, models)
    return {
        "df": df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "models": models,
        "tracking": tracking,
    }
