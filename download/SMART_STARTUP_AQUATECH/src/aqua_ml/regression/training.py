"""Entraînement des régresseurs de la Partie II (baseline officielle V0).

Reproduit le protocole du notebook : les trois modèles imposés par le cahier
pédagogique (linéaire, arbre, voisinage) sont ajustés sur (X_train, y_train).
Le StandardScaler du pipeline KNN est ajusté sur le seul entraînement —
aucune information du test n'entre dans l'apprentissage (prévention des
fuites, cahier pédagogique section 5).
"""

from __future__ import annotations

import time

import pandas as pd

from aqua_ml.regression import config


def train_baseline_models(X_train, y_train, models: dict | None = None) -> pd.DataFrame:
    """Entraîne les trois régresseurs et retourne un tableau de suivi.

    Returns
    -------
    pd.DataFrame
        Une ligne par modèle : nom, durée d'ajustement (s), profondeur ou
        nombre de voisins lorsque applicable.
    """
    models = config.build_baseline_models() if models is None else models
    rows = []
    for name, pipe in models.items():
        t0 = time.time()
        pipe.fit(X_train, y_train)
        params = dict(pipe.named_steps["model"].get_params())
        rows.append({
            "modele": name,
            "duree_s": round(time.time() - t0, 3),
            "parametres_cles": {
                k: v for k, v in params.items()
                if k in ("fit_intercept", "max_depth", "n_neighbors")
            },
        })
    return pd.DataFrame(rows)


def residual_frame(pipe, X_test, y_test) -> pd.DataFrame:
    """Construit le tableau des résidus du test pour l'analyse visuelle :
    y réel, ŷ prédit, résidu, résidu relatif (%) et erreur absolue."""
    pred = pipe.predict(X_test)
    df = pd.DataFrame({
        "y_reel": y_test.values,
        "y_pred": pred,
        "residu": y_test.values - pred,
    })
    df["residu_relatif_pct"] = 100 * df["residu"] / df["y_reel"]
    df["erreur_absolue"] = df["residu"].abs()
    return df
