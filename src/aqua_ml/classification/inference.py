"""Inférence : prédiction d'une nouvelle observation avec le modèle exporté.

Charge l'artefact production/ via aqua_ml.export.load_production_model (un
seul point de chargement pour le script CLI, l'API et les tests), valide
l'observation (mêmes règles que l'API), puis produit une réponse structurée :
classe prédite, libellé documenté, probabilités, niveau de confiance et
avertissements de prudence.
"""

from __future__ import annotations

from typing import Any

from aqua_ml.classification import config


def predict_record(model, record: dict[str, Any]) -> dict:
    """Prédit la classe d'une observation unique avec l'artefact exporté.

    Parameters
    ----------
    model:
        Pipeline chargé (joblib) — doit exposer predict et predict_proba.
    record:
        Dictionnaire des 14 variables physico-chimiques.

    Returns
    -------
    dict
        Classe prédite et libellé, probabilités par classe, confiance
        (probabilité maximale), avertissements de plage et rappel des limites.
    """
    from aqua_ml.preprocessing import prepare_features, range_warnings

    values = prepare_features(record)

    import pandas as pd

    # DataFrame avec noms de colonnes : cohérent avec l'entraînement (le
    # modèle a été ajusté sur un DataFrame) et évite l'avertissement sklearn.
    X = pd.DataFrame([[values[c] for c in config.FEATURES]], columns=config.FEATURES)
    predicted = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    probabilities = {int(c): float(p) for c, p in zip(model.classes_, proba)}
    confidence = float(max(probabilities.values()))

    return {
        "classe_predite": predicted,
        "libelle": config.CLASS_LABELS[predicted],
        "probabilites_par_classe": probabilities,
        "confiance": confidence,
        "avertissements": range_warnings(values),
        "note_prudence": (
            "Prototype entraîné sur données synthétiques : la prédiction restitue la "
            "règle de génération du jeu d'entraînement, elle ne remplace ni une mesure "
            "terrain ni le jugement d'un exploitant. À valider sur données réelles."
        ),
    }


def predict_records(model, records: list[dict[str, Any]]) -> list[dict]:
    """Prédiction par lot : même sortie que predict_record, par observation."""
    return [predict_record(model, r) for r in records]
