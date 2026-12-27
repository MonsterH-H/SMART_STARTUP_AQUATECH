"""Prédicteur : chargement unique de l'artefact au démarrage du service.

L'API ne réentraîne jamais rien : elle charge une seule fois
models/production/random_forest_final.joblib au démarrage (ou au premier
appel en mode test), puis chaque requête est servie par l'artefact en
mémoire. Les performances mesurées et l'avertissement scientifique viennent
de models/model_metadata.json, écrit par scripts/export_models.py.
"""

from __future__ import annotations

import json
from functools import lru_cache

from aqua_ml import config
from aqua_ml.export import load_production_model


class ModelNotLoadedError(RuntimeError):
    """ Levée si l'artefact est indisponible au moment d'une requête. """


@lru_cache(maxsize=1)
def get_metadata() -> dict:
    """Métadonnées de l'artefact production (models/model_metadata.json)."""
    meta_path = config.MODELS_DIR / "model_metadata.json"
    if not meta_path.exists():
        raise ModelNotLoadedError(
            "models/model_metadata.json introuvable — exécutez scripts/export_models.py."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_predictor() -> object:
    """Charge le pipeline final une seule fois (cache de processus)."""
    return load_production_model()


def model_info() -> dict:
    """Documente le modèle servi : algorithme, hyperparamètres, performances."""
    meta = get_metadata()
    prod = meta["modeles"]["production"]
    return {
        "modele": "RandomForest(100) — baseline officielle V0 (pipeline final retenu)",
        "algorithme": prod["algorithme"],
        "hyperparametres": prod["hyperparametres"],
        "variables_entree": config.FEATURES,
        "libelles_classes": {int(k): v for k, v in config.CLASS_LABELS.items()},
        "performances_test": prod["performances_mesurees"],
        "version_experimentale": prod["version_experimentale"],
        "sklearn_version": meta["sklearn_version"],
        "avertissement_scientifique": meta["avertissement_scientifique"],
        "artefact": "models/production/random_forest_final.joblib",
        "statut": prod["statut"],
    }


def predict(observation: dict) -> dict:
    """Prédiction d'une observation validée par le schéma Pydantic."""
    from aqua_ml.inference import predict_record

    model = get_predictor()
    result = predict_record(model, observation)
    result["modele"] = "RandomForest(100) — baseline officielle V0"
    result["version_experimentale"] = "V7-final (identique à la baseline V0)"
    return result
