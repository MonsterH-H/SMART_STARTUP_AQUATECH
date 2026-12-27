"""API FastAPI AquaSentinel — service de prédiction de la qualité de l'eau.

Prototype expérimental du service imaginé par la startup fictive
AquaSentinel (Smart Startup Aquatech, Partie I). Il charge l'artefact
entraîné (models/production/random_forest_final.joblib) au démarrage et
sert trois endpoints :

    GET  /health       — état du service et de l'artefact
    GET  /model-info   — documentation complète du modèle servi
    POST /predict      — prédiction d'une observation (14 variables)
    POST /predict-batch — prédictions par lot (≤ 1 000 observations)

Démarrage :
    uvicorn api.main:app --reload          # développement
    uvicorn api.main:app --host 0.0.0.0 --port 8000   # démonstration

Documentation interactive : http://127.0.0.1:8000/docs (OpenAPI/Swagger).

Avertissement scientifique : le modèle a été entraîné sur un jeu de données
synthétique (Mendeley Data, DOI 10.17632/y78ty2g293.1, CC BY 4.0). Les
métriques mesurent la reconstruction d'une règle de génération par plages et
ne prouvent aucune performance terrain. Ce service est un prototype
pédagogique, pas un système validé pour des décisions d'exploitation.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Rend le paquet aqua_ml importable quand l'API est lancée depuis la racine
# du dépôt (uvicorn api.main:app) — src/ n'est pas installé par pip.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fastapi import Depends, FastAPI, HTTPException, status  # noqa: E402

from api import predictor  # noqa: E402
from api.schemas import (  # noqa: E402
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    WaterObservation,
)

app = FastAPI(
    title="AquaSentinel — API de classification de la qualité de l'eau",
    description=(
        "Prototype expérimental du service AquaSentinel (Partie I — Classification). "
        "Prédit la classe de qualité de l'eau (0, 1, 2) d'un bassin d'élevage à partir "
        "de 14 paramètres physico-chimiques. Modèle : Random Forest baseline (100 arbres), "
        "entraîné sur le jeu synthétique attribué au Groupe 5. "
        "**Limite essentielle** : entraîné sur données synthétiques — à valider sur données "
        "réelles avant tout usage opérationnel."
    ),
    version="1.0.0",
)


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["service"],
    summary="État de fonctionnement du service",
)
def health() -> HealthResponse:
    """Vérifie que le service répond et que l'artefact est chargé."""
    try:
        predictor.get_predictor()
        return HealthResponse(
            status="ok",
            modele_charge=True,
            artefact="models/production/random_forest_final.joblib",
        )
    except Exception:
        return HealthResponse(status="degraded", modele_charge=False)


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
    tags=["service"],
    summary="Documentation du modèle servi",
)
def model_info(info: dict = Depends(predictor.model_info)) -> ModelInfoResponse:
    """Algorithme, hyperparamètres, variables, performances mesurées et limites."""
    return ModelInfoResponse(**info)


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        422: {"description": "Observation invalide (variable manquante, non numérique, pH impossible…)"},
        503: {"description": "Artefact indisponible (export non exécuté)"},
    },
    tags=["prediction"],
    summary="Prédit la classe de qualité de l'eau d'une observation",
)
def predict(observation: WaterObservation) -> PredictionResponse:
    """Prédiction d'une observation unique.

    Exemple de requête (corps JSON) :

        {
          "Temp": 20.08, "Turbidity_cm": 42.19, "DO_mgL": 3.51,
          "BOD_mgL": 1.73, "CO2": 7.92, "pH": 8.46,
          "Alkalinity_mgL": 87.23, "Hardness_mgL": 147.96,
          "Calcium_mgL": 26.49, "Ammonia_mgL": 0.012,
          "Nitrite_mgL": 0.006, "Phosphorus_mgL": 0.359,
          "H2S_mgL": 0.0192, "Plankton_noL": 3115
        }

    Réponse : classe prédite, libellé documenté, probabilités par classe,
    confiance, avertissements d'extrapolation et note de prudence.
    """
    try:
        result = predictor.predict(observation.as_record())
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Modèle non disponible : {exc}",
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    return PredictionResponse(**result)


@app.post(
    "/predict-batch",
    response_model=BatchPredictResponse,
    tags=["prediction"],
    summary="Prédit un lot d'observations (1 à 1 000)",
)
def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    """Prédictions par lot : mêmes sorties que /predict, observation par observation."""
    predictions = []
    for i, obs in enumerate(request.observations):
        try:
            predictions.append(PredictionResponse(**predictor.predict(obs.as_record())))
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Modèle non disponible : {exc}",
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Observation {i + 1} invalide : {exc}",
            )
    return BatchPredictResponse(predictions=predictions, n_observations=len(predictions))
