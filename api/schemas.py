"""Schémas Pydantic de l'API : entrée, réponses et erreurs.

La validation Pydantic applique exactement les règles du paquet aqua_ml
(présence des 14 variables, numérique, fini, plausibilité) : une requête
invalide est rejetée en 422 avec un message précis, sans jamais interrompre
le service.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from aqua_ml import config


class WaterObservation(BaseModel):
    """Une observation physico-chimique complète (14 variables)."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    Temp: float = Field(..., description=config.FEATURE_DESCRIPTIONS["Temp"])
    Turbidity_cm: float = Field(..., ge=0, description=config.FEATURE_DESCRIPTIONS["Turbidity_cm"])
    DO_mgL: float = Field(..., ge=0, description=config.FEATURE_DESCRIPTIONS["DO_mgL"])
    BOD_mgL: float = Field(..., ge=0, description=config.FEATURE_DESCRIPTIONS["BOD_mgL"])
    CO2: float = Field(..., ge=0, description=config.FEATURE_DESCRIPTIONS["CO2"])
    pH: float = Field(..., ge=0, le=14, description="Potentiel hydrogène (0–14)")
    Alkalinity_mgL: float = Field(..., ge=0, description=config.FEATURE_DESCRIPTIONS["Alkalinity_mgL"])
    Hardness_mgL: float = Field(..., ge=0, description=config.FEATURE_DESCRIPTIONS["Hardness_mgL"])
    Calcium_mgL: float = Field(..., ge=0, description=config.FEATURE_DESCRIPTIONS["Calcium_mgL"])
    Ammonia_mgL: float = Field(..., ge=0, description=config.FEATURE_DESCRIPTIONS["Ammonia_mgL"])
    Nitrite_mgL: float = Field(..., ge=0, description=config.FEATURE_DESCRIPTIONS["Nitrite_mgL"])
    Phosphorus_mgL: float = Field(..., ge=0, description=config.FEATURE_DESCRIPTIONS["Phosphorus_mgL"])
    H2S_mgL: float = Field(..., ge=0, description=config.FEATURE_DESCRIPTIONS["H2S_mgL"])
    Plankton_noL: float = Field(..., ge=0, description=config.FEATURE_DESCRIPTIONS["Plankton_noL"])

    def as_record(self) -> dict[str, float]:
        return self.model_dump()


class PredictionResult(BaseModel):
    """Réponse d'une prédiction unique."""

    classe_predite: int = Field(..., description="Classe prédite (0, 1 ou 2)")
    libelle: str = Field(..., description="Libellé documenté de la classe")
    probabilites_par_classe: dict[int, float] = Field(
        ..., description="Probabilité de chaque classe (somme = 1)"
    )
    confiance: float = Field(..., description="Probabilité de la classe prédite")
    avertissements: list[str] = Field(
        default_factory=list,
        description="Valeurs hors plages observées pendant l'audit (extrapolation)",
    )
    note_prudence: str = Field(..., description="Rappel des limites du modèle")


class PredictionResponse(PredictionResult):
    """Prédiction + résumé du modèle utilisé (traçabilité de la réponse)."""

    model_config = ConfigDict(protected_namespaces=())

    modele: str = Field(..., description="Nom du pipeline utilisé")
    version_experimentale: str = Field(..., description="Version du protocole d'origine")


class BatchPredictRequest(BaseModel):
    """Requête de prédiction par lot."""

    observations: list[WaterObservation] = Field(
        ..., min_length=1, max_length=1000, description="Liste d'observations (1 à 1 000)"
    )


class BatchPredictResponse(BaseModel):
    """Réponse de prédiction par lot."""

    predictions: list[PredictionResponse]
    n_observations: int


class ErrorResponse(BaseModel):
    """Corps d'erreur standardisé."""

    detail: str


class HealthResponse(BaseModel):
    """Réponse de GET /health."""

    status: str
    modele_charge: bool
    artefact: Optional[str] = None


class ModelInfoResponse(BaseModel):
    """Réponse de GET /model-info."""

    model_config = ConfigDict(protected_namespaces=())

    modele: str
    algorithme: str
    hyperparametres: dict
    variables_entree: list[str]
    libelles_classes: dict[int, str]
    performances_test: dict
    version_experimentale: str
    sklearn_version: str
    avertissement_scientifique: str
    artefact: str
    statut: str
