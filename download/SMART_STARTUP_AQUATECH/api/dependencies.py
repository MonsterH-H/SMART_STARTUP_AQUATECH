"""Dépendances FastAPI : accès au prédicteur et aux métadonnées.

Injection explicite plutôt qu'import direct : les tests peuvent remplacer
la dépendance par un double, et le cycle de chargement reste contrôlé (une
seule tentative au premier appel, erreurs claires ensuite).
"""

from __future__ import annotations

from api import predictor


def require_metadata() -> dict:
    """Dépendance : métadonnées de l'artefact (422/503 si absentes)."""
    return predictor.get_metadata()


def require_model_info() -> dict:
    """Dépendance : documentation du modèle servi (GET /model-info)."""
    return predictor.model_info()


def require_predictor():
    """Dépendance : pipeline chargé en mémoire (POST /predict)."""
    return predictor.get_predictor()
