"""Modules de la Partie II — Régression (REGRESSION_FishPrice).

Séparés du paquet de classification pour garder chaque partie lisible et
testable indépendamment. Le protocole suit le cahier des charges :
80/20, random_state=42, trois modèles obligatoires (approche linéaire,
arbre, voisinage), métriques MAE, RMSE, R².
"""

from aqua_ml.regression.config import (
    FEATURES,
    TARGET,
    RANDOM_STATE,
    TEST_SIZE,
    build_baseline_models,
    build_final_model,
    FINAL_MODEL_KEY,
)

__all__ = [
    "FEATURES",
    "TARGET",
    "RANDOM_STATE",
    "TEST_SIZE",
    "build_baseline_models",
    "build_final_model",
    "FINAL_MODEL_KEY",
]
