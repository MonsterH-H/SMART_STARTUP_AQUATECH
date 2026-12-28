"""Configuration et modèles de la Partie II — Régression.

Jeu de données : REGRESSION_FishPrice.csv (2 281 observations).
Cible continue : Price.TL (prix en livres turques).
Protocole du cahier des charges : 80 % entraînement / 20 % test,
random_state = 42, pas de stratification (cible continue).

Trois modèles obligatoires (cahier pédagogique, section 6.4) :
- LinearRegression (fit_intercept=True)     — approche linéaire ;
- DecisionTreeRegressor (max_depth=5)       — approche par arbre ;
- KNeighborsRegressor (n_neighbors=5)       — approche par voisinage.

Standardisation : le cahier pédagogique impose StandardScaler avant KNN ;
pour que la comparaison reste équitable, le même scaler ajusté sur le train
est appliqué à la Pipeline des trois modèles (les arbres et la régression
linéaire sont invariants ou non perturbés par ce scaling).
"""

from __future__ import annotations

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

# --- Chemins -----------------------------------------------------------------
# Racine du dépôt (…/src/aqua_ml/regression/config.py → racine = parents[3])
ROOT = Path(__file__).resolve().parents[3]
RAW_CSV = ROOT / "data" / "raw" / "REGRESSION_FishPrice.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_CSV = PROCESSED_DIR / "regression_fishprice.csv"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "regression"
FIGURES_DIR = ROOT / "figures" / "regression"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Ordre canonique des colonnes (les artefacts l'exigent dans cet ordre).
FEATURES = [
    "Weight.g",
    "Length.cm",
    "Width.cm",
    "Height.cm",
    "Cost.TL",
    "Age.years",
    "Quality Score",
    "Season Availability",
]
TARGET = "Price.TL"

# --- Modèles de la baseline officielle (V0) ----------------------------------

BASELINE_MODELS: dict[str, dict] = {
    "Régression linéaire": {
        "model": LinearRegression(fit_intercept=True),
        "scaler": False,       # la régression linéaire n'exige pas de scaling
        "hypers": "fit_intercept=True (cahier pédagogique 6.4)",
    },
    "Arbre de régression": {
        "model": DecisionTreeRegressor(max_depth=5, random_state=RANDOM_STATE),
        "scaler": False,       # invariant d'échelle
        "hypers": "max_depth=5 (cahier pédagogique 6.4), random_state=42",
    },
    "KNN régression": {
        "model": KNeighborsRegressor(n_neighbors=5),
        "scaler": True,        # imposé par le cahier pédagogique
        "hypers": "n_neighbors=5 (cahier pédagogique 6.4), StandardScaler",
    },
}

# Clé du modèle final retenu (mise à jour après l'évaluation comparative).
FINAL_MODEL_KEY = "Régression linéaire"


def _pipeline(entry: dict) -> Pipeline:
    steps = [("scaler", StandardScaler())] if entry["scaler"] else []
    steps.append(("model", entry["model"]))
    return Pipeline(steps)


def build_baseline_models() -> dict[str, Pipeline]:
    """Construit les trois pipelines de la baseline officielle V0."""
    return {name: _pipeline(entry) for name, entry in BASELINE_MODELS.items()}


def build_final_model() -> Pipeline:
    """Pipeline du modèle final retenu pour l'exploitation (baseline)."""
    return _pipeline(BASELINE_MODELS[FINAL_MODEL_KEY])


def demo_records() -> list[dict]:
    """Quatre observations réelles du jeu (lignes 0, 700, 1400, 2279) pour
    les démonstrations de prédiction. Rechargées par les scripts et tests."""
    import pandas as pd

    df = pd.read_csv(PROCESSED_CSV)
    return df.iloc[[0, 700, 1400, 2279]][FEATURES].to_dict("records")
