"""Configuration de la Partie III — Clustering.

Jeu de données : CLUSTERING_Pondsdata.csv (18 102 relevés de capteurs).
Variables retenues : les 7 mesures physico-chimiques numériques (Station et
Date sont des identifiants / horodatages : écartés du regroupement, la date
étant documentée en annexe du notebook).
Hyperparamètres imposés par le cahier des charges : K-Means avec
n_clusters=3, n_init=10, random_state=42, StandardScaler avant modélisation.
"""

from __future__ import annotations

from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --- Chemins -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]
RAW_CSV = ROOT / "data" / "raw" / "CLUSTERING_Pondsdata.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_CSV = PROCESSED_DIR / "clustering_pondsdata.csv"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "clustering"
EXPERIMENTS_DIR = RESULTS_DIR / "experiments"
FIGURES_DIR = ROOT / "figures" / "clustering"

RANDOM_STATE = 42
N_CLUSTERS = 3
N_INIT = 10

# Variables retenues pour le regroupement (unités d'origine conservées).
FEATURES = [
    "NITRATE(PPM)",
    "PH",
    "AMMONIA(mg/l)",
    "TEMP",
    "DO",
    "TURBIDITY",
    "MANGANESE(mg/l)",
]

FEATURES_FR = {
    "NITRATE(PPM)": "Nitrate (ppm)",
    "PH": "pH",
    "AMMONIA(mg/l)": "Ammoniac (mg/L)",
    "TEMP": "Température (°C)",
    "DO": "Oxygène dissous (mg/L)",
    "TURBIDITY": "Turbidité (NTU)",
    "MANGANESE(mg/l)": "Manganèse (mg/L)",
}


def build_kmeans(n_clusters: int = N_CLUSTERS) -> Pipeline:
    """Pipeline officiel : StandardScaler + KMeans (cahier des charges).

    k=3 est imposé pour le modèle final ; l'exploration du coude et de la
    silhouette (k de 2 à 8) reste possible en passant ``n_clusters``.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(
            n_clusters=n_clusters, n_init=N_INIT, random_state=RANDOM_STATE
        )),
    ])
