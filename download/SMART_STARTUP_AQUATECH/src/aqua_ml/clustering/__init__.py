"""Modules de la Partie III — Clustering (CLUSTERING_Pondsdata).

Séparés des parties I (classification) et II (régression). Protocole du
cahier des charges : K-Means (n_clusters=3, n_init=10, random_state=42)
sur variables numériques standardisées, évaluation par critères internes
(inertie, silhouette), aucune colonne cible.
"""

from aqua_ml.clustering.config import (
    FEATURES,
    RANDOM_STATE,
    N_CLUSTERS,
    N_INIT,
    build_kmeans,
)

__all__ = ["FEATURES", "RANDOM_STATE", "N_CLUSTERS", "N_INIT", "build_kmeans"]
