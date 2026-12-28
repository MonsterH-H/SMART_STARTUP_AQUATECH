"""Évaluation des regroupements (Partie III) : inertie, silhouette, profils.

Critères internes uniquement (cahier des charges) : inertie (somme des
carrés des distances intra-cluster) et score de silhouette moyen. Les
profils moyens sont restitués dans les unités d'origine pour l'interprétation
métier ; les distances au centroïde servent à repérer les observations
atypiques ou mal rattachées (question III.3-8).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from aqua_ml.clustering import config


def fit_and_evaluate(df: pd.DataFrame, n_clusters: int = config.N_CLUSTERS):
    """Ajuste le pipeline K-Means officiel et calcule les critères internes.

    Returns
    -------
    (pipe, X_scaled, labels, metrics) : pipeline ajusté, matrice standardisée,
    étiquettes de cluster et dictionnaire {inertie, silhouette, n_clusters}.
    """
    X = df[config.FEATURES]
    pipe = config.build_kmeans(n_clusters)
    labels = pipe.fit_predict(X)
    X_scaled = pipe.named_steps["scaler"].transform(X)
    inertie = float(pipe.named_steps["kmeans"].inertia_)
    sil = float(silhouette_score(X_scaled, labels)) if len(set(labels)) > 1 else float("nan")
    metrics = {"n_clusters": n_clusters, "inertie": inertie, "silhouette": sil}
    return pipe, X_scaled, labels, metrics


def explore_k(df: pd.DataFrame, k_range=range(2, 9)) -> pd.DataFrame:
    """Méthode du coude + silhouette pour k = 2..8 (exploration seulement ;
    le modèle final conserve k = 3 imposé par le cahier des charges)."""
    X = df[config.FEATURES]
    rows = []
    for k in k_range:
        pipe = config.build_kmeans(k)
        labels = pipe.fit_predict(X)
        X_scaled = pipe.named_steps["scaler"].transform(X)
        # Silhouette exacte si n <= 10 000, sinon estimation sur un
        # échantillon fixe de 10 000 lignes (graine 42) — la métrique
        # finale du modèle k=3 reste calculée sur l'ensemble complet.
        n = len(X_scaled)
        if n > 10_000:
            sil = float(silhouette_score(
                X_scaled, labels, sample_size=10_000, random_state=config.RANDOM_STATE))
        else:
            sil = float(silhouette_score(X_scaled, labels))
        rows.append({
            "k": k,
            "inertie": float(pipe.named_steps["kmeans"].inertia_),
            "silhouette": sil,
        })
    out = pd.DataFrame(rows)
    config.EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.EXPERIMENTS_DIR / "clustering_exploration_k.csv", index=False)
    return out


def cluster_profiles(df: pd.DataFrame, labels) -> pd.DataFrame:
    """Effectifs et profils moyens par cluster, dans les unités d'origine.

    Returns
    -------
    DataFrame indexée par cluster : effectif, part (%), moyenne des 7
    variables et distance moyenne au centroïde (espace standardisé).
    """
    X = df[config.FEATURES]
    scaler = config.build_kmeans().named_steps["scaler"]  # non ajusté ; recalculé
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    out = df.groupby(pd.Series(labels, name="cluster"))[config.FEATURES].mean()
    out.insert(0, "effectif", df.groupby(pd.Series(labels, name="cluster")).size())
    out.insert(1, "part_pct", 100 * out["effectif"] / len(df))

    # distance moyenne au centroïde du cluster (espace standardisé)
    km = config.build_kmeans().named_steps["kmeans"]
    # centroïdes recalculés depuis les labels (moyennes des points standardisés)
    cents = np.vstack([X_scaled[np.asarray(labels) == c].mean(axis=0)
                       for c in sorted(set(labels))])
    dists = np.linalg.norm(X_scaled - cents[np.asarray(labels)], axis=1)
    dist_df = pd.DataFrame({"cluster": labels, "dist": dists}).groupby("cluster")["dist"].mean()
    out["distance_moyenne_centroide"] = dist_df
    return out.round(3)


def atypical_points(df: pd.DataFrame, labels, quantile: float = 0.99) -> pd.DataFrame:
    """Observations atypiques : distance au centroïde > quantile 99 (Q III.3-8)."""
    from sklearn.preprocessing import StandardScaler
    X = df[config.FEATURES]
    X_scaled = StandardScaler().fit(X).transform(X)
    labels = np.asarray(labels)
    cents = np.vstack([X_scaled[labels == c].mean(axis=0) for c in sorted(set(labels))])
    dists = np.linalg.norm(X_scaled - cents[labels], axis=1)
    seuil = np.quantile(dists, quantile)
    mask = dists > seuil
    out = df.loc[mask, ["Station", "Date"] + config.FEATURES].copy()
    out["cluster"] = labels[mask]
    out["distance_centroide"] = dists[mask].round(3)
    return out


def save_metrics(metrics: dict, name: str = "clustering_kmeans_final") -> None:
    """Écrit les métriques du modèle final dans results/clustering/."""
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.METRICS_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
