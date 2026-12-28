"""Configuration centrale du projet.

Un seul endroit définit les chemins, la graine aléatoire, la liste et l'ordre
des variables, les hyperparamètres de la baseline officielle (V0) et le
registre des modèles. Les valeurs reproduisent exactement le protocole du
notebook de référence : si une valeur change ici, elle doit être revalidée.
"""

from __future__ import annotations

import json
from pathlib import Path

# --------------------------------------------------------------------------
# Racine du dépôt : src/aqua_ml/classification/config.py -> remonte de trois niveaux.
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]

# Répertoires (arborescence cible du projet finalisé)
DATA_RAW_DIR = ROOT / "data" / "raw"
DATA_PROCESSED_DIR = ROOT / "data" / "processed"
NOTEBOOKS_DIR = ROOT / "notebooks"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "classification"
EXPERIMENTS_DIR = RESULTS_DIR / "experiments"
MODELS_DIR = ROOT / "models"
API_DIR = ROOT / "api"
TESTS_DIR = ROOT / "tests"

# Fichiers de données
RAW_CSV_PATH = DATA_RAW_DIR / "CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).csv"
RAW_XLSX_PATH = DATA_RAW_DIR / "CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).xlsx"
PROCESSED_CSV_PATH = DATA_PROCESSED_DIR / "dataset_nettoyé_audit.csv"

# Fichiers de résultats de référence (générés et vérifiés par le notebook)
MODEL_METRICS_CSV = METRICS_DIR / "model_metrics.csv"
CROSS_VALIDATION_CSV = METRICS_DIR / "cross_validation.csv"
FINAL_EVAL_JSON = METRICS_DIR / "final_model_evaluation.json"
MANUAL_GLOBAL_CSV = METRICS_DIR / "verification_manuelle_globale.csv"

# Reproductibilité — graine unique du projet (consignée dans experiment_metadata.json)
RANDOM_STATE = 42

# Séparation entraînement/test imposée par le cahier pédagogique
TEST_SIZE = 0.2

# Validation croisée sur l'entraînement uniquement
CV_SPLITS = 5

# --------------------------------------------------------------------------
# Variables : liste ET ordre de référence. Le modèle exporté attend
# exactement ces 14 colonnes, dans cet ordre. Ne pas réordonner sans
# invalider les artefacts déjà exportés.
# --------------------------------------------------------------------------
FEATURES = [
    "Temp",
    "Turbidity_cm",
    "DO_mgL",
    "BOD_mgL",
    "CO2",
    "pH",
    "Alkalinity_mgL",
    "Hardness_mgL",
    "Calcium_mgL",
    "Ammonia_mgL",
    "Nitrite_mgL",
    "Phosphorus_mgL",
    "H2S_mgL",
    "Plankton_noL",
]

TARGET = "Water_Quality"

# Plausibilité physique des entrées (documentation de la source [1] et audit
# du notebook, section 3.4). Servent à la validation des entrées d'inférence :
# une valeur hors intervalle est signalée, pas rejetée silencieusement —
# l'exploitant doit savoir que la mesure sort des plages observées.
FEATURE_RANGES = {
    "Temp": (None, None),        # unité non précisée dans la source ; plage observée 0,19–84,25 (artefacts)
    "Turbidity_cm": (0.0, None),
    "DO_mgL": (0.0, 30.0),
    "BOD_mgL": (0.0, 50.0),
    "CO2": (0.0, 100.0),
    "pH": (0.0, 14.0),
    "Alkalinity_mgL": (0.0, 500.0),
    "Hardness_mgL": (0.0, 1000.0),
    "Calcium_mgL": (0.0, 500.0),
    "Ammonia_mgL": (0.0, 5.0),
    "Nitrite_mgL": (0.0, 10.0),
    "Phosphorus_mgL": (0.0, 10.0),
    "H2S_mgL": (0.0, 2.0),
    "Plankton_noL": (0.0, None),
}

# Correspondance documentée par la source du jeu de données [1]
# (Mendeley Data, DOI 10.17632/y78ty2g293.1 — cf. references/bibliographie.md).
# Le code n'utilise jamais ces libellés pour entraîner : ils servent
# uniquement à l'affichage et à la documentation.
CLASS_LABELS = {
    0: "Qualité excellente",
    1: "Qualité bonne",
    2: "Qualité mauvaise",
}

# Description brève du rôle de chaque variable (documentation d'entrée API)
FEATURE_DESCRIPTIONS = {
    "Temp": "Température de l'eau (unité non précisée dans la source ; °C présumés)",
    "Turbidity_cm": "Turbidité / transparence (cm ; lecture type disque de Secchi suggérée)",
    "DO_mgL": "Oxygène dissous (mg/L)",
    "BOD_mgL": "Demande biochimique en oxygène (mg/L)",
    "CO2": "Dioxyde de carbone (unité non précisée ; mg/L présumés)",
    "pH": "Potentiel hydrogène (sans unité)",
    "Alkalinity_mgL": "Alcalinité totale (mg/L)",
    "Hardness_mgL": "Dureté totale (mg/L)",
    "Calcium_mgL": "Calcium (mg/L)",
    "Ammonia_mgL": "Ammoniac (mg/L)",
    "Nitrite_mgL": "Nitrite (mg/L)",
    "Phosphorus_mgL": "Phosphore (mg/L)",
    "H2S_mgL": "Sulfure d'hydrogène (mg/L)",
    "Plankton_noL": "Plancton (nombre par litre)",
}

# --------------------------------------------------------------------------
# Baseline officielle V0 — les cinq modèles imposés par le cahier pédagogique,
# avec leurs hyperparamètres imposés. Le pipeline final retenu est la forêt
# aléatoire baseline (décision argumentée V7 : gain non significatif des
# candidats optimisés, parcimonie et interprétabilité).
# Le scaler n'est intégré QUE là où le cahier l'impose (KNN, régression
# logistique) — les modèles arborescents n'en ont pas besoin.
# --------------------------------------------------------------------------
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import RobustScaler, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402


def build_baseline_models() -> dict[str, Pipeline | object]:
    """Construit les cinq pipelines de la baseline officielle V0.

    Retourne un dictionnaire nommée → estimateur non entraîné. Chaque appel
    renvoie de nouvelles instances (aucun état partagé entre entraînements).
    """
    return {
        "KNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "Régression logistique": Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Arbre de décision (prof=5)": DecisionTreeClassifier(
            max_depth=5, random_state=RANDOM_STATE
        ),
        "GaussianNB": GaussianNB(var_smoothing=1e-9),
        "Random Forest (100 arbres)": RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE
        ),
    }


# Clé du modèle final retenu (V7 — baseline officielle).
FINAL_MODEL_KEY = "Random Forest (100 arbres)"


def build_final_model():
    """Pipeline du modèle final retenu : RandomForest(100, random_state=42).

    Aucun scaler : les arbres sont invariants d'échelle et la baseline
    officielle n'en comporte pas (cf. rapport, question 13).
    """
    return RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)


def build_optimized_models() -> dict:
    """Construit les cinq pipelines optimisés V5 (meilleurs hyperparamètres du
    GridSearchCV — notebook section 8.5, résultats consignés dans
    results/experiments/gridsearch_best_params.json).

    Fidélité vérifiée : ces pipelines reproduisent exactement les scores CV
    documentés (écart 0,00e+00 sur les cinq, mêmes données, SKF graine 42).
    Statut : candidats expérimentaux V5 — aucun n'a remplacé la baseline
    (décision argumentée V7 : gain non significatif, parcimonie).
    """
    return {
        "KNN optimisé (V5)": Pipeline([
            ("scaler", RobustScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=3, weights="uniform", metric="euclidean")),
        ]),
        "Régression logistique optimisée (V5)": Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, C=100, penalty="l2", random_state=RANDOM_STATE)),
        ]),
        "Arbre de décision optimisé (V5)": DecisionTreeClassifier(
            criterion="entropy", max_depth=None, min_samples_leaf=1, random_state=RANDOM_STATE
        ),
        "GaussianNB optimisé (V5)": GaussianNB(var_smoothing=1e-8),
        "Random Forest optimisée (V5)": RandomForestClassifier(
            n_estimators=250, max_features="sqrt", min_samples_leaf=1, random_state=RANDOM_STATE
        ),
    }


def load_reference_metrics() -> dict:
    """Charge les métriques de référence évaluées par le notebook.

    Source de vérité : results/classification/final_model_evaluation.json. Sert aux
    tests de non-régression et à la documentation des artefacts.
    """
    with open(FINAL_EVAL_JSON, encoding="utf-8") as f:
        return json.load(f)
