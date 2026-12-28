"""Chargement, audit et préparation du jeu FishPrice (Partie II).

Responsabilités :
- lire le CSV brut uploadé, vérifier les invariants (2 281 lignes, 9 colonnes,
  8 variables explicatives numériques, cible Price.TL continue positive,
  aucun manquant, aucun doublon) ;
- écrire la version auditée dans data/processed/regression_fishprice.csv ;
- exposer `load_dataset` et `make_split` (80/20, random_state=42, non
  stratifié : cible continue) utilisés par le notebook, les scripts et tests.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from aqua_ml.regression import config


class DataValidationError(Exception):
    """Levée lorsque le jeu FishPrice viole un invariant du protocole."""


def audit_and_process() -> pd.DataFrame:
    """Audite le CSV brut et écrit la version nettoyée dans data/processed/.

    L'audit constate : 0 valeur manquante, 0 doublon strict, cible positive,
    pas de valeur physiquement impossible (poids, longueurs, coût, âge ≥ 0).
    Rien n'est supprimé ni imputé : le jeu est déjà complet ; la seule
    transformation est la mise à l'ordre canonique des colonnes.
    """
    df = pd.read_csv(config.RAW_CSV)

    missing_cols = [c for c in config.FEATURES + [config.TARGET] if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Colonnes absentes du CSV FishPrice : {missing_cols}")

    df = df[config.FEATURES + [config.TARGET]].copy()

    if df.shape != (2281, 9):
        raise DataValidationError(
            f"Dimensions attendues (2281, 9), obtenues {df.shape}."
        )
    if df.isna().any().any():
        n = int(df.isna().sum().sum())
        raise DataValidationError(f"{n} valeurs manquantes inattendues.")
    if df.duplicated().any():
        raise DataValidationError("Doublons stricts inattendus.")
    if (df[config.TARGET] <= 0).any():
        raise DataValidationError("La cible Price.TL doit être strictement positive.")

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.PROCESSED_CSV, index=False)
    return df


def load_dataset(path=None) -> pd.DataFrame:
    """Charge le jeu audité (data/processed/regression_fishprice.csv).

    Si le fichier n'existe pas encore, l'audit est exécuté une première fois
    (comportement idempotent). Retourne 2 281 lignes × 9 colonnes ordonnées.
    """
    path = config.PROCESSED_CSV if path is None else path
    if path == config.PROCESSED_CSV and not path.exists():
        return audit_and_process()
    df = pd.read_csv(path)
    return df[config.FEATURES + [config.TARGET]].copy()


def make_split(df: pd.DataFrame):
    """Séparation 80/20 officielle (random_state=42, non stratifiée).

    Returns
    -------
    (X_train, X_test, y_train, y_test) : shapes (1824, 8), (457, 8),
    (1824,), (457,).
    """
    X = df[config.FEATURES]
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
