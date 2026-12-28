"""Chargement et validation des données.

Responsabilités :
- lire le jeu audité (data/processed/dataset_nettoyé_audit.csv), reconstruit et
  validé cellule par cellule par le notebook (question 2 du rapport) ;
- vérifier les invariants du protocole : 4 300 lignes, 15 colonnes, 14
  variables numériques, cible entière à trois modalités, aucun manquant,
  aucun doublon — tout écart est une erreur bloquante, pas un avertissement ;
- exposer `load_dataset` et `make_split` utilisés par les scripts, les tests
  et l'API (jamais deux codes de chargement différents).
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from aqua_ml.classification import config


class DataValidationError(Exception):
    """ Levée lorsque le jeu de données viole un invariant du protocole. """


def load_dataset(path=None) -> pd.DataFrame:
    """Charge le jeu audité et vérifie tous les invariants du protocole.

    Parameters
    ----------
    path:
        Chemin optionnel d'un CSV alternatif (utilisé par les tests pour
        vérifier la robustesse). Par défaut : config.PROCESSED_CSV_PATH.

    Returns
    -------
    pd.DataFrame
        4 300 lignes × 15 colonnes, colonnes ordonnées FEATURES + [TARGET].
    """
    path = config.PROCESSED_CSV_PATH if path is None else path
    df = pd.read_csv(path)

    # Ordre canonique : FEATURES puis cible — l'ordre des 14 variables est
    # celui attendu par les modèles exportés.
    missing = [c for c in config.FEATURES + [config.TARGET] if c not in df.columns]
    if missing:
        raise DataValidationError(f"Colonnes absentes du fichier {path} : {missing}")
    df = df[config.FEATURES + [config.TARGET]].copy()

    if df.shape != (4300, 15):
        raise DataValidationError(
            f"Dimensions attendues (4300, 15), obtenues {df.shape} — "
            "le fichier source a-t-il été modifié ?"
        )
    if df[config.FEATURES].isna().any().any():
        n = int(df[config.FEATURES].isna().sum().sum())
        raise DataValidationError(f"{n} valeurs manquantes inattendues dans X.")
    if df[config.TARGET].isna().any():
        raise DataValidationError("Valeurs manquantes inattendues dans la cible.")
    if df.duplicated().any():
        raise DataValidationError("Doublons stricts inattendus (audit : 0 doublon).")
    if not df[config.FEATURES].apply(pd.api.types.is_numeric_dtype).all():
        bad = [c for c in config.FEATURES if not pd.api.types.is_numeric_dtype(df[c])]
        raise DataValidationError(f"Variables non numériques : {bad}")
    if sorted(df[config.TARGET].unique().tolist()) != [0, 1, 2]:
        raise DataValidationError(
            f"Modalités de la cible attendues {{0, 1, 2}}, obtenues {sorted(df[config.TARGET].unique().tolist())}."
        )
    expected_counts = {0: 1400, 1: 1400, 2: 1500}
    counts = df[config.TARGET].value_counts().to_dict()
    if {k: counts[k] for k in expected_counts} != expected_counts:
        raise DataValidationError(
            f"Effectifs par classe attendus {expected_counts}, obtenus {counts}."
        )
    return df


def make_split(df: pd.DataFrame):
    """Reproduit la séparation imposée par le cahier pédagogique.

    train_test_split(test_size=0.2, random_state=42, stratify=y) — exactement
    les paramètres du notebook : la répartition obtenue est donc
    Train 3 440 (1 120/1 120/1 200) et Test 860 (280/280/300).
    """
    X = df[config.FEATURES]
    y = df[config.TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test
