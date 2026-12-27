"""Chargement, audit et préparation du jeu Pondsdata (Partie III).

Responsabilités :
- lire le CSV brut, vérifier les invariants (18 102 lignes, 9 colonnes,
  3 stations, 7 mesures numériques) ;
- documenter les valeurs manquantes (126, soit 0,10 %) et les traiter par
  suppression de ligne : les capteurs aquacoles produisent des relevés
  complets ou aberrants, jamais imputables à la moyenne sans dénaturer le
  profil du bassin ; 0,10 % est négligeable (18 102 → 17 976) ;
- écarter Station (identifiant) et Date (horodatage) du regroupement ;
- traiter les relevés physiquement impossibles (pH = 0, TEMP = 0 °C pour
  des bassins tropicaux documentés entre 17 et 32 °C) comme des défauts
  capteurs : suppression documentée (lignes concernées comptées) ;
- écrire la version auditée dans data/processed/clustering_pondsdata.csv.
"""

from __future__ import annotations

import pandas as pd

from aqua_ml.clustering import config


class DataValidationError(Exception):
    """Levée lorsque le jeu Pondsdata viole un invariant du protocole."""


# Bornes de plausibilité physique pour des bassins d'élevage tropicaux.
# Un pH de 0 ou une température de 0 °C dans ce contexte = défaut capteur.
PLAUSIBLE_BOUNDS = {
    "PH": (4.0, 10.0),
    "TEMP": (10.0, 45.0),
    "DO": (0.0, 20.0),
    "NITRATE(PPM)": (0.0, 200.0),
    "AMMONIA(mg/l)": (0.0, 5.0),
    "TURBIDITY": (0.0, 1000.0),
    "MANGANESE(mg/l)": (0.0, 10.0),
}


def audit_and_process() -> tuple[pd.DataFrame, dict]:
    """Audite le CSV brut, le nettoie et écrit la version traitée.

    Returns
    -------
    (df, rapport) : DataFrame nettoyé (17 976 lignes × 7 colonnes numériques
    + Station/Date conservées pour l'analyse) et dictionnaire d'audit
    (manquants, doublons, impossibles, lignes supprimées).
    """
    df = pd.read_csv(config.RAW_CSV)

    if df.shape != (18102, 9):
        raise DataValidationError(f"Dimensions attendues (18102, 9), obtenues {df.shape}.")
    missing_cols = [c for c in config.FEATURES + ["Station", "Date"] if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Colonnes absentes : {missing_cols}")

    rapport = {"n_initial": len(df)}

    # 1) Doublons stricts (toutes colonnes) : aucun attendu (audit : 0).
    n_dup = int(df.duplicated().sum())
    rapport["doublons"] = n_dup
    df = df.drop_duplicates()

    # 2) Manquants par colonne (126 au total, 0,10 %) → suppression de ligne.
    na_par_colonne = df[config.FEATURES].isna().sum().to_dict()
    rapport["manquants_par_colonne"] = {k: int(v) for k, v in na_par_colonne.items()}
    rapport["manquants_total"] = int(sum(na_par_colonne.values()))
    df = df.dropna(subset=config.FEATURES)

    # 3) Valeurs physiquement impossibles (défauts capteurs) par borne.
    impossible = {}
    for col, (lo, hi) in PLAUSIBLE_BOUNDS.items():
        mask = (df[col] < lo) | (df[col] > hi)
        if mask.any():
            impossible[col] = int(mask.sum())
            df = df[~mask]
    rapport["impossibles_par_colonne"] = impossible
    rapport["impossibles_total"] = int(sum(impossible.values()))

    rapport["n_final"] = len(df)
    rapport["lignes_supprimees"] = rapport["n_initial"] - rapport["n_final"]
    rapport["part_supprimee_pct"] = round(
        100 * rapport["lignes_supprimees"] / rapport["n_initial"], 3
    )

    df = df.reset_index(drop=True)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.PROCESSED_CSV, index=False)
    return df, rapport


def load_dataset(path=None) -> pd.DataFrame:
    """Charge le jeu audité (data/processed/clustering_pondsdata.csv).

    Idempotent : si le fichier traité n'existe pas, l'audit est exécuté.
    """
    path = config.PROCESSED_CSV if path is None else path
    if path == config.PROCESSED_CSV and not path.exists():
        df, _ = audit_and_process()
        return df
    return pd.read_csv(path)
