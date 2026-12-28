"""Préparation des variables pour l'entraînement et l'inférence.

Le protocole anti-fuite impose que toute transformation « apprenante » vive
à l'intérieur des pipelines scikit-learn (question 13 du rapport) : la
standardisation de KNN et de la régression logistique est ajustée sur chaque
pli d'entraînement, jamais sur le jeu complet. Ce module ne fait donc aucun
ajustement lui-même : il prépare uniquement X et y et fournit la validation
des entrées utilisée à la fois par le script de prédiction et par l'API.
"""

from __future__ import annotations

from typing import Any

from aqua_ml.classification import config


def prepare_features(record: dict[str, Any]) -> dict[str, float]:
    """Valide et normalise une observation unique destinée à la prédiction.

    Vérifie :
    1. présence des 14 variables exactement (ni plus ni moins) ;
    2. valeurs numériques convertibles (les chaînes numériques sont acceptées) ;
    3. finitude (ni NaN, ni infini) ;
    4. plausibilité physique : les valeurs sortant des plages documentées de la
       source [1] sont signalées dans la réponse, pas rejetées — l'exploitant
       doit savoir qu'une mesure sort des plages observées pendant l'audit.

    Returns
    -------
    dict[str, float]
        Les 14 variables validées, dans l'ordre canonique.

    Raises
    ------
    ValueError
        Avec un message précis si une règle dure (présence, type, finitude,
        pH impossible) est violée.
    """
    missing = [c for c in config.FEATURES if c not in record]
    if missing:
        raise ValueError(f"Variables manquantes : {missing}.")
    extra = [c for c in record if c not in config.FEATURES]
    if extra:
        raise ValueError(f"Variables inconnues : {extra}.")

    import math

    values: dict[str, float] = {}
    for name in config.FEATURES:
        raw = record[name]
        if isinstance(raw, bool):
            raise ValueError(f"{name} : booléen inattendu (valeur numérique attendue).")
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} : valeur non numérique ({raw!r}).") from exc
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"{name} : valeur non finie ({raw!r}).")
        values[name] = value

    # Plausibilité physique — rejet dur uniquement pour le pH, quantité
    # physico-chimique sans unité dont l'échelle est universelle ; pour les
    # autres variables, l'écart aux plages observées est signalé en aval via
    # `range_warnings` (l'API et le script l'affichent en avertissement).
    for name, (low, high) in config.FEATURE_RANGES.items():
        value = values[name]
        if low is not None and value < low:
            raise ValueError(f"{name} : valeur {value} inférieure à la borne basse {low}.")
        if high is not None and value > high:
            if name == "pH":
                raise ValueError(f"pH : valeur {value} physiquement impossible (> 14).")
            # Hors plage documentée mais pas impossible : on laisse passer,
            # `range_warnings` le signalera.
    return values


def range_warnings(values: dict[str, float]) -> list[str]:
    """Liste les variables qui sortent des plages observées pendant l'audit.

    La source [1] documente des plages « acceptable / souhaitable / stress » ;
    l'audit du notebook (section 3.4) a de surcroît repéré des artefacts de
    génération (pH jusqu'à 14,85, température jusqu'à 84,25). Une prédiction
    effectuée hors des plages observées sur les 4 300 lignes doit donc être
    accompagnée d'un avertissement explicite : elle constitue une
    extrapolation, pas une interpolation.
    """
    observed = {
        "Temp": (0.19, 84.25),
        "Turbidity_cm": (0.0, 90.0),
        "DO_mgL": (0.134, 14.97),
        "BOD_mgL": (0.0, 100.0),
        "CO2": (0.0, 100.0),
        "pH": (0.0, 14.85),
        "Alkalinity_mgL": (0.0, 500.0),
        "Hardness_mgL": (0.0, 1000.0),
        "Calcium_mgL": (0.0, 500.0),
        "Ammonia_mgL": (0.0, 1.0),
        "Nitrite_mgL": (0.0, 5.0),
        "Phosphorus_mgL": (0.0, 10.0),
        "H2S_mgL": (0.0, 0.1),
        "Plankton_noL": (0.0, 20000.0),
    }
    warnings: list[str] = []
    for name, (low, high) in observed.items():
        v = values.get(name)
        if v is None:
            continue
        if v < low or v > high:
            warnings.append(
                f"{name} = {v} : hors plage observée pendant l'audit "
                f"[{low} ; {high}] — prédiction extrapolée, à interpréter avec prudence."
            )
    return warnings
