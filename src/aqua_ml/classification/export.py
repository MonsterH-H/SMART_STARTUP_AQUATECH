"""Exportation des modèles entraînés au format joblib + métadonnées JSON.

Chaque artefact est un pipeline complet (prétraitement inclus lorsqu'il
existe) : un consommateur charge l'artefact et prédit directement à partir
des 14 variables brutes, sans réexécuter le notebook ni recalculer un scaler.

Trois statuts documentés (ne jamais présenter un modèle expérimental comme
validé pour la production) :
- baseline/    : les 5 modèles officiels V0 (référence pédagogique) ;
- optimized/   : candidats optimisés V5 (GridSearchCV, entraînement seul) ;
- production/  : le pipeline final retenu (V7 = RF baseline), le seul dont
                 l'évaluation sur test est officielle.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import joblib
import sklearn

from aqua_ml.classification import config


def _artifact_filename(model_name: str) -> str:
    """Nom de fichier sûr : accents et espaces neutralisés."""
    clean = (
        model_name.lower()
        .replace("é", "e")
        .replace("(", "")
        .replace(")", "")
        .replace(" ", "_")
        .replace("=", "_")
        .replace("'", "")
    )
    return f"{clean}.joblib"


def export_models(models: dict, X_test, y_test, summary_final: dict,
                  optimized: dict | None = None,
                  optimized_cv: dict | None = None) -> list[Path]:
    """Exporte les 5 modèles baseline, les 5 candidats optimisés V5 et le
    modèle final, avec métadonnées complètes.

    Parameters
    ----------
    models:
        Les cinq pipelines de la baseline officielle V0 (entraînés).
    X_test, y_test:
        Jeu de test réservé (utilisé uniquement pour documenter le modèle
        final — jamais pour les candidats optimisés).
    summary_final:
        Évaluation du modèle final (summaryze_final_model).
    optimized:
        Dictionnaire optionnel nommée → pipeline optimisé V5 entraîné
        (config.build_optimized_models + train_baseline_models). Si fourni,
        les artefacts sont écrits dans models/optimized/.
    optimized_cv:
        Dictionnaire optionnel nommée → {"moyenne": float, "ecart_type": float}
        des scores CV (train uniquement) des candidats optimisés, consignés
        dans les métadonnées à des fins de traçabilité.

    Returns
    -------
    list[Path]
        Chemins des fichiers joblib écrits.
    """
    written: list[Path] = []
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    for name, estimator in models.items():
        path = config.MODELS_DIR / "baseline" / _artifact_filename(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(estimator, path)
        written.append(path)

    optimized_entries: dict = {}
    if optimized:
        for name, estimator in optimized.items():
            path = config.MODELS_DIR / "optimized" / _artifact_filename(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(estimator, path)
            written.append(path)
            cv_stats = (optimized_cv or {}).get(name, {})
            optimized_entries[name] = {
                "fichier": f"optimized/{_artifact_filename(name)}",
                "algorithme": type(estimator).__name__,
                "configuration": repr(estimator),
                "hyperparametres": (
                    estimator.get_params()
                    if not hasattr(estimator, "named_steps")
                    else {f"{step}": est.get_params() for step, est in estimator.named_steps.items()}
                ),
                "version_experimentale": "V5 (GridSearchCV, train uniquement)",
                "cv_5_folds_f1_macro": cv_stats,
                "source_scores": "results/experiments/gridsearch_best_params.json",
                "statut": (
                    "Candidat expérimental V5 — score CV sur le train uniquement ; "
                    "non retenu (décision V7 : gain non significatif vs baseline, "
                    "parcimonie et interprétabilité). Ne pas utiliser en production."
                ),
            }

    final_path = config.MODELS_DIR / "production" / "random_forest_final.joblib"
    final_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models[config.FINAL_MODEL_KEY], final_path)
    written.append(final_path)

    metadata = {
        "projet": "Smart Startup Aquatech — Partie I : Classification de la qualité de l'eau",
        "genere_le": now,
        "graine_aleatoire": config.RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "variables_entree": config.FEATURES,
        "ordre_variables": "strict — les 14 variables doivent être fournies dans cet ordre",
        "cible": {"nom": config.TARGET, "modalites": [0, 1, 2]},
        "libelles_documentes": config.CLASS_LABELS,
        "avertissement_scientifique": (
            "Modèle entraîné sur un jeu de données synthétique (Mendeley Data, "
            "DOI 10.17632/y78ty2g293.1, CC BY 4.0) : les métriques mesurent la "
            "reconstruction d'une règle de génération par plages et ne prouvent "
            "aucune performance terrain. Validation sur données réelles requise "
            "avant tout usage opérationnel (cf. rapport, question 21)."
        ),
        "statuts": {
            "baseline": (
                "Les cinq modèles officiels V0, entraînés sur (X_train, y_train) ; "
                "évaluation officielle sur le test (cf. results/classification/model_metrics.csv)."
            ),
            "optimized": (
                "Candidats issus du GridSearchCV V5 (résultats CV sur le train "
                "uniquement, cf. results/experiments/gridsearch_best_params.json) ; "
                "aucun n'a remplacé la baseline (décision V7)."
            ),
            "production": (
                "Pipeline final retenu : RandomForest(100, random_state=42) — "
                "baseline officielle V0 (décision argumentée V7 : gain des candidats "
                "non significatif, parcimonie et interprétabilité)."
            ),
        },
        "modeles": {
            "baseline": {
                name: {
                    "fichier": f"baseline/{_artifact_filename(name)}",
                    "algorithme": type(estimator).__name__,
                    "configuration": repr(estimator),
                    "hyperparametres": (
                        estimator.get_params()
                        if not hasattr(estimator, "named_steps")
                        else {f"{step}": est.get_params() for step, est in estimator.named_steps.items()}
                    ),
                    "statut": "Référence pédagogique V0 — évaluation officielle sur test",
                    "performance_test": {
                        "accuracy": None,
                        "f1_macro": None,
                    },
                }
                for name, estimator in models.items()
            },
            "optimized": optimized_entries,
            "production": {
                "fichier": "production/random_forest_final.joblib",
                "algorithme": "RandomForestClassifier",
                "hyperparametres": {
                    "n_estimators": 100,
                    "criterion": "gini",
                    "bootstrap": True,
                    "random_state": 42,
                },
                "variables_entree": config.FEATURES,
                "version_experimentale": "V7-final (identique à la baseline V0)",
                "date_entrainement": now,
                "performances_mesurees": {
                    "accuracy_test": summary_final["accuracy_test"],
                    "precision_macro_test": summary_final["precision_macro_test"],
                    "recall_macro_test": summary_final["recall_macro_test"],
                    "f1_macro_test": summary_final["f1_macro_test"],
                    "matrice_confusion_test": summary_final["matrice_confusion_test"],
                    "cv_5_folds_f1_macro": {"moyenne": 0.9922, "ecart_type": 0.0052},
                    "source": "results/classification/final_model_evaluation.json",
                },
                "statut": (
                    "Pipeline final retenu, évalué une seule fois sur le test intact ; "
                    "usage limité au prototype — validation terrain requise."
                ),
            },
        },
        "emplacement_des_metadonnees": "models/model_metadata.json",
    }
    meta_path = config.MODELS_DIR / "model_metadata.json"
    meta_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    written.append(meta_path)
    return written


def load_production_model(path: Path | None = None):
    """Charge le pipeline final depuis un nouveau processus Python.

    C'est la fonction d'entrée de l'API et du script de prédiction : elle
    garantit qu'un seul artefact est utilisé partout.
    """
    path = config.MODELS_DIR / "production" / "random_forest_final.joblib" if path is None else path
    if not path.exists():
        raise FileNotFoundError(
            f"Artefact introuvable : {path}. Lancez d'abord "
            "`python scripts/export_models.py` ou le notebook (section 15)."
        )
    return joblib.load(path)
