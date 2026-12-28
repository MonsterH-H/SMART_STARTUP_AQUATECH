#!/usr/bin/env python3
"""Évalue les modèles entraînés et vérifie la cohérence avec le notebook.

Usage :
    python scripts/evaluate.py           # entraîne, évalue, compare au référence
    python scripts/evaluate.py --json

Reproduit l'évaluation officielle (test + CV 5 plis sur le train) et compare
chaque métrique aux valeurs consignées dans results/classification/ — un écart
supérieur à 1e-6 signale une dérive du protocole et échoue (exit 1).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqua_ml import config  # noqa: E402
from aqua_ml.data import load_dataset, make_split  # noqa: E402
from aqua_ml.evaluation import (  # noqa: E402
    check_against_reference,
    cross_validate_models,
    evaluate_on_test,
    summarize_final_model,
)
from aqua_ml.training import train_baseline_models  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="sortie JSON")
    args = parser.parse_args()

    df = load_dataset()
    X_train, X_test, y_train, y_test = make_split(df)
    models = config.build_baseline_models()
    train_baseline_models(X_train, y_train, models)

    test_metrics = evaluate_on_test(models, X_test, y_test)
    cv_metrics = cross_validate_models(models, X_train, y_train)
    final_summary = summarize_final_model(models, X_test, y_test)
    problems = check_against_reference(test_metrics)

    if args.json:
        print(json.dumps(
            {
                "metriques_test": test_metrics.to_dict(orient="records"),
                "validation_croisee": cv_metrics.to_dict(orient="records"),
                "modele_final": final_summary,
                "ecarts_vs_reference": problems,
            },
            ensure_ascii=False, indent=2, default=str,
        ))
    else:
        print("=== Métriques sur le test (n = 860) ===")
        print(test_metrics.to_string(index=False))
        print("\n=== Validation croisée 5 plis (train uniquement) ===")
        print(cv_metrics.to_string(index=False))
        print("\n=== Modèle final retenu ===")
        print(json.dumps(final_summary, ensure_ascii=False, indent=2))
        if problems:
            print("\n⚠ Écarts vs résultats de référence :")
            for p in problems:
                print(f"  - {p}")
        else:
            print("\nCohérence vérifiée : chaque métrique coïncide avec results/classification/ (écart < 1e-6).")

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
