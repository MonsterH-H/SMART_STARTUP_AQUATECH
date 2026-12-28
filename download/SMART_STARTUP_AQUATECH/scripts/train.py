#!/usr/bin/env python3
"""Entraîne les cinq modèles de la baseline officielle V0.

Usage :
    python scripts/train.py            # entraîne et affiche le suivi
    python scripts/train.py --json    # sort le tableau en JSON

Charge le jeu audité, applique la séparation imposée (test_size=0.2,
random_state=42, stratify=y), entraîne les cinq modèles et calcule les
métriques du test. Sert de validation croisée du notebook : les métriques
doivent coïncider avec results/classification/model_metrics.csv (tolérance 1e-6).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Rend src/ importable quel que soit le répertoire d'appel
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqua_ml import config  # noqa: E402
from aqua_ml.data import load_dataset, make_split  # noqa: E402
from aqua_ml.evaluation import evaluate_on_test  # noqa: E402
from aqua_ml.training import train_baseline_models  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="sortie JSON")
    args = parser.parse_args()

    df = load_dataset()
    X_train, X_test, y_train, y_test = make_split(df)

    models = config.build_baseline_models()
    tracking = train_baseline_models(X_train, y_train, models)
    test_metrics = evaluate_on_test(models, X_test, y_test)

    tracking_out = tracking.drop(columns=["estimator"])
    summary = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "graine": config.RANDOM_STATE,
        "durees_entrainement_s": tracking_out.to_dict(orient="records"),
        "metriques_test": test_metrics.to_dict(orient="records"),
    }

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    else:
        print("Baseline officielle V0 — entraînement des cinq modèles imposés")
        print(f"  Train : {summary['n_train']} obs. | Test : {summary['n_test']} obs. | graine 42\n")
        print(test_metrics.to_string(index=False))
        print("\nDurées d'entraînement :")
        print(tracking_out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
