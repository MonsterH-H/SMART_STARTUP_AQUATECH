#!/usr/bin/env python3
"""Exporte les modèles entraînés (joblib + métadonnées JSON).

Usage :
    python scripts/export_models.py

Entraîne la baseline, exporte les cinq modèles dans models/baseline/, le
pipeline final retenu dans models/production/ et écrit models/model_metadata.json
documentant chaque artefact (algorithme, hyperparamètres, variables d'entrée,
version scikit-learn, performances mesurées, statut). Vérifie ensuite que
l'artefact final se recharge depuis un processus Python neuf et reproduit
exactement les prédictions du modèle en mémoire.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqua_ml import config  # noqa: E402
from aqua_ml.data import load_dataset, make_split  # noqa: E402
from aqua_ml.evaluation import cross_validate_models, summarize_final_model  # noqa: E402
from aqua_ml.export import export_models, load_production_model  # noqa: E402
from aqua_ml.inference import predict_record  # noqa: E402
from aqua_ml.training import train_baseline_models  # noqa: E402

# Observations de démonstration lues directement dans le jeu audité au
# moment de l'exécution (lignes 2900 et 0 — classes réelles 0 et 2). Les
# valeurs ne sont pas recopiées en dur : le jeu étant synthétique avec des
# seuils stricts, un simple arrondi de H2S_mgL (0,0192 → 0,019) suffit à
# changer la classe prédite — les valeurs exactes du fichier sont donc lues
# telles quelles.
def _demo_records():
    from aqua_ml.data import load_dataset

    df = load_dataset()
    out = []
    for idx in (2900, 0):
        row = df.iloc[idx]
        rec = {c: float(row[c]) for c in config.FEATURES}
        out.append((f"ligne {idx} — classe réelle {int(row[config.TARGET])}", rec))
    return out


def main() -> int:
    print("Chargement du jeu audité et séparation officielle (graine 42)…")
    df = load_dataset()
    X_train, X_test, y_train, y_test = make_split(df)

    print("Entraînement de la baseline officielle V0 (5 modèles)…")
    models = config.build_baseline_models()
    train_baseline_models(X_train, y_train, models)

    print("Évaluation du modèle final retenu sur le test (n = 860)…")
    summary_final = summarize_final_model(models, X_test, y_test)
    print(json.dumps(summary_final, ensure_ascii=False, indent=2))

    print("\nEntraînement des 5 candidats optimisés V5 (meilleurs hyperparamètres GridSearchCV)…")
    optimized = config.build_optimized_models()
    train_baseline_models(X_train, y_train, optimized)
    cv_opt = cross_validate_models(optimized, X_train, y_train)
    optimized_cv = {
        r["modele"]: {"moyenne": float(r["cv_f1_macro_moyenne"]),
                      "ecart_type": float(r["cv_f1_macro_ecart_type"])}
        for _, r in cv_opt.iterrows()
    }
    # Contrôle de fidélité : les scores CV reconstruits doivent coïncider avec
    # les valeurs documentées du GridSearchCV (tolérance 1e-6).
    gs_doc = json.loads(
        (config.EXPERIMENTS_DIR / "gridsearch_best_params.json").read_text(encoding="utf-8")
    )
    couples = [
        ("KNN optimisé (V5)", "KNN"),
        ("Régression logistique optimisée (V5)", "LogReg"),
        ("Arbre de décision optimisé (V5)", "DecisionTree"),
        ("GaussianNB optimisé (V5)", "GaussianNB"),
        ("Random Forest optimisée (V5)", "RandomForest"),
    ]
    for name_v5, key in couples:
        mes = optimized_cv[name_v5]["moyenne"]
        doc = float(gs_doc[key]["best_cv_f1_macro"])
        if abs(mes - doc) > 1e-6:
            print(f"  ✗ {name_v5} : CV reconstruit {mes:.6f} ≠ documenté {doc:.6f}")
            return 1
    print("  fidélité V5 vérifiée : les 5 scores CV coïncident avec "
          "results/experiments/gridsearch_best_params.json (écart < 1e-6).")

    print("\nExport des artefacts joblib + métadonnées…")
    written = export_models(models, X_test, y_test, summary_final,
                             optimized=optimized, optimized_cv=optimized_cv)
    for p in written:
        print(f"  écrit : {p.relative_to(config.ROOT)}")

    # --- Vérification 1 : rechargement depuis un processus Python neuf ---
    print("\nVérification : rechargement de l'artefact dans un processus Python neuf…")
    probe = subprocess.run(
        [sys.executable, "-I", "-c", (
            "import sys, json;"
            "sys.path.insert(0, r'%s');"
            "from aqua_ml.export import load_production_model;"
            "from aqua_ml.inference import predict_record;"
            "m = load_production_model();"
            "r = predict_record(m, json.loads(sys.argv[1]));"
            "print(json.dumps({'classe': r['classe_predite'], 'confiance': round(r['confiance'], 6)}))"
        ) % str(config.ROOT / "src"), json.dumps(_demo_records()[0][1])],
        capture_output=True, text=True, cwd=str(config.ROOT),
    )
    if probe.returncode != 0:
        print(probe.stderr)
        return 1
    print(f"  processus neuf → {probe.stdout.strip()}")

    # --- Vérification 2 : cohérence mémoire vs artefact rechargé ---
    reloaded = load_production_model()
    for label, rec in _demo_records():
        a = predict_record(models[config.FINAL_MODEL_KEY], rec)
        b = predict_record(reloaded, rec)
        if a["classe_predite"] != b["classe_predite"] or abs(a["confiance"] - b["confiance"]) > 1e-9:
            print(f"  ✗ Incohérence sur l'observation « {label} »")
            return 1
    print("  cohérence vérifiée : artefact rechargé == modèle en mémoire (2 observations).")
    print("\nExport terminé : models/baseline/, models/production/, models/model_metadata.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
