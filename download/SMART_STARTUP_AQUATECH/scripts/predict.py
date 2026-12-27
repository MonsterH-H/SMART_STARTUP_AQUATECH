#!/usr/bin/env python3
"""Prédiction autonome à partir du modèle exporté (sans notebook).

Usage :
    python scripts/predict.py                          # 4 observations de démonstration
    python scripts/predict.py --json                  # sortie JSON complète
    python scripts/predict.py --file mesures.json     # fichier JSON (1 obs. ou liste)
    python scripts/predict.py --temp 26.2 --do 5.8 --ph 7.9 ...   # une observation

Charge models/production/random_forest_final.joblib, valide l'observation,
prédit la classe, affiche les probabilités par classe, le niveau de
confiance et une interprétation prudente. Les observations de démonstration
proviennent du jeu de données lui-même (indices et valeurs indiqués), pas de
mesures terrain indépendantes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqua_ml import config  # noqa: E402


def demo_records() -> list[tuple[str, dict, int | None]]:
    """Observations de démonstration tirées du jeu audité (reproductibles).

    Chaque entrée : (description, valeurs des 14 variables, classe réelle si
    connue). Les indices des lignes du CSV sont donnés pour traçabilité — le
    but est de montrer le fonctionnement de l'inférence, pas de présenter des
    mesures terrain indépendantes.
    """
    df = None
    try:
        from aqua_ml.data import load_dataset
        df = load_dataset()
    except Exception:
        pass

    records = []
    if df is not None:
        picks = [
            ("ligne 2900 — profil classe 0", 2900),
            ("ligne 1500 — profil classe 1", 1500),
            ("ligne 0 — profil classe 2 (mauvaise qualité)", 0),
            ("ligne 48 — oxygène dissous minimal du jeu (0,134 mg/L)", 48),
        ]
        for label, idx in picks:
            row = df.iloc[idx]
            rec = {c: float(row[c]) for c in config.FEATURES}
            records.append((label, rec, int(row[config.TARGET])))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="sortie JSON")
    parser.add_argument("--file", type=str, default=None,
                        help="fichier JSON : un objet ou une liste d'objets")
    for feat in config.FEATURES:
        # Deux formes acceptées : la variable exacte (--DO_mgL) et sa forme
        # minuscule sans tiret bas (--do-mgl), plus confortable au clavier.
        parser.add_argument(
            f"--{feat}",
            f"--{feat.replace('_', '-').lower()}",
            dest=feat,
            type=float,
            default=None,
            help=config.FEATURE_DESCRIPTIONS.get(feat, feat),
        )
    args = parser.parse_args()

    from aqua_ml.export import load_production_model
    from aqua_ml.inference import predict_record

    try:
        model = load_production_model()
    except FileNotFoundError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    # --- Source des observations ---
    records: list[tuple[str, dict, int | None]] = []
    if args.file:
        payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
        payload = [payload] if isinstance(payload, dict) else payload
        records = [(f"observation {i+1} ({args.file})", rec, None)
                   for i, rec in enumerate(payload)]
    else:
        cli_values = {feat: getattr(args, feat) for feat in config.FEATURES}
        if any(v is not None for v in cli_values.values()):
            missing = [k for k, v in cli_values.items() if v is None]
            if missing:
                print(f"Erreur : variables manquantes en ligne de commande : {missing}",
                      file=sys.stderr)
                return 1
            records = [("observation fournie en CLI", cli_values, None)]
        else:
            records = demo_records()

    # --- Prédiction ---
    results = []
    for label, rec, true_class in records:
        try:
            out = predict_record(model, rec)
        except ValueError as exc:
            print(f"Erreur sur « {label} » : {exc}", file=sys.stderr)
            return 1
        out["observation"] = label
        out["classe_reelle"] = true_class
        results.append(out)

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    for out in results:
        print("=" * 78)
        print(f"Observation : {out['observation']}")
        if out["classe_reelle"] is not None:
            print(f"  Classe réelle (jeu de données) : {out['classe_reelle']} — "
                  f"{config.CLASS_LABELS.get(out['classe_reelle'], '?')}")
        print(f"  → Classe prédite : {out['classe_predite']} — {out['libelle']}")
        print(f"  Probabilités : " + " | ".join(
            f"classe {c} : {p:.4f}" for c, p in sorted(out["probabilites_par_classe"].items())))
        print(f"  Confiance : {out['confiance']:.4f}")
        if out["avertissements"]:
            for w in out["avertissements"]:
                print(f"  ⚠ {w}")
        print(f"  Note : {out['note_prudence']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
