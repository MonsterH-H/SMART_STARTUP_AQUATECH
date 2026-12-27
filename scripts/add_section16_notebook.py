#!/usr/bin/env python3
"""Ajoute la section « Exploitation » au notebook, avant la conclusion.

Résultat : « ## 15. Exploitation : export des modèles, inférence autonome
et API » insérée avant « ## 16. Conclusion » (renumérotée depuis 15).
La section utilise le paquet src/aqua_ml — aucune valeur en dur.
"""

import json
from pathlib import Path

NB = Path("notebooks/classification_aquaculture.ipynb")
nb = json.loads(NB.read_text(encoding="utf-8"))
cells = nb["cells"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


# --- Repérer la conclusion -------------------------------------------------
conclusion_idx = None
for i, c in enumerate(cells):
    src = "".join(c.get("source", []))
    if c["cell_type"] == "markdown" and src.strip().startswith("## 15. Conclusion"):
        conclusion_idx = i
        break
assert conclusion_idx is not None, "Cellule « ## 15. Conclusion » introuvable"

# --- Renuméroter la conclusion : 15 → 16 -----------------------------------
conc_src = "".join(cells[conclusion_idx]["source"])
assert "## 15. Conclusion" in conc_src
cells[conclusion_idx]["source"] = conc_src.replace(
    "## 15. Conclusion", "## 16. Conclusion", 1
).splitlines(keepends=True)

# --- Contenu de la nouvelle section 15 --------------------------------------
section = [
    md("""## 15. Exploitation : export des modèles, inférence autonome et API

Les sections précédentes ont produit un modèle validé (la forêt aléatoire
baseline, décision argumentée en 10.1) ; cette section rend ce modèle
**réellement utilisable en dehors du notebook**. Trois livrables techniques
en découlent, tous fondés sur le paquet `src/aqua_ml` du dépôt :

1. **des artefacts joblib** (`models/baseline/`, `models/production/`) :
   pipelines complets rechargeables depuis n'importe quel script Python,
   documentés par `models/model_metadata.json` (algorithme, hyperparamètres,
   ordre des variables, performances mesurées, statut) ;
2. **un script de prédiction autonome** (`scripts/predict.py`) : charge
   l'artefact, valide une observation, prédit la classe et affiche les
   probabilités, la confiance et les avertissements d'extrapolation ;
3. **une API FastAPI** (`api/`) : prototype du service AquaSentinel avec
   `GET /health`, `GET /model-info`, `POST /predict` et `POST /predict-batch`,
   validée par les tests `tests/test_api.py`.

Point de vigilance scientifique : les artefacts exportés sont entraînés sur
un jeu **synthétique** — leur statut est « prototype pédagogique », pas
« système validé pour la production » (cf. section 14 et question 21)."""),
    code("""# Section 15 — Exploitation : export, rechargement et inférence autonome.
# Le paquet src/aqua_ml centralise la configuration (variables, graine,
# hyperparamètres) : le notebook et les scripts partagent la même source de vérité.
import sys, os

SRC = os.path.join(BASE, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from aqua_ml import config as cfg
from aqua_ml.data import load_dataset, make_split
from aqua_ml.evaluation import summarize_final_model
from aqua_ml.export import export_models, load_production_model
from aqua_ml.inference import predict_record
from aqua_ml.training import train_baseline_models

print("Paquet aqua_ml importé depuis :", SRC)
print("Variables attendues (ordre canonique) :", cfg.FEATURES[:3], "…")
print("Graine :", cfg.RANDOM_STATE, "| Test :", int(cfg.TEST_SIZE * 100), "%")"""),
    md("""### 15.1 Export des artefacts joblib et métadonnées

L'export réentraîne la baseline officielle avec exactement les paramètres de
la section 7 (graine 42, split stratifié), évalue le modèle final sur le test
et écrit les fichiers. Le scaler des pipelines KNN / régression logistique
fait partie de l'artefact : un consommateur n'a rien à recalculer."""),
    code("""# Entraînement officiel puis export complet (baseline + production + métadonnées)
df_exploit = load_dataset()
X_train_e, X_test_e, y_train_e, y_test_e = make_split(df_exploit)

models_exploit = cfg.build_baseline_models()
train_baseline_models(X_train_e, y_train_e, models_exploit)

summary_exploit = summarize_final_model(models_exploit, X_test_e, y_test_e)
print("Évaluation du modèle final exporté (test n =", summary_exploit["n_test"], ") :")
print("  accuracy  :", round(summary_exploit["accuracy_test"], 6))
print("  F1 macro  :", round(summary_exploit["f1_macro_test"], 6))

written = export_models(models_exploit, X_test_e, y_test_e, summary_exploit)
print("\\nFichiers écrits :")
for p in written:
    print("  -", os.path.relpath(p, BASE))"""),
    md("""### 15.2 Rechargement depuis le disque et inférence sur des observations réelles

Le test décisif : **un nouveau chargement** de l'artefact (sans le modèle en
mémoire) doit reproduire exactement les prédictions. Les observations de
démonstration sont des lignes réelles du jeu audité — indices 2900 (classe
réelle 0), 1500 (classe 1) et 0 (classe 2) — et non des mesures terrain
indépendantes. La lecture des valeurs se fait directement dans le fichier :
le jeu étant construit par plages de seuils, un simple arrondi de `H2S_mgL`
(0,0192 → 0,019) suffit à changer la classe prédite, ce que la section 10.6
documentait déjà sur le bruit de mesure."""),
    code("""# Rechargement depuis le disque (simule un nouveau processus)
modele_charge = load_production_model()
print("Artefact rechargé :", type(modele_charge).__name__)

demo_indices = {"ligne 2900 (réelle 0)": 2900, "ligne 1500 (réelle 1)": 1500, "ligne 0 (réelle 2)": 0}
for label, idx in demo_indices.items():
    row = df_exploit.iloc[idx]
    record = {c: float(row[c]) for c in cfg.FEATURES}
    out = predict_record(modele_charge, record)
    print(f"\\n{label} :")
    print(f"  classe prédite : {out['classe_predite']} — {out['libelle']}")
    print(f"  probabilités   : " + ", ".join(
        f"classe {c} : {p:.4f}" for c, p in sorted(out['probabilites_par_classe'].items())))
    print(f"  confiance      : {out['confiance']:.4f}")
    if out['avertissements']:
        for w in out['avertissements']:
            print(f"  ⚠ {w}")"""),
    md("""### 15.3 L'API FastAPI du prototype AquaSentinel

Le dossier `api/` transforme l'artefact en service : l'application charge
le modèle **une seule fois au démarrage** puis sert chaque requête sans
réentraînement. La validation Pydantic applique les mêmes règles que
`prepare_features` (variables obligatoires, types numériques, pH ≤ 14) ;
une requête invalide est rejetée en HTTP 422 sans interrompre le service.

```bash
# Démarrage du service (depuis la racine du dépôt)
uvicorn api.main:app --reload

# Endpoints
#   GET  /health        → {"status": "ok", "modele_charge": true, ...}
#   GET  /model-info   → algorithme, hyperparamètres, performances, limites
#   POST /predict      → classe prédite, libellé, probabilités, confiance
#   POST /predict-batch → prédictions par lot (≤ 1 000)
```

Exemple de réponse de `POST /predict` (ligne 2900 du jeu) :

```json
{"classe_predite": 0, "libelle": "Qualité excellente",
 "probabilites_par_classe": {"0": 1.0, "1": 0.0, "2": 0.0},
 "confiance": 1.0, "avertissements": [],
 "note_prudence": "Prototype entraîné sur données synthétiques : …"}
```

La suite de tests `tests/` (31 tests, `pytest tests/ -v`) vérifie de bout en
bout : les invariants des données, la reproduction des métriques de
référence (écart < 1e-6), le rechargement des artefacts, la cohérence
notebook ↔ artefact ↔ API, et le rejet propre des entrées invalides."""),
]

cells[conclusion_idx:conclusion_idx] = section

NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Notebook mis à jour : {len(cells)} cellules — section 15 (exploitation) insérée, conclusion renumérotée en 16")
