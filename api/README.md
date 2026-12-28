# API AquaSentinel — service de prédiction de la qualité de l'eau

API FastAPI du prototype **AquaSentinel** (Smart Startup Aquatech — Partie I).
Elle charge au démarrage l'artefact entraîné
`models/production/random_forest_final.joblib` (exporté par
`scripts/export_models.py`) et sert des prédictions **sans jamais
réentraîner** le modèle à chaque requête.

> ⚠️ **Prototype expérimental.** Le modèle est entraîné sur un jeu de données
> **synthétique** (Mendeley Data, DOI 10.17632/y78ty2g293.1, CC BY 4.0) :
> les métriques (accuracy test 0,9872 ; F1 macro 0,9873) mesurent la
> reconstruction d'une règle de génération par plages et **ne prouvent aucune
> performance terrain**. À valider sur données réelles avant tout usage
> opérationnel (cf. rapport, question 21).

## Démarrage

```bash
# Depuis la racine du dépôt, après installation des dépendances
# et export des modèles (python scripts/export_models.py)
uvicorn api.main:app --reload                  # développement
uvicorn api.main:app --host 0.0.0.0 --port 8000  # démonstration
```

Documentation interactive : **http://127.0.0.1:8000/docs** (Swagger UI),
spécification OpenAPI : http://127.0.0.1:8000/openapi.json.

## Endpoints

| Endpoint | Méthode | Rôle |
|---|---|---|
| `/health` | GET | État du service et de l'artefact |
| `/model-info` | GET | Algorithme, hyperparamètres, variables, performances, limites |
| `/predict` | POST | Prédiction d'une observation (14 variables) |
| `/predict-batch` | POST | Prédictions par lot (1 à 1 000 observations) |

## Exemples

### GET /health

```json
{"status": "ok", "modele_charge": true, "artefact": "models/production/random_forest_final.joblib"}
```

### POST /predict — requête

```json
{
  "Temp": 20.08, "Turbidity_cm": 42.19, "DO_mgL": 3.51,
  "BOD_mgL": 1.73, "CO2": 7.92, "pH": 8.46,
  "Alkalinity_mgL": 87.23, "Hardness_mgL": 147.96,
  "Calcium_mgL": 26.49, "Ammonia_mgL": 0.012,
  "Nitrite_mgL": 0.006, "Phosphorus_mgL": 0.359,
  "H2S_mgL": 0.0192, "Plankton_noL": 3115
}
```

*(Ligne 2900 du jeu audité — classe réelle 0 ; cf. `scripts/predict.py`.)*

### POST /predict — réponse

```json
{
  "classe_predite": 0,
  "libelle": "Qualité excellente",
  "probabilites_par_classe": {"0": 1.0, "1": 0.0, "2": 0.0},
  "confiance": 1.0,
  "avertissements": [],
  "note_prudence": "Prototype entraîné sur données synthétiques : …",
  "modele": "RandomForest(100) — baseline officielle V0",
  "version_experimentale": "V7-final (identique à la baseline V0)"
}
```

### curl

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @exemple_observation.json
```

### Entrées invalides (HTTP 422)

- variable manquante, champ inconnu, valeur non numérique ;
- valeur négative d'une variable à bornes physiques (DO, pH…) ;
- **pH > 14** : physiquement impossible, rejet systématique ;
- les valeurs hors plages *observées* pendant l'audit ne sont pas rejetées :
  elles déclenchent un **avertissement d'extrapolation** dans la réponse.

## Schéma d'entrée

Les 14 variables attendues (noms et types exacts) sont documentées dans
`api/schemas.py` (`WaterObservation`) et dans `src/aqua_ml/classification/config.py`
(`FEATURES` — l'ordre y est canonique). L'API ne modifie jamais les données :
les valeurs transitent du JSON vers le modèle telles quelles.

## Architecture du chargement

- `api/predictor.py` : charge l'artefact **une seule fois** (cache processus,
  `functools.lru_cache`) et lit `models/model_metadata.json` ;
- `api/dependencies.py` : injection FastAPI des prédicteurs ;
- `api/schemas.py` : validation Pydantic (rejet 422 propre, service jamais
  interrompu par une donnée invalide) ;
- `api/main.py` : routes et documentation OpenAPI.

## Tests

```bash
pytest tests/test_api.py -v          # endpoints complets (TestClient)
pytest tests/ -v                     # suite entière (données, modèles, inférence, API)
```
