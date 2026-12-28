# Smart Startup Aquatech — Partie I : Classification
# Raccourcis des opérations courantes. Python 3.12 requis.
# Usage : make <cible>   (make help pour la liste)

.PHONY: help install notebook notebook-regression notebook-clustering train evaluate export predict api test test-fast lint clean bundle

PYTHON ?= python3
VENV   ?= .venv
BIN    := $(VENV)/bin

help: ## Affiche cette aide
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Crée le virtualenv et installe les dépendances
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt
	@echo "Virtualenv prêt : source $(VENV)/bin/activate"

notebook: ## Réexécute le notebook de classification de haut en bas (≈ 12 min)
	$(BIN)/jupyter nbconvert --to notebook --execute --inplace \
		notebooks/classification_aquaculture.ipynb

notebook-regression: ## Réexécute le notebook de la Partie II (≈ 1 min)
	$(BIN)/jupyter nbconvert --to notebook --execute --inplace \
		notebooks/regression_fishprice.ipynb

notebook-clustering: ## Réexécute le notebook de la Partie III (≈ 1 min)
	$(BIN)/jupyter nbconvert --to notebook --execute --inplace \
		notebooks/clustering_pondsdata.ipynb

train: ## Entraîne les 5 modèles de la baseline et affiche les métriques
	$(BIN)/python scripts/train.py

evaluate: ## Évalue les modèles ; échoue si écart > 1e-6 vs résultats de référence
	$(BIN)/python scripts/evaluate.py

export: ## Exporte les 11 artefacts joblib + model_metadata.json (avec vérifications)
	$(BIN)/python scripts/export_models.py

predict: ## Prédiction de démonstration sur 4 observations réelles du jeu
	$(BIN)/python scripts/predict.py

api: ## Démarre l'API FastAPI (http://127.0.0.1:8000/docs)
	$(BIN)/uvicorn api.main:app --reload

test: ## Suite complète des tests pytest (59 tests : I 33, II 13, III 13)
	$(BIN)/pytest tests/ -v

test-fast: ## Tests sans la CV des modèles optimisés (rapide)
	$(BIN)/pytest tests/ -v -k "not optimized_rf_reproducible"

lint: ## Vérifie que les scripts se compilent (syntaxe)
	$(BIN)/python -m py_compile src/aqua_ml/*.py scripts/*.py api/*.py tests/*.py
	@echo "Syntaxe OK"

clean: ## Supprime les caches locaux
	rm -rf .pytest_cache src/aqua_ml/__pycache__ api/__pycache__ tests/__pycache__ scripts/__pycache__
	find . -name "*.pyc" -delete

bundle: ## Crée un bundle git de sauvegarde (SMART_STARTUP_AQUATECH.bundle)
	git bundle create SMART_STARTUP_AQUATECH.bundle main --all
	@echo "Bundle créé : SMART_STARTUP_AQUATECH.bundle"
