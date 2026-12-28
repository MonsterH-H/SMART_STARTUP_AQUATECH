"""Paquet AquaML — Smart Startup Aquatech.

Organisation : un sous-paquet par activité (classification, regression,
clustering), chacun autonome. Les imports historiques `from aqua_ml import
config`, `from aqua_ml.data import ...` restent pris en charge et
correspondent à l'activité de classification (Partie I).
"""

__version__ = "1.0.0"

# Compatibilité : les modules de la Partie I restent accessibles à la racine
# du paquet (aqua_ml.config, aqua_ml.data, ...) pour les scripts, l'API et
# les notebooks existants. On enregistre des alias de modules après avoir
# chargé le sous-paquet, sans quoi l'import cyclique au démarrage
# (classification → aqua_ml) casserait le chargement.
import importlib as _importlib

from aqua_ml import classification as _classification  # noqa: F401,E402

for _mod in ("config", "data", "preprocessing", "training", "evaluation", "export", "inference"):
    import sys as _sys
    _sys.modules[f"aqua_ml.{_mod}"] = _importlib.import_module(f"aqua_ml.classification.{_mod}")
