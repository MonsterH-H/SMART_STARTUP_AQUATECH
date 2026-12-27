#!/usr/bin/env python3
"""Audit du notebook classification_aquaculture.ipynb :
cellules, erreurs, imports, hyperparamètres, labels, chemins, graines, splits."""
import json
import re
from pathlib import Path

NB = Path("/home/z/my-project/download/SMART_STARTUP_AQUATECH/classification_aquaculture.ipynb")
nb = json.loads(NB.read_text(encoding="utf-8"))
cells = nb.get("cells", [])
code = [c for c in cells if c.get("cell_type") == "code"]
md = [c for c in cells if c.get("cell_type") == "markdown"]

print(f"TOTAL {len(cells)} cells | {len(code)} code | {len(md)} markdown")
errors = 0
unexec = 0
for i, c in enumerate(cells):
    if c.get("cell_type") != "code":
        continue
    for o in c.get("outputs", []):
        if o.get("output_type") == "error":
            errors += 1
            print(f"  ERROR cell {i}: {o.get('ename')}: {str(o.get('evalue'))[:120]}")
    if not c.get("execution_count"):
        unexec += 1
print(f"error outputs: {errors} | unexecuted code cells: {unexec}")


def src_text(c):
    return "".join(c.get("source", []))


print("\n=== IMPORTS ===")
imports = set()
for c in code:
    for m in re.findall(r"^\s*(?:import|from)\s+([\w.]+)", src_text(c), re.M):
        imports.add(m.split(".")[0])
print(sorted(imports))

print("\n=== CONSTRUCTEURS DE MODELES / PARAMS ===")
pat = re.compile(r"(Classifier|Regress|GaussianNB|KNeighbors|RandomForest|DecisionTree|Logistic|SVC|MLP|GradientBoost|Dummy|Voting|GridSearch|Bagging|AdaBoost)", re.I)
seen = set()
for i, c in enumerate(code):
    for line in src_text(c).splitlines():
        s = line.strip()
        if pat.search(s) and not s.startswith("#") and s not in seen:
            seen.add(s)
            print(f"  [{i}] {s[:170]}")

print("\n=== GRILLES D'HYPERPARAMETRES ===")
for i, c in enumerate(code):
    for line in src_text(c).splitlines():
        s = line.strip()
        if re.search(r"param_grid|param_dist|n_estimators|max_depth|n_neighbors|min_samples|weights=|bootstrap|C\s*=|gamma|learning_rate|subsample", s) and not s.startswith("#"):
            print(f"  [{i}] {s[:170]}")

print("\n=== SEMANTIQUE DES CLASSES / LABELS ===")
seen = set()
for i, c in enumerate(cells):
    for line in src_text(c).splitlines():
        s = line.strip()
        if (re.search(r"\b(Good|Poor|Moderate|Acceptable)\b", s, re.I)
                or re.search(r"(mapping|correspondance|libell|signification|dictionnaire)", s, re.I)
                or re.search(r"\{\s*0\s*:", s)):
            if s not in seen:
                seen.add(s)
                print(f"  [{i}] {s[:170]}")

print("\n=== CHEMINS REFERENCEES ===")
paths = set()
for c in code:
    for m in re.findall(r"[\w./\-é]+(?:\.(?:csv|png|xlsx|json|joblib|txt|md))", src_text(c)):
        paths.add(m)
for p in sorted(paths):
    print(f"  {p}")

print("\n=== RANDOM STATE / SEEDS ===")
seeds = set()
for c in code:
    for m in re.findall(r"random_state\s*=\s*(\d+)", src_text(c)):
        seeds.add(m)
print(sorted(seeds))

print("\n=== SPLITS ===")
for i, c in enumerate(code):
    for line in src_text(c).splitlines():
        s = line.strip()
        if "train_test_split" in s or "test_size" in s or "StratifiedKFold" in s or "cv\s*=" in s:
            print(f"  [{i}] {s[:170]}")

print("\n=== TITRES DES CELLULES MARKDOWN ===")
for i, c in enumerate(md):
    for line in src_text(c).splitlines():
        if line.startswith("#"):
            print(f"  [{i}] {line[:110]}")
