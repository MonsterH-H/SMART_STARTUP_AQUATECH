#!/usr/bin/env python3
"""Régénération ciblée des figures harmonisées, à partir des résultats réels
versionnés (aucune valeur inventée) :
  - figures/classification/07_comparaison_modeles.png : axe 0-100 %, barres étiquetées en %
  - figures/clustering/C1_coude_silhouette.png : axe « Coefficient de silhouette moyen »
Reprend exactement le code des notebooks (mis à jour), exécuté isolément.
"""
import json
import sys
from pathlib import Path

ROOT = Path("/home/z/my-project/download/SMART_STARTUP_AQUATECH")
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
          "/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf"]:
    fm.fontManager.addfont(f)
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans SC"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- 07 comparaison
from aqua_ml.classification import config as cfgc

mm = pd.read_csv(ROOT / "results/classification/model_metrics.csv").set_index("modele")[
    ["accuracy_test", "precision_macro", "recall_macro", "f1_macro_test"]
]

fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
x = np.arange(len(mm))
w = 0.2
for i, (col, lab) in enumerate(zip(mm.columns, ["Taux de bonnes prédictions", "Précision moyenne", "Rappel moyen", "Score F1 moyen"])):
    bars = ax.bar(x + (i - 1.5) * w, mm[col] * 100, w, label=lab)
    for b, v in zip(bars, mm[col]):
        ax.text(b.get_x() + b.get_width() / 2, v * 100 + 0.8, f"{v*100:.1f} %",
                ha="center", fontsize=7, rotation=90)
ax.set_xticks(x)
ax.set_xticklabels([m.replace(" (", "\n(") for m in mm.index], fontsize=9)
ax.set_ylim(0, 112)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_ylabel("Score sur le jeu de test (%)")
ax.set_title("Comparaison des cinq modèles sur le jeu de test (n = 860)")
ax.legend(ncol=4, loc="lower center", fontsize=8)
out = ROOT / "figures/classification/07_comparaison_modeles.png"
fig.savefig(out, dpi=300)
plt.close(fig)
print("07_comparaison_modeles.png régénérée :", out.stat().st_size, "octets")

# ---------------------------------------------------------------- C1 coude/silhouette
from aqua_ml.clustering import config as cfgk

expl = pd.read_csv(ROOT / "results/experiments/clustering_exploration_k.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
ax1.plot(expl["k"], expl["inertie"], marker="o", color="#2E86AB")
ax1.set_xlabel("k (nombre de groupes)")
ax1.set_ylabel("Inertie (somme des carrés internes)")
ax1.set_title("(a) Méthode du coude — inertie en fonction de k", fontsize=11)
ax1.grid(alpha=.3)
ax2.plot(expl["k"], expl["silhouette"], marker="s", color="#E63946")
ax2.axvline(3, ls="--", color="grey", lw=1)
ax2.annotate("k final = 3\n(imposé par le cahier)", xy=(3, float(expl[expl.k == 3].silhouette.iloc[0])),
             xytext=(4.2, 0.52), fontsize=9,
             arrowprops=dict(arrowstyle="->", lw=.8))
ax2.set_xlabel("k (nombre de groupes)")
ax2.set_ylabel("Coefficient de silhouette moyen")
ax2.set_title("(b) Coefficient de silhouette moyen en fonction de k", fontsize=11)
ax2.grid(alpha=.3)
fig.suptitle("Figure — Exploration de k : coude et coefficient de silhouette (k final = 3)", fontsize=12)
out = ROOT / "figures/clustering/C1_coude_silhouette.png"
fig.savefig(out, dpi=300)
plt.close(fig)
print("C1_coude_silhouette.png régénérée :", out.stat().st_size, "octets")
