#!/usr/bin/env python3
"""Prépare le contenu du rapport markdown pour la génération DOCX.

Parse rapport_classification.md ligne par ligne et produit un JSON de blocs
ordonnés : heading / paragraph / table / list / figure. Robuste : chaque
branche avance TOUJOURS d'au moins une ligne.
"""

import json
import re
from pathlib import Path

ROOT = Path("/home/z/my-project/download/SMART_STARTUP_AQUATECH")
MD = ROOT / "rapport_classification.md"

lines = MD.read_text(encoding="utf-8").splitlines()

FIG_FILES = {
    1: "01_boxplots_outliers.png", 2: "02_distributions_histogrammes.png",
    3: "03_distribution_classes.png", 4: "04_correlation_heatmap.png",
    5: "05_boxplots_par_classe.png", 6: "06_profils_moyens_classes.png",
    7: "07_comparaison_modeles.png", 8: "08_matrices_confusion_tous.png",
    9: "09_feature_importance_rf.png", 10: "10_arbre_decision_visuel.png",
    11: "11_courbes_apprentissage.png", 12: "12_courbes_validation.png",
    13: "13_analyse_erreurs.png", 14: "14_intervalles_confiance_bootstrap.png",
    15: "15_stabilite_importances.png", 16: "16_synthese_experimentations.png",
}


def clean_inline(s: str) -> str:
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    return s.strip()


BULLET = re.compile(r"^\s*[-*]\s+\S")
NUMBERED = re.compile(r"^\s*\d+\.\s+\S")
SEP_ROW = re.compile(r"^\s*\|[\s:|-]+\|\s*$")

blocks = []
i = 0
N = len(lines)
guard = 0

while i < N:
    guard += 1
    assert guard < 50000, "boucle infinie"
    line = lines[i]
    stripped = line.strip()

    # --- Tableau ---
    if stripped.startswith("|") and i + 1 < N and SEP_ROW.match(lines[i + 1]):
        header = [clean_inline(c) for c in stripped.strip("|").split("|")]
        rows = []
        j = i + 2
        while j < N and lines[j].strip().startswith("|"):
            rows.append([clean_inline(c) for c in lines[j].strip().strip("|").split("|")])
            j += 1
        blocks.append({"type": "table", "header": header, "rows": rows})
        i = j
        continue

    # --- Titre ---
    m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
    if m:
        level = len(m.group(1))
        content = clean_inline(m.group(2))
        if level == 1:
            i += 1
            continue
        if content == "Table des matières":
            while i < N and lines[i].strip() != "---":
                i += 1
            i += 1
            continue
        blocks.append({"type": "heading", "level": level, "text": content})
        i += 1
        continue

    # --- Séparateur ---
    if stripped == "---":
        i += 1
        continue

    # --- Citation (avertissement d'intégrité) ---
    if line.startswith(">"):
        buf = []
        while i < N and lines[i].startswith(">"):
            buf.append(re.sub(r"^>\s?", "", lines[i]))
            i += 1
        blocks.append({"type": "quote", "text": clean_inline(" ".join(buf))})
        continue

    # --- Bloc code (annexe E : diagramme d'architecture) ---
    if stripped.startswith("```"):
        buf = []
        i += 1
        while i < N and not lines[i].strip().startswith("```"):
            buf.append(lines[i])
            i += 1
        i += 1
        blocks.append({"type": "codeblock", "text": "\n".join(buf)})
        continue

    # --- Liste à puces ---
    if BULLET.match(line):
        items = []
        while i < N and BULLET.match(lines[i]):
            items.append(clean_inline(re.sub(r"^\s*[-*]\s+", "", lines[i])))
            i += 1
        blocks.append({"type": "list", "items": items})
        continue

    # --- Liste numérotée ---
    if NUMBERED.match(line):
        items = []
        while i < N and NUMBERED.match(lines[i]):
            items.append(clean_inline(re.sub(r"^\s*\d+\.\s+", "", lines[i])))
            i += 1
        blocks.append({"type": "olist", "items": items})
        continue

    # --- Paragraphe ---
    if stripped:
        buf = []
        while i < N and lines[i].strip() \
                and not lines[i].lstrip().startswith(("#", "|", ">")) \
                and not lines[i].strip().startswith("```") \
                and not BULLET.match(lines[i]) and not NUMBERED.match(lines[i]) \
                and lines[i].strip() != "---":
            buf.append(lines[i])
            i += 1
        blocks.append({"type": "paragraph", "text": clean_inline(" ".join(buf))})
        continue

    i += 1  # ligne vide

# --- Insertion des figures après la première citation « Figure N » ---
inserted = set()
out = []
fig_pattern = re.compile(r"Figure\s+(\d+)")
for b in blocks:
    out.append(b)
    if b["type"] in ("paragraph", "heading", "quote"):
        for m in fig_pattern.finditer(b.get("text", "")):
            n = int(m.group(1))
            if n not in inserted and 1 <= n <= 16:
                out.append({"type": "figure", "num": n, "file": FIG_FILES[n]})
                inserted.add(n)
blocks = out

# --- Figures non citées dans le corps : placement manuel raisonné.
# La liste des figures du MD cite les 16 mais a été ignorée avec la TOC ;
# chaque figure restante est insérée dans la section qui traite son contenu.
MANUAL_FIGS = {
    1: "6. Partie I.1",       # boîtes à moustaches / atypiques (Q4 audit IQR)
    6: "Résultat principal — un signal à deux composantes",  # fin Q7 : profils moyens
    9: "12. Explicabilité",   # importances RF
    10: "12. Explicabilité",  # arbre de décision visuel
    11: "Annexe D",           # courbes d'apprentissage
    12: "Annexe D",           # courbes de validation
    13: "Annexe D",           # analyse des erreurs
    14: "Annexe D",           # bootstrap
    15: "Annexe D",           # stabilité des importances
}
FIG_TITLES = {
    1: "Boîtes à moustaches et valeurs atypiques des 14 variables",
    2: "Histogrammes et densités des 14 variables",
    3: "Répartition des classes de la cible Water_Quality",
    4: "Carte thermique des corrélations entre variables numériques",
    5: "Distributions des variables par classe (boîtes à moustaches)",
    6: "Profils moyens normalisés des trois classes",
    7: "Comparaison des cinq modèles sur le jeu de test",
    8: "Matrices de confusion des cinq modèles sur le même jeu de test",
    9: "Importances des variables du Random Forest final",
    10: "Arbre de décision individuel de la baseline (profondeur 5)",
    11: "Courbes d'apprentissage des cinq modèles",
    12: "Courbes de validation : k du KNN et profondeur de l'arbre",
    13: "Analyse des erreurs du modèle final",
    14: "Intervalles de confiance bootstrap (F1 macro, B = 1 000)",
    15: "Stabilité des importances de permutation entre folds",
    16: "Synthèse des expérimentations V1–V6 par F1 macro CV",
}
if inserted != set(range(1, 17)):
    # repérer les index d'ancrage par texte de titre
    out = []
    anchor_idx = {}
    for pos, b in enumerate(blocks):
        for fig_no, anchor in MANUAL_FIGS.items():
            if fig_no not in inserted and (
                (b["type"] == "heading" and b["text"].startswith(anchor))
                or (b["type"] == "paragraph" and b["text"].startswith(anchor))
            ):
                anchor_idx.setdefault(fig_no, pos)
    # insérer après le dernier bloc de la section d'ancrage (avant le titre suivant)
    # → plus simple : insérer juste après le 1er paragraphe/liste suivant l'ancrage
    for fig_no in sorted(MANUAL_FIGS):
        if fig_no in inserted:
            continue
        pos = anchor_idx.get(fig_no)
        if pos is None:
            continue
        # avancer jusqu'à la fin du contenu de la section ancrée (1er paragraphe)
        insert_at = pos + 1
        while insert_at < len(blocks) and blocks[insert_at]["type"] not in ("paragraph", "list", "table"):
            insert_at += 1
        insert_at += 1
        blocks.insert(insert_at, {"type": "figure", "num": fig_no, "file": FIG_FILES[fig_no]})
        inserted.add(fig_no)
        # décaler les ancrages suivants
        for k in list(anchor_idx):
            if anchor_idx[k] >= insert_at:
                anchor_idx[k] += 1

assert inserted == set(range(1, 17)), f"figures manquantes : {set(range(1,17)) - inserted}"

meta = {
    "module": "Digital Skills & IA — cycle d'ingénieur IAGE, filière Aquaculture et Gestion des Exploitations",
    "groupe": "Groupe 5 — startup fictive « AquaSentinel »",
    "annee": "2026–2027",
    "dataset": "CLASSIFICATION_Groupe5_AquacultureWaterQuality.xlsx",
}

Path("/home/z/my-project/scripts/rapport_blocks.json").write_text(
    json.dumps({"meta": meta, "fig_titles": FIG_TITLES, "blocks": blocks}, ensure_ascii=False, indent=1),
    encoding="utf-8",
)
counts = {}
for b in blocks:
    counts[b["type"]] = counts.get(b["type"], 0) + 1
print("Blocs :", counts)
print("Figures insérées :", sorted(inserted))
qs = [b for b in blocks if b["type"] == "heading" and b["level"] == 3 and b["text"].startswith("Question")]
print("Questions H3 :", len(qs))
