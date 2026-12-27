#!/usr/bin/env python3
"""Parseur générique des rapports markdown (Parties II et III).

Même grammaire que parse_rapport.py (heading/paragraph/table/list/figure),
paramétrée par rapport : source MD, figures (dossier + noms), titres, couverture.

Usage :
    python3 parse_rapport_generic.py regression
    python3 parse_rapport_generic.py clustering
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path("/home/z/my-project/download/SMART_STARTUP_AQUATECH")

CONFIGS = {
    "final": {
        "md": ROOT / "rapport_final_consolide.md",
        "figures_dir": "",  # pas de figures dans le consolidé (tableaux de synthèse)
        "fig_files": {},
        "fig_titles": {},
        "cover": {
            "title": "Rapport final — Smart Startup Aquatech",
            "subtitle": "Classification, régression et clustering au service d'AquaSentinel",
            "englishLabel": "AQUASENTINEL — SMART STARTUP AQUATECH",
            "metaLines": [
                "Module : Digital Skills & IA — cycle d'ingénieur IAGE",
                "Filière : Aquaculture et Gestion des Exploitations",
                "Groupe 5 — startup fictive « AquaSentinel »",
                "Année universitaire 2026–2027",
                "Trois activités : classification (I), régression (II), clustering (III)",
            ],
            "footerLeft": "Groupe 5 — AquaSentinel",
            "footerRight": "2026–2027",
        },
        "header": "Smart Startup Aquatech — Rapport final : trois activités ML pour AquaSentinel",
    },
    "regression": {
        "md": ROOT / "rapport_regression.md",
        "figures_dir": "regression",
        "fig_files": {
            1: "R1_distribution_cible_variables.png",
            2: "R2_heatmap_correlations.png",
            3: "R3_predictions_vs_reels.png",
            4: "R4_residus.png",
            5: "R5_coefficients.png",
        },
        "fig_titles": {
            1: "Distribution de la cible Price.TL et des variables explicatives",
            2: "Carte thermique des corrélations du jeu FishPrice",
            3: "Prédictions vs valeurs réelles des trois modèles (test, n = 457)",
            4: "Analyse des résidus du modèle linéaire retenu",
            5: "Coefficients standardisés du modèle linéaire retenu",
        },
        "cover": {
            "title": "Rapport de projet appliqué — Smart Startup Aquatech",
            "subtitle": "Partie II — Régression : prédiction du prix du poisson (FishPrice)",
            "englishLabel": "AQUASENTINEL — SMART STARTUP AQUATECH",
            "metaLines": [
                "Module : Digital Skills & IA — cycle d'ingénieur IAGE",
                "Filière : Aquaculture et Gestion des Exploitations",
                "Groupe 5 — startup fictive « AquaSentinel »",
                "Année universitaire 2026–2027",
                "Jeu de données : REGRESSION_FishPrice.csv — cible Price.TL",
            ],
            "footerLeft": "Groupe 5 — AquaSentinel",
            "footerRight": "2026–2027",
        },
        "header": "Smart Startup Aquatech — Partie II : régression du prix du poisson",
    },
    "clustering": {
        "md": ROOT / "rapport_clustering.md",
        "figures_dir": "clustering",
        "fig_files": {
            1: "C1_coude_silhouette.png",
            2: "C2_clusters.png",
            3: "C3_dispersion_clusters.png",
        },
        "fig_titles": {
            1: "Exploration de k : méthode du coude et silhouette (k final = 3)",
            2: "Regroupements K-Means (k = 3) des 18 053 relevés de bassins",
            3: "Dispersion des variables discriminantes par cluster (unités d'origine)",
        },
        "cover": {
            "title": "Rapport de projet appliqué — Smart Startup Aquatech",
            "subtitle": "Partie III — Clustering : segmentation des bassins (Pondsdata)",
            "englishLabel": "AQUASENTINEL — SMART STARTUP AQUATECH",
            "metaLines": [
                "Module : Digital Skills & IA — cycle d'ingénieur IAGE",
                "Filière : Aquaculture et Gestion des Exploitations",
                "Groupe 5 — startup fictive « AquaSentinel »",
                "Année universitaire 2026–2027",
                "Jeu de données : CLUSTERING_Pondsdata.csv — sans étiquette",
            ],
            "footerLeft": "Groupe 5 — AquaSentinel",
            "footerRight": "2026–2027",
        },
        "header": "Smart Startup Aquatech — Partie III : clustering des bassins",
    },
}


def clean_inline(s: str) -> str:
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
    s = re.sub(r"\*([^*]+)\*", r"\1", s)
    return s.strip()


BULLET = re.compile(r"^\s*[-*]\s+\S")
NUMBERED = re.compile(r"^\s*\d+\.\s+\S")
SEP_ROW = re.compile(r"^\s*\|[\s:|-]+\|\s*$")


def parse(md_path: Path, cfg: dict) -> list[dict]:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    fig_files = cfg["fig_files"]
    nfig = len(fig_files)

    blocks = []
    i = 0
    N = len(lines)
    guard = 0
    while i < N:
        guard += 1
        assert guard < 50000, "boucle infinie"
        line = lines[i]
        stripped = line.strip()

        # Tableau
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

        # Titres
        m = re.match(r"^(#{2,4})\s+(.*)$", stripped)
        if m:
            blocks.append({"type": "heading", "level": len(m.group(1)), "text": clean_inline(m.group(2))})
            i += 1
            continue

        # Code block
        if stripped.startswith("```"):
            j = i + 1
            buf = []
            while j < N and not lines[j].strip().startswith("```"):
                buf.append(lines[j])
                j += 1
            blocks.append({"type": "codeblock", "text": "\n".join(buf)})
            i = j + 1
            continue

        # Citations
        if stripped.startswith(">"):
            buf = []
            while i < N and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip()[1:].strip())
                i += 1
            blocks.append({"type": "quote", "text": clean_inline(" ".join(buf))})
            continue

        # Listes à puces
        if BULLET.match(stripped):
            buf = []
            while i < N and BULLET.match(lines[i].strip()):
                buf.append(clean_inline(re.sub(r"^\s*[-*]\s+", "", lines[i])))
                i += 1
            blocks.append({"type": "list", "items": buf})
            continue

        # Listes numérotées (y compris "1." après texte) → olist
        if NUMBERED.match(stripped) and not re.match(r"^\s*\d+\.\s+\d", stripped):
            buf = []
            while i < N and NUMBERED.match(lines[i].strip()) \
                    and not re.match(r"^\s*\d+\.\s+\d", lines[i].strip()):
                buf.append(clean_inline(re.sub(r"^\s*\d+\.\s+", "", lines[i])))
                i += 1
            blocks.append({"type": "olist", "items": buf})
            continue

        # Paragraphe
        if stripped and stripped != "---":
            buf = [stripped]
            j = i + 1
            while j < N and lines[j].strip() \
                    and not lines[j].strip().startswith("|") \
                    and not lines[j].strip().startswith("#") \
                    and not lines[j].strip().startswith("```") \
                    and not lines[j].strip().startswith(">") \
                    and not BULLET.match(lines[j].strip()) \
                    and not NUMBERED.match(lines[j].strip()) \
                    and lines[j].strip() != "---":
                buf.append(lines[j].strip())
                j += 1
            blocks.append({"type": "paragraph", "text": clean_inline(" ".join(buf))})
            i = j
            continue

        i += 1  # ligne vide ou séparateur

    # Insertion des figures après la première citation « figure R1 » / « Figure C2 »
    fig_pattern = re.compile(r"[Ff]igure\s+(?:R|C)?(\d+)")
    inserted = set()
    out = []
    for b in blocks:
        out.append(b)
        if b["type"] in ("paragraph", "heading", "quote"):
            for m in fig_pattern.finditer(b.get("text", "")):
                n = int(m.group(1))
                if n not in inserted and n in fig_files:
                    out.append({"type": "figure", "num": n, "file": fig_files[n]})
                    inserted.add(n)
    blocks = out

    # Figures non citées : insertion après ancrage texte (ex. « La figure R1 » déjà
    # couvert) — ici toutes les figures sont citées dans le corps des MD.
    missing = set(fig_files) - inserted
    assert not missing, f"figures non citées dans le MD : {missing}"
    _ = nfig  # (préservé pour la lisibilité)

    return blocks


if __name__ == "__main__":
    report = sys.argv[1] if len(sys.argv) > 1 else "regression"
    cfg = CONFIGS[report]
    blocks = parse(cfg["md"], cfg)

    payload = {
        "meta": {
            "module": "Digital Skills & IA — cycle d'ingénieur IAGE, filière Aquaculture et Gestion des Exploitations",
            "groupe": "Groupe 5 — startup fictive « AquaSentinel »",
            "annee": "2026–2027",
            "dataset": cfg["cover"]["metaLines"][-1],
        },
        "fig_subdir": cfg["figures_dir"],
        "fig_titles": cfg["fig_titles"],
        "cover": cfg["cover"],
        "header": cfg["header"],
        "blocks": blocks,
    }
    out = Path(f"/home/z/my-project/scripts/rapport_{report}_blocks.json")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    counts = {}
    for b in blocks:
        counts[b["type"]] = counts.get(b["type"], 0) + 1
    qs = sum(1 for b in blocks if b["type"] == "heading" and b["text"].startswith("Question"))
    figs = [b["num"] for b in blocks if b["type"] == "figure"]
    print(f"{report} : {counts} | questions : {qs} | figures insérées : {figs}")
