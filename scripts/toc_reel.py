#!/usr/bin/env python3
"""Sommaire réel : extrait les pages réelles de chaque titre depuis le PDF
et injecte des entrées TOC avec pagination exacte (add_toc_placeholders --entries).

Usage : python3 toc_reel.py <docx> <pdf>
"""
import json
import re
import subprocess
import sys
from pathlib import Path

from docx import Document

ROMAINS = ["i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"]


def pages_texte(pdf: Path):
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(
        ["pdfinfo", str(pdf)], capture_output=True, text=True).stdout).group(1))
    pages = []
    for p in range(1, n + 1):
        out = subprocess.run(["pdftotext", "-layout", "-f", str(p), "-l", str(p), str(pdf), "-"],
                             capture_output=True, text=True).stdout
        pages.append(out)
    return pages


def main():
    docx_path, pdf_path = Path(sys.argv[1]), Path(sys.argv[2])
    pages = pages_texte(pdf_path)
    norm = lambda s: re.sub(r"\s+", " ", s).strip()

    # pages de sommaire = pages truffées de pointillés (à exclure de la recherche)
    toc_pages = {i + 1 for i, t in enumerate(pages) if t.count("....") >= 8}
    print("pages sommaire exclues :", sorted(toc_pages))

    doc = Document(docx_path)
    headings = []
    for para in doc.paragraphs:
        style = para.style.name if para.style else ""
        m = re.match(r"Heading (\d)", style)
        if not m:
            continue
        level = int(m.group(1))
        if level > 2 or not para.text.strip():
            continue
        headings.append((level, norm(para.text)))
    print(f"{len(headings)} titres H1-H2 extraits du docx")

    # recherche monotone : d'abord hors pages de sommaire, puis dedans
    found = []
    cur = 1
    for level, text in headings:
        page = None
        for p in range(cur, len(pages) + 1):
            if p in toc_pages:
                continue
            if norm(text) in norm(pages[p - 1]):
                page = p
                break
        if page is None:
            for p in range(cur, len(pages) + 1):
                if p not in toc_pages:
                    continue
                if norm(text) in norm(pages[p - 1]):
                    page = p
                    break
        if page is None:
            print(f"  INTROUVABLE : {text[:60]}")
            continue
        found.append((level, text, page))
        cur = page
    for lv, tx, pg in found:
        print(f"  H{lv} p{pg:02d} | {tx[:70]}")

    # corps = page de « Introduction générale »
    body_start = next(pg for lv, tx, pg in found if tx == "Introduction générale")

    def label(pg: int) -> str:
        if pg < body_start:
            return ROMAINS[pg - 2]  # couverture = p1 sans pied ; liminaires i, ii, ...
        return str(pg - body_start + 1)

    entries = [{"level": lv, "text": tx, "page": label(pg)} for lv, tx, pg in found]
    json.dump(entries, open("/tmp/toc_entries.json", "w"), ensure_ascii=False, indent=1)
    print("corps commence p.", body_start, "→", len(entries), "entrées écrites dans /tmp/toc_entries.json")


if __name__ == "__main__":
    main()
