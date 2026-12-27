#!/usr/bin/env python3
"""Patche les pieds de page du rapport DOCX : numérotation romaine pour la
section liminaire (TOC), arabe pour le corps.

La section 1 (couverture) n'a pas de pied de page ; la section 2 (liminaires)
doit afficher I, II… ; la section 3 (corps) doit repartir à 1 en arabe.
LibreOffice ne reprend pas toujours les formats PAGE \\* ROMAN écrits par docx,
d'où ce patch explicite des instructions de champ dans les footerN.xml.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import zipfile

def patch_footers(docx_path: str) -> None:
    tmp = "/tmp/docx_patch"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)

    with zipfile.ZipFile(docx_path) as z:
        z.extractall(tmp)

    rels_path = os.path.join(tmp, "word", "_rels", "document.xml.rels")
    rels = open(rels_path, encoding="utf-8").read()
    rid2file = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="(footer\d+\.xml)"', rels))

    doc_path = os.path.join(tmp, "word", "document.xml")
    xml = open(doc_path, encoding="utf-8").read()
    xml = xml.replace("<w:pgNumType/>", "")
    open(doc_path, "w", encoding="utf-8").write(xml)

    # Ordre d'apparition des footerReference dans document.xml = ordre des
    # sections : la première référence (liminaires) est en romain, les
    # suivantes (corps) en arabe.
    sect_footers = re.findall(
        r'<w:footerReference w:type="default" r:id="(rId\d+)"/>', xml)
    patched = []
    for i, rid in enumerate(sect_footers):
        fname = rid2file.get(rid)
        if not fname:
            continue
        fpath = os.path.join(tmp, "word", fname)
        content = open(fpath, encoding="utf-8").read()
        fmt = "ROMAN" if i == 0 else "arabic"
        new = re.sub(
            r"(<w:instrText[^>]*>)\s*PAGE\s*(</w:instrText>)",
            rf"\1 PAGE \\* {fmt} \\* MERGEFORMAT \2",
            content,
        )
        if new != content:
            open(fpath, "w", encoding="utf-8").write(new)
            patched.append(f"{fname} → {fmt}")

    out = "/tmp/rapport_patched.docx"
    if os.path.exists(out):
        os.remove(out)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(tmp):
            for fn in files:
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, tmp))
    shutil.move(out, docx_path)
    print(f"footers patchés : {', '.join(patched) if patched else 'rien à faire'}")

if __name__ == "__main__":
    patch_footers(sys.argv[1] if len(sys.argv) > 1 else "rapport_classification.docx")
