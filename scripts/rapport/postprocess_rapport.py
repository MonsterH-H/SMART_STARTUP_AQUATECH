#!/usr/bin/env python3
"""Post-traitement du DOCX final (règles toc.md du skill docx).

1. Pied de la section liminaire : PAGE \\* ROMAN ; pied du corps : PAGE \\* arabic
   (WPS ignore pgNumType fmt → l'instrText doit porter le switch).
2. Suppression des <w:pgNumType/> vides (section couverture).
3. add_toc_placeholders.py --auto : entrées de sommaire réelles.
"""
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DOCX = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/z/my-project/download/SMART_STARTUP_AQUATECH/rapport_final/rapport_final_aquatech.docx")
SKILL = Path("/home/z/my-project/skills/docx/scripts")

tmp = Path("/tmp/docx_patch")
if tmp.exists():
    shutil.rmtree(tmp)
tmp.mkdir()

with zipfile.ZipFile(DOCX) as z:
    z.extractall(tmp)

# --- 1. pieds de page : le pied romain et le pied arabe sont des fichiers footerN.xml distincts
footers = sorted((tmp / "word").glob("footer*.xml"))
doc_xml = (tmp / "word/document.xml").read_text(encoding="utf-8")

# identifier l'ordre des sections : couverture (titlePg, sans footer), liminaire (romain), corps (arabe)
# docx-js écrit les sectPr dans document.xml ; les footerReference r:id pointent vers les footers.
# Le premier footer référencé après la couverture = liminaire (romain), le second = corps (arabic).
rels = (tmp / "word/_rels/document.xml.rels").read_text(encoding="utf-8")
footer_refs = re.findall(r'<w:footerReference[^>]*r:id="(rId\d+)"', doc_xml)
rel_map = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="(footer\d+\.xml)"', rels))
print("footerReference en ordre d'apparition :", footer_refs, "→", rel_map)

romain_done = arabe_done = False
for rid in footer_refs:
    fname = rel_map.get(rid)
    if not fname:
        continue
    fpath = tmp / "word" / fname
    xml = fpath.read_text(encoding="utf-8")
    if "roman" in xml or "arabic" in xml:
        continue  # déjà patché
    if not romain_done:
        xml = re.sub(r"(<w:instrText[^>]*>)\s*PAGE\s*(</w:instrText>)",
                     r"\1 PAGE \\* roman \\* MERGEFORMAT \2", xml)
        fpath.write_text(xml, encoding="utf-8")
        print(f"{fname} → ROMAN")
        romain_done = True
    elif not arabe_done:
        xml = re.sub(r"(<w:instrText[^>]*>)\s*PAGE\s*(</w:instrText>)",
                     r"\1 PAGE \\* arabic \\* MERGEFORMAT \2", xml)
        fpath.write_text(xml, encoding="utf-8")
        print(f"{fname} → arabic")
        arabe_done = True

# --- 2. pgNumType vides
n_avant = doc_xml.count("<w:pgNumType/>")
doc_xml = doc_xml.replace("<w:pgNumType/>", "")
(tmp / "word/document.xml").write_text(doc_xml, encoding="utf-8")
print(f"pgNumType vides supprimés : {n_avant}")

# --- ré-zipper
out = Path("/tmp/docx_patched.docx")
if out.exists():
    out.unlink()
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(tmp.rglob("*")):
        if f.is_file():
            z.write(f, f.relative_to(tmp))
shutil.move(out, DOCX)
print("DOCX repackagé")

# --- 3. sommaire : placeholders réels, limités aux niveaux 1-2 (template)
import importlib.util
spec = importlib.util.spec_from_file_location("tocph", SKILL / "add_toc_placeholders.py")
tocph = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tocph)
entries = tocph._extract_headings_from_docx(str(DOCX), max_level=2)
import json as _json
r = subprocess.run(["python3", str(SKILL / "add_toc_placeholders.py"), str(DOCX),
                    "--entries", _json.dumps(entries, ensure_ascii=False)],
                   capture_output=True, text=True)
print(f"entrées sommaire H1-H2 : {len(entries)}")
print(r.stdout[-1500:] if r.stdout else "")
if r.returncode != 0:
    print("ERREUR add_toc_placeholders :", r.stderr[-500:])
    sys.exit(1)
print("add_toc_placeholders OK (exit 0)")
