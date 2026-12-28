#!/usr/bin/env python3
"""Nettoie le paragraphe du fldChar « separate » du sommaire : supprime les
runs/hyperlinks résiduels (entrées TOC auto anciennes) qui s'y trouvent après
le separate. Usage : python3 fix_toc_para.py <docx>"""
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

docx = Path(sys.argv[1])
tmp = Path(tempfile.mkdtemp())
with zipfile.ZipFile(docx) as z:
    z.extractall(tmp)

doc_xml = tmp / "word" / "document.xml"
root = etree.parse(str(doc_xml)).getroot()

removed = 0
for para in root.iter(f"{{{W}}}p"):
    runs = para.findall(f"{{{W}}}r")
    has_toc_instr = any("TOC" in (it.text or "") for it in para.iter(f"{{{W}}}instrText"))
    sep_run = None
    end_run = None
    for r in runs:
        fc = r.find(f"{{{W}}}fldChar")
        if fc is not None:
            t = fc.get(f"{{{W}}}fldCharType")
            if t == "separate" and sep_run is None:
                sep_run = r
            if t == "end":
                end_run = r
    if sep_run is None or not has_toc_instr:
        continue
    children = list(para)
    sep_idx = children.index(sep_run)
    for el in children[sep_idx + 1:]:
        if el is end_run:
            break
        para.remove(el)
        removed += 1
    break

root.getroottree().write(str(doc_xml), xml_declaration=True, encoding="UTF-8", standalone=True)
print(f"éléments résiduels supprimés du paragraphe separate : {removed}")

out = docx.with_suffix(".tmp.docx")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(tmp.rglob("*")):
        if f.is_file():
            zf.write(f, f.relative_to(tmp))
shutil.move(str(out), docx)
shutil.rmtree(tmp, ignore_errors=True)
print(f"docx réécrit : {docx}")
