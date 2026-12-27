# -*- coding: utf-8 -*-
"""Assemble classification_aquaculture.ipynb à partir des définitions de cellules validées."""
import nbformat as nbf
import sys

sys.path.insert(0, "/home/z/my-project/scripts")
from nb_cells_part1 import CELLS_1
from nb_cells_part2 import CELLS_2
from nb_cells_part3 import CELLS_3

nb = nbf.v4.new_notebook()
nb.metadata.update({
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
})
cells = []
for typ, src in CELLS_1 + CELLS_2 + CELLS_3:
    if typ == "md":
        cells.append(nbf.v4.new_markdown_cell(src))
    else:
        cells.append(nbf.v4.new_code_cell(src))
nb.cells = cells

out = "/home/z/my-project/download/SMART_STARTUP_AQUATECH/classification_aquaculture.ipynb"
with open(out, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

n_md = sum(1 for t, _ in CELLS_1 + CELLS_2 + CELLS_3 if t == "md")
n_code = sum(1 for t, _ in CELLS_1 + CELLS_2 + CELLS_3 if t == "code")
print(f"Notebook écrit : {out}")
print(f"{len(cells)} cellules ({n_md} markdown, {n_code} code)")
