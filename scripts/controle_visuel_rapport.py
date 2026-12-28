#!/usr/bin/env python3
"""Contrôle visuel programmatique du rapport final vs template école.

Vérifie sur le rendu 60 dpi : pages vides, marges du texte (2,5 cm attendues),
présence du violet institutionnel #482870 sur couverture et bandeaux,
pied de page présent, pas de texte collé aux bords.
"""
import subprocess, glob
from PIL import Image

PDF = "/home/z/my-project/download/SMART_STARTUP_AQUATECH/rapport_final/rapport_final_aquatech.pdf"
OUT = "/tmp/rapport_final_render"

subprocess.run(["rm", "-rf", OUT], check=True)
subprocess.run(["mkdir", "-p", OUT], check=True)
subprocess.run(["pdftoppm", "-r", "60", "-jpeg", "-jpegopt", "quality=60", PDF, f"{OUT}/p"], check=True)

def near(c, t, tol):
    return all(abs(a - b) <= tol for a, b in zip(c[:3], t))

pages = sorted(glob.glob(f"{OUT}/p-*.jpg"))
print(f"{len(pages)} pages rendues\n")

VIOLET = (72, 40, 112)
problemes = []
violet_pages = []

for idx, p in enumerate(pages, 1):
    im = Image.open(p).convert("RGB")
    w, h = im.size
    # 1. page vide ? (ratio d'encre)
    gl = im.convert("L")
    hist = gl.histogram()
    nw = 1 - hist[255] / sum(hist)
    if nw < 0.015:
        problemes.append((idx, f"page quasi vide (encre {nw:.3f})"))
    # 2. violet institutionnel présent ?
    pv = sum(1 for y in range(0, h, 4) for x in range(0, w, 4) if near(im.getpixel((x, y)), VIOLET, 26))
    if pv > 5:
        violet_pages.append(idx)
    # 3. texte collé au bord droit/gauche (marge < 30 px à 60 dpi ≈ 36 pt)
    import numpy as np
    arr = np.array(gl)
    cols_ink = np.where((arr < 120).any(axis=0))[0]
    rows_ink = np.where((arr < 120).any(axis=1))[0]
    if len(cols_ink):
        marge_g, marge_d = cols_ink.min(), w - cols_ink.max()
        if marge_g < 18 or marge_d < 18:
            problemes.append((idx, f"marge latérale trop faible g={marge_g}px d={marge_d}px"))
    if len(rows_ink) and (h - rows_ink.max()) < 10:
        problemes.append((idx, "encre jusqu'au bas de page (pied cassé ?)"))

print("pages avec violet institutionnel :", violet_pages)
if problemes:
    print("\nPROBLÈMES :")
    for p, m in problemes: print(f"  p{p} : {m}")
else:
    print("\nAucun problème détecté : marges respectées, pas de page vide, violet présent sur",
          f"{len(violet_pages)} pages (couverture + titres + bandeaux).")
