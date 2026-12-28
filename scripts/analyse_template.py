#!/usr/bin/env python3
"""Extrait la charte colorielle du template institutionnel (échantillonnage PIL).

Rend chaque page du template en PNG, identifie les couleurs dominantes non
texte (bandeaux, filets, accents) et les associe aux éléments de page.
"""
import subprocess
from collections import Counter
from PIL import Image

SRC = "/home/z/my-project/upload/Template-rapport- Smart Startup Aquatech.pdf"
OUT = "/tmp/template_render"

subprocess.run(["rm", "-rf", OUT], check=True)
subprocess.run(["mkdir", "-p", OUT], check=True)
subprocess.run(["pdftoppm", "-r", "80", "-png", SRC, f"{OUT}/page"], check=True)

import glob
pages = sorted(glob.glob(f"{OUT}/page-*.png"))
print(f"{len(pages)} pages rendues\n")

def near(c, target, tol=30):
    return all(abs(a - b) <= tol for a, b in zip(c[:3], target))

for pth in pages:
    im = Image.open(pth).convert("RGB")
    w, h = im.size
    # Ignorer blanc pur, quasi-noir (texte) et gris clair
    cnt = Counter()
    for y in range(0, h, 3):
        for x in range(0, w, 3):
            px = im.getpixel((x, y))
            r, g, b = px
            if r > 240 and g > 240 and b > 240:
                continue  # blanc
            if r < 60 and g < 60 and b < 60:
                continue  # texte noir
            if abs(r - g) < 12 and abs(g - b) < 12 and r > 180:
                continue  # gris clair
            # Quantifier par pas de 8 pour regrouper les aplats
            cnt[(r // 8 * 8, g // 8 * 8, b // 8 * 8)] += 1
    dom = cnt.most_common(6)
    name = pth.split("/")[-1]
    print(f"--- {name} : couleurs dominantes (quantifiées /8, hors blanc, noir, gris clair) ---")
    for (r, g, b), n in dom:
        print(f"  #{r:02x}{g:02x}{b:02x}  rgb({r},{g},{b})  x{n}")
