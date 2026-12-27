"""Extraction du texte des deux cahiers des charges PDF."""
import pdfplumber
import os

UPLOAD = "/home/z/my-project/upload"
OUT = "/home/z/my-project/scripts/extracted"
os.makedirs(OUT, exist_ok=True)

files = {
    "pedagogique": "Cahier des charges pédagogique - Smart Startup Aquatech (1).pdf",
    "technique": "Cahier des charges technique - Smart Startup Aquatech (1).pdf",
}

for key, fname in files.items():
    path = os.path.join(UPLOAD, fname)
    out_path = os.path.join(OUT, f"{key}.txt")
    with pdfplumber.open(path) as pdf:
        n_pages = len(pdf.pages)
        texts = []
        for i, page in enumerate(pdf.pages):
            t = page.extract_text() or ""
            texts.append(f"===== PAGE {i+1}/{n_pages} =====\n{t}")
    full = "\n\n".join(texts)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(full)
    print(f"{key}: {n_pages} pages, {len(full)} caracteres -> {out_path}")
