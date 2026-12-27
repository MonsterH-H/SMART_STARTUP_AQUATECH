"""Audit brut du dataset : CSV et XLSX, détection du problème de colonnes fusionnées."""
import pandas as pd
import openpyxl
import os

UPLOAD = "/home/z/my-project/upload"
csv_path = os.path.join(UPLOAD, "CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).csv")
xlsx_path = os.path.join(UPLOAD, "CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).xlsx")

print("=" * 70)
print("1) Fichier CSV - lecture brute (5 premières lignes)")
print("=" * 70)
with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
    for i, line in enumerate(f):
        print(repr(line[:300]))
        if i >= 4:
            break

print()
print("=" * 70)
print("2) Fichier XLSX - structure des feuilles et cellules")
print("=" * 70)
wb = openpyxl.load_workbook(xlsx_path, read_only=True)
print("Feuilles:", wb.sheetnames)
for sheet_name in wb.sheetnames:
    ws = wb[sheet_name]
    print(f"\nFeuille '{sheet_name}': max_row={ws.max_row}, max_col={ws.max_column}")
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        print(f"  L{i+1}: {row}")
        if i >= 4:
            break
wb.close()

print()
print("=" * 70)
print("3) Lecture pandas du CSV (séparateur virgule)")
print("=" * 70)
df = pd.read_csv(csv_path)
print("shape:", df.shape)
print("colonnes:", list(df.columns))
print(df.head(3).to_string())
print()
print("dtypes:\n", df.dtypes)
