#!/usr/bin/env python3
"""Mesure de la couverture du seuil de confiance 99 % (abstention) — vérifiable."""
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

pipe = joblib.load('models/production/random_forest_final.joblib')
df = pd.read_csv('data/raw/CLASSIFICATION_Groupe5_AquacultureWaterQuality (2).csv')
print('colonnes:', list(df.columns))
target_col = [c for c in df.columns if 'qual' in c.lower() or 'class' in c.lower() or 'cible' in c.lower()]
print('candidats cible:', target_col)
