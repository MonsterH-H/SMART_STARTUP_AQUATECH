"""
PHASE VI — Vérification mathématique (questions 18 et 19 du cahier technique).
Calcul MANUEL des métriques à partir de la matrice de confusion du modèle final
(Random Forest baseline), approche One-vs-Rest, comparaison avec scikit-learn.
Inclut la démonstration de la convention pour dénominateur nul.
"""
import numpy as np
import pandas as pd
import os
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)

np.set_printoptions(suppress=True)

# ------------------------------------------------------------------
# 1) Matrice de confusion du modèle final (RF baseline) sur le test
# ------------------------------------------------------------------
BASE = "/home/z/my-project/download/SMART_STARTUP_AQUATECH"
df = pd.read_csv("/home/z/my-project/scripts/outputs/data_audit.csv")
features = [c for c in df.columns if c != "Water_Quality"]
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
X_train, X_test, y_train, y_test = train_test_split(
    df[features], df["Water_Quality"], test_size=0.2, random_state=42, stratify=df["Water_Quality"])
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
y_pred = rf.predict(X_test)
cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
print("Matrice de confusion du modèle final (RF) — lignes : réel, colonnes : prédit")
cm_df = pd.DataFrame(cm,
                     index=[f"Classe {k} (réel)" for k in range(3)],
                     columns=[f"Classe {k} (prédit)" for k in range(3)])
cm_df["Total"] = cm_df.sum(axis=1)
cm_df.loc["Total"] = cm_df.sum()
print(cm_df.to_string())
n_total = cm.sum()
print(f"\nTotal des observations du test : {n_total}")

# ------------------------------------------------------------------
# 2) Formules et convention
# ------------------------------------------------------------------
print("""
Formules (approche One-vs-Rest, pour chaque classe i) :
  VP_i = cm[i, i]                                   (diagonale)
  FN_i = somme de la ligne i - VP_i                 (ligne réelle i, prédit != i)
  FP_i = somme de la colonne i - VP_i               (colonne prédite i, réel != i)
  VN_i = total - VP_i - FP_i - FN_i
  Accuracy = (VP + VN) / (VP + VN + FP + FN)   [somme diagonale / total]
  Precision_i = VP_i / (VP_i + FP_i)
  Recall_i    = VP_i / (VP_i + FN_i)
  F1_i = 2 x (Precision_i x Recall_i) / (Precision_i + Recall_i)
  Moyennes macro = moyenne arithmétique sur les 3 classes.
Convention si un dénominateur est nul : la métrique vaut 0 (même convention que
scikit-learn avec zero_division=0). Démonstration en section 5.
""")

def safe_div(num, den):
    """Division avec convention documentée : 0 si le dénominateur est nul."""
    return num / den if den != 0 else 0.0

# ------------------------------------------------------------------
# 3) Calculs manuels détaillés par classe
# ------------------------------------------------------------------
manual = {}
for i in range(3):
    VP = int(cm[i, i])
    FN = int(cm[i, :].sum() - cm[i, i])
    FP = int(cm[:, i].sum() - cm[i, i])
    VN = int(n_total - VP - FP - FN)
    prec = safe_div(VP, VP + FP)
    rec = safe_div(VP, VP + FN)
    f1 = safe_div(2 * prec * rec, prec + rec)
    manual[i] = {"VP": VP, "FP": FP, "FN": FN, "VN": VN,
                 "precision": prec, "recall": rec, "f1": f1}
    print(f"Classe {i} : VP={VP}  FP={FP}  FN={FN}  VN={VN}")
    print(f"  Précision = {VP}/({VP}+{FP}) = {VP}/{VP+FP} = {prec:.6f}")
    print(f"  Rappel    = {VP}/({VP}+{FN}) = {VP}/{VP+FN} = {rec:.6f}")
    print(f"  F1 = 2 x ({prec:.6f} x {rec:.6f}) / ({prec:.6f} + {rec:.6f}) = {f1:.6f}\n")

vp_sum = int(np.trace(cm))
acc_manual = safe_div(vp_sum, n_total)
print(f"Accuracy = somme de la diagonale / total = {vp_sum}/{n_total} = {acc_manual:.6f}")
prec_macro = np.mean([manual[i]["precision"] for i in range(3)])
rec_macro = np.mean([manual[i]["recall"] for i in range(3)])
f1_macro_manual = np.mean([manual[i]["f1"] for i in range(3)])
print(f"Précision macro = ({manual[0]['precision']:.6f} + {manual[1]['precision']:.6f} + {manual[2]['precision']:.6f}) / 3 = {prec_macro:.6f}")
print(f"Rappel macro    = ({manual[0]['recall']:.6f} + {manual[1]['recall']:.6f} + {manual[2]['recall']:.6f}) / 3 = {rec_macro:.6f}")
print(f"F1 macro (moyenne des F1 par classe) = {f1_macro_manual:.6f}")
f1_macro_from_pr = safe_div(2 * prec_macro * rec_macro, prec_macro + rec_macro)
print(f"Remarque : F1 macro recalculé à partir des précisions/rappels macro = {f1_macro_from_pr:.6f}")
print("  -> léger écart possible entre les deux conventions de F1 macro (moyenne des F1 vs")
print("     F1 des moyennes) ; nous utilisons la moyenne des F1 par classe, comme scikit-learn.")

# ------------------------------------------------------------------
# 4) Comparaison avec scikit-learn
# ------------------------------------------------------------------
acc_sk = accuracy_score(y_test, y_pred)
prec_sk = precision_score(y_test, y_pred, average="macro", zero_division=0)
rec_sk = recall_score(y_test, y_pred, average="macro", zero_division=0)
f1_sk = f1_score(y_test, y_pred, average="macro", zero_division=0)
print("\n=== Comparaison manuel vs scikit-learn ===")
comp = pd.DataFrame({
    "métrique": ["Accuracy", "Précision macro", "Rappel macro", "F1 macro"],
    "calcul_manuel": [acc_manual, prec_macro, rec_macro, f1_macro_manual],
    "scikit_learn": [acc_sk, prec_sk, rec_sk, f1_sk],
    "écart": [acc_manual - acc_sk, prec_macro - prec_sk, rec_macro - rec_sk, f1_macro_manual - f1_sk],
})
print(comp.round(6).to_string(index=False))
assert np.allclose([acc_manual, prec_macro, rec_macro, f1_macro_manual],
                    [acc_sk, prec_sk, rec_sk, f1_sk], atol=1e-9), "ÉCART DÉTECTÉ !"
print("Toutes les métriques manuelles coïncident avec scikit-learn (écart < 1e-9).")

# ------------------------------------------------------------------
# 5) Démonstration de la convention dénominateur nul
# ------------------------------------------------------------------
print("\n=== Cas particulier : dénominateur nul (démonstration de la convention) ===")
fake_y_true = np.array([0, 0, 1, 1, 2, 2])
fake_y_pred = np.array([0, 1, 0, 0, 0, 0])  # la classe 2 n'est JAMAIS prédite
cm_fake = confusion_matrix(fake_y_true, fake_y_pred, labels=[0, 1, 2])
print("Matrice factice (le modèle ne prédit jamais la classe 2) :")
print(cm_fake)
i = 2
VP = int(cm_fake[i, i]); FP = int(cm_fake[:, i].sum() - VP)
prec = safe_div(VP, VP + FP)
prec_sk_none = precision_score(fake_y_true, fake_y_pred, average=None, zero_division=0)
print(f"Classe 2 : VP={VP}, FP={FP} -> précision = {VP}/{VP+FP} -> dénominateur nul -> convention 0 -> {prec}")
print(f"Précisions par classe selon scikit-learn (zero_division=0) : {prec_sk_none}")
print(f"Précision de la classe 2 selon scikit-learn : {prec_sk_none[2]:.6f} -> identique à notre convention.")
print("La convention retenue (valeur 0) est donc la même que celle de scikit-learn avec zero_division=0.")

# ------------------------------------------------------------------
# 6) Sauvegarde
# ------------------------------------------------------------------
out = pd.DataFrame(manual).T
out["classe"] = out.index
out.to_csv(os.path.join(BASE, "results", "verification_manuelle_par_classe.csv"), index=False)
with open(os.path.join(BASE, "results", "verification_manuelle_globale.csv"), "w") as f:
    f.write("metrique,valeur_manuelle,valeur_scikitlearn\n")
    f.write(f"accuracy,{acc_manual:.6f},{acc_sk:.6f}\n")
    f.write(f"precision_macro,{prec_macro:.6f},{prec_sk:.6f}\n")
    f.write(f"recall_macro,{rec_macro:.6f},{rec_sk:.6f}\n")
    f.write(f"f1_macro,{f1_macro_manual:.6f},{f1_sk:.6f}\n")
print("\nRésultats de la vérification sauvegardés dans results/.")
