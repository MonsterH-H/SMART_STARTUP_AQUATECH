"""
Expérimentations V1-V4 : qualité des données, outliers, feature engineering,
sélection de variables. Évaluation systématique par la MÊME validation croisée
StratifiedKFold(5, shuffle, rs=42) sur X_train uniquement. Le test reste intact.
Sortie : results/experiments_v1_v4.csv
"""
import pandas as pd
import numpy as np
import os, time
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFE
from sklearn.preprocessing import PolynomialFeatures

np.random.seed(42)
BASE = "/home/z/my-project/download/SMART_STARTUP_AQUATECH"
RES = os.path.join(BASE, "results")

df = pd.read_csv("/home/z/my-project/scripts/outputs/data_audit.csv")
features = [c for c in df.columns if c != "Water_Quality"]
X = df[features]
y = df["Water_Quality"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
SKEWED = ["Ammonia_mgL", "H2S_mgL", "BOD_mgL", "Nitrite_mgL", "Phosphorus_mgL"]

# ------------------------------------------------------------------
# Transformateurs réutilisables
# ------------------------------------------------------------------
class Winsorizer(BaseEstimator, TransformerMixin):
    """Écrête les valeurs aux bornes [Q1 - k*IQR ; Q3 + k*IQR] apprises sur le train."""
    def __init__(self, k=3.0):
        self.k = k
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.quantile(X, 0.25, axis=0)
        q3 = np.quantile(X, 0.75, axis=0)
        iqr = q3 - q1
        self.lo_, self.hi_ = q1 - self.k * iqr, q3 + self.k * iqr
        return self
    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lo_, self.hi_)

def log_cols(df_cols):
    return FunctionTransformer(lambda Z: np.log1p(np.asarray(Z, dtype=float)), validate=False)

log_step = ColumnTransformer(
    [("log1p", FunctionTransformer(np.log1p, validate=False), SKEWED),
     ("pass", "passthrough", [c for c in features if c not in SKEWED])],
    verbose_feature_names_out=False)

# Baseline CV (recalculée ici pour référence directe)
def cv_eval(model, Xtr, ytr, version, hypothesis, model_name, baseline_f1):
    t0 = time.time()
    res = cross_validate(model, Xtr, ytr, cv=SKF, scoring=["accuracy", "f1_macro"], n_jobs=-1)
    model.fit(Xtr, ytr)
    f1_train = f1_macro_train = None
    from sklearn.metrics import f1_score
    ytr_pred = model.predict(Xtr)
    f1_train = f1_score(ytr, ytr_pred, average="macro")
    row = {
        "version": version,
        "hypothese": hypothesis,
        "modele": model_name,
        "f1_macro_cv_moy": res["test_f1_macro"].mean(),
        "f1_macro_cv_std": res["test_f1_macro"].std(),
        "accuracy_cv_moy": res["test_accuracy"].mean(),
        "accuracy_cv_std": res["test_accuracy"].std(),
        "f1_macro_train": f1_train,
        "ecart_train_cv": f1_train - res["test_f1_macro"].mean(),
        "accuracy_test": None, "f1_macro_test": None,
        "gain_f1_cv_vs_baseline": res["test_f1_macro"].mean() - baseline_f1,
        "duree_s": round(time.time() - t0, 2),
    }
    print(f"[{version}] {model_name} : F1 CV = {row['f1_macro_cv_moy']:.4f} ± {row['f1_macro_cv_std']:.4f} "
          f"(baseline RF = {baseline_f1:.4f}) — {row['duree_s']}s")
    return row

rows = []

# Baseline RF CV de référence
BASE_RF = RandomForestClassifier(n_estimators=100, random_state=42)
res_ref = cross_validate(BASE_RF, X_train, y_train, cv=SKF, scoring=["f1_macro"], n_jobs=-1)
RF_BASE_CV = res_ref["test_f1_macro"].mean()
print(f"Référence baseline RF : F1 macro CV = {RF_BASE_CV:.4f} ± {res_ref['test_f1_macro'].std():.4f}\n")

# ================= V1 : qualité des données / scalers / transformations ==========
rows.append(cv_eval(Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(5))]),
                   X_train, y_train, "V1 (référence)", "Baseline KNN(5)+StandardScaler (référence)",
                   "KNN(5)", RF_BASE_CV))
rows.append(cv_eval(Pipeline([("scaler", RobustScaler()), ("knn", KNeighborsClassifier(5))]),
                   X_train, y_train, "V1a", "RobustScaler au lieu de StandardScaler (sensibilité aux valeurs extrêmes)",
                   "KNN(5)", RF_BASE_CV))
rows.append(cv_eval(Pipeline([("log", log_step), ("scaler", StandardScaler()), ("knn", KNeighborsClassifier(5))]),
                   X_train, y_train, "V1b", "log1p sur variables asymétriques + StandardScaler",
                   "KNN(5)", RF_BASE_CV))
rows.append(cv_eval(Pipeline([("log", log_step), ("scaler", RobustScaler()), ("knn", KNeighborsClassifier(5))]),
                   X_train, y_train, "V1c", "log1p + RobustScaler",
                   "KNN(5)", RF_BASE_CV))
rows.append(cv_eval(Pipeline([("log", log_step), ("nb", GaussianNB(var_smoothing=1e-9))]),
                   X_train, y_train, "V1d", "log1p avant GaussianNB (rapprocher de la normalité)",
                   "GaussianNB", RF_BASE_CV))
rows.append(cv_eval(Pipeline([("log", log_step), ("scaler", StandardScaler()),
                              ("lr", LogisticRegression(max_iter=1000, random_state=42))]),
                   X_train, y_train, "V1e", "log1p + StandardScaler pour la régression logistique",
                   "LogReg", RF_BASE_CV))

# ================= V2 : traitement des valeurs extrêmes =========================
rows.append(cv_eval(Pipeline([("wins", Winsorizer(k=3.0)), ("scaler", StandardScaler()),
                              ("knn", KNeighborsClassifier(5))]),
                   X_train, y_train, "V2a", "Winsorisation IQR k=3 (écrêtage aux bornes apprises sur le train)",
                   "KNN(5)", RF_BASE_CV))
rows.append(cv_eval(Pipeline([("wins", Winsorizer(k=1.5)), ("scaler", StandardScaler()),
                              ("knn", KNeighborsClassifier(5))]),
                   X_train, y_train, "V2b", "Winsorisation IQR k=1,5 (plus agressive)",
                   "KNN(5)", RF_BASE_CV))
rows.append(cv_eval(Pipeline([("wins", Winsorizer(k=3.0)), ("rf", RandomForestClassifier(100, random_state=42))]),
                   X_train, y_train, "V2c", "Winsorisation IQR k=3 avant RF (les arbres étant insensibles aux échelles, effet attendu faible)",
                   "RF(100)", RF_BASE_CV))

# V2d : suppression des lignes au pH physiquement impossible (>14) DANS LE TRAIN UNIQUEMENT
mask_phys = (X_train["pH"] > 14) | (X_train["pH"] < 0)
print(f"\nV2d : {mask_phys.sum()} lignes de pH hors [0,14] dans le train -> suppression testée (train seulement)")
X_train_p = X_train.loc[~mask_phys]
y_train_p = y_train.loc[~mask_phys]
rows.append(cv_eval(Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(5))]),
                   X_train_p, y_train_p, "V2d", "Suppression (train seul) des pH hors [0,14] — valeurs physiquement impossibles",
                   "KNN(5)", RF_BASE_CV))
rows.append(cv_eval(RandomForestClassifier(100, random_state=42),
                   X_train_p, y_train_p, "V2e", "Suppression (train seul) des pH hors [0,14] pour RF",
                   "RF(100)", RF_BASE_CV))

# ================= V3 : feature engineering =====================================
def add_engineered(Xin):
    Xe = Xin.copy()
    Xe["ratio_Ca_Hardness"] = Xe["Calcium_mgL"] / (Xe["Hardness_mgL"] + 1e-9)
    Xe["ratio_Ca_Alcalinite"] = Xe["Calcium_mgL"] / (Xe["Alkalinity_mgL"] + 1e-9)
    Xe["interaction_DO_BOD"] = Xe["DO_mgL"] * Xe["BOD_mgL"]
    return Xe

X_train_e = add_engineered(X_train)
rows.append(cv_eval(Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(5))]),
                   X_train_e, y_train, "V3a", "Ajout de ratios chimiques (Ca/dureté, Ca/alcalinité) et interaction DO×DBO",
                   "KNN(5)", RF_BASE_CV))
rows.append(cv_eval(RandomForestClassifier(100, random_state=42),
                   X_train_e, y_train, "V3b", "Variables dérivées chimiques pour RF",
                   "RF(100)", RF_BASE_CV))
# V3c : régression logistique + polynomial d'ordre 2
poly_pipe = Pipeline([("poly", PolynomialFeatures(2, include_bias=False)),
                      ("scaler", StandardScaler()),
                      ("lr", LogisticRegression(max_iter=2000, random_state=42))])
rows.append(cv_eval(poly_pipe, X_train, y_train, "V3c", "Polynômes d'ordre 2 pour la régression logistique (termes d'interaction)",
                   "LogReg+poly2", RF_BASE_CV))

# ================= V4 : sélection de variables ==================================
rows.append(cv_eval(Pipeline([("select", SelectKBest(mutual_info_classif, k=6)),
                              ("rf", RandomForestClassifier(100, random_state=42))]),
                   X_train, y_train, "V4a", "SelectKBest (information mutuelle, k=6) avant RF",
                   "RF(100)", RF_BASE_CV))
rows.append(cv_eval(Pipeline([("select", SelectKBest(mutual_info_classif, k=8)),
                              ("rf", RandomForestClassifier(100, random_state=42))]),
                   X_train, y_train, "V4b", "SelectKBest (information mutuelle, k=8) avant RF",
                   "RF(100)", RF_BASE_CV))
rfe = RFE(RandomForestClassifier(100, random_state=42), n_features_to_select=8)
rows.append(cv_eval(Pipeline([("select", rfe), ("rf", RandomForestClassifier(100, random_state=42))]),
                   X_train, y_train, "V4c", "RFE (RF, 8 variables conservées) avant RF",
                   "RF(100)", RF_BASE_CV))
rows.append(cv_eval(Pipeline([("select", SelectKBest(mutual_info_classif, k=6)),
                              ("scaler", StandardScaler()), ("knn", KNeighborsClassifier(5))]),
                   X_train, y_train, "V4d", "SelectKBest (MI, k=6) avant KNN",
                   "KNN(5)", RF_BASE_CV))

# Stabilité de la sélection MI entre folds
print("\nStabilité SelectKBest(MI, k=6) entre les 5 folds (nombre de folds où la variable est retenue) :")
stab = {c: 0 for c in features}
for tr_idx, _ in SKF.split(X_train, y_train):
    sel = SelectKBest(mutual_info_classif, k=6).fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
    for c in list(np.array(features)[sel.get_support()]):
        stab[c] += 1
for c, n in sorted(stab.items(), key=lambda kv: -kv[1]):
    print(f"  {c:16s} retenu dans {n}/5 folds")

# ================= Sauvegarde =================
exp_df = pd.DataFrame(rows)
exp_df.to_csv(os.path.join(RES, "experiments_v1_v4.csv"), index=False)
print("\nTableau V1-V4 sauvegardé :")
print(exp_df[["version", "modele", "f1_macro_cv_moy", "f1_macro_cv_std", "gain_f1_cv_vs_baseline"]]
      .round(4).to_string(index=False))
