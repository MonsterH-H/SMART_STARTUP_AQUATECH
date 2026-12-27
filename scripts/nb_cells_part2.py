# -*- coding: utf-8 -*-
"""Cellules du notebook — Partie 2 : sections 6 à 9."""

CELLS_2 = []
md = lambda s: CELLS_2.append(("md", s))
code = lambda s: CELLS_2.append(("code", s))

# ==================================================================
# 6. PROTOCOLE EXPÉRIMENTAL
# ==================================================================
md("""## 6. Protocole expérimental et protection contre les fuites

**Objectif de cette section** : fixer **avant toute modélisation** les règles du protocole qui sera
appliqué jusqu'au bout, afin que la comparaison des modèles soit honnête et reproductible.

### Versions expérimentales

| Version | Contenu |
|---|---|
| **V0** | **Baseline officielle** : 5 modèles imposés par le cahier pédagogique, hyperparamètres imposés, protocole 80/20 stratifié, `random_state=42`. Conservée **sans modification** comme référence. |
| V1 | Qualité des données : RobustScaler, transformations log1p des variables asymétriques |
| V2 | Traitement des valeurs extrêmes : winsorisation (k=3 puis k=1,5), suppression des pH physiquement impossibles (train seul) |
| V3 | Feature engineering : ratios chimiques (Ca/dureté, Ca/alcalinité), interaction DO×DBO, polynômes d'ordre 2 pour la régression logistique |
| V4 | Sélection de variables : SelectKBest (information mutuelle), RFE, stabilité entre folds |
| V5 | Optimisation GridSearchCV des cinq modèles (grilles raisonnables) |
| V6 | Modèles complémentaires : ExtraTrees, GradientBoosting, HistGradientBoosting, Voting |
| V7 | Sélection finale du pipeline, comparaison appariée à la baseline, CV imbriquée, évaluation finale unique sur le test |

### Règles anti-fuite (appliquées à toutes les sections)

1. Le **jeu de test est réservé** à l'évaluation finale : aucune décision d'optimisation ne l'utilise.
2. Toute optimisation (GridSearchCV, expérimentations V1-V6) est conduite **sur le seul jeu
   d'entraînement**, par validation croisée stratifiée à 5 folds `StratifiedKFold(5, shuffle=True,
   random_state=42)`.
3. Les transformations apprises (standardisation, winsorisation) vivent **dans les pipelines** et
   sont ajustées uniquement sur la partie entraînement de chaque fold.
4. Les comparaisons entre stratégies utilisent **les mêmes folds** (mêmes graines) — y compris les
   tests statistiques appariés.
5. Aucune suppression d'observation n'est faite dans la baseline ; les variantes nettoyées sont des
   expériences séparées, comparées honnêtement.
6. Le modèle final est évalué **une seule fois** sur le test resté intact.

### Critères de sélection du modèle final

Le meilleur score brut ne suffit pas. Le choix final intègre : F1 macro et accuracy en validation
croisée, écart entraînement–validation (surapprentissage), stabilité entre folds (écart-type), tests
statistiques appariés face à la baseline, complexité et interprétabilité, conséquences métier des
erreurs par classe.""")

code("""from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_score

# Folds communs à toutes les comparaisons
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("Validation croisée commune : StratifiedKFold(n_splits=5, shuffle=True, random_state=42)")
print("Scoring principal : F1 macro (moyenne harmonique équilibrée entre classes).")""")

# ==================================================================
# 7. MODÉLISATION — BASELINE V0
# ==================================================================
md("""## 7. Modélisation : baseline officielle (V0)

Les cinq modèles imposés par le cahier pédagogique sont entraînés **réellement**, avec les
hyperparamètres imposés. Pour chacun : principe de fonctionnement, justification de son emploi,
entraînement, puis évaluation sur le jeu de test.

### 7.1 Les plus proches voisins — `KNeighborsClassifier(n_neighbors=5)`

**Principe** : pour classer une observation, le modèle regarde les k observations d'entraînement les
plus proches au sens d'une distance (ici euclidienne) et vote à la majorité. **Justification** :
méthode non paramétrique locale, adaptée aux frontières irrégulières ; la **standardisation est
indispensable** (imposée par le cahier) car les distances sont sensibles aux échelles — sans elle,
Plankton (milliers) écraserait Ammoniac (dizièmes de mg/L).

**Objectif de la cellule** : entraîner le pipeline StandardScaler + KNN(k=5) sur le train, puis
l'évaluer : scores d'entraînement, scores de test, rapport de classification par classe.""")

code("""from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)

resultats_baseline, cv_baseline, cms = [], [], {}

def evalue_modele(nom, modele, Xtr=X_train, ytr=y_train, Xte=X_test, yte=y_test):
    \"\"\"Entraîne un modèle, évalue train et test, calcule la matrice de confusion.\"\"\"
    modele.fit(Xtr, ytr)
    pred_tr = modele.predict(Xtr)
    pred_te = modele.predict(Xte)
    return {
        "modele": nom,
        "accuracy_train": accuracy_score(ytr, pred_tr),
        "f1_macro_train": f1_score(ytr, pred_tr, average="macro"),
        "accuracy_test": accuracy_score(yte, pred_te),
        "precision_macro": precision_score(yte, pred_te, average="macro"),
        "recall_macro": recall_score(yte, pred_te, average="macro"),
        "f1_macro_test": f1_score(yte, pred_te, average="macro"),
        "pred_test": pred_te,
    }

knn_res = evalue_modele("KNN (k=5)", MODELES_BASELINE["KNN (k=5)"])
print(classification_report(y_test, knn_res["pred_test"],
                            target_names=["Classe 0", "Classe 1", "Classe 2"], digits=4))
print(f"Entraînement : accuracy = {knn_res['accuracy_train']:.4f}, F1 macro = {knn_res['f1_macro_train']:.4f}")""")

md("""**Lecture KNN** : accuracy test = 0,8558, F1 macro = 0,8477. Le modèle reconnaît parfaitement
l'existence de la classe 2 (précision 1,000) mais **en rate 41 %** (rappel 0,587) : la classe 2,
très dispersée dans l'espace des variables (section 4.7), est souvent majoritaire localement en
faveur des classes 0 et 1. L'écart entraînement–test (0,909 → 0,856) signale un surapprentissage
modéré, typique d'un k petit face à des zones de recouvrement.

### 7.2 Régression logistique multiclasse — `LogisticRegression(max_iter=1000, random_state=42)`

**Principe** : modèle linéaire généralisé ; pour la classification multiclasse, scikit-learn ajuste
par défaut une combinaison softmax (une fonction linéaire par classe) et prédit la classe de
probabilité maximale. **Justification** : modèle de référence interprétable, rapide ; la
standardisation (imposée) assure une convergence fiable avec `max_iter=1000`.""")

code("""lr_res = evalue_modele("Régression logistique", MODELES_BASELINE["Régression logistique"])
print(classification_report(y_test, lr_res["pred_test"],
                            target_names=["Classe 0", "Classe 1", "Classe 2"], digits=4))
print(f"Entraînement : accuracy = {lr_res['accuracy_train']:.4f}, F1 macro = {lr_res['f1_macro_train']:.4f}")""")

md("""**Lecture régression logistique** : accuracy test = 0,8140, F1 macro = 0,8080 — le plus faible
des cinq. C'est le résultat **attendu** au vu de l'EDA : la cible n'est liée à aucune variable par
une relation linéaire monotone (corrélations |r| ≤ 0,10, section 4.5). Un modèle linéaire ne peut
approximer que des frontières hyperplaniques, alors que la structure réelle est faite de plages par
classe. Ce résultat n'est pas un échec de réglage : il **démontre la nature non linéaire du
problème** (hypothèse confirmée ensuite par V3c : ajouter des termes d'interaction d'ordre 2 fait
passer ce modèle de 0,829 à 0,941 en CV — voir section 9).

### 7.3 Arbre de décision — `DecisionTreeClassifier(max_depth=5, random_state=42)`

**Principe** : partitionnement récursif du plan des variables par des tests de seuils (indice de Gini)
; chaque feuille attribue la classe majoritaire locale. **Justification** : les règles de seuils sont
exactement la structure attendue du problème (section 4.8) ; la profondeur maximale 5 est **imposée**
par le cahier, ce qui bride volontairement la complexité.""")

code("""dt_res = evalue_modele("Arbre de décision (prof=5)", MODELES_BASELINE["Arbre de décision (prof=5)"])
print(classification_report(y_test, dt_res["pred_test"],
                            target_names=["Classe 0", "Classe 1", "Classe 2"], digits=4))
print(f"Entraînement : accuracy = {dt_res['accuracy_train']:.4f}, F1 macro = {dt_res['f1_macro_train']:.4f}")
print(f"Nombre de feuilles : {MODELES_BASELINE['Arbre de décision (prof=5)'].get_n_leaves()}")""")

md("""**Lecture arbre** : accuracy test = 0,9233, F1 macro = 0,9241 — étonnamment **supérieur en test
qu'en entraînement** (0,9206) : le modèle bridé à 5 niveaux est légèrement **sous-ajusté** (les
courbes de validation de la section 8 montreront qu'une profondeur de 9 à 11 ferait mieux), mais
robuste et parfaitement interprétable (18 feuilles).

### 7.4 Classifieur bayésien naïf gaussien — `GaussianNB(var_smoothing=1e-9)`

**Principe** : classification bayésienne ; chaque variable est modélisée par une loi gaussienne
indépendante par classe, la classe prédite maximise la vraisemblance composée. **Justification** :
modèle probabiliste extrêmement rapide, utile comme référence ; l'hypothèse d'indépendance est
forte mais les corrélations entre variables étant faibles (section 4.5), elle est ici acceptable.""")

code("""nb_res = evalue_modele("GaussianNB", MODELES_BASELINE["GaussianNB"])
print(classification_report(y_test, nb_res["pred_test"],
                            target_names=["Classe 0", "Classe 1", "Classe 2"], digits=4))
print(f"Entraînement : accuracy = {nb_res['accuracy_train']:.4f}, F1 macro = {nb_res['f1_macro_train']:.4f}")""")

md("""**Lecture GaussianNB** : accuracy test = 0,8698, F1 macro = 0,8640. Même pathologie que KNN sur
la classe 2 (rappel 0,627) : les gaussiennes étroites des classes 0 et 1 « écrasent » la gaussienne
étalée de la classe 2 sur les recouvrements.

### 7.5 Forêt aléatoire — `RandomForestClassifier(n_estimators=100, random_state=42)`

**Principe** : agrégation (bagging) de 100 arbres de décision entraînés chacun sur un échantillon
bootstrap et un sous-ensemble aléatoire de variables à chaque division ; la prédiction est le vote
majoritaire. **Justification** : les arbres sont adaptés à la structure par seuils du problème
(démontrée en 4.8), et l'agrégation réduit la variance individuelle des arbres profonds.""")

code("""rf_res = evalue_modele("Random Forest (100 arbres)", MODELES_BASELINE["Random Forest (100 arbres)"])
print(classification_report(y_test, rf_res["pred_test"],
                            target_names=["Classe 0", "Classe 1", "Classe 2"], digits=4))
print(f"Entraînement : accuracy = {rf_res['accuracy_train']:.4f}, F1 macro = {rf_res['f1_macro_train']:.4f}")""")

md("""**Lecture Random Forest** : accuracy test = 0,9872, F1 macro = 0,9873 — 11 erreurs seulement
sur 860 observations, avec un **rappel quasi identique sur les trois classes** (0,989 / 0,993 / 0,980),
contrairement à KNN et GaussianNB. Le score parfait à l'entraînement (1,000) n'est **pas** un
symptôme pathologique de surapprentissage ici : la validation croisée (section 8) le confirmera
(0,992 ± 0,005) — c'est la variance d'agrégation typique d'une forêt profonde, l'écart entraînement–
validation restant inférieur à 1 point.

### 7.6 Tableau comparatif et figure 7

**Objectif** : rassembler les métriques des cinq modèles (accuracy, précision macro, rappel macro,
F1 macro sur le test ; scores d'entraînement pour le diagnostic), les sauvegarder, et produire la
**figure 7** demandée par la question 17.""")

code("""resultats_baseline = [knn_res, lr_res, dt_res, nb_res, rf_res]
metrics_df = pd.DataFrame([{k: v for k, v in r.items() if k != "pred_test"}
                           for r in resultats_baseline])
metrics_df["ecart_acc_train_test"] = metrics_df["accuracy_train"] - metrics_df["accuracy_test"]
metrics_df.to_csv(os.path.join(RES, "model_metrics.csv"), index=False)

fig, ax = plt.subplots(figsize=(11, 5.5))
mm = metrics_df.set_index("modele")[["accuracy_test", "precision_macro", "recall_macro", "f1_macro_test"]]
x = np.arange(len(mm))
w = 0.2
for i, (col, lab) in enumerate(zip(mm.columns, ["Accuracy", "Précision macro", "Rappel macro", "F1 macro"])):
    bars = ax.bar(x + (i - 1.5) * w, mm[col], w, label=lab)
    for b, v in zip(bars, mm[col]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", fontsize=7, rotation=90)
ax.set_xticks(x)
ax.set_xticklabels([m.replace(" (", "\\n(") for m in mm.index], fontsize=9)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score sur le jeu de test")
ax.set_title("Comparaison des cinq modèles de la baseline sur le jeu de test (n = 860)")
ax.legend(ncol=4, loc="lower center")
fig.savefig(os.path.join(FIG, "07_comparaison_modeles.png"))
plt.show()

metrics_df.round(4)""")

md("""### 7.7 Matrices de confusion de tous les modèles (figure 8)

**Objectif** : produire la matrice de confusion de chaque modèle sur le même jeu de test (question 16),
les sauvegarder en CSV dans `results/confusion_matrices/`, et afficher la **figure 8**.""")

code("""fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
for ax, r in zip(axes, resultats_baseline):
    cm = confusion_matrix(y_test, r["pred_test"], labels=[0, 1, 2])
    cms[r["modele"]] = cm
    np.savetxt(os.path.join(RES, "confusion_matrices", f"cm_{r['modele'].split(' ')[0].lower()}.csv"),
               cm, fmt="%d", delimiter=",")
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["0", "1", "2"], yticklabels=["0", "1", "2"], annot_kws={"size": 9})
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(r["modele"], fontsize=9.5)
fig.suptitle("Matrices de confusion des cinq modèles de la baseline sur le jeu de test (lignes : réel, colonnes : prédit)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(FIG, "08_matrices_confusion_tous.png"))
plt.show()""")

md("""**Analyse des confusions (question 16)** :
- **Classes les mieux reconnues** : pour tous les modèles, la classe 0 est celle dont la précision
  est la plus élevée (1,000 pour KNN et GaussianNB ; 1,000 pour l'arbre) — son profil « resserré »
  sur des plages étroites la rend quasi toujours identifiable.
- **Classes les plus confondues** : les erreurs se concentrent massivement sur la **classe 2 vue
  comme 0 ou 1** (KNN : 124 erreurs de ce type sur 124 erreurs au total ; GaussianNB : 112 sur 112 —
  toutes leurs erreurs proviennent de la classe 2). La classe 2
  partage en effet les plages « favorables » de la plupart des variables pour une partie de ses
  observations : sans les six variables fortes, elle est indiscernable.
- **Random Forest** : 11 erreurs réparties (3+2+6), sans classe sacrifiée. Les confusions 2↔0 et 2↔1
  subsistent aux frontières des plages.
- **Explication métier prudente** : si l'on retient la correspondance documentée par la source
  (2 = qualité « mauvaise »), ces erreurs correspondent à des **fausses alertes** (qualité médiocre
  vue comme bonne/excellente) ; nous quantifions ce risque en section 10 et 13. Il faut toutefois
  rappeler que cette correspondance provient de la documentation de la source, pas d'une mesure
  terrain.""")

# ==================================================================
# 8. VALIDATION CROISÉE
# ==================================================================
md("""## 8. Validation croisée et diagnostic de généralisation

### 8.1 Validation croisée des cinq modèles (sur le train uniquement)

**Objectif** : estimer la performance de généralisation de chaque modèle par
`StratifiedKFold(5, shuffle=True, random_state=42)` sur le **jeu d'entraînement** (le test reste
intact), avec moyenne et écart-type du F1 macro et de l'accuracy — exigences de la phase IV.""")

code("""cv_rows = []
for nom, modele in MODELES_BASELINE.items():
    cvres = cross_validate(modele, X_train, y_train, cv=SKF,
                            scoring=["accuracy", "f1_macro"], n_jobs=-1)
    cv_rows.append({"modele": nom,
                    "f1_macro_cv_moy": cvres["test_f1_macro"].mean(),
                    "f1_macro_cv_std": cvres["test_f1_macro"].std(),
                    "accuracy_cv_moy": cvres["test_accuracy"].mean(),
                    "accuracy_cv_std": cvres["test_accuracy"].std(),
                    "f1_par_fold": np.round(cvres["test_f1_macro"], 4).tolist()})
cv_df = pd.DataFrame(cv_rows)
cv_df.to_csv(os.path.join(RES, "cross_validation.csv"), index=False)
cv_df.round(4)""")

md("""**Stabilité des performances** : les écarts-types entre folds restent faibles pour tous les
modèles (0,007 à 0,017) — les scores ne dépendent pas fortement de la partition. La hiérarchie
observée sur le test se reproduit en validation croisée (RF : 0,9922 ± 0,0052 ; arbre : 0,9197 ±
0,0066 ; GaussianNB : 0,8914 ± 0,0171 ; KNN : 0,8790 ± 0,0146 ; logistique : 0,8289 ± 0,0107),
ce qui confirme que les scores de test ne sont pas des coups de chance.

### 8.2 Courbes d'apprentissage (figure 11)

**Objectif** : observer l'évolution du F1 macro (entraînement vs validation) en fonction de la taille
du jeu d'entraînement, pour diagnostiquer le sous-apprentissage (deux courbes basses et convergentes)
et le surapprentissage (écart persistant).""")

code("""from sklearn.model_selection import learning_curve

fig, axes = plt.subplots(1, 5, figsize=(21, 4.3))
tailles = np.linspace(0.1, 1.0, 8)
for ax, (nom, modele) in zip(axes, MODELES_BASELINE.items()):
    ts, tr_sc, va_sc = learning_curve(modele, X_train, y_train, train_sizes=tailles,
                                       cv=SKF, scoring="f1_macro", n_jobs=-1,
                                       shuffle=True, random_state=42)
    ax.plot(ts, tr_sc.mean(axis=1), "o-", color="#d62828", label="Entraînement")
    ax.plot(ts, va_sc.mean(axis=1), "s-", color="#1d3557", label="Validation croisée")
    ax.fill_between(ts, va_sc.mean(axis=1) - va_sc.std(axis=1),
                    va_sc.mean(axis=1) + va_sc.std(axis=1), alpha=0.15, color="#1d3557")
    ax.set_title(nom, fontsize=10)
    ax.set_xlabel("Taille de l'échantillon d'entraînement")
    ax.set_ylabel("F1 macro")
    ax.set_ylim(0.55, 1.03)
    ax.legend(fontsize=8, loc="lower right")
fig.suptitle("Courbes d'apprentissage : évolution du F1 macro selon la taille du jeu d'entraînement (5 folds)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(os.path.join(FIG, "11_courbes_apprentissage.png"))
plt.show()""")

md("""### 8.3 Courbes de validation (figure 12)

**Objectif** : diagnostiquer l'effet des hyperparamètres de complexité — le nombre de voisins k du KNN
et la profondeur de l'arbre — afin de situer les valeurs imposées par le cahier et de motiver les
grilles de la section 9.""")

code("""from sklearn.model_selection import validation_curve

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
ax = axes[0]
ks = list(range(1, 22, 2))
tr_k, va_k = validation_curve(Pipeline([("scaler", StandardScaler()),
                                          ("knn", KNeighborsClassifier())]),
                                X_train, y_train, param_name="knn__n_neighbors", param_range=ks,
                                cv=SKF, scoring="f1_macro", n_jobs=-1)
ax.plot(ks, tr_k.mean(axis=1), "o-", color="#d62828", label="Entraînement")
ax.plot(ks, va_k.mean(axis=1), "s-", color="#1d3557", label="Validation croisée")
ax.fill_between(ks, va_k.mean(axis=1)-va_k.std(axis=1), va_k.mean(axis=1)+va_k.std(axis=1),
                alpha=0.15, color="#1d3557")
ax.axvline(5, color="gray", linestyle=":", label="k = 5 imposé")
ax.set_xlabel("Nombre de voisins k"); ax.set_ylabel("F1 macro")
ax.set_title("Validation croisée : choix de k (KNN + StandardScaler)")
ax.legend(fontsize=8)
ax = axes[1]
depths = list(range(1, 16))
tr_d, va_d = validation_curve(DecisionTreeClassifier(random_state=42),
                                X_train, y_train, param_name="max_depth", param_range=depths,
                                cv=SKF, scoring="f1_macro", n_jobs=-1)
ax.plot(depths, tr_d.mean(axis=1), "o-", color="#d62828", label="Entraînement")
ax.plot(depths, va_d.mean(axis=1), "s-", color="#1d3557", label="Validation croisée")
ax.fill_between(depths, va_d.mean(axis=1)-va_d.std(axis=1), va_d.mean(axis=1)+va_d.std(axis=1),
                alpha=0.15, color="#1d3557")
ax.axvline(5, color="gray", linestyle=":", label="profondeur 5 imposée")
ax.set_xlabel("Profondeur maximale de l'arbre"); ax.set_ylabel("F1 macro")
ax.set_title("Validation croisée : profondeur de l'arbre de décision")
ax.legend(fontsize=8)
fig.suptitle("Courbes de validation : diagnostic de sous-apprentissage et de surapprentissage", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.9])
fig.savefig(os.path.join(FIG, "12_courbes_validation.png"))
plt.show()""")

md("""**Diagnostic de généralisation complet (phase IV)** :
- **Random Forest** : entraînement à 1,000 mais CV à 0,992 ± 0,005 — écart < 1 point : **pas de
  surapprentissage problématique** ; la courbe d'apprentissage montre une validation qui monte
  lentement vers l'entraînement, le signal étant déjà presque saturé.
- **Arbre prof=5** : validation ≈ entraînement (0,920) et courbe de validation qui montre un gain
  jusqu'à une profondeur de 9-11 (≈ 0,975) : le modèle imposé est **légèrement sous-ajusté** — c'est
  une limite assumée de la baseline pédagogique, levée par l'optimisation V5.
- **KNN** : écart entraînement–CV ≈ 3 points (0,909 vs 0,879) et k=5 au-delà de l'optimum CV
  (k=3, figure 12) : **surapprentissage modéré**, réductible (V5).
- **Régression logistique** : deux courtes basses et proches — **sous-apprentissage structurel** lié à
  l'hypothèse linéaire (c'est la forme du problème qui manque, pas la quantité de données).
- **GaussianNB** : courbes proches, variance fold élevée — plafond lié à l'hypothèse d'indépendance.""")

# ==================================================================
# 9. EXPÉRIMENTATIONS ET OPTIMISATION
# ==================================================================
md("""## 9. Recherche expérimentale : V1 à V6

Conformément à l'exigence « ne pas s'arrêter à la baseline », nous testons maintenant des
**hypothèses d'amélioration** raisonnables. Chaque expérience est évaluée par la **même** validation
croisée à 5 folds sur le train, et comparée à la baseline RF (F1 macro CV = 0,9922) et à sa propre
référence de modèle. Le tableau de synthèse complet est conservé dans `results/experiments_v1_v4.csv`
et `results/experiments_v5_v7.csv`.

### 9.1 V1 — Qualité des données : scalers et transformations

**Hypothèses testées** : (a) RobustScaler (médiane/quartiles) domine moins les valeurs extrêmes que
StandardScaler ; (b) la transformation log1p des variables asymétriques (Ammoniac, H2S, DBO,
Nitrite, Phosphore) rapproche de la normalité et aide les modèles gaussiens et de distance ;
(c) un arbre (RF) étant insensible aux échelles, il ne sert à rien de le transformer.""")

code("""from sklearn.preprocessing import RobustScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin

SKEWED = ["Ammonia_mgL", "H2S_mgL", "BOD_mgL", "Nitrite_mgL", "Phosphorus_mgL"]
log_step = ColumnTransformer(
    [("log1p", FunctionTransformer(np.log1p, validate=False), SKEWED),
     ("pass", "passthrough", [c for c in features if c not in SKEWED])],
    verbose_feature_names_out=False)

class Winsorizer(BaseEstimator, TransformerMixin):
    \"\"\"Écrête les valeurs aux bornes [Q1 - k*IQR ; Q3 + k*IQR] apprises sur le train.\"\"\"
    def __init__(self, k=3.0):
        self.k = k
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.quantile(X, 0.25, axis=0)
        q3 = np.quantile(X, 0.75, axis=0)
        iqr_ = q3 - q1
        self.lo_, self.hi_ = q1 - self.k * iqr_, q3 + self.k * iqr_
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

RF_BASE_CV = float(cv_df.loc[cv_df.modele == "Random Forest (100 arbres)", "f1_macro_cv_moy"].iloc[0])
print(f"Référence baseline RF (recalculée depuis la section 8.1) : F1 macro CV = {RF_BASE_CV:.4f}")
exp_v1_v4 = []

def cv_eval(modele, Xtr, ytr, version, hypothese, nom_modele, ref_cv):
    \"\"\"Évalue un pipeline par la CV commune ; enregistre l'expérience.\"\"\"
    res = cross_validate(modele, Xtr, ytr, cv=SKF, scoring=["accuracy", "f1_macro"], n_jobs=-1)
    modele.fit(Xtr, ytr)
    f1_tr = f1_score(ytr, modele.predict(Xtr), average="macro")
    exp_v1_v4.append({"version": version, "hypothese": hypothese, "modele": nom_modele,
                      "f1_macro_cv_moy": res["test_f1_macro"].mean(),
                      "f1_macro_cv_std": res["test_f1_macro"].std(),
                      "accuracy_cv_moy": res["test_accuracy"].mean(),
                      "accuracy_cv_std": res["test_accuracy"].std(),
                      "f1_macro_train": f1_tr,
                      "ecart_train_cv": f1_tr - res["test_f1_macro"].mean(),
                      "gain_f1_cv_vs_baseline": res["test_f1_macro"].mean() - RF_BASE_CV})
    print(f"[{version:4s}] {nom_modele:16s} F1 CV = {res['test_f1_macro'].mean():.4f} "
          f"± {res['test_f1_macro'].std():.4f}  (réf. baseline RF : {RF_BASE_CV:.4f})")
    return res["test_f1_macro"].mean()

cv_eval(Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(5))]),
        X_train, y_train, "V1-", "Référence : KNN(5)+StandardScaler (baseline)", "KNN(5)", RF_BASE_CV)
cv_eval(Pipeline([("scaler", RobustScaler()), ("knn", KNeighborsClassifier(5))]),
        X_train, y_train, "V1a", "RobustScaler au lieu de StandardScaler", "KNN(5)", RF_BASE_CV)
cv_eval(Pipeline([("log", log_step), ("scaler", StandardScaler()), ("knn", KNeighborsClassifier(5))]),
        X_train, y_train, "V1b", "log1p + StandardScaler", "KNN(5)", RF_BASE_CV)
cv_eval(Pipeline([("log", log_step), ("scaler", RobustScaler()), ("knn", KNeighborsClassifier(5))]),
        X_train, y_train, "V1c", "log1p + RobustScaler", "KNN(5)", RF_BASE_CV)
cv_eval(Pipeline([("log", log_step), ("nb", GaussianNB(var_smoothing=1e-9))]),
        X_train, y_train, "V1d", "log1p avant GaussianNB (gaussianisation)", "GaussianNB", RF_BASE_CV)
cv_eval(Pipeline([("log", log_step), ("scaler", StandardScaler()),
                  ("lr", LogisticRegression(max_iter=1000, random_state=42))]),
        X_train, y_train, "V1e", "log1p + StandardScaler pour la régression logistique", "LogReg", RF_BASE_CV)""")

md("""**Décisions V1** : RobustScaler améliore légèrement KNN (+0,004 → 0,8830, retenu pour la grille
V5). Le log1p **améliore GaussianNB** (0,8914 → 0,9015) **et la régression logistique** (0,8289 →
0,8400) mais **dégrade KNN** (les écarts inter-quantiles deviennent plus proches après transformation,
ce qui gêne le vote local). Aucune de ces variantes n'approche la baseline RF : ces gains sont
marginaux et ne changent pas la hiérarchie.""")

md("""### 9.2 V2 — Traitement expérimental des valeurs extrêmes

**Hypothèses testées** : (a) winsorisation douce (k=3) ou agressive (k=1,5) des queues de
distribution ; (b) suppression des lignes au pH physiquement impossible (> 14) **dans le train
seulement** (13 lignes), le test restant intact ; (c) contrôle : une forêt est-elle sensible à
l'écrêtage ?""")

code("""cv_eval(Pipeline([("wins", Winsorizer(k=3.0)), ("scaler", StandardScaler()),
                      ("knn", KNeighborsClassifier(5))]),
        X_train, y_train, "V2a", "Winsorisation IQR k=3 (bornes apprises sur le train)", "KNN(5)", RF_BASE_CV)
cv_eval(Pipeline([("wins", Winsorizer(k=1.5)), ("scaler", StandardScaler()),
                      ("knn", KNeighborsClassifier(5))]),
        X_train, y_train, "V2b", "Winsorisation IQR k=1,5 (agressive)", "KNN(5)", RF_BASE_CV)
cv_eval(Pipeline([("wins", Winsorizer(k=3.0)), ("rf", RandomForestClassifier(100, random_state=42))]),
        X_train, y_train, "V2c", "Winsorisation k=3 avant RF (effet attendu nul)", "RF(100)", RF_BASE_CV)

mask_phys = (X_train["pH"] > 14) | (X_train["pH"] < 0)
X_train_p, y_train_p = X_train.loc[~mask_phys], y_train.loc[~mask_phys]
print(f"\\nV2d/V2e : {int(mask_phys.sum())} lignes de pH hors [0;14] supprimées du train uniquement "
      f"(le test reste intact) ; train : {len(X_train_p)} lignes.")
cv_eval(Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(5))]),
        X_train_p, y_train_p, "V2d", "Suppression (train seul) des pH impossibles — KNN", "KNN(5)", RF_BASE_CV)
cv_eval(RandomForestClassifier(100, random_state=42),
        X_train_p, y_train_p, "V2e", "Suppression (train seul) des pH impossibles — RF", "RF(100)", RF_BASE_CV)""")

md("""**Décisions V2** : la winsorisation douce est neutre pour KNN (0,8826) ; la winsorisation
**agressive dégrade nettement** KNN (0,8617, −1,7 point) : les valeurs extrêmes sont ici
**informatives** — elles portent la classe 2 (plages de stress). La suppression des pH impossibles
est quasi neutre (KNN +0,002 ; RF inchangé, std réduite de 0,0052 à 0,0030). **Décision : aucun
traitement d'outliers n'est retenu** dans le pipeline final — la baseline sur données brutes reste
la référence ; les observations extrêmes sont conservées comme éléments du signal, conformément
à la génération documentée du jeu.""")

md("""### 9.3 V3 — Feature engineering

**Hypothèses testées** : (a) trois variables dérivées de chimie des eaux vérifiables : rapport
Ca/dureté (part du calcium dans la dureté), rapport Ca/alcalinité, interaction DO×DBO (charge
organique vs oxygénation) ; (b) pour la régression logistique seule : élargissement polynomial
d'ordre 2 (interactions entre variables) — le seul moyen pour un modèle linéaire d'exprimer des
frontières par plages.""")

code("""from sklearn.preprocessing import PolynomialFeatures

def ajoute_variables_derivees(Xin):
    Xe = Xin.copy()
    Xe["ratio_Ca_Hardness"] = Xe["Calcium_mgL"] / (Xe["Hardness_mgL"] + 1e-9)
    Xe["ratio_Ca_Alcalinite"] = Xe["Calcium_mgL"] / (Xe["Alkalinity_mgL"] + 1e-9)
    Xe["interaction_DO_BOD"] = Xe["DO_mgL"] * Xe["BOD_mgL"]
    return Xe

X_train_e = ajoute_variables_derivees(X_train)
cv_eval(Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(5))]),
        X_train_e, y_train, "V3a", "Ratios Ca/dureté, Ca/alcalinité et interaction DO×DBO — KNN", "KNN(5)", RF_BASE_CV)
cv_eval(RandomForestClassifier(100, random_state=42),
        X_train_e, y_train, "V3b", "Variables dérivées chimiques — RF", "RF(100)", RF_BASE_CV)
cv_eval(Pipeline([("poly", PolynomialFeatures(2, include_bias=False)),
                  ("scaler", StandardScaler()),
                  ("lr", LogisticRegression(max_iter=2000, random_state=42))]),
        X_train, y_train, "V3c", "Polynômes d'ordre 2 (interactions) pour la régression logistique",
        "LogReg+poly2", RF_BASE_CV)""")

md("""**Décisions V3** : les ratios chimiques n'apportent presque rien à RF (+0,0009, dans le bruit) ni
à KNN (−0,003) : les arbres capturent déjà les combinaisons utiles, et la génération synthétique du
jeu n'a visiblement **pas** introduit de dépendance spécifique entre dureté, calcium et alcalinité
(utilisable). En revanche, le polynôme d'ordre 2 **fait bondir la régression logistique** de 0,829 à
0,9415 (+0,11) : hypothèse non linéaire confirmée. Ces variables dérivées ne sont pas retenues dans
le pipeline final (aucun gain démontré sur le meilleur modèle).""")

md("""### 9.4 V4 — Sélection de variables

**Hypothèses testées** : réduire les 14 variables aux plus informatives (SelectKBest sur
l'information mutuelle, k=6 puis k=8 ; RFE avec RF, 8 variables) pourrait simplifier le modèle sans
perdre de performance. La stabilité de la sélection entre folds est également mesurée.""")

code("""from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFE

cv_eval(Pipeline([("select", SelectKBest(mutual_info_classif, k=6)),
                  ("rf", RandomForestClassifier(100, random_state=42))]),
        X_train, y_train, "V4a", "SelectKBest (MI, k=6) avant RF", "RF(100)", RF_BASE_CV)
cv_eval(Pipeline([("select", SelectKBest(mutual_info_classif, k=8)),
                  ("rf", RandomForestClassifier(100, random_state=42))]),
        X_train, y_train, "V4b", "SelectKBest (MI, k=8) avant RF", "RF(100)", RF_BASE_CV)
cv_eval(Pipeline([("select", RFE(RandomForestClassifier(100, random_state=42), n_features_to_select=8)),
                  ("rf", RandomForestClassifier(100, random_state=42))]),
        X_train, y_train, "V4c", "RFE (RF, 8 variables) avant RF", "RF(100)", RF_BASE_CV)
cv_eval(Pipeline([("select", SelectKBest(mutual_info_classif, k=6)),
                  ("scaler", StandardScaler()), ("knn", KNeighborsClassifier(5))]),
        X_train, y_train, "V4d", "SelectKBest (MI, k=6) avant KNN", "KNN(5)", RF_BASE_CV)

print("\\nStabilité de SelectKBest(MI, k=6) entre les 5 folds (retenues dans n folds) :")
stab = {c: 0 for c in features}
for tr_idx, _ in SKF.split(X_train, y_train):
    sel = SelectKBest(mutual_info_classif, k=6).fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
    for c in list(np.array(features)[sel.get_support()]):
        stab[c] += 1
for c, n in sorted(stab.items(), key=lambda kv: -kv[1]):
    print(f"  {c:18s} retenu dans {n}/5 folds")""")

md("""**Décisions V4** : la sélection de variables **dégrade tous les modèles** — RF passe de 0,9922 à
0,9072 (k=6), 0,9361 (k=8) ou 0,9662 (RFE) ; KNN perd 2,5 points. Le résultat est cohérent avec
l'EDA : les huit variables « à signal faible de localisation » portent néanmoins un signal de
**dispersion** exploitable par les arbres ; les retirer détruit de l'information réelle. La sélection
est donc **rejetée** (décision : conserver les 14 variables). À retenir : l'information mutuelle
sélectionne de façon **stable** (5/5 folds) DO, DBO, pH, Ammoniac, Phosphore et H2S.

### 9.5 V5 — Optimisation des hyperparamètres (GridSearchCV)

**Objectif** : chercher, pour chaque modèle de la baseline, de meilleurs réglages par
`GridSearchCV(cv=StratifiedKFold(5, shuffle, rs42), scoring='f1_macro')` **sur le train uniquement**,
avec des grilles raisonnables. La baseline reste intacts et reste la référence.""")

code("""from sklearn.model_selection import GridSearchCV
import time

gs_results, modeles_opt = {}, {}
grilles = {
    "KNN": (Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())]),
            {"scaler": [StandardScaler(), RobustScaler()],
             "model__n_neighbors": [3, 5, 7, 9, 11, 13, 15, 17, 21],
             "model__weights": ["uniform", "distance"],
             "model__metric": ["euclidean", "manhattan"]}),
    "LogReg": (Pipeline([("scaler", StandardScaler()),
                          ("model", LogisticRegression(max_iter=1000, random_state=42))]),
               {"model__C": [0.01, 0.1, 1, 10, 100], "model__penalty": ["l2"]}),
    "DecisionTree": (DecisionTreeClassifier(random_state=42),
                     {"max_depth": [3, 5, 7, 9, 11, None], "min_samples_leaf": [1, 5, 10, 20],
                      "criterion": ["gini", "entropy"]}),
    "GaussianNB": (GaussianNB(), {"var_smoothing": list(np.logspace(-11, -4, 8))}),
    "RandomForest": (RandomForestClassifier(random_state=42),
                     {"n_estimators": [100, 250], "max_features": ["sqrt", "log2", None],
                      "min_samples_leaf": [1, 2, 5]}),
}
for nom, (pipe, grille) in grilles.items():
    t0 = time.time()
    gs = GridSearchCV(pipe, grille, cv=SKF, scoring="f1_macro", n_jobs=-1, refit=True)
    gs.fit(X_train, y_train)
    gs_results[nom] = {"best_cv_f1_macro": gs.cv_results_["mean_test_score"][gs.best_index_],
                       "std_cv_f1_macro": gs.cv_results_["std_test_score"][gs.best_index_],
                       "n_combinaisons": len(gs.cv_results_["mean_test_score"]),
                       "duree_s": round(time.time() - t0, 1),
                       "best_params": {k: str(v) for k, v in gs.best_params_.items()}}
    modeles_opt[nom] = gs.best_estimator_
    print(f"  GS {nom:12s}: F1 CV = {gs_results[nom]['best_cv_f1_macro']:.4f} ± "
          f"{gs_results[nom]['std_cv_f1_macro']:.4f} | {gs.best_params_} | {gs_results[nom]['duree_s']}s")

with open(os.path.join(RES, "gridsearch_best_params.json"), "w", encoding="utf-8") as f:
    json.dump(gs_results, f, indent=2, ensure_ascii=False)""")

md("""**Lecture V5** : chaque modèle progresse modérément par rapport à sa propre baseline —
KNN 0,8790 → 0,8903 (k=3, RobustScaler, euclidienne) ; arbre 0,9197 → 0,9891 (profondeur illimitée,
entropy : la profondeur 5 imposée bridait bien le modèle) ; GaussianNB 0,8914 → 0,8978
(var_smoothing=1e-8) ; logistique 0,8289 → 0,8312 (C=100) ; **RF 0,9922 → 0,9928**
(250 arbres, max_features=sqrt). Aucun modèle optimisé n'atteint 100 % : le plafond semble être le
recouvrement irréductible des plages de génération.

### 9.6 V6 — Modèles complémentaires

**Objectif** : explorer des ensembles au-delà des cinq modèles imposés, uniquement pour mesurer si un
bénéfice réel existe : ExtraTrees, GradientBoosting, HistGradientBoosting, et un vote doux
(RF + ExtraTrees + GB).""")

code("""from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                               HistGradientBoostingClassifier, VotingClassifier)

complements = {
    "ExtraTrees(300)": ExtraTreesClassifier(n_estimators=300, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
    "HistGradBoosting": HistGradientBoostingClassifier(random_state=42),
    "Voting (RF+ET+GB, soft)": VotingClassifier(
        estimators=[("rf", RandomForestClassifier(100, random_state=42)),
                     ("et", ExtraTreesClassifier(100, random_state=42)),
                     ("gb", GradientBoostingClassifier(random_state=42))], voting="soft"),
}
comp_scores = {}
for nom, modele in complements.items():
    f1_folds = cross_val_score(modele, X_train, y_train, cv=SKF, scoring="f1_macro", n_jobs=-1)
    comp_scores[nom] = {"f1_cv_moy": f1_folds.mean(), "f1_cv_std": f1_folds.std()}
    print(f"  {nom:28s}: F1 CV = {f1_folds.mean():.4f} ± {f1_folds.std():.4f}")""")

md("""**Lecture V6** : HistGradientBoosting (0,9960 ± 0,0023) et le Voting doux (0,9954 ± 0,0028)
font **mieux que la baseline RF en moyenne**, devant GradientBoosting (0,9940) et le RF optimisé
(0,9928). ExtraTrees, lui, est nettement en retrait (0,9621) : les seuils aléatoires extraient
déforment les plages très fines de certaines variables (H2S quasi constant). Ces gains sont faibles
(≤ +0,004) : la question de leur significativité est tranchée en V7 par un test apparié.""")

md("""### 9.7 Synthèse des expérimentations (figure 16)

**Objectif** : compiler toutes les variantes V1-V6 et visualiser la comparaison globale des F1 macro
en validation croisée.""")

code("""exp_v1_v4_df = pd.DataFrame(exp_v1_v4)
exp_v1_v4_df.to_csv(os.path.join(RES, "experiments_v1_v4.csv"), index=False)

exp_v5_v6 = []
for nom in ["KNN", "LogReg", "DecisionTree", "GaussianNB", "RandomForest"]:
    exp_v5_v6.append({"version": f"V5-{nom}", "hypothese": f"GridSearchCV {nom} (train uniquement)",
                      "modele": f"{nom} optimisé",
                      "f1_macro_cv_moy": gs_results[nom]["best_cv_f1_macro"],
                      "f1_macro_cv_std": gs_results[nom]["std_cv_f1_macro"],
                      "gain_f1_cv_vs_baseline": gs_results[nom]["best_cv_f1_macro"] - RF_BASE_CV})
for nom, sc in comp_scores.items():
    exp_v5_v6.append({"version": "V6", "hypothese": f"Modèle complémentaire {nom}", "modele": nom,
                      "f1_macro_cv_moy": sc["f1_cv_moy"], "f1_macro_cv_std": sc["f1_cv_std"],
                      "gain_f1_cv_vs_baseline": sc["f1_cv_moy"] - RF_BASE_CV})
exp_v5_v6_df = pd.DataFrame(exp_v5_v6)

all_exp = pd.concat([exp_v1_v4_df, exp_v5_v6_df], ignore_index=True)
all_exp["etiquette"] = all_exp["version"].astype(str) + " · " + all_exp["modele"].astype(str)
all_exp = all_exp.sort_values("f1_macro_cv_moy", ascending=True)

fig, ax = plt.subplots(figsize=(11, 8.5))
cols = ["#d1495b" if str(v).startswith(("V1-", "V0")) else "#8ecae6" for v in all_exp["version"]]
ax.barh(all_exp["etiquette"], all_exp["f1_macro_cv_moy"],
        xerr=all_exp["f1_macro_cv_std"], color=cols, edgecolor="black", linewidth=0.5,
        error_kw=dict(ecolor="black", capsize=3))
ax.axvline(RF_BASE_CV, color="#d1495b", linestyle="--", linewidth=1.3,
           label="Baseline officielle RF(100) : 0,9922")
ax.set_xlabel("F1 macro en validation croisée (moyenne ± écart-type, 5 folds stratifiés)")
ax.set_title("Synthèse des expérimentations V1 à V6 : toutes les variantes testées")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=True)
ax.tick_params(axis="y", labelsize=8)
fig.savefig(os.path.join(FIG, "16_synthese_experimentations.png"))
plt.show()

all_exp[["version", "modele", "f1_macro_cv_moy", "f1_macro_cv_std", "gain_f1_cv_vs_baseline"]] \\
    .sort_values("f1_macro_cv_moy", ascending=False).round(4)""")
