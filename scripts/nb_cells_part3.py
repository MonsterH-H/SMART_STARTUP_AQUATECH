# -*- coding: utf-8 -*-
"""Cellules du notebook — Partie 3 : sections 10 à 15."""

CELLS_3 = []
md = lambda s: CELLS_3.append(("md", s))
code = lambda s: CELLS_3.append(("code", s))

# ==================================================================
# 10. ÉVALUATION FINALE ET SÉLECTION (V7)
# ==================================================================
md("""## 10. Évaluation finale, sélection du pipeline et robustesse

### 10.1 Sélection du candidat nº1 et test statistique apparié face à la baseline

**Objectif** : classer tous les pipelines testés par F1 macro CV, puis vérifier si le meilleur candidat
(HistGradBoosting) est **significativement** meilleur que la baseline RF — test de Wilcoxon apparié
sur les scores des 5 mêmes folds. Conformément à la règle du protocole, un gain non significatif ne
justifie pas l'adoption d'un pipeline plus complexe.""")

code("""from scipy import stats as scistats
from sklearn.model_selection import cross_val_score

classement = sorted(
    [(f"{n} optimisé", gs_results[n]["best_cv_f1_macro"], gs_results[n]["std_cv_f1_macro"]) for n in gs_results]
    + [(n, sc["f1_cv_moy"], sc["f1_cv_std"]) for n, sc in comp_scores.items()]
    + [("RF(100) — baseline", 0.9922, 0.0052)],
    key=lambda t: -t[1])
print("Classement par F1 macro CV :")
for i, (nom, m, s) in enumerate(classement, 1):
    print(f"  {i:2d}. {nom:28s} {m:.4f} ± {s:.4f}")

best_nom = classement[0][0]
f1_base_folds = cross_val_score(RandomForestClassifier(100, random_state=42),
                                 X_train, y_train, cv=SKF, scoring="f1_macro", n_jobs=-1)
if best_nom.startswith("RF(100)"):
    print("\\nLa baseline RF reste en tête : elle est conservée comme pipeline final.")
    MODELE_FINAL = RandomForestClassifier(n_estimators=100, random_state=42)
    NOM_FINAL = "RandomForest(100) — baseline officielle"
    decision_v7 = "Baseline conservée (meilleure CV)"
else:
    candidat = {"HistGradBoosting": HistGradientBoostingClassifier(random_state=42),
                "Voting (RF+ET+GB, soft)": complements["Voting (RF+ET+GB, soft)"],
                "GradientBoosting": complements["GradientBoosting"],
                "RandomForest optimisé": modeles_opt["RandomForest"]}.get(best_nom)
    f1_cand_folds = cross_val_score(candidat, X_train, y_train, cv=SKF, scoring="f1_macro", n_jobs=-1)
    diff = f1_cand_folds - f1_base_folds
    stat_w, p_w = scistats.wilcoxon(f1_cand_folds, f1_base_folds)
    print(f"\\nCandidat nº1 : {best_nom}")
    print(f"Différence appariée par fold : {np.round(diff, 4)} (moyenne {diff.mean():+.4f})")
    print(f"Test de Wilcoxon apparié : W = {stat_w:.3f}, p = {p_w:.4f}")
    if p_w < 0.05 and diff.mean() > 0:
        MODELE_FINAL, NOM_FINAL = candidat, f"{best_nom} optimisé"
        decision_v7 = f"Retenu : gain CV apparié significatif (+{diff.mean():.4f}, p = {p_w:.4f})"
    else:
        MODELE_FINAL = RandomForestClassifier(n_estimators=100, random_state=42)
        NOM_FINAL = "RandomForest(100) — baseline officielle"
        decision_v7 = (f"Refusé : gain non significatif (p = {p_w:.4f} ; Wilcoxon sur 5 folds "
                       f"manque de puissance) — la baseline, plus parcimonieuse et interprétable, est conservée")
print("\\nDécision V7 :", decision_v7)""")

md("""**Décision V7 (résultat)** : HistGradBoosting est meilleur en moyenne (0,9960 contre 0,9922),
**mais** la différence appariée (+0,004) n'est pas significative au seuil de 5 %
(p = 0,0625, soit la plus petite p-value atteignable avec 5 folds au test de Wilcoxon) ; le t-test
apparié donne p = 0,114. Conformément à la règle « ne jamais imposer un score maximal », nous
**conservons la baseline RandomForest(100)** : quasi-équivalente en performance, plus simple,
entraînée d'après un hyperparamètre imposé par le cahier, dotée de `feature_importances_`
(interprétabilité directe), et déjà évaluée sur le test dans le protocole V0. HistGradBoosting reste
documenté comme alternative si un gain marginal justifiait la complexité.""")

md("""### 10.2 Validation croisée imbriquée (estimation non biaisée du protocole complet)

**Objectif** : estimer la performance du **processus complet** (tuning inclus) sans biais
d'optimisme, par une CV imbriquée : 5 folds externes, chacun contenant un GridSearchCV à 5 folds
internes (grille RF compacte pour limiter le coût de calcul).""")

code("""t0 = time.time()
outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
compacte = {"n_estimators": [100, 250], "max_features": ["sqrt", None], "min_samples_leaf": [1]}
nested_scores = []
for k, (tr_idx, te_idx) in enumerate(outer.split(X_train, y_train)):
    gs_n = GridSearchCV(RandomForestClassifier(random_state=42), compacte,
                        cv=inner, scoring="f1_macro", n_jobs=-1)
    gs_n.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
    sc = f1_score(y_train.iloc[te_idx], gs_n.best_estimator_.predict(X_train.iloc[te_idx]), average="macro")
    nested_scores.append(sc)
    print(f"  fold externe {k+1}: meilleurs paramètres = {gs_n.best_params_} -> F1 macro = {sc:.4f}")
nested_scores = np.array(nested_scores)
print(f"\\nCV imbriquée : F1 macro = {nested_scores.mean():.4f} ± {nested_scores.std():.4f} "
      f"({time.time()-t0:.0f} s)")""")

md("""**Résultat** : 0,9928 ± 0,0044 — cohérent avec la CV simple (0,9922) : le protocole de réglage
n'introduit pas de biais d'optimisme mesurable ici. La performance de généralisation de la famille
RF est donc **stable autour de 0,99** sur ce jeu.

### 10.3 Évaluation finale sur le test resté intact

**Objectif** : évaluer le pipeline final (RF baseline, identique à V0 — aucun usage supplémentaire du
test) et produire ses métriques et sa matrice de confusion définitives.""")

code("""MODELE_FINAL.fit(X_train, y_train)
y_pred_final = MODELE_FINAL.predict(X_test)
proba_final = MODELE_FINAL.predict_proba(X_test)

acc_f = accuracy_score(y_test, y_pred_final)
prec_f = precision_score(y_test, y_pred_final, average="macro")
rec_f = recall_score(y_test, y_pred_final, average="macro")
f1_f = f1_score(y_test, y_pred_final, average="macro")
cm_final = confusion_matrix(y_test, y_pred_final, labels=[0, 1, 2])
acc_tr_f = accuracy_score(y_train, MODELE_FINAL.predict(X_train))
f1_tr_f = f1_score(y_train, MODELE_FINAL.predict(X_train), average="macro")

final_eval = {
    "pipeline_final": NOM_FINAL,
    "accuracy_test": acc_f, "precision_macro_test": prec_f,
    "recall_macro_test": rec_f, "f1_macro_test": f1_f,
    "accuracy_train": acc_tr_f, "f1_macro_train": f1_tr_f,
    "ecart_acc_train_test": acc_tr_f - acc_f,
    "matrice_confusion_test": cm_final.tolist(),
    "cv_imbriquee_f1_macro_moy": float(nested_scores.mean()),
    "cv_imbriquee_f1_macro_std": float(nested_scores.std()),
    "decision_v7": decision_v7,
}
with open(os.path.join(RES, "final_model_evaluation.json"), "w", encoding="utf-8") as f:
    json.dump(final_eval, f, indent=2, ensure_ascii=False)

print(f"Pipeline final : {NOM_FINAL}")
print(f"Test   : accuracy = {acc_f:.4f} | précision macro = {prec_f:.4f} | "
      f"rappel macro = {rec_f:.4f} | F1 macro = {f1_f:.4f}")
print(f"Train  : accuracy = {acc_tr_f:.4f} | F1 macro = {f1_tr_f:.4f} | écart acc train-test = {acc_tr_f - acc_f:+.4f}")
print("Matrice de confusion (test) :")
print(pd.DataFrame(cm_final, index=["réel 0", "réel 1", "réel 2"],
                   columns=["prédit 0", "prédit 1", "prédit 2"]).to_string())""")

md("""### 10.4 Analyse des erreurs et de l'incertitude du modèle final (figure 13)

**Objectif** : caractériser les 11 erreurs du modèle final — entre quelles classes, avec quelle
confiance — et vérifier si le modèle « sait qu'il doute » : un modèle bien calibré commet ses
erreurs à faible confiance.""")

code("""err_mask = (y_pred_final != y_test.values)
print(f"Erreurs du modèle final sur le test : {int(err_mask.sum())} / {len(y_test)}")
err_df = X_test[err_mask].copy()
err_df["classe_reelle"] = y_test[err_mask]
err_df["classe_predite"] = y_pred_final[err_mask]
err_df["proba_max"] = proba_final[err_mask].max(axis=1)
err_df.to_csv(os.path.join(RES, "erreurs_modele_final.csv"), index=False)
err_df[["classe_reelle", "classe_predite", "proba_max"]].round(3)""")

md("""**Objectif de la cellule suivante** : produire la **figure 13** — répartition des erreurs par
paire de classes, distribution de la confiance selon la correction, et diagramme de fiabilité.""")

code("""pairs_err = (pd.DataFrame({"vraie": y_test[err_mask], "predite": y_pred_final[err_mask]})
             .groupby(["vraie", "predite"]).size().reset_index(name="n"))

fig = plt.figure(figsize=(15, 4.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.15, 1.15])
ax = fig.add_subplot(gs[0])
labels = [f"{int(r.vraie)}→{int(r.predite)}" for _, r in pairs_err.iterrows()]
ax.bar(labels, pairs_err["n"].values, color="#d1495b", edgecolor="black")
for i, n in enumerate(pairs_err["n"].values):
    ax.text(i, n + 0.06, str(int(n)), ha="center")
ax.set_xlabel("Erreur : classe réelle → classe prédite")
ax.set_ylabel("Nombre d'observations")
ax.set_title(f"Erreurs du modèle final sur le test (n = {int(err_mask.sum())} / 860)")
ax.set_ylim(0, max(pairs_err["n"]) + 1.2)
ax = fig.add_subplot(gs[1])
maxp = proba_final.max(axis=1)
bins = np.linspace(0.33, 1.0, 15)
ax.hist(maxp[~err_mask], bins=bins, alpha=0.65, color="#2a9d8f", label="Prédictions correctes", density=True)
ax.hist(maxp[err_mask], bins=bins, alpha=0.65, color="#d1495b", label="Erreurs", density=True)
ax.set_xlabel("Confiance du modèle (probabilité maximale prédite)")
ax.set_ylabel("Densité")
ax.set_title("Incertitude : confiance des prédictions selon leur correction")
ax.legend(fontsize=8)
ax = fig.add_subplot(gs[2])
n_bins = 10
quantiles = np.quantile(maxp, np.linspace(0, 1, n_bins + 1))
quantiles[-1] += 1e-9
accs, confs = [], []
for i in range(n_bins):
    m = (maxp >= quantiles[i]) & (maxp < quantiles[i + 1])
    if m.sum() > 0:
        accs.append((~err_mask[m]).mean())
        confs.append(maxp[m].mean())
ax.plot([0, 1], [0, 1], "--", color="gray", label="Calibration parfaite")
ax.plot(confs, accs, "o-", color="#1d3557", label="Modèle final (RF)")
ax.set_xlabel("Confiance moyenne prédite")
ax.set_ylabel("Proportion de prédictions correctes")
ax.set_title("Diagramme de fiabilité (10 quantiles de confiance)")
ax.legend(fontsize=8)
fig.suptitle("Analyse des erreurs et de l'incertitude du modèle final", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.9])
fig.savefig(os.path.join(FIG, "13_analyse_erreurs.png"))
plt.show()""")

md("""**Objectif de la cellule suivante** : quantifier la calibration du modèle final — log-loss,
score de Brier multiclasse (moyenne One-vs-Rest) et couverture/exactitude des prédictions à haute
confiance.""")

code("""from sklearn.metrics import log_loss, brier_score_loss

ll = log_loss(y_test, proba_final)
oh = np.eye(3)[y_test.values]
brier_mc = np.mean([brier_score_loss(oh[:, k], proba_final[:, k]) for k in range(3)])
part_conf = (maxp >= 0.99).mean()
acc_conf = (~err_mask)[maxp >= 0.99].mean()
print(f"Log-loss = {ll:.4f} | Brier multiclasse (moyenne OvR) = {brier_mc:.4f}")
print(f"Part des prédictions émises avec une confiance >= 0,99 : {part_conf:.3f}")
print(f"Exactitude sur ces prédictions à haute confiance : {acc_conf:.4f}")
conf_err = proba_final[err_mask].max(axis=1).mean()
conf_ok = maxp[~err_mask].mean()
print(f"Confiance moyenne des erreurs : {conf_err:.4f} "
      f"(contre {conf_ok:.4f} pour les prédictions correctes)")""")

md("""**Lecture de l'analyse d'erreurs** :
- Les 11 erreurs se répartissent en 3+2+6 : des confusions **exclusivement adjacentes** aux
  frontières des plages (0↔2 : 6 cas, 2↔1 : 5 cas) — aucune confusion 0↔1, ces deux classes étant
  séparées par des plages disjointes sur plusieurs variables fortes.
- Le modèle **est conscient de ses doutes** : les erreurs ont une confiance moyenne de ≈ 0,63
  contre ≈ 0,96 pour les prédictions correctes ; 61,4 % des prédictions sont émises avec une
  confiance ≥ 0,99 et **toutes sont correctes**. Le log-loss (0,053) et le Brier OvR (0,008)
  confirment une calibration excellente.
- **Conséquence opérationnelle** : une stratégie d'abstention (ne pas alerter si confiance < 0,99,
  demander une mesure humaine) éliminerait formellement les fausses alertes automatiques du modèle
  — au prix d'un ralentissement des alertes réelles. Cette option est développée en section 13.""")

md("""### 10.5 Intervalles de confiance bootstrap (figure 14)

**Objectif** : quantifier l'incertitude des scores de test des cinq modèles de la baseline (évalués
sur le test conformément au protocole) par bootstrap des prédictions (B = 1 000 rééchantillonnages),
afin de ne pas surinterpréter de petits écarts de score.""")

code("""preds_test = {r["modele"]: r["pred_test"] for r in resultats_baseline}
rng = np.random.default_rng(42)
B = 1000
boot = {nom: [] for nom in preds_test}
idx_all = np.arange(len(y_test))
for b in range(B):
    idx = rng.choice(idx_all, size=len(y_test), replace=True)
    yt = y_test.values[idx]
    if len(np.unique(yt)) < 3:
        continue
    for nom, yp in preds_test.items():
        boot[nom].append(f1_score(yt, yp[idx], average="macro"))
boot_stats = {nom: (np.mean(v), np.percentile(v, 2.5), np.percentile(v, 97.5))
              for nom, v in boot.items()}
boot_df = pd.DataFrame({"modele": list(boot_stats),
                        "f1_macro_moy_bootstrap": [boot_stats[n][0] for n in boot_stats],
                        "ic95_basse": [boot_stats[n][1] for n in boot_stats],
                        "ic95_haute": [boot_stats[n][2] for n in boot_stats]})
boot_df.to_csv(os.path.join(RES, "bootstrap_intervalles.csv"), index=False)

fig, ax = plt.subplots(figsize=(10, 4.8))
names = list(boot_stats)
means = [boot_stats[n][0] for n in names]
lo = [boot_stats[n][1] for n in names]
hi = [boot_stats[n][2] for n in names]
colors = ["#8ecae6"] * 4 + ["#d1495b"]
bars = ax.bar(names, means, color=colors, edgecolor="black", linewidth=0.7)
ax.errorbar(names, means, yerr=[np.array(means) - np.array(lo), np.array(hi) - np.array(means)],
            fmt="none", ecolor="black", capsize=5, linewidth=1.2)
for b, m_, lo_, hi_ in zip(bars, means, lo, hi):
    ax.text(b.get_x() + b.get_width() / 2, hi_ + 0.006,
            f"{m_:.3f}\\n[{lo_:.3f} ; {hi_:.3f}]", ha="center", fontsize=8)
ax.set_ylabel("F1 macro (bootstrap du test, B = 1000)")
ax.set_ylim(0.75, 1.04)
ax.set_title("F1 macro sur le test et intervalles de confiance à 95 % (bootstrap des prédictions)")
plt.xticks(fontsize=9)
fig.savefig(os.path.join(FIG, "14_intervalles_confiance_bootstrap.png"))
plt.show()
boot_df.round(4)""")

md("""**Lecture bootstrap** : RF [0,979 ; 0,994] contre arbre [0,906 ; 0,941] : les intervalles à 95 %
ne se chevauchent pas — l'écart RF/arbre est robuste. Un test de McNemar confirme (ci-dessous) la
supériorité de RF sur l'arbre (p = 4,7e-12) : 58 observations correctes pour RF seul contre 3 pour
l'arbre seul.""")

code("""from statsmodels.stats.contingency_tables import mcnemar

ok_rf = (y_pred_final == y_test.values)
dt_pred = resultats_baseline[2]["pred_test"]
ok_dt = (dt_pred == y_test.values)
b01 = int((ok_rf & ~ok_dt).sum())   # RF seul correct
b10 = int((~ok_rf & ok_dt).sum())   # arbre seul correct
res_m = mcnemar([[int((ok_rf & ok_dt).sum()), b01],
                 [b10, int((~ok_rf & ~ok_dt).sum())]], exact=False, correction=True)
print(f"McNemar RF vs arbre : RF seul correct = {b01}, arbre seul correct = {b10}, "
      f"statistique = {res_m.statistic:.2f}, p = {res_m.pvalue:.2e}")""")

md("""### 10.6 Robustesse : quasi-doublons et perturbations des mesures

**Objectif** : (1) vérifier qu'aucune observation du test n'est quasiment identique à une observation
du train (ce qui gonflerait artificiellement les scores) ; (2) mesurer la sensibilité du modèle final
à des perturbations gaussiennes plausibles des mesures (1 % à 10 % de l'écart-type de chaque
variable) — simulateur de bruit de capteur.""")

code("""sc = StandardScaler().fit(X_train)
Xtr_s, Xte_s = sc.transform(X_train), sc.transform(X_test)
dmins = ((Xte_s[:, None, :] - Xtr_s[None, :, :]) ** 2).sum(axis=2).min(axis=1) ** 0.5
print("Distance euclidienne standardisée de chaque point du test à son plus proche voisin du train :")
print(f"  min = {dmins.min():.3f} | médiane = {np.median(dmins):.3f} | max = {dmins.max():.3f}")
print(f"  part des points de test à distance < 0,1 d'un point du train : {(dmins < 0.1).mean():.4f}")

stds = X_train.std().values
robuste_rows = []
for pct in [0.0, 0.01, 0.02, 0.05, 0.10]:
    rngn = np.random.default_rng(42)
    Xn = X_test.values + rngn.normal(0, pct * stds, size=X_test.shape)
    f1n = f1_score(y_test, MODELE_FINAL.predict(Xn), average="macro")
    robuste_rows.append({"bruit_relatif_pct": 100 * pct, "f1_macro_test": round(f1n, 4)})
    print(f"  Bruit gaussien = {100*pct:4.0f} % de l'écart-type -> F1 macro test = {f1n:.4f}")
robuste_df = pd.DataFrame(robuste_rows)
robuste_df.to_csv(os.path.join(RES, "robustesse_bruit.csv"), index=False)""")

md("""**Résultats de robustesse** :
- **Aucun quasi-doublon** : le point de test le plus proche d'un point du train est à une distance
  standardisée de 0,21 — les scores ne reposent pas sur de la mémorisation de points jumeaux.
- **Sensibilité au bruit** : F1 macro 0,987 (sans bruit) → 0,967 (1 %) → 0,934 (2 %) → 0,826 (5 %) →
  0,666 (10 %). La performance se dégrade nettement avec l'imprécision des capteurs : les frontières
  de plages étant fines (H2S à 0,02 près), **la qualité métrologique sera déterminante en
  conditions réelles**. Ce résultat conditionne les recommandations de déploiement (section 14).""")

# ==================================================================
# 11. VÉRIFICATION MATHÉMATIQUE
# ==================================================================
md("""## 11. Vérification mathématique des métriques (questions 18 et 19)

**Objectif** : recalculer **à la main**, à partir de la matrice de confusion du modèle final, toutes
les métriques de chaque classe (approche One-vs-Rest), les moyennes macro et l'accuracy, puis les
comparer aux sorties de scikit-learn. Une convention explicite est prévue pour le cas d'un
dénominateur nul.""")

code("""print("Matrice de confusion du modèle final — lignes : classes réelles, colonnes : classes prédites")
cm_verif = pd.DataFrame(cm_final,
                         index=[f"Classe {k} (réel)" for k in range(3)],
                         columns=[f"Classe {k} (prédit)" for k in range(3)])
cm_verif["Total"] = cm_verif.sum(axis=1)
cm_verif.loc["Total"] = cm_verif.sum()
cm_verif.to_csv(os.path.join(RES, "confusion_matrices", "cm_finale_avec_totaux.csv"))
n_total = int(cm_final.sum())
cm_verif""")

md("""**Objectif de la cellule suivante** : calculer **manuellement** les effectifs VP, FP, FN, VN et
les métriques de chaque classe (approche One-vs-Rest) à partir de la matrice ci-dessus, avec la
convention documentée en cas de dénominateur nul, puis en déduire l'accuracy et les moyennes macro.""")

code("""def safe_div(num, den):
    \"\"\"Convention documentée : si le dénominateur est nul, la métrique vaut 0
    (identique à scikit-learn avec zero_division=0).\"\"\"
    return num / den if den != 0 else 0.0

manual = {}
for i in range(3):
    VP = int(cm_final[i, i])
    FN = int(cm_final[i, :].sum() - cm_final[i, i])
    FP = int(cm_final[:, i].sum() - cm_final[i, i])
    VN = int(n_total - VP - FP - FN)
    prec = safe_div(VP, VP + FP)
    rec = safe_div(VP, VP + FN)
    f1c = safe_div(2 * prec * rec, prec + rec)
    manual[i] = {"VP": VP, "FP": FP, "FN": FN, "VN": VN,
                 "precision": prec, "recall": rec, "f1": f1c}
    print(f"Classe {i} : VP = {VP}, FP = {FP}, FN = {FN}, VN = {VN}")
    print(f"   Précision = VP/(VP+FP) = {VP}/{VP+FP} = {prec:.6f}")
    print(f"   Rappel    = VP/(VP+FN) = {VP}/{VP+FN} = {rec:.6f}")
    print(f"   F1 = 2×(P×R)/(P+R) = {f1c:.6f}")

acc_manual = safe_div(int(np.trace(cm_final)), n_total)
prec_macro = np.mean([manual[i]["precision"] for i in range(3)])
rec_macro = np.mean([manual[i]["recall"] for i in range(3)])
f1_macro_manual = np.mean([manual[i]["f1"] for i in range(3)])
print(f"\\nNombre d'observations correctement classées : {int(np.trace(cm_final))} / {n_total}")
print(f"Accuracy = {int(np.trace(cm_final))}/{n_total} = {acc_manual:.6f}")
print(f"Précision macro = {prec_macro:.6f} | Rappel macro = {rec_macro:.6f} | F1 macro = {f1_macro_manual:.6f}")

acc_sk = accuracy_score(y_test, y_pred_final)
prec_sk = precision_score(y_test, y_pred_final, average="macro", zero_division=0)
rec_sk = recall_score(y_test, y_pred_final, average="macro", zero_division=0)
f1_sk = f1_score(y_test, y_pred_final, average="macro", zero_division=0)
comparaison = pd.DataFrame({
    "metrique": ["Accuracy", "Précision macro", "Rappel macro", "F1 macro"],
    "calcul_manuel": [acc_manual, prec_macro, rec_macro, f1_macro_manual],
    "scikit_learn": [acc_sk, prec_sk, rec_sk, f1_sk]})
comparaison["ecart_absolu"] = (comparaison["calcul_manuel"] - comparaison["scikit_learn"]).abs()
comparaison.to_csv(os.path.join(RES, "verification_manuelle_globale.csv"), index=False)
comparaison.round(6)""")

md("""**Objectif de la cellule suivante** : démontrer la convention retenue sur un cas factice où un
dénominateur est nul (classe jamais prédite), puis vérifier que les calculs manuels et scikit-learn
coïncident exactement.""")

code("""# Démonstration de la convention pour un dénominateur nul
fake_y_true = np.array([0, 0, 1, 1, 2, 2])
fake_y_pred = np.array([0, 1, 0, 0, 0, 0])   # la classe 2 n'est jamais prédite
cm_fake = confusion_matrix(fake_y_true, fake_y_pred, labels=[0, 1, 2])
print("Matrice factice (le modèle ne prédit jamais la classe 2) :")
print(cm_fake)
VP, FP = int(cm_fake[2, 2]), int(cm_fake[:, 2].sum() - cm_fake[2, 2])
print(f"Classe 2 : VP = {VP}, FP = {FP} -> précision = {VP}/{VP+FP} : dénominateur nul -> convention 0 -> {safe_div(VP, VP+FP)}")
prec_none = precision_score(fake_y_true, fake_y_pred, average=None, zero_division=0)
print(f"Précisions par classe scikit-learn (zero_division=0) : {prec_none} -> même convention.")
assert np.allclose([acc_manual, prec_macro, rec_macro, f1_macro_manual], [acc_sk, prec_sk, rec_sk, f1_sk], atol=1e-9)
print("\\nVérification réussie : les calculs manuels coïncident avec scikit-learn (écart < 1e-9).")""")

md("""**Vérification réussie** : accuracy manuelle = 849/860 = 0,987209 ; précision macro = 0,987296 ;
rappel macro = 0,987381 ; F1 macro = 0,987336 — **identiques aux sorties scikit-learn au seuil de
1e-9**. Détail pédagogique : le F1 macro est la **moyenne des F1 par classe** (0,989286 + 0,991087 +
0,981636)/3, légèrement différent du F1 calculé à partir des moyennes macro de précision et de rappel
(0,987338) ; scikit-learn retient la première convention, que nous suivons.""")

# ==================================================================
# 12. EXPLICABILITÉ
# ==================================================================
md("""## 12. Explicabilité : importance des variables et arbre

### 12.1 Importances du Random Forest (figure 9)

**Objectif** : croiser deux mesures d'importance complémentaires — l'**importance d'impureté**
(`feature_importances_`, pondération des réductions de Gini dans les 100 arbres) et l'**importance
de permutation** (baisse de F1 macro sur le test quand on brouille une variable, 30 répétitions).
La seconde est plus fiable face aux biais d'échelle.""")

code("""from sklearn.inspection import permutation_importance

imp_imp = pd.Series(MODELE_FINAL.feature_importances_, index=features).sort_values(ascending=False)
perm = permutation_importance(MODELE_FINAL, X_test, y_test, n_repeats=30,
                              random_state=42, scoring="f1_macro", n_jobs=-1)
perm_mean = pd.Series(perm.importances_mean, index=features)
perm_order = perm_mean.sort_values(ascending=False).index
perm_pos = [features.index(c) for c in perm_order]

fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
ax = axes[0]
imp_imp.plot.barh(ax=ax, color="#2a9d8f", edgecolor="black", linewidth=0.5)
ax.invert_yaxis()
ax.set_xlabel("Importance (impureté, moyenne des 100 arbres)")
ax.set_title("Importances d'impureté (Gini) du Random Forest final")
ax = axes[1]
ax.boxplot(perm.importances[perm_pos].T, vert=False,
           tick_labels=[c for c in perm_order],
           patch_artist=True, boxprops=dict(facecolor="#8ecae6"),
           medianprops=dict(color="#d62828"))
ax.axvline(0, color="gray", linewidth=0.8)
ax.set_xlabel("Baisse de F1 macro quand la variable est permutée (test, 30 répétitions)")
ax.set_title("Importance de permutation calculée sur le jeu de test")
fig.suptitle("Explicabilité du Random Forest final : deux mesures complémentaires", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(FIG, "09_feature_importance_rf.png"))
plt.show()

imp_table = pd.DataFrame({"impurete": imp_imp, "permutation_moy": perm_mean,
                          "permutation_std": perm.importances_std}).sort_values("permutation_moy", ascending=False)
imp_table.to_csv(os.path.join(RES, "feature_importances_rf.csv"))
imp_table.round(4)""")

md("""**Variables les plus influentes** : les deux méthodes désignent **les mêmes six variables** —
DBO, turbidité, oxygène dissous, ammoniac, H2S et nitrite — mais dans un ordre différent : les
importances d'impureté placent H2S en tête (0,185) alors que la permutation place la DBO en tête
(baisse de 0,341 de F1 macro) et H2S en cinquième position (baisse de 0,299). Permuter la DBO, la
turbidité, l'oxygène dissous, l'ammoniac ou H2S coûte **entre 0,30 et 0,34 point de F1 macro
chacune** ; le nitrite suit (baisse de 0,178). Les huit autres variables ont une importance de
permutation quasi nulle (≤ 0,07) — sans être inutiles pour autant (cf. V4 : les retirer dégrade
le modèle) : leur contribution est collective et redondante.

**Limites explicites des importances** :
- une importance n'est **pas une preuve de causalité** ni une norme métier ; elle mesure seulement
  l'utilité prédictive dans ce modèle et ce jeu ;
- l'importance d'impureté surestime les variables à forte cardinalité et peut répartir le crédit
  entre variables corrélées ;
- la permutation évalue chaque variable **marginalement** : la suppression d'une variable redondante
  coûte peu si une autre la remplace.

### 12.2 Arbre de décision individuel (figure 10)

**Objectif** : visualiser l'arbre de la baseline à profondeur imposée 5, entièrement lisible
(le fichier 300 DPI est fourni en pleine résolution dans `figures/`).""")

code("""from sklearn.tree import plot_tree

dt_vis = MODELES_BASELINE["Arbre de décision (prof=5)"]
fig, ax = plt.subplots(figsize=(22, 12))
plot_tree(dt_vis, feature_names=features, class_names=["Classe 0", "Classe 1", "Classe 2"],
          filled=True, rounded=True, fontsize=7, impurity=True, ax=ax)
ax.set_title("Arbre de décision de la baseline (max_depth = 5, criterion = gini, random_state = 42)\\n"
             "Entraîné sur 3 440 observations — figure haute résolution (zoom recommandé)", fontsize=13)
fig.savefig(os.path.join(FIG, "10_arbre_decision_visuel.png"))
plt.show()""")

md("""L'arbre confirme visuellement la structure détectée en 4.8 : les premières divisions portent sur
H2S ≤ 0,02, Nitrite, DBO et Oxygène dissous — les variables de la « liste forte ». Les feuilles pures
côté classe 0 correspondent aux plages resserrées de cette classe ; les feuilles mixtes au bas de
l'arbre matérialisent les zones de recouvrement avec la classe 2.

### 12.3 Stabilité des importances entre folds (figure 15)

**Objectif** : vérifier que les importances de permutation ne dépendent pas de la partition —
condition pour en tirer des conclusions.""")

code("""perm_folds = []
for k, (tr_idx, va_idx) in enumerate(SKF.split(X_train, y_train)):
    rf_k = RandomForestClassifier(100, random_state=42).fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
    pk = permutation_importance(rf_k, X_train.iloc[va_idx], y_train.iloc[va_idx],
                                n_repeats=10, random_state=42, scoring="f1_macro", n_jobs=-1)
    for i, c in enumerate(features):
        perm_folds.append({"fold": k + 1, "variable": c, "importance": pk.importances_mean[i]})
perm_df = pd.DataFrame(perm_folds)
perm_df.to_csv(os.path.join(RES, "permutation_importance_stabilite.csv"), index=False)
order = perm_df.groupby("variable")["importance"].median().sort_values(ascending=False).index

fig, ax = plt.subplots(figsize=(10, 5.2))
sns.boxplot(data=perm_df, y="variable", x="importance", order=order, ax=ax,
            color="#8ecae6", medianprops=dict(color="#d62828"))
ax.axvline(0, color="gray", linewidth=0.8)
ax.set_xlabel("Baisse de F1 macro sur le fold de validation (moyenne de 10 permutations)")
ax.set_ylabel("")
ax.set_title("Stabilité des importances de permutation du Random Forest entre les 5 folds")
fig.savefig(os.path.join(FIG, "15_stabilite_importances.png"))
plt.show()""")

md("""**Stabilité confirmée** : le classement des variables dominantes (H2S, DBO, DO, Ammoniac,
Turbidité, Nitrite) est **identique dans les 5 folds** — seules les importances faibles changent
d'ordre. Les variables dont la boîte chevauche 0 (CO2, pH, Plancton, Calcium, Dureté, Température)
ont un effet prédictif marginal **instable** : elles aident (cf. V4 : les retirer dégrade), mais
sans qu'on puisse leur attribuer un rôle individuel fiable.""")

# ==================================================================
# 13. INTERPRÉTATION MÉTIER (AQUACOLE)
# ==================================================================
md("""## 13. Interprétation aquacole

**Avertissement méthodologique** : le jeu de données étant **synthétique** (généré par plages seuils,
source officielle), tout ce qui suit distingue rigoureusement (a) ce que **les données démontrent**,
(b) ce que la **source documente**, et (c) les **connaissances scientifiques générales** citées en
bibliographie. Aucune espèce, site, saison ou protocole d'élevage n'étant décrit dans le fichier,
aucune conclusion ne sera formulée à leur sujet.

### 13.1 Ce que les données démontrent seules

- Les six variables les plus discriminantes sont **H2S, DBO, oxygène dissous, ammoniac, nitrite et
  turbidité** — c'est-à-dire les marqueurs classiques de la charge organique et de l'état
  d'oxydo-réduction d'un bassin. Les erreurs de classification se produisent quasi exclusivement aux
  **frontières des plages** de ces variables.
- La classe 0 se distingue par des plages **étroites** (faible variance) ; la classe 2 par des plages
  **larges** (forte dispersion) : un modèle ne peut pas séparer les classes par de simples seuils
  moyens sur les variables faibles.
- Une mesure ponctuelle des 14 variables suffit, sur ce jeu, à retrouver la classe dans ≈ 99 cas
  sur 100 avec le modèle retenu — mais ce chiffre mesure la reconstruction d'une règle de génération,
  pas une performance terrain.

### 13.2 Ce que la source documente

- Classes 0/1/2 = excellente / bonne / mauvaise qualité, construites par seuillage (WQI et plages
  acceptable / souhaitable / stress) [1] ; correspondance reprise par un article académique
  utilisant le même jeu [2].
- Le jeu est synthétique et les plages extrêmes (84 °C, pH 14,85) sont des artefacts de génération,
  pas des mesures réelles.

### 13.3 Connaissances générales utiles au service (référencées, hors dataset)

- L'oxygène dissous est le facteur de survie critique : des valeurs basses chroniques (< 3-4 mg/L)
  provoquent stress, moindre croissance et mortalités [3] ; les nourrissages et la biomasse élevée
  amplifient la consommation nocturne d'oxygène — d'où l'intérêt de mesures **répétées** plutôt
  que ponctuelles.
- L'ammoniac non ionisé (NH3) est toxique et sa fraction augmente avec le pH et la température ;
  des valeurs > 0,2-1 mg/L selon les espèces sont considérées dangereuses [3, 4]. Notre jeu plafonne
  l'ammoniac à 1 mg/L — donc le service devra être recalibré sur données réelles.
- H2S apparaît en conditions anoxiques ; des teneurs très faibles suffisent à être létales, d'où sa
  surveillance prioritaire [3].
- Ces seuils issus de la littérature sont cités à titre de **contexte général** : le dataset ne
  permet pas de les valider.

### 13.4 Conséquences métier des erreurs de classification

Si l'on retient la correspondance documentée (2 = mauvaise qualité) :
- **Faux négatif** (classe 2 prédite 0 ou 1) = **alerte manquée** : risque pour la survie des
  poissons et le rendement de l'exploitation. C'est l'erreur la plus coûteuse en aquaculture ; le
  modèle retenu en commet 6/300 sur le test (2 %).
- **Faux positif** (classe 0/1 prédite 2) = **fausse alerte** : coût d'inspection et stress
  opérationnel injustifiés ; 5 occurrences sur le test.
- Le rappel par classe du modèle retenu est **homogène** (0,989 / 0,993 / 0,980) : contrairement à
  KNN et GaussianNB (rappel classe 2 ≈ 0,59-0,63), il ne sacrifie pas la classe à risque — critère
  décisif de sélection métier.

### 13.5 Détection précoce et architecture d'usage

L'intérêt d'un service de surveillance est la **détection précoce** : mesurer souvent, alerter dès
que le modèle passe en classe 2 (ou que sa confiance chute), vérifier humainement, agir (aération,
réduction de l'alimentation, renouvellement d'eau). La calibration mesurée (section 10.4) permet un
règle opérationnelle simple : **alerte seulement si la confiance ≥ 0,99** (toutes les alertes du
modèle final étaient correctes sur le test), sinon demande de contre-mesure. Ce mécanisme réduit le
risque de fausses alertes mais augmente le délai de détection des cas ambigus — arbitrage à régler
avec les exploitants.""")

# ==================================================================
# 14. LIMITES, ÉTHIQUE ET DÉPLOIEMENT
# ==================================================================
md("""## 14. Limites, éthique et conditions de déploiement

### 14.1 Limites identifiées (sans dissimulation)

| Limite | Élément factuel | Conséquence |
|---|---|---|
| **Origine synthétique** | La source décrit un jeu généré par plages seuils [1] ; bornes « rondes » observées (Ammoniac < 1 ; Nitrite < 5 ; H2S < 0,1) ; valeurs impossibles (pH 14,85 ; 84,25 °C) | Les excellentes métriques mesurent la reconstruction d'une règle de génération ; **aucune généralisation terrain n'est démontrée** |
| Absence de contexte | Ni espèce, ni site, ni saison, ni profondeur, ni protocole de mesure dans le fichier | Impossible de calibrer des seuils métier, de prédire des effets saisonniers, ou de tenir compte d'espèces à tolérances différentes |
| Finesse des frontières | Le signal repose sur des plages fines (ex. H2S ≈ 0,02 mg/L) et la robustesse au bruit chute : F1 macro 0,987 → 0,934 à 2 % de bruit, 0,826 à 5 % | Une dérive ou un bruit de capteur réaliste suffirait à dégrader fortement les performances |
| Plafond de performance | 11 erreurs subsistent, aux recouvrements de plages ; aucun modèle testé ne dépasse 0,996 en CV | Le bruit d'étiquette/génération est irréductible par le modèle |
| Taille et diversité | 4 300 lignes, une seule distribution de capteurs (absente en fait : aucune colonne capteur) ; quasi-doublons vérifiés absents (distance min 0,21) | Bonne taille pour un prototype ; aucune preuve de couverture des conditions réelles |

### 14.2 Risques opérationnels et éthiques

- **Alertes manquées** ( faux négatifs classe 2) : risque biologique et économique ; atténué par le
  choix d'un modèle au rappel homogène et par une politique de surveillance continue.
- **Fausses alertes** : coût de vérification et « cry wolf » (l'exploitant finirait par ignorer les
  alertes) ; atténué par le seuil de confiance ≥ 0,99 mesuré en section 10.4.
- **Dérive des capteurs** : les résultats de robustesse imposent une calibration périodique et une
  surveillance de la distribution d'entrée (drift detection).
- **Transparence** : l'arbre unique (prof=5) atteint 0,92 et est lisible figure 10 ; il peut servir
  de modèle « pédagogique » pour discuter avec les exploitants, tandis que le RF est le moteur
  opérationnel. Un compromis hybride règles/ML est discuté dans le rapport.
- **Responsabilité** : aucune décision létale (vidange, arrêt d'alimentation) ne devrait être
  déléguée au seul modèle sans vérification humaine.

### 14.3 Architecture minimale réaliste

`Capteurs IoT (pH, DO, température, turbidité, ammoniac…) → Acquisition périodique (passerelle,
cache locale) → Prétraitement (validation de plages, nettoyage, standardisation apprise à
l'entraînement) → Modèle ML (API de prédiction, RF sérialisé) → Tableau de bord (tendances,
classe prédite, confiance) → Alertes (SMS/notification si classe 2 ET confiance ≥ 0,99)`.

### 14.4 Conditions nécessaires avant toute utilisation réelle

1. **Validation sur données terrain** multisites et multisaisons (l'actuel modèle n'est PAS
   déployable en production).
2. **Calibration et maintenance métrologique** des capteurs (dérive < seuils critiques : la
   robustesse mesurée impose < 1-2 % d'erreur relative sur les variables fortes).
3. **Surveillance continue des performances** : suivi du drift, rappel périodique d'un jeu étiqueté
   par un humain.
4. **Réentraînement planifié** sur données réelles étiquetées (le modèle actuel devant devenir une
   simple amorce).
5. **Traçabilité** : chaque prédiction stockée avec version du modèle, mesures d'entrée et décision
   humaine associée.
6. **Supervision humaine** : le modèle aide à prioriser, l'exploitant décide.

> **Affirmation interdite et non faite** : le modèle n'est pas prêt pour une exploitation
> commerciale ; ces résultats constituent une preuve de concept sur données synthétiques.""")

# ==================================================================
# 15. CONCLUSION
# ==================================================================
md("""## 15. Conclusion

La Partie I — Classification du projet Smart Startup Aquatech a été menée intégralement : audit
rigoureux (fichier Excel à colonne unique reconstruit et validé cellule par cellule), analyse
exploratoire démontrant une structure par plages de génération, préparation sans fuite de données,
baseline complète des cinq modèles imposés, validation croisée, recherche expérimentale organisée
en versions V1 à V7, vérification mathématique manuelle, explicabilité et analyse critique.

**Résultats réellement obtenus** :
- Le modèle recommandé est la **Random Forest baseline (100 arbres, random_state = 42)** — celle-là
  même que le cahier pédagogique imposait : F1 macro test = **0,9873**, accuracy = 0,9872, rappel
  homogène sur les trois classes (0,989 / 0,993 / 0,980), CV = 0,9922 ± 0,0052, CV imbriquée =
  0,9928 ± 0,0044, calibration excellente (100 % d'exactitude sur les prédictions à confiance ≥ 0,99).
- Les alternatives plus complexes (HistGradBoosting : 0,9960 en CV) ne fournissent **aucun gain
  statistiquement significatif** (p = 0,0625) : elles ont été documentées puis écartées, la parcimonie
  et l'interprétabilité l'emportant.
- Les six variables dominantes sont H2S, DBO, oxygène dissous, ammoniac, turbidité et nitrite ; les
  erreurs (11/860) sont concentrées aux frontières de plages.

**Limites essentielles** : jeu de données synthétique documenté comme tel ; aucune donnée terrain ;
robustesse au bruit de mesure limitée (0,93 à 2 % de bruit relatif) ; signification métier des
classes issue de la documentation de la source. Ces limites imposent la feuille de route de la
section 14 : validation terrain, calibration, surveillance, réentraînement, traçabilité et
supervision humaine avant tout usage opérationnel du service AquaSentinel.

**Ce que ce travail apporte à la startup** : une preuve de concept méthodologiquement défendable du
moteur de classification d'un service de surveillance de la qualité de l'eau, un diagnostic honnête
de ce que les données peuvent et ne peuvent pas prouver, et un protocole d'expérimentation
reproductible (`results/`, graine 42) prêt à être rejoué sur de futures données réelles.""")

md("""---
*Notebook exécuté intégralement de haut en bas. Compagnon du rapport `rapport_classification.md`
(réponses aux 21 questions), des figures `figures/` et des résultats `results/`.*""")
