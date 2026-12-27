---

## 10. Partie I.5 — Évaluation des modèles

### Question 16. *Présentez la matrice de confusion de chaque modèle sur le même jeu de test. Identifiez les classes les mieux reconnues et celles qui sont le plus souvent confondues. Proposez une explication métier lorsque les données le permettent.*

**Démarche.** Les cinq matrices de confusion sont calculées sur le **même jeu de test** (860
observations, classes 280/280/300) et présentées côte à côte — **Figure 8**
(`08_matrices_confusion_tous.png`) ; les fichiers CSV sont dans `results/confusion_matrices/`.

**Classes les mieux reconnues.** La **classe 0** est la mieux reconnue en précision par tous les
modèles (1,000 pour KNN, GaussianNB et l'arbre ; 0,989 pour le Random Forest) : son profil
« resserré sur des plages étroites » (I.1, question 7) la rend presque toujours identifiable.
Pour le Random Forest, la classe 1 est la mieux reconnue en rappel (0,993).

**Classes les plus confondues.** KNN et GaussianNB concentrent **toutes** leurs erreurs sur la
**classe 2 vue à tort comme 0 ou 1** (KNN : 124 erreurs sur 124 ; GaussianNB : 112 sur 112) ; la
classe 2, très dispersée (plages de « stress » étendues), partage l'espace des variables avec des
observations dont le profil local ressemble aux classes 0 et 1. Pour l'arbre et le Random Forest,
les confusions restent cantonnées aux paires **2↔0 et 2↔1** (le Random Forest : 3+3 cas 0↔2 et
2+3 cas 1↔2) ; la paire 0↔1 n'est **jamais** confondue par le Random Forest — ces deux classes
étant séparées par des plages disjointes sur plusieurs variables fortes.

**Explication métier (lorsque les données le permettent).** Si l'on retient la correspondance
documentée par la source (0 = excellente, 1 = bonne, 2 = mauvaise qualité [1]), les confusions ont
une lecture opérationnelle asymétrique : confondre « mauvaise » avec « bonne/excellente »
(**fausse alerte manquée**) expose le cheptel, tandis que l'inverse (**fausse alerte**) coûte une
vérification humaine. La concentration des erreurs sur la classe 2 signale donc que KNN et
GaussianNB seraient **inacceptables** pour un service d'alerte — 4 erreurs sur 10 dans la classe à
risque — quand le Random Forest en commet 6 sur 300 (2 %). Cette lecture métier s'appuie sur la
correspondance documentée [1] ; le fichier seul ne suffirait pas à l'établir.

### Question 17. *Calculez les métriques de chaque modèle en Python. Ajoutez une ligne par modèle testé et présentez une figure comparative avec une légende et une interprétation.*

**Tableau 10 — Métriques des cinq modèles de la baseline sur le jeu de test (860 observations)**
(`results/model_metrics.csv` ; Figure 7).

| Modèle | Accuracy | Précision macro | Rappel macro | F1 macro |
|---|---|---|---|---|
| KNN (k = 5) + StandardScaler | 0,8558 | 0,8821 | 0,8622 | 0,8477 |
| Régression logistique + StandardScaler | 0,8140 | 0,8137 | 0,8190 | 0,8080 |
| Arbre de décision (prof. 5) | 0,9233 | 0,9280 | 0,9248 | 0,9241 |
| GaussianNB (var_smoothing = 1e-9) | 0,8698 | 0,8922 | 0,8756 | 0,8640 |
| Random Forest (100 arbres) | **0,9872** | **0,9873** | **0,9874** | **0,9873** |

La **figure comparative** demandée (Figure 7, `07_comparaison_modeles.png`) présente, pour chaque
modèle, quatre barres (accuracy, précision macro, rappel macro, F1 macro) avec valeurs numériques,
légende complète et interprétation ci-dessous.

**Interprétation.** Le Random Forest domine nettement et surtout **uniformément** : ses quatre
métriques sont égales à ±0,0002, signe d'un modèle performant sur toutes les classes (rappels :
0,989 / 0,993 / 0,980). L'arbre bridé à 5 niveaux est homogène mais plafonné (0,92). KNN et
GaussianNB affichent un F1 macro nettement inférieur à leur accuracy (0,85 et 0,86 contre 0,86 et
0,87) : le rappel de la classe 2 les pénalise — exactement le défaut que le F1 macro est conçu pour
révéler (question 4). La régression logistique ferme la marche (0,81) : résultat attendu d'un modèle
linéaire face à une structure par plages non monotones (question 6) — l'expérience V3c le confirme
en faisant grimper ce même modèle à 0,9415 en CV dès que des termes d'interaction d'ordre 2 lui
permettent d'exprimer des frontières par intervalles.

**Diagnostic de généralisation complémentaire (validation croisée sur le train uniquement).**

**Tableau 11 — Validation croisée 5 folds stratifiés (entraînement uniquement)**
(`results/cross_validation.csv`).

| Modèle | F1 macro CV (moy ± std) | Accuracy CV | F1 par fold |
|---|---|---|---|
| KNN (k = 5) | 0,8790 ± 0,0146 | 0,8828 | 0,8714 ; 0,8751 ; 0,8918 ; 0,8986 ; 0,8578 |
| Régression logistique | 0,8289 ± 0,0107 | 0,8334 | 0,8152 ; 0,8387 ; 0,8386 ; 0,8357 ; 0,8164 |
| Arbre (prof. 5) | 0,9197 ± 0,0066 | 0,9189 | 0,9151 ; 0,9181 ; 0,9194 ; 0,9324 ; 0,9137 |
| GaussianNB | 0,8914 ± 0,0171 | 0,8942 | 0,8815 ; 0,8897 ; 0,9071 ; 0,9128 ; 0,8658 |
| Random Forest | **0,9922 ± 0,0052** | **0,9922** | 0,9842 ; 0,9899 ; 0,9986 ; 0,9971 ; 0,9914 |

**Diagnostic de sur/sous-apprentissage** (écarts entraînement–test et courbes, figures 11-12) :
l'arbre est légèrement **sous-ajusté** par construction (profondeur 5 imposée ; test 0,9233 >
train 0,9206, et la courbe de validation montre un gain jusqu'à une profondeur de 9-11) ; le KNN
présente un surapprentissage modéré (écart 0,053) ; la régression logistique est sous-ajustée
**structurellement** (hypothèse de linéarité, pas un problème de quantité de données) ; le Random
Forest affiche un entraînement parfait (1,000) mais une CV à 0,992 ± 0,005 — un écart inférieur à
1 point et une excellente CV : ce score d'entraînement reflète la variance des arbres profonds
agrégés, **pas un surapprentissage pathologique**, comme le confirment la validation croisée
imbriquée (0,9928 ± 0,0044) et la stabilité inter-folds.

**Résultats de la recherche expérimentale (V1 à V6).** Chaque hypothèse a été testée sur les mêmes
folds ; le Tableau 12 résume les variantes et les décisions (détails complets et gains dans
`results/experiments_v1_v4.csv`, `results/experiments_v5_v7.csv` ; visualisation Figure 16).

**Tableau 12 — Expérimentations V1–V6 (F1 macro en validation croisée, train uniquement).**

| Version | Hypothèse / modification | Modèle | F1 macro CV (moy ± std) | Gain vs baseline RF (0,9922) | Décision |
|---|---|---|---|---|---|
| V1-a | RobustScaler au lieu de StandardScaler | KNN | 0,8830 ± 0,0138 | −0,109 | Retenu pour la grille V5 du KNN (meilleur scaler pour KNN) |
| V1-b/c | log1p (+ Standard ou Robust) | KNN | 0,8702 / 0,8735 | −0,12 | Rejeté (dégrade KNN) |
| V1-d | log1p avant GaussianNB | GaussianNB | 0,9015 ± 0,0184 | −0,091 | Amélioration réelle du modèle (+0,010) ; ne change pas la hiérarchie |
| V1-e | log1p pour la régression logistique | LogReg | 0,8400 ± 0,0115 | −0,152 | Idem (+0,011) |
| V2-a/b | Winsorisation k = 3 / k = 1,5 | KNN | 0,8826 / 0,8617 | −0,110 / −0,131 | **Rejeté** : la winsorisation agressive dégrade (les extrêmes informent la classe 2) |
| V2-c | Winsorisation k = 3 avant RF | RF | 0,9922 ± 0,0052 | 0,000 | Neutre — arbres insensibles aux échelles/queues |
| V2-d/e | Suppression des pH > 14 (train seul) | KNN / RF | 0,8809 / 0,9922 ± 0,0030 | — / −0,000 | Quasi neutre ; **aucune suppression retenue** dans le pipeline final |
| V3-a/b | Ratios Ca/dureté, Ca/alcalinité, DO×DBO | KNN / RF | 0,8764 / 0,9931 ± 0,0042 | −0,116 / **+0,0009** | **Rejeté** : gain dans le bruit ; la génération n'a pas introduit de dépendance exploitable |
| V3-c | Polynômes d'ordre 2 | LogReg | **0,9415 ± 0,0067** | −0,051 | Retenu comme **preuve de non-linéarité** (+0,11 pour ce modèle) |
| V4-a/b | SelectKBest MI k = 6 / k = 8 | RF | 0,9072 / 0,9361 | −0,085 / −0,056 | **Rejeté** : la sélection détruit du signal réel |
| V4-c | RFE (8 variables) | RF | 0,9662 ± 0,0109 | −0,026 | **Rejeté** (idem) |
| V4-d | SelectKBest k = 6 | KNN | 0,8537 ± 0,0043 | −0,139 | **Rejeté** (idem) |
| V5 | GridSearchCV (grilles raisonnables) | KNN | 0,8903 ± 0,0123 (k=3, RobustScaler) | −0,102 | Candidat optimisé |
| V5 | idem | LogReg | 0,8312 ± 0,0120 (C=100) | −0,161 | Candidat optimisé |
| V5 | idem | Arbre | **0,9891 ± 0,0057** (prof. illimitée, entropy) | −0,003 | Candidat optimisé — confirme le sous-ajustement de la profondeur 5 |
| V5 | idem | GaussianNB | 0,8978 ± 0,0184 (var_smoothing=1e-8) | −0,094 | Candidat optimisé |
| V5 | idem | RF | **0,9928 ± 0,0044** (250 arbres, max_features=√) | +0,0006 | Candidat optimisé |
| V6 | Modèles complémentaires | ExtraTrees | 0,9621 ± 0,0069 | −0,030 | Documenté, non retenu |
| V6 | idem | GradientBoosting | 0,9940 ± 0,0033 | +0,0018 | Documenté |
| V6 | idem | **HistGradBoosting** | **0,9960 ± 0,0023** | **+0,0038** | Meilleur score CV — testé contre la baseline en V7 |
| V6 | idem | Voting (RF+ET+GB) | 0,9954 ± 0,0028 | +0,0032 | Documenté |

**Tableau 13 — Sélection finale (V7).**

| Pipeline | F1 macro CV | Écart entraînement–CV | Test (évaluation unique) | Décision |
|---|---|---|---|---|
| **Random Forest baseline (100 arbres)** | 0,9922 ± 0,0052 | 1,000 → 0,992 (écart 0,8 pt) | accuracy 0,9872 ; F1 macro 0,9873 | **Pipeline final retenu** |
| HistGradBoosting (V6) | 0,9960 ± 0,0023 | 1,000 → 0,996 | non évalué sur le test (candidat rejeté avant l'évaluation finale) | Rejeté : gain non significatif |

**Test statistique apparié (V7).** Sur les 5 mêmes folds, HistGradBoosting surpasse la baseline RF
de +0,0037 en moyenne ([+0,0101 ; +0,0058 ; 0,0000 ; +0,0014 ; +0,0014]), mais le test de Wilcoxon
apparié donne **p = 0,0625** (t apparié : p = 0,114) — non significatif au seuil de 5 % ; avec 5
folds, 0,0625 est d'ailleurs la plus petite p-value atteignable, donc le test manque de puissance
pour trancher. **Décision argumentée** : conformément à la règle qui interdit de sélectionner sur un
score maximal isolé, la **baseline RF est conservée** : elle est quasi équivalente en performance,
plus simple (hyperparamètres imposés par le cahier), interprétable (`feature_importances_`, arbre
lisible), déjà évaluée selon le protocole, et son gain de complexité par rapport à HistGradBoosting
est nul en bénéfice démontré. La **validation croisée imbriquée** (5 externes × 5 internes) estime le
processus complet de réglage à **0,9928 ± 0,0044** — cohérente avec la CV simple : pas de biais
d'optimisme mesurable.

**Robustesse et incertitude (modèle final et baseline).** Bootstrap du test (B = 1 000) : F1 macro
RF = 0,987, IC 95 % [0,979 ; 0,994], contre arbre 0,924 [0,906 ; 0,941] — intervalles disjoints,
hiérarchie robuste ; test de McNemar RF contre arbre : 58 observations correctes pour RF seul contre
3 pour l'arbre seul, **p = 4,7 × 10⁻¹²**. L'audit de quasi-doublons montre qu'aucune observation du
test n'est quasi identique à une du train (distance standardisée minimale 0,21) : les scores ne
reposent pas sur de la mémorisation. La calibration est excellente : log-loss 0,053 ; Brier OvR
0,008 ; **61,4 % des prédictions sont émises avec une confiance ≥ 0,99 et toutes sont correctes** ;
les 11 erreurs du modèle final ont une confiance moyenne de 0,63 (contre 0,96 pour les prédictions
correctes) — le modèle « sait quand il doute ». Enfin, la robustesse métrologique est quantifiée
(Tableau 18, section I.7) : le F1 macro passe de 0,987 (sans bruit) à 0,934 avec 2 % de bruit
relatif sur les mesures et 0,826 avec 5 % — un résultat qui conditionne le déploiement.

---

## 11. Partie I.6 — Vérification des métriques à partir de la matrice

### Question 18. *Choisissez l'une de vos matrices de confusion. Reproduisez ses effectifs dans un tableau dont les lignes représentent les classes réelles et les colonnes les classes prédites. Adaptez le nombre de lignes et de colonnes au nombre de classes de votre jeu de données.*

**Démarche.** La matrice choisie est celle du **modèle final retenu** (Random Forest baseline) sur
le jeu de test. Le jeu comportant trois classes, le tableau compte 3 lignes (classes réelles) et
3 colonnes (classes prédites) plus les totaux marginaux.

**Tableau 14 — Matrice de confusion du modèle final (lignes : réel, colonnes : prédit ; n = 860).**

| Réel \ Prédit | Classe 0 | Classe 1 | Classe 2 | Total |
|---|---|---|---|---|
| **Classe 0** | 277 | 0 | 3 | 280 |
| **Classe 1** | 0 | 278 | 2 | 280 |
| **Classe 2** | 3 | 3 | 294 | 300 |
| **Total** | 280 | 281 | 299 | 860 |

### Question 19. *Donnez les formules de l'accuracy, de la précision, du rappel et du F1. Calculez le nombre d'observations correctement classées, puis les métriques. Calculez la précision, le rappel et le F1 pour chaque classe avant d'en faire les moyennes macro. Si un dénominateur est nul, indiquez la convention retenue et utilisez la même pour le calcul en Python. Comparez ensuite vos résultats manuels aux résultats du code.*

**Formules (approche « un contre tous », One-vs-Rest, pour chaque classe i).** Pour chaque classe :
VP_i = n_ii (diagonale) ; FN_i = Σ_j n_ij − n_ii (ligne i hors diagonale) ; FP_i = Σ_j n_ji − n_ii
(colonne i hors diagonale) ; VN_i = N − VP_i − FP_i − FN_i.

- Accuracy = (VP + VN) / (VP + VN + FP + FN) = Σ_i n_ii / N (trace sur total)
- Précision_i = VP_i / (VP_i + FP_i)
- Rappel_i = VP_i / (VP_i + FN_i)
- F1_i = 2 × (Précision_i × Rappel_i) / (Précision_i + Rappel_i)
- Les moyennes **macro** sont les moyennes arithmétiques des trois valeurs par classe.

**Adaptation multiclasse.** En multiclasse, chaque classe est traitée comme un problème binaire
« cette classe contre toutes les autres » ; l'accuracy se calcule globalement (diagonale), tandis
que précision, rappel et F1 se calculent par classe puis se moyennent (macro). Ce choix convient à
des classes équilibrées comme ici ; la moyenne « weighted » est citée dans le notebook pour
comparaison mais la macro est la métrique principale (exigée par le protocole).

**Convention pour un dénominateur nul.** Si VP_i + FP_i = 0 (classe jamais prédite) ou
VP_i + FN_i = 0 (classe jamais présente), la métrique correspondante est **posée égale 0** — même
convention que scikit-learn avec `zero_division=0`. Cette convention a été implémentée dans une
fonction `safe_div` et **démontrée** sur un cas factice (matrice d'un modèle ne prédisant jamais la
classe 2 : précision de la classe 2 = 0/0 → 0, identique à scikit-learn).

**Calculs manuels détaillés (effectifs réels du Tableau 14).**

*Classe 0 :* VP = 277 ; FP = 3 (colonne 0 : 277+0+3) ; FN = 3 (ligne 0 : 3 prédits en 2) ; VN = 577.
- Précision = 277/(277+3) = 277/280 = **0,989286**
- Rappel = 277/(277+3) = 277/280 = **0,989286**
- F1 = 2×(0,989286×0,989286)/(0,989286+0,989286) = **0,989286**

*Classe 1 :* VP = 278 ; FP = 3 (colonne 1 : 0+278+3) ; FN = 2 ; VN = 577.
- Précision = 278/281 = **0,989324**
- Rappel = 278/280 = **0,992857**
- F1 = 2×(0,989324×0,992857)/(0,989324+0,992857) = **0,991087**

*Classe 2 :* VP = 294 ; FP = 5 (3+2) ; FN = 6 (3+3) ; VN = 555.
- Précision = 294/299 = **0,983278**
- Rappel = 294/300 = **0,980000**
- F1 = 2×(0,983278×0,98)/(0,983278+0,98) = **0,981636**

**Nombre d'observations correctement classées** = 277 + 278 + 294 = **849** sur 860, d'où
**Accuracy = 849/860 = 0,987209**.

**Moyennes macro** :
- Précision macro = (0,989286 + 0,989324 + 0,983278)/3 = **0,987296**
- Rappel macro = (0,989286 + 0,992857 + 0,980000)/3 = **0,987381**
- F1 macro = (0,989286 + 0,991087 + 0,981636)/3 = **0,987336**

**Tableau 15 — Calculs manuels par classe** (recopiés des sorties du notebook).

| Classe | VP | FP | FN | VN | Précision | Rappel | F1 |
|---|---|---|---|---|---|---|---|
| 0 | 277 | 3 | 3 | 577 | 0,989286 | 0,989286 | 0,989286 |
| 1 | 278 | 3 | 2 | 577 | 0,989324 | 0,992857 | 0,991087 |
| 2 | 294 | 5 | 6 | 555 | 0,983278 | 0,980000 | 0,981636 |

**Tableau 16 — Comparaison calcul manuel / scikit-learn** (`results/verification_manuelle_globale.csv`).

| Métrique | Calcul manuel | scikit-learn | Écart |
|---|---|---|---|
| Accuracy | 0,987209 | 0,987209 | 0,000000 |
| Précision macro | 0,987296 | 0,987296 | 0,000000 |
| Rappel macro | 0,987381 | 0,987381 | 0,000000 |
| F1 macro | 0,987336 | 0,987336 | 0,000000 |

**Comparaison.** Les quatre métriques recalculées à la main coïncident **exactement** avec les
sorties de `scikit-learn` (écart < 10⁻⁹ ; l'assertion correspondante est exécutée dans le notebook).
Note pédagogique : le F1 macro (moyenne des F1 par classe, 0,987336) diffère très légèrement du F1
calculé à partir des précisions/rappels macro (0,987338) ; scikit-learn retient la première
convention, que nous suivons. **Conclusion partielle** : les métriques rapportées dans ce rapport
sont vérifiables de bout en bout, de la matrice brute aux moyennes macro.

---

## 12. Explicabilité et importance des variables

**Méthodes.** Deux mesures complémentaires sur le modèle final (Random Forest) : (i)
`feature_importances_` — importance d'impureté (réduction moyenne de Gini) sur les 100 arbres ;
(ii) **importance de permutation** calculée sur le jeu de test (30 répétitions ; baisse de F1 macro
quand une variable est brouillée) ; (iii) la stabilité de cette dernière entre les 5 folds
(figure 15). L'arbre de décision individuel de la baseline (profondeur imposée 5) est visualisé en
figure 10.

**Tableau 17 — Importances du modèle final (extrait ; fichier complet : `results/feature_importances_rf.csv`).**

| Variable | Impureté (Gini) | Permutation sur test (baisse de F1 macro) |
|---|---|---|
| H2S | **0,185** | 0,299 |
| BOD (DBO) | 0,142 | **0,341** |
| DO (Oxygène dissous) | 0,134 | 0,332 |
| Turbidity (Turbidité) | 0,125 | 0,337 |
| Nitrite | 0,107 | 0,178 |
| Ammonia (Ammoniac) | 0,087 | 0,311 |
| 8 autres variables | 0,009 à 0,059 | −0,001 à 0,067 |

**Lecture.** Les deux mesures désignent **les mêmes six variables dominantes** — H2S, DBO, oxygène
dissous, turbidité, nitrite, ammoniac — dans un ordre différent : l'impureté place H2S en tête, la
permutation place la DBO en tête (une permutation coûte 0,30 à 0,34 point de F1 macro à chacune des
cinq premières). Les huit autres variables ont une permutation quasi nulle alors que les retirer
**dégrade** le modèle (V4) : leur contribution est collective et redondante — un résultat
caractéristique de la structure par plages générées. Le classement des variables dominantes est
**stable dans les 5 folds** (figure 15). L'arbre de décision (figure 10) est cohérent : ses
premières divisions portent sur H2S ≤ 0,02, nitrite, DBO et oxygène dissous.

**Limites explicites des importances** : une importance mesure l'utilité prédictive **dans ce modèle
et ce jeu**, jamais une causalité ni une norme métier ; l'importance d'impureté surestime les
variables à forte cardinalité et répartit le crédit entre variables corrélées ; la permutation
évalue chaque variable marginalement. Aucune importance n'est ici présentée comme un effet
biologique — surtout sur un jeu synthétique dont la cible fut construite par seuils.

---

## 13. Partie I.7 — Interprétation, limites et recommandations

### Question 20. *Quel modèle recommandez-vous au regard des métriques et des erreurs qui comptent pour votre usage ? Discutez des limites observées, par exemple le manque de données, la proximité de certaines classes, le surapprentissage ou l'absence de variables utiles.*

**Modèle recommandé : la Random Forest baseline à 100 arbres** (`n_estimators=100`,
`random_state=42`), sans standardisation. La recommandation ne repose pas sur le score seul mais
sur un faisceau de critères :

1. **Performance** : F1 macro test 0,9873, accuracy 0,9872 ; CV 0,9922 ± 0,0052 ; CV imbriquée
   0,9928 ± 0,0044 — le meilleur ou quasi-meilleur sur toutes les métriques.
2. **Erreurs qui comptent pour l'usage** : rappel **homogène** par classe (0,989 / 0,993 / 0,980) ;
   si la classe 2 est la « mauvaise » qualité [1], le modèle ne sacrifie pas la classe à risque —
   critère décisif pour un service d'alerte (6 fausses alertes manquées sur 300, contre 41 % pour
   le KNN).
3. **Stabilité et robustesse** : écart-type de CV le plus faible des cinq modèles (0,005) ;
   intervalles bootstrap disjoints du second modèle (arbre) ; supériorité sur l'arbre confirmée par
   McNemar (p = 4,7 × 10⁻¹²) ; recalibration excellente (100 % d'exactitude sur les prédictions à
   confiance ≥ 0,99, utiles pour filtrer les alertes).
4. **Complexité et interprétabilité** : deux hyperparamètres actifs, entraînement en 0,9 s,
   importances directement disponibles ; l'alternative mieux placée en CV (HistGradBoosting,
   0,9960) n'apporte **aucun gain statistiquement significatif** (Wilcoxon apparié p = 0,0625) et
   coûte l'interprétabilité et la conformité au cahier — elle est écartée en connaissance de cause.
5. **Conformité** : le modèle retenu est exactement la baseline imposée par le cahier pédagogique ;
   aucune optimisation n'a été substituée aux résultats officiels.

**Limites observées (discutées sans complaisance).**
- **Origine synthétique du jeu** : la source décrit un jeu généré par plages seuils [1]. Les
  excellentes métriques mesurent la reconstruction de la règle de génération ; elles ne préjugent
  **en rien** d'une performance sur des mesures réelles.
- **Plafond irréductible** : 11 erreurs subsistent sur le test (recouvrements de plages entre
  classes 2 et 0/1) ; aucun des 24 pipelines testés ne dépasse 0,996 en CV : la limite est dans les
  données, pas dans les modèles.
- **Proximité des classes 2 et 0/1** : la classe 2 partage des plages avec les deux autres sur la
  plupart des variables ; seules les six variables fortes la séparent, et uniquement dans les
  zones où leurs plages diffèrent.
- **Sensibilité métrologique** : avec 2 % de bruit relatif, le F1 macro tombe à 0,934 ; à 5 %,
  0,826 (**Tableau 18**). Les frontières fines (H2S ≈ 0,02 mg/L) exigent des capteurs précis et
  calibrés — c'est la limite opérationnelle n° 1.
- **Absence de contexte** : ni saison, ni espèce, ni site, ni protocole de mesure ne figurent dans
  le fichier ; des variables classiques de surveillance (nitrates, salinité, chlorophylle, position
  temporelle) sont absentes, et rien ne permet d'étudier la dérive temporelle des capteurs.
- **Valeurs physiquement impossibles** (16 pH > 14 ; 100 températures > 45 °C) : artefacts de
  génération documentés, conservés dans la baseline par principe de non-suppression, et dont
  l'élimination s'est révélée quasi neutre (V2).
- **Surapprentissage** : le score d'entraînement parfait du RF est un artefact d'agrégation
  (variance), pas un défaut pathologique — la CV imbriquée l'établit ; l'arbre à profondeur imposée
  est en revanche légèrement sous-ajusté (0,92 ; l'optimisation montre 0,99 possible).

**Tableau 18 — Robustesse du modèle final à un bruit gaussien sur les mesures** (`results/robustesse_bruit.csv`).

| Bruit relatif (× écart-type) | 0 % | 1 % | 2 % | 5 % | 10 % |
|---|---|---|---|---|---|
| F1 macro sur test | 0,9873 | 0,9667 | 0,9338 | 0,8255 | 0,6660 |

**Tableau 19 — Les 11 erreurs du modèle final** (extrait ; fichier complet :
`results/erreurs_modele_final.csv`).

| Classe réelle | Classe prédite | Confiance du modèle |
|---|---|---|
| 2 | 1 | 0,73 |
| 0 | 2 | 0,57 |
| 2 | 0 | 0,70 |
| 2 | 1 | 0,67 |
| 0 | 2 | 0,54 |
| 2 | 0 | 0,51 |
| 2 | 0 | 0,52 |
| 1 | 2 | 0,57 |
| 0 | 2 | 0,51 |
| 2 | 1 | 0,83 |
| 1 | 2 | 0,77 |

Aucune erreur n'atteint la barre de confiance 0,99 : un filtre d'abstention à ce seuil serait, sur
ce jeu, compatible avec « zéro fausse alerte automatique » — au prix de soumettre 38,6 % des
prédictions à une vérification humaine.

### Question 21. *Le modèle retenu pourrait-il être intégré à un service de votre startup ? Précisez le rôle qu'il jouerait et les conditions nécessaires à son utilisation.*

**Rôle dans le service AquaSentinel.** Le modèle serait le **moteur de classification** d'une
chaîne de surveillance : capteurs mesurant les 14 paramètres → acquisition périodique →
prétraitement (validations de plages, standardisation avec les μ/σ appris à l'entraînement) →
modèle (API de prédiction) → tableau de bord (tendance, classe prédite, confiance) → alertes
(notification si classe 2 **et** confiance ≥ 0,99). Son rôle est de **prioriser l'attention de
l'exploitant** — détecter précocement un basculement vers la « mauvaise » qualité (classe 2
documentée [1]) et déclencher les vérifications et actions correctives (aération, réduction
d'alimentation, renouvellement d'eau) — en complément des alarmes de seuil simples, que l'arbre
de décision lisible (figure 10) permet aussi d'expliquer en formation. La calibration mesurée
(confiance ≥ 0,99 ⇒ zéro erreur observée sur le test) fonde le mécanisme d'alerte « haute
priorité » et la voie de repli « vérification humaine ».

**Conditions nécessaires à son utilisation — sans lesquelles l'intégration serait indue :**

1. **Validation sur données terrain** multi-sites et multi-saisons : le modèle actuel est entraîné
   sur un jeu **synthétique** ; l'affirmer prêt pour la production serait malhonnête. Le protocole
   complet de ce rapport (pipelines, CV, tests) est conçu pour être rejoué tel quel sur des données
   réelles étiquetées.
2. **Qualité métrologique** : la robustesse mesurée impose des capteurs calibrés périodiquement,
   avec un bruit relatif visé ≤ 1-2 % sur les variables fortes, et une surveillance de dérive des
   distributions d'entrée (détection de « data drift »).
3. **Surveillance continue des performances** : suivi des taux d'alerte, échantillonnage périodique
   de prédictions vérifiées par un humain, indicateurs de recalage.
4. **Réentraînement planifié** sur données réelles étiquetées, avec validation bloquée dans le
   temps (le modèle actuel servant d'amorce).
5. **Traçabilité** : chaque prédiction archivée avec la version du modèle, les mesures d'entrée, la
   confiance, et la décision humaine associée.
6. **Supervision humaine** : le modèle priorise, l'exploitant décide ; aucune action létale (vidange,
   arrêt d'alimentation) ne doit être déléguée au seul modèle.
7. **Transparence métier** : expliciter aux utilisateurs que les classes proviennent d'un étiquetage
   par seuils [1], que les seuils métier réels dépendent de l'espèce et du site, et que les
   correspondances documentées (0/1/2) doivent être re-validées sur le terrain.

**Ce que le modèle n'est pas** : un instrument de décision autonome, un certifieur de qualité
d'eau, ou un substitut aux normes de biosécurité. **Ce qu'il apporte dès aujourd'hui** : une
preuve de concept méthodologiquement défendable du moteur de classification, un protocole
d'évaluation et de sélection rigoureux et reproductible, et une quantification honnête des limites
métrologiques à lever avant tout pilote réel.

---

## 14. Conclusion générale

La Partie I — Classification du projet Smart Startup Aquatech a été menée de bout en bout :
audit du fichier attribué (dont le défaut de format Excel — 15 colonnes fusionnées en une colonne
textuelle — a été diagnostiqué, corrigé et validé cellule par cellule), analyse exploratoire
démontrant un signal à deux composantes (décalage de localisation sur six variables « fortes »,
contraste de dispersion sur les huit autres, cohérent avec la génération documentée par plages),
préparation sans fuite de données, entraînement réel des cinq modèles imposés, diagnostic complet
de généralisation, recherche expérimentale V0–V7 de 24 pipelines, vérification mathématique
manuelle exacte des métriques, explicabilité et analyse critique.

**Résultats saillants** : le modèle recommandé est la **Random Forest baseline (100 arbres)** —
accuracy 0,9872, F1 macro 0,9873 sur le test, rappel homogène sur les trois classes, CV 0,9922 ±
0,0052, CV imbriquée 0,9928 ± 0,0044, calibration exploitable en production (confiance ≥ 0,99 ⇒
100 % d'exactitude observée). Les alternatives plus complexes n'apportent aucun gain
statistiquement significatif (p = 0,0625) et ont été documentées puis écartées — décision
argumentée, conforme à l'exigence de ne pas poursuivre le score maximal. Les six variables les
plus influentes sont H2S, DBO, oxygène dissous, turbidité, nitrite et ammoniac.

**Ce que ce travail ne prétend pas** : le jeu est synthétique et la cible construite par seuils ;
aucune performance terrain n'est démontrée ; la robustesse au bruit impose une métrologie de
qualité ; l'absence de saison, d'espèce et de localisation borne l'interprétation biologique.
Ces limites, quantifiées et documentées, tracent la feuille de route du service AquaSentinel :
validation terrain, calibration, surveillance, réentraînement, traçabilité et supervision humaine.
Le livrable est donc double : un moteur de classification de preuve de concept, et un protocole
expérimental reproductible prêt à être rejoué sur les données réelles à venir.
