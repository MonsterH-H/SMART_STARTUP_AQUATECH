# Registre de revue multi-agents — Rapport final AquaSentinel (Groupe 5)

Date : 28 décembre 2026. Cible : `rapport_final_aquatech.md` → `.docx` → `.pdf`
(28 pages, régénérés après corrections). Méthode : six relectures indépendantes
(scientifique/pédagogique, data science, enseignant-chercheur évaluateur,
écriture scientifique, éditorial/template, audit indépendant de fin de chaîne),
registres fusionnés puis classés par sévérité, corrections appliquées et
vérifiées sur le PDF final (pagination réelle du sommaire, 59 tests CI,
scanner FR, contrôle visuel des pages clés).

## Synthèse par agent

| Agent | Angle | Verdict |
|---|---|---|
| 1 — Sciences / pédagogie | correcteur méthodologique | ACCEPTÉ SOUS RÉSERVE (4 majeurs) |
| 2 — Data science | cohérence numérique et ML | ACCEPTÉ SOUS RÉSERVE (1 majeur) |
| 3 — Enseignant-chercheur | conformité jury, note | ACCEPTÉ SOUS RÉSERVE — 17,5/20 |
| 4 — Écriture scientifique | français, voix « nous » | ACCEPTÉ SOUS RÉSERVE (12 incidents) |
| 5 — Éditorial / template | structure, listes, PDF | ACCEPTÉ SOUS RÉSERVE (2 critiques) |
| 6 — Audit indépendant | traçabilité MD↔DOCX↔PDF | LIVRABLE SOUS RÉSERVE de 3 correctifs |

## Registre fusionné et résolutions

| # | Sév. | Problème (fusion des agents) | Résolution appliquée | Statut |
|---|---|---|---|---|
| 1 | CRITIQUE | Sommaire : pagination périmée (Introduction « 11 », Annexes « 93 »), entrée « Remerciements » dupliquée, note interne « Nota » imprimée | Boucle de pagination réelle (`toc_reel.py`) : pages extraites du PDF puis réinjectées (35 entrées, chiffres arabes et romains vérifiés) ; doublon supprimé (`fix_toc_para.py`) ; « Nota » retiré du générateur | Corrigé |
| 2 | CRITIQUE | Couverture : startup et groupe absents ; tableau des 6 membres vide | « Startup présentée — « AquaSentinel » · Groupe n° 5 » ajouté en couverture ; les noms des membres restent à saisir par le groupe (consigne du commanditaire) | Corrigé (noms : à compléter) |
| 3 | MAJEUR | I.5 + Annexe B : lecture des erreurs contredisait la matrice (« classes voisines » alors que 6/11 erreurs sont 0↔2, extrêmes) | Flux exacts rétablis (3×0→2, 3×2→0, 3×2→1, 2×1→2, aucune 0↔1) et liés à la règle d'abstention ; Annexe B corrigée | Corrigé |
| 4 | MAJEUR | III.1 : « huit variables … et surface » faux (7 variables, « surface » inexistante ; colonnes Station/Date niées) | Sept variables réelles listées (nitrates, pH, ammoniac, température, DO, turbidité, manganèse) ; Station/Date écartées des distances, conservées pour l'interprétation | Corrigé |
| 5 | MAJEUR | IV : incohérence capteurs (5) vs entrées du modèle (14) non traitée | Paragraphe liminaire ajouté : 9 variables issues d'analyses labo périodiques + mode dégradé sur les 5 variables capteurs ; figurée sur le schéma d'architecture | Corrigé |
| 6 | MAJEUR | II.3 + Conclusion : « 493,80 TL/kg » présenté comme prix au kilo alors que c'est la valeur marginale du gramme | Reformulé : « par kilogramme supplémentaire, toutes autres caractéristiques inchangées », distinct du prix moyen observé (≈ 864 TL/kg, recalculé depuis le jeu : 863,89) | Corrigé |
| 7 | MAJEUR | IV.1 : seuil de 99 % jamais mesuré (taux d'abstention inconnu, confiance non calibrée) | Mesure rejouée sur le jeu de test : couverture 61,4 % (528/860), F1 macro des prédictions couvertes 100 %, les 11 erreurs toutes ≤ 0,83 de confiance ; artifact `results/classification/seuil_confiance_99.json` ; nature de la confiance (votes, granularité 0,01, calibration isotonique à l'étude) documentée | Corrigé |
| 8 | MAJEUR | Emphase Markdown multi-lignes rendue littéralement (~42 astérisques dans le PDF) | Jointeur de paragraphes dans le générateur ; zéro astérisque résiduel vérifié dans le PDF final | Corrigé |
| 9 | MAJEUR | Espaces insécables absentes ( %, : ; milliers) | Typographie française appliquée à toutes les runs (corps, légendes, tableaux, couverture) | Corrigé |
| 10 | MAJEUR | Titre parasite « I. Classification (suite) » (corps + sommaire) ; parties I–IV absentes du sommaire | Titre supprimé du MD ; bannières de partie converties en titres réels → le sommaire liste les quatre parties | Corrigé |
| 11 | MAJEUR | Tableaux du corps sans intitulé (juste « Tableau N ») et tableaux 1–11 jamais appelés par numéro | Légendes complètes (titre repris de la Liste des tableaux) + phrase d'appel explicite ajoutée pour chaque tableau 1–11 | Corrigé |
| 12 | MAJEUR | Français : « si bien que nous ayons retenu », « s'élisent de concert », « les nuages … s'alignent », réponse orpheline « Oui : », « Part ( %) », anglicismes (accuracy, baseline, single-instance), KNN « poisson d'eau », ton consultant des nouveaux passages IV | Toutes les occurrences corrigées ; MAPE défini à première occurrence (10,66 %) ; « accuracy » remplacé par « taux de bonnes prédictions » sauf terme technique défini ; nouveau passage IV.2 réécrit sobrement | Corrigé |
| 13 | MINEUR | CV : jeu d'application non précisé ; comparaison hétérogène accuracy/F1 dans le résumé et la conclusion ; Wilcoxon sans p-value ; résidus « sans structure » ; pH 5,5 du groupe sains sans réserve ; en-tête « d(A→C₁) » | Précisions ajoutées : CV sur le seul entraînement, p = 0,0625 (test peu puissant à 5 plis), hétéroscédasticité nommée, réserve pH synthétique, en-tête corrigé ; résumé et conclusion harmonisés (F1 test 98,73 % vs F1 CV 99,22 %) | Corrigé |
| 14 | MINEUR | Scalabilité, réseau rural, sécurité et chiffrage financier jugés minces (jury) | Ordre de grandeur capacitif ajouté (50 bassins ≈ <1 req/s vs inférence ~10 ms), mémoire tampon store-and-forward sur la passerelle, périmètre du chiffrage explicité (pilote terrain requis, aucun prix inventé) ; ligne « sécurité » couverte par les services transverses du schéma et l'éthique IV.1 | Corrigé / assumé |
| 15 | MINEUR | Marché non sourcé ; renumérotation I.6/I.7 du template ; matrices complètes absentes de l'annexe B | Assumés : positioning qualitatif d'étudiants sans source inventée ; numérotation héritée du cahier de questions ; matrices référencées par chemin vérifiable plutôt que recopiées (place) | Assumé (documenté) |

## Preuves de non-régression

- `pytest` : 59/59 tests verts.
- Scanner FR : 0 tic « hard » ; 3 triades acceptées (intitulés du cahier).
- PDF : 28 pages (cap 25–30), sommaire avec pagination exacte (35 entrées),
  11 figures et 12 tableaux numérotés, légendés, appelés et commentés ;
  chiffres clés identiques sur toute la chaîne MD → DOCX → PDF ;
  zéro placeholder, zéro astérisque Markdown, zéro mojibake.
- Contrôle visuel (7 pages clés : couverture, sommaire ×2, figures 10–11,
  tableau 12, dernière page) : PASS sur les 7.
