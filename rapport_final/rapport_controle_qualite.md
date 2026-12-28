# Rapport de contrôle qualité — Mission « équipe de compétences »

Projet Smart Startup Aquatech — Groupe 5 — 2026-2027. Ce document rend compte de
la passe qualité appliquée au rapport final unique : compétences mobilisées,
corrections apportées, résultats des cinq contrôles indépendants et points qui
relèvent encore d'une validation humaine.

## 1. Inventaire des compétences examinées

### Dépôts externes demandés (11/11 vérifiés)

| Dépôt | Existence | Licence | Verdict |
|---|---|---|---|
| neverbiasu/awesome-research-skills | oui | CC0 (liste) | index de 158 skills externes, aucun skill local — utilisé comme annuaire, pas installé |
| kinandigital/scientific-agent-skills | oui | MIT | fork de K-Dense ; 147 skills bioinformatique/chimie/labo — hors sujet pour un rapport aquacole FR |
| blader/humanizer | oui | MIT | **retenu et installé** (26 motifs, protection des faits, vérif post-écriture) |
| DaganGera/humanize | oui | MIT | mesurable mais baselines anglaises (Europe PMC) — non significatif pour du français : documenté, non retenu |
| n-eriksson/humanize-writing | oui | MIT | **retenu et installé** (9 causes, listes de mots, auto-vérification 11 points) |
| kchemorion/academic-manuscript-skill | oui | MIT | orienté journaux anglophones (Vancouver/Nature/Zotero) — inadapté au template UEA : écarté |
| Boom5426/Nature-Paper-Skills | oui | MIT + MITNC-1.0 | clause MITNC restrictive + workflow Nature en anglais : écarté |
| FBisca/agent-skills | oui | MIT | pipeline dev (idea→spec→build) — hors périmètre documentaire : écarté |
| KalarisLabs/research-agent-skills | oui | MIT | 250 skills recherche ; **démarche citation-verification retenue** et réimplémentée localement (vérif DOI par Crossref/DataCite) |
| eigent-ai/agent-skills | oui | Apache-2.0 | docx/pdf/pptx redondants avec les skills locaux déjà installés : écarté |
| DXBMark/pdf-pro | oui | MIT | doublon du skill `pdf` local : écarté |

### Skills locaux préexistants examinés

| Skill | Rôle tenu dans la mission |
|---|---|
| `docx` | chargé avant production (SKILL.md, routes, toc.md, common-rules.md, scène academic.md) ; fournit postcheck.py et add_toc_placeholders.py, tous deux exécutés |
| `unslop` | méthode de révision lue (core-contract) ; **scanners refusent le français** (détection EN-only vérifiée) → utilisé comme grille de lecture, pas comme détecteur |
| `copy-editing` | les sept passes (clarté → CTA) appliquées en passe éditoriale sur le rapport |
| `ds-scientific-writing` | principes IMRaD et rigueur citation appliqués (adaptés, le template UEA prévalant sur IMRaD) |
| `verification-before-completion` | checklist appliquée : chaque affirmation de ce rapport renvoie à un contrôle exécuté |

### Skills effectivement installés et vérifiés

1. **humanizer** (blader/humanizer, MIT) — cloné, SKILL.md 408 lignes lu intégralement, installé dans `skills-externes/humanizer/`. Règle clé appliquée : « What to protect » (citations, chiffres, conclusions de l'auteur intacts).
2. **humanize-writing** (n-eriksson, MIT) — cloné, SKILL.md + references/word-lists.md lus intégralement, installé dans `skills-externes/humanize-writing/`. Règle clé appliquée : « le révélateur est la densité, pas l'occurrence ».
3. **Scanner FR dédié** (`scripts/scanner_fr.py`) — construit pour cette mission : adaptation française des listes des deux skills (16 motifs d'importance, 12 queues d'analyse superficielle, 7 attributions vagues, connecteurs, registre assistant + les 4 tics que vous avez explicitement bannis). Exécution vérifiée : 0 tics majeurs, 3 triades correspondant à des titres officiels du template (protégées).

Aucun de ces outils n'appelle d'API payante ; tout fonctionne hors ligne (les
vérifications Crossref/DataCite sont des requêtes HTTP publiques ponctuelles).

## 2. Système graphique documentaire

Le template institutionnel prévaut sur toute préférence. Le système appliqué :

- **Couverture** : reproduction de la page 1 du cahier technique — mentions
  UEA / FST Tanger / module / cycle, titre « RAPPORT DE PROJET APPLIQUÉ —
  Smart Startup Aquatech », tableau des membres (6 rangées), encadrement,
  année 2026-2027.
- **Palette** : violet institutionnel #482870 (extrait du template par
  échantillonnage programmatique des 10 pages) et son pastel #E8D8E8 ;
  gris #687078 pour légendes ; noir corps. Aucune couleur ajoutée.
- **Typographie** : Segoe UI pour titres et bandeaux (police du template,
  confirmée par pdffonts), Times New Roman 11 pt pour le corps (cahier
  pédagogique §7.2), Consolas pour le code (police du template).
- **Mise en page** : A4, marges 2,5 cm, interligne 1,5 justifié, titres
  12/13/14 pt, résumé 10 pt (template p. 2), figures numérotées centrées
  avec légendes, tableaux à filets fins et en-tête grisé.
- **Structure** : couverture sans folio → liminaires i-iii (remerciements,
  résumé, sommaire à champs Word 32 entrées, listes figures/tableaux/
  abréviations) → corps 1-26 (intro, startup, 4 parties avec bandeaux
  « PARTIE N — … » pleine largeur, discussion, conclusion, références
  IEEE, annexes A-C).

## 3. Corrections substantielles apportées (traçabilité)

| # | Avant | Après | Preuve |
|---|---|---|---|
| 1 | silhouette finale « 40,41 % » (7 endroits) | 40,44 % (valeur du fichier clustering_kmeans_final.json) ; 40,41 % conservé uniquement pour la passe d'exploration | controle_scientifique.py, vérif. n° III-Q6 |
| 2 | CV régression « 71,00 % ± 2,30 » | 70,97 % ± 2,31 (regression_cv.csv) | vérif. II-Q6 |
| 3 | médiane Temp « 25,05 » | 25,04 (statistiques_descriptives.csv) | vérif. I-Q5 |
| 4 | « élevages de Tilapia » | description factuelle des colonnes du jeu (aucune colonne espèce) | audit colonnes FishPrice |
| 5 | typos : « contredit », « alimaster », « turbidé métrique » | corrigées | grep post-correction : 0 occurrence |
| 6 | titre référence [2] tronqué | titre complet + DOI 10.3390/w18121523 + 5 auteurs | Crossref |
| 7 | pas de discussion transversale | « Discussion générale » (4 §, chiffres vérifiés) | template p. 3 |
| 8 | pas de figure des résidus | Figure 7 — R4_residus.png (II, Q6) | figures/regression/ |
| 9 | sommaire descriptif sans pagination | sommaire Word à champs (updateFields), 32 entrées | add_toc_placeholders exit 0 |
| 10 | pagination continue 1-30 | romain i-iii puis arabe 1-26 | pieds du PDF |
| 11 | résumé 11 pt | 10 pt, 199 mots (≤ 250) | template p. 2 |
| 12 | « quasi exclusivement du poids » | « l'essentiel de la variance » (R² 70 % réel) | rôle A |

Aucune donnée ni résultat n'a été modifié pour améliorer le rapport : les 12
corrections alignent le texte sur les résultats déjà versionnés.

## 4. Résultats des cinq contrôles indépendants

### Contrôle scientifique (rôles A + B)

**104 vérifications chiffrées** (`controle_scientifique.py`, exit 0) : chaque
métrique, effectif, coefficient, distance et matrice du rapport recoupée avec
les CSV/JSON de `results/`. Plus **9 vérifications qualitatives** : latence
réelle mesurée (0,1 ms/pred, l'allégation prudente « une dizaine de ms » tient),
atypiques toutes dans le cluster dégradé, confusions 0↔2 marginales (3+3),
graine 42 dans les trois configs, 59 tests collectés.

### Contrôle éditorial (rôles C + D)

Scanner FR : 0 tics majeurs ; les 4 tics que vous avez interdits sont absents ;
typo « contredit » corrigée ; transitions naturelles entre parties (chaque
bandeau introduit le changement d'objectif scientifique, pas de transition
mécanique répétée) ; conclusion resserrée (sans répétition des tableaux) ;
résumé 199 mots.

### Contrôle documentaire

Sommaire à champs + updateFields ✓ ; pagination i-iii/1-26 ✓ ; 12 références
IEEE vérifiées (Mendeley via DataCite, MDPI/Breiman/Rousseeuw/Wilcoxon/ESL/
Pedregosa-JMLR/Boyd-Tucker via Crossref, MacQueen et Kruskal-Wallis cités
comme actes imprimés classiques) ✓ ; 9 figures légendées ✓ ; 12 tableaux ✓ ;
annexes A-C ✓ ; numérotation continue figures 1-9 et tableaux 1-12 ✓.

### Contrôle visuel

30 pages rendues (pdftoppm 60 dpi) : 0 page vide, 0 page clairsemée sous
0,02 d'encre, marges latérales respectées sur les 30 pages, violet
institutionnel présent sur 23 pages, 0 titre orphelin en bas de page après
correction (keepNext), 0 débordement, postcheck docx : 0 erreur.

### Contrôle de traçabilité

Chaque correction du §3 renvoie à un fichier de résultats versionné ; les
scripts de contrôle sont conservés (`scripts/controle_scientifique.py`,
`scanner_fr.py`, `postprocess_rapport.py`, générateurs v1/v2) ; la matrice de
conformité (`rapport_final/matrice_conformite.csv`) croise 70 exigences
officielles avec preuves et sections : 68 conformes, 2 pointées pour validation
humaine (voir §5).

## 5. Limites et validations humaines requises

1. **Noms des membres du groupe** : la couverture contient le tableau à 6
   rangées mais les noms et rôles ne sont pas pré-remplis — c'est à chaque
   membre de compléter (la contribution de chacun doit rester identifiable,
   cahier pédagogique §7.2).
2. **Défense orale** : le cahier (§8) exige que chaque membre puisse expliquer
   et défendre les choix, le code et les conclusions. Ce rapport et les
   notebooks sont traçables, mais la préparation orale reste humaine.
3. **Diaporama de soutenance** (gr5.pptx, cahier §7.1) : non produit — la
   mission portait sur le rapport ; il reste à le préparer (7-10 minutes).
4. **Sommaire dans Word** : les numéros de page du sommaire s'actualisent par
   « Mettre à jour les champs » (note insérée dans le document) ; la
   relecture finale dans Word/WPS par le groupe reste nécessaire.
5. **Généralisation** : aucune performance terrain n'est démontrée (jeux
   synthétique et pédagogique) ; l'avertissement scientifique du rapport doit
   être tenu dans la soutenance.
6. **MacQueen (1967) et Kruskal-Wallis (1952)** : actes imprimés classiques,
   non vérifiables en ligne librement (bot-protection sur Project Euclid) ;
   citations conservées comme références imprimées standard — à juger bon
   d'accepter lors de la relecture.

## 6. Livrables de cette mission

| Livrable | Emplacement |
|---|---|
| Rapport final Word (éditable, sommaire à champs) | rapport_final/rapport_final_aquatech.docx |
| Rapport final PDF (30 pages) | rapport_final/rapport_final_aquatech.pdf |
| Source éditable du rapport | rapport_final/rapport_final_aquatech.md |
| Matrice de conformité (70 exigences × preuves) | rapport_final/matrice_conformite.csv |
| Journal du contrôle scientifique (104 vérifs) | rapport_final/controle_scientifique.json |
| Skills externes installés + scanner FR | skills-externes/ ; scripts/scanner_fr.py |
| Scripts de contrôle rejouables | scripts/controle_scientifique.py, postprocess_rapport.py, generate_rapport_final_v2.js |
| Figures et tableaux (traçabilité) | figures/classification|regression|clustering + results/ (41 fichiers, 0 doublon) |
| Le présent rapport de contrôle qualité | rapport_final/rapport_controle_qualite.docx / .pdf |
