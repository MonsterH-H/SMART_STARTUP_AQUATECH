#!/usr/bin/env python3
"""Scanner FR des tics de rédaction assistée — adaptation française des skills
humanize-writing (n-eriksson) et humanizer (blader), both MIT.

D'après la règle 2 de humanize-writing : le révélateur est la DENSITÉ,
pas l'occurrence isolée. Le rapport signale chaque occurrence avec sévérité
(hard = à corriger ; soft = jugement selon le registre).

Catégories (calquées sur les 9 tells + listes de humanize-writing) :
1. remplissage d'importance (significance inflation)
2. analyse superficielle en queue de phrase (…, soulignant que…)
3. attribution vague (weasel)
4. parallélisme négatif (pas seulement X mais Y)
5. triades systématiques
6. vocabulaire passe-partout FR (delve→examiner, etc.)
7. connecteurs par défaut à varier
8. fuites de registre assistant
9. tics de détecteur FR listés par l'utilisateur
"""
import re
import sys
import json

CATEGORIES = {
    "importance": {
        "severite": "soft",
        "motifs": [
            r"il convient de souligner",
            r"il convient de noter",
            r"force est de constater",
            r"il est important de souligner",
            r"il est essentiel de souligner",
            r"soulignons que",
            r"à noter que",  # OK en note, surfait dans le corps
            r"ne saurait être sous-estimé",
            r"joue un rôle (?:crucial|capital|clé|pivot|déterminant)",
            r"revêt une importance (?:capitale|cruciale|particulière)",
            r"marque un tournant",
            r"constitue une véritable",
            r"témoigne de l'importance",
            r"reflète une tendance de fond",
            r"dans un contexte (?:où|de plus en plus)",
            r"à l'ère (?:du|de la|des)",
            r"au cœur des enjeux",
        ],
    },
    "analyse-superficielle": {
        "severite": "hard",
        "motifs": [
            r",\s*soulignant\b",
            r",\s*soulignant que\b",
            r",\s*mettant en (?:évidence|lumière)",
            r",\s*illustrant (?:parfaitement )?",
            r",\s*soulignant l'importance",
            r",\s*témoignant de",
            r",\s*reflétant (?:ainsi )?",
            r",\s*montrant (?:ainsi )?(?:que|l')",
            r",\s*démontrant (?:que|l')",
            r",\s*prouvant (?:que|l')",
            r",\s*confirmant (?:que|l')",
            r",\s*réaffirmant",
            r",\s*manifestant",
        ],
    },
    "attribution-vague": {
        "severite": "hard",
        "motifs": [
            r"les experts (?:affirment|soulignent|estiment)",
            r"il est largement (?:admis|reconnu|considéré)",
            r"il est communément admis",
            r"la plupart des (?:études|chercheurs) (?:s'accordent|estiment)",
            r"de nombreux (?:travaux|auteurs) (?:montrent|soulignent)",
            r"il est (?:généralement|souvent) (?:considéré|admis)",
            r"on peut (?:affirmer|considérer) que",  # sans source
        ],
    },
    "parallellisme-negatif": {
        "severite": "soft",
        "motifs": [
            r"pas seulement\b",
            r"non seulement\b[^.]*\bmais (?:aussi|encore|également)\b",
            r"ne s'agit pas (?:seulement )?de\b[^.]*\bmais",
            r"ce n'est pas (?:seulement )?\b X\b, c'est",
            r"plus qu(?:e|') (?:une? )?(?:simple|simplement)\b",
            r"au-delà de (?:la|du|des) (?:simple|simplement)",
        ],
    },
    "triades": {
        "severite": "soft",
        "motifs": [
            r"\b\w+, \w+ et \w+\b(?: (?:des|les|de))? [a-zéè]+s",  # X, Y et Z (structurels répétés)
        ],
    },
    "vocabulaire-passe-partout": {
        "severite": "soft",
        "motifs": [
            r"\bpermet de mettre en évidence\b",
            r"\bpermettent de mettre en évidence\b",
            r"\bmise en évidence d'une (?:tendance|relation)",
            r"\bplonger (?:au cœur|dans) \b",  # delve
            r"\bvéritable (?:levier|atout|pierre angulaire)\b",
            r"\bpierre angulaire\b",
            r"\bpanel (?:diversifié|riche|large)\b",
            r"\briche (?:panel|écosystème|potentiel)\b",
            r"\bvaste (?:éventail|panorama|gamme)\b",
            r"\béventail (?:complet|riche|vaste)\b",
            r"\bmoment (?:pivot|charnière)\b",
            r"\bsans précédent\b",
            r"\bdans le monde d'aujourd'hui\b",
            r"\bà l'intersection de\b",
            r"\bde manière (?:transparente|fluide|naturelle)\b",
            r"\bfaçon (?:fluide|naturelle|organique)\b",
            r"\bs'inscrit dans\b[^.]{0,50}\bdynamique\b",
            r"\bs'inscrit dans (?:la|une) (?:continuité|logique|démarche)\b",
            r"\bvéritable (?:plus-value|valeur ajoutée)\b",
        ],
    },
    "connecteurs-defaut": {
        "severite": "soft",
        "motifs": [
            r"^(?:En outre|De plus|De surcroît|Par ailleurs|En effet|Ainsi,|Ainsi ,|Par conséquent|En conséquence|En somme|En résumé|En conclusion|De manière générale|Globalement,|En définitive|Ultimement,)\b",
        ],
    },
    "registre-assistant": {
        "severite": "hard",
        "motifs": [
            r"\bvoilà qui\b",
            r"\bcomme nous (?:l')?avons vu\b",
            r"\bnous (?:allons|verrons) (?:maintenant |ci-dessous |d'abord )?(?:examiner|explorer|analyser)\b",
            r"\bdans cette section, nous\b",
            r"\bplongeons-nous\b",
            r"\brestons (?:concentrés|branchés)\b",
            r"\ben résumé, pour (?:résumer|conclure)\b",
            r"\bpour (?:récapituler|faire le point)\b",
            r"\bn'hésitez pas\b",
            r"\bj'espère que (?:cela|ceci)\b",
        ],
    },
    "user-banned": {
        "severite": "hard",
        "motifs": [
            r"dans un contexte où",
            r"cette approche permet de mettre en évidence",
            r"il convient de souligner",
            r"force est de constater",
        ],
    },
}


def scanner(texte, chemin=""):
    resultats = []
    for cat, cfg in CATEGORIES.items():
        for motif in cfg["motifs"]:
            for m in re.finditer(motif, texte, re.IGNORECASE | re.MULTILINE):
                debut = texte.rfind("\n", 0, m.start()) + 1
                fin = texte.find("\n", m.end())
                if fin == -1:
                    fin = len(texte)
                ligne_no = texte[:m.start()].count("\n") + 1
                ligne = texte[debut:fin].strip()
                resultats.append({
                    "categorie": cat,
                    "severite": cfg["severite"],
                    "ligne": ligne_no,
                    "motif": m.group(0)[:60],
                    "contexte": ligne[:100],
                    "fichier": chemin,
                })
    return resultats


if __name__ == "__main__":
    cible = sys.argv[1] if len(sys.argv) > 1 else None
    if cible:
        texte = open(cible, encoding="utf-8").read()
        res = scanner(texte, cible)
        hard = [r for r in res if r["severite"] == "hard"]
        soft = [r for r in res if r["severite"] == "soft"]
        print(f"{cible}")
        print(f"  hard : {len(hard)} | soft : {len(soft)}")
        for r in hard:
            print(f"  [HARD] {r['categorie']} L{r['ligne']} : « {r['motif']} » — {r['contexte'][:80]}")
        for r in soft:
            print(f"  [soft] {r['categorie']} L{r['ligne']} : « {r['motif']} »")
        sys.exit(0 if not hard else 1)
    else:
        print("usage : scanner_fr.py <fichier.md>")
