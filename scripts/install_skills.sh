#!/bin/bash
# Installation curatoriale des skills Data Science audités (tous MIT, vérifiés existants).
# Provenance documentée dans PROVENANCE.md de chaque skill.
set -e
SKILLS=/home/z/my-project/skills
REPOS=/tmp/skills_repos
mkdir -p "$SKILLS"

install() {
  local src="$1" dst="$2" origin="$3"
  rm -rf "$dst"
  mkdir -p "$dst"
  cp -r "$src/." "$dst/"
  cat > "$dst/PROVENANCE.md" <<EOF
# Provenance
- Dépôt d'origine : $origin
- Licence : MIT (vérifiée dans le dépôt cloné le $(date +%Y-%m-%d))
- Installé tel quel (sans modification du contenu officiel) pour le projet Smart Startup Aquatech.
- Ce skill est une ressource méthodologique ; il ne remplace ni les cahiers des charges du projet,
  ni l'exécution réelle du code, ni la validation des résultats.
EOF
  echo "installé: $dst"
}

# --- itallstartedwithaidea/agent-skills (scientific-research) ---
install "$REPOS/repo_itall/skills/scientific-research/machine-learning" \
        "$SKILLS/ds-machine-learning" \
        "https://github.com/itallstartedwithaidea/agent-skills (skills/scientific-research/machine-learning)"
install "$REPOS/repo_itall/skills/scientific-research/data-analysis" \
        "$SKILLS/ds-data-analysis" \
        "https://github.com/itallstartedwithaidea/agent-skills (skills/scientific-research/data-analysis)"
install "$REPOS/repo_itall/skills/scientific-research/scientific-writing" \
        "$SKILLS/ds-scientific-writing" \
        "https://github.com/itallstartedwithaidea/agent-skills (skills/scientific-research/scientific-writing)"
install "$REPOS/repo_itall/skills/scientific-research/research-methodology" \
        "$SKILLS/ds-research-methodology" \
        "https://github.com/itallstartedwithaidea/agent-skills (skills/scientific-research/research-methodology)"

# --- magnus919/agent-skills ---
install "$REPOS/repo_magnus/data-scientist" \
        "$SKILLS/ds-data-scientist" \
        "https://github.com/magnus919/agent-skills (data-scientist)"

# --- eduardocornelsen/data-skills : playbooks auto-contenus (SKILL.md + playbook référencé) ---
declare -A PB=( [eda]=02_EDA.md [hypothesis-testing]=04_HYPOTHESIS_TESTING.md
                [feature-engineering]=05_FEATURE_ENGINEERING.md
                [model-training]=06_MODEL_TRAINING.md [model-evaluation]=07_MODEL_EVALUATION.md )
for name in "${!PB[@]}"; do
  doc="${PB[$name]}"
  src="$REPOS/repo_data/.claude/skills/playbooks/$name"
  dst="$SKILLS/ds-playbook-$name"
  rm -rf "$dst"; mkdir -p "$dst"
  cp "$src/SKILL.md" "$dst/" 2>/dev/null || true
  cp "$REPOS/repo_data/playbooks/$doc" "$dst/playbook.md" 2>/dev/null || echo "  (doc playbook $doc absent, SKILL.md seul)"
  cat > "$dst/PROVENANCE.md" <<EOF
# Provenance
- Dépôt d'origine : https://github.com/eduardocornelsen/data-skills (.claude/skills/playbooks/$name)
- Fichier métier copié : playbooks/$doc -> playbook.md
- Licence : MIT (vérifiée)
- Installé pour le projet Smart Startup Aquatech ; ressource méthodologique uniquement.
EOF
  echo "installé: $dst"
done

echo "--- Vérification ---"
ls -d "$SKILLS"/ds-* 
for d in "$SKILLS"/ds-*; do
  test -f "$d/SKILL.md" && echo "OK  $d" || echo "MANQUE SKILL.md: $d"
done
