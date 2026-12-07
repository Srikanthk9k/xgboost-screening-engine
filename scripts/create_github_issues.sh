#!/usr/bin/env bash
# Create one GitHub issue per file in docs/issues/, in the repo of the current
# directory. Needs the GitHub CLI (`gh auth login`) and a pushed repo.
#
#   scripts/create_github_issues.sh            # dry run: print what would be created
#   scripts/create_github_issues.sh --apply    # create the issues
set -euo pipefail
cd "$(dirname "$0")/.."

apply=false
[[ "${1:-}" == "--apply" ]] && apply=true

for file in docs/issues/*.md; do
  title=$(sed -n 's/^title: "\(.*\)"$/\1/p' "$file")
  labels=$(sed -n 's/^labels: //p' "$file")
  body=$(awk 'BEGIN{n=0} /^---$/{n++; next} n>=2' "$file")
  if $apply; then
    # Labels must exist first; create any that are missing.
    IFS=',' read -ra parts <<< "$labels"
    for label in "${parts[@]}"; do
      gh label create "$label" --force >/dev/null 2>&1 || true
    done
    gh issue create --title "$title" --label "$labels" --body "$body"
  else
    echo "would create: $title  [$labels]"
  fi
done
