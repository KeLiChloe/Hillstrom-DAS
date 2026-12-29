#!/usr/bin/env bash
# Run in tmux with: bash scripts/auto_git_push.sh
# Use --dry-run to list pending changes without staging, committing or pushing.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
INTERVAL=18000
EXPIRES="${EXPIRES:-2027-02-01}"

if [[ ${1:-} == --dry-run ]]; then
    git status --short --untracked-files=all -- .
    exit
fi

exec 9>"$(git rev-parse --git-path auto-push-results.lock)"
flock -n 9 || { echo 'Repository autopush is already running.' >&2; exit 1; }

push_repository() {
    local changes
    if [[ $(git symbolic-ref --short HEAD) != main ]]; then
        echo 'Switch back to main for repository autopush to continue.' >&2
        return 1
    fi

    changes=$(git status --porcelain -- .) || return
    if [[ -n $changes ]]; then
        git add -A -- . || return
        if ! git diff --cached --quiet -- .; then
            git commit --only -m "auto: checkpoint repository" -- . || return
        fi
    fi

    git fetch --quiet origin main || return
    if [[ $(git rev-parse HEAD) == "$(git rev-parse origin/main)" ]]; then
        echo 'main is up to date with origin/main.'
        return
    fi
    if ! git merge-base --is-ancestor origin/main HEAD; then
        echo 'main is behind or has diverged from origin/main.' >&2
        return 1
    fi
    git push origin main
}

while [[ $(date +%F) < $EXPIRES || $(date +%F) == "$EXPIRES" ]]; do
    printf '[%s] Checking repository %s\n' "$(date '+%F %T')" "$PWD"
    push_repository || echo 'Autopush will retry at the next check.' >&2
    sleep "$INTERVAL"
done
