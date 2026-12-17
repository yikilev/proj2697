#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

export GIT_TERMINAL_PROMPT=0
timeout 45s git fetch --quiet --atomic --no-tags origin \
    refs/heads/main:refs/remotes/origin/main \
    refs/heads/production:refs/remotes/origin/production

target=$(git rev-parse origin/production)
if [[ "$target" != "$(git rev-parse origin/main)" ]]; then
    echo "Ожидается публикация текущего main."
    exit 0
fi

marker=$(git rev-parse --git-path deployed-commit)
if [[ -f "$marker" && "$(<"$marker")" == "$target" ]]; then
    exit 0
fi

if [[ $(git branch --show-current) != main || -n $(git status --porcelain) ]]; then
    echo "Для деплоя нужна чистая рабочая копия main." >&2
    exit 1
fi
git merge --ff-only "$target"
if [[ $(git rev-parse HEAD) != "$target" ]]; then
    echo "Локальная ветка опережает проверенный коммит." >&2
    exit 1
fi

bash scripts/deploy.sh
printf '%s\n' "$target" > "$marker"
echo "Установлен коммит $target"
