#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

project=${COMPOSE_PROJECT_NAME:-proj2697}
compose() { docker compose -p "$project" -f compose.yaml "$@"; }
postgres() { compose exec -T postgres psql -X -U proj2697 -v ON_ERROR_STOP=1 "$@"; }

if [[ -z ${POSTGRES_PASSWORD:-} ]] && ! grep -qsE '^[[:space:]]*(export +)?POSTGRES_PASSWORD[[:space:]]*=' .env; then
    volume=$(docker volume ls -q --filter "name=^${project}_postgres_data$")
    if [[ -n "$volume" ]]; then
        echo "Для существующего тома $volume укажите прежний POSTGRES_PASSWORD в .env." >&2
        exit 1
    fi
    password=$(openssl rand -hex 24)
    (umask 077; touch .env)
    chmod 600 .env
    printf '\nPOSTGRES_PASSWORD=%s\n' "$password" >> .env
    echo "В .env добавлен пароль для нового PostgreSQL. Сохраните его вместе с резервной копией БД."
fi

compose build backend
compose up -d --wait postgres
db=$(compose exec -T postgres printenv POSTGRES_DB)
# POSTGRES_DB создаётся самим образом PostgreSQL только на новом томе.
postgres -d postgres -v db="$db" <<'SQL'
SELECT format('CREATE DATABASE %I', :'db')
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = :'db') \gexec
SQL

tables=$(postgres -d "$db" -Atc "SELECT count(*) FROM pg_tables WHERE schemaname = 'public'")
if [[ "$tables" == 0 ]]; then
    echo "Загрузка каталога в $db"
    postgres -d "$db" --single-transaction -q -f - < infrastructure/vkr_dump.sql
fi
if [[ $(postgres -d "$db" -Atc "SELECT to_regclass('public.works') IS NOT NULL") != t ]] ||
   [[ $(postgres -d "$db" -Atc 'SELECT EXISTS (SELECT FROM works)') != t ]]; then
    echo "В БД $db уже есть таблицы, но нет работ. Для дампа укажите новую POSTGRES_DB в .env." >&2
    exit 1
fi

compose stop backend
compose run --rm --no-deps -T backend python -m scripts.migrate
cards=$(postgres -d "$db" -Atc 'SELECT count(*) FROM cards')
if [[ "$cards" == 0 ]]; then
    compose run --rm --no-deps -T backend python -m scripts.build_index --from-catalog bm25
else
    echo "Используется существующий индекс: $cards карточек"
fi
compose up -d --wait --wait-timeout 120 backend
compose exec -T backend python - <<'PY'
import json
from urllib.request import ProxyHandler, build_opener

client = build_opener(ProxyHandler({}))
for path in ('/health', '/stats', '/auth/me'):
    with client.open('http://127.0.0.1:8000' + path, timeout=10) as response:
        data = json.load(response)
    if path == '/auth/me':
        print('Вход через МИЭМ:', 'настроен' if data['login_available'] else 'отключён')
    else:
        print(path, data)
PY
address=$(compose port backend 8000)
echo "Поиск: http://$address/"
echo "Swagger: http://$address/docs"
