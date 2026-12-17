# Поиск выпускных квалификационных работ

Локальный FastAPI-бэкенд ищет карточки ВКР по описанию темы. BM25 работает
без Ollama, весов модели и GPU. По желанию подключается гибридный поиск:
BM25 + семантические векторы BGE-M3 через отдельно установленную Ollama.
Результаты — существующие карточки, а не сгенерированные ответы.

Сервер требует PostgreSQL с применёнными миграциями и может стартовать без корпуса.
`PUT /theses` загружает корпус в PostgreSQL
и сразу обновляет поиск; после перезапуска корпус восстанавливается из БД.
Тип поиска выбирается в каждом запросе: `bm25` (по умолчанию) или `hybrid`.
Пользовательская страница поиска — `/`, документация API — Swagger `/docs`.
HTML/CSS/JavaScript обслуживаются FastAPI с того же origin, без frontend-сборки и CDN.

## Сервер с каталогом ВКР (CPU, BM25)

Нужны Bash, Docker с Compose v2 и файл `infrastructure/vkr_dump.sql` на сервере.
Для нового тома без заданного `POSTGRES_PASSWORD` скрипт генерирует пароль
через OpenSSL и добавляет его в `.env` с правами 600. Сохраните этот файл.
При переходе с SQLite старый том `proj2697_corpus` сохраняется. Новый каталог
загружается из дампа, данные из SQLite автоматически не переносятся.
Если том PostgreSQL уже есть, сначала сделайте
резервную копию БД и сохраните прежний `POSTGRES_PASSWORD` в серверном `.env`.

**Если сейчас в индексе 657 работ и каталог пуст**, добавьте в `.env`
`POSTGRES_DB=vkr_catalog`. Старая БД `proj2697` останется в том же томе.
Если каталог с личными данными уже загружен, укажите имя именно этой БД.
Compose подключается к своему PostgreSQL по имени `POSTGRES_DB` (по умолчанию
`proj2697`), переменная `DATABASE_URL` на хосте используется для запуска через Python.

Из корня проекта на сервере:

```bash
bash scripts/deploy.sh
```

Скрипт собирает образ, запускает PostgreSQL, создаёт БД при необходимости,
загружает дамп одной транзакцией только в пустую схему `public`, применяет миграции
и строит BM25 при отсутствии карточек. Если в БД уже есть таблицы, но нет работ
в каталоге, скрипт останавливается без импорта. Для штатного обновления:

```bash
git pull --ff-only && bash scripts/deploy.sh
```

На время миграций API останавливается. Повторный запуск сохраняет индекс,
избранное и запросы. Не удаляйте том `proj2697_postgres_data`. После запуска
скрипт проверяет `/health`, `/stats`, `/auth/me` и печатает адреса поиска и Swagger.
Для исходного дампа ожидаются 658 работ и 117 преподавателей.

По умолчанию API доступен на хосте по адресу `127.0.0.1:8000`, PostgreSQL на
`127.0.0.1:55432`. Порты меняются через `API_PORT` и `POSTGRES_PORT` в `.env`.
Для прямого доступа по IP добавьте `API_BIND_IP=0.0.0.0` в серверный `.env`.
Это публикует API и Swagger на всех IPv4-интерфейсах. PostgreSQL остаётся локальной.
Чтобы применить настройку к работающему проекту, выполните:

```bash
docker compose -p proj2697 -f compose.yaml up -d --no-deps --force-recreate backend
docker compose -p proj2697 -f compose.yaml port backend 8000
```

Для входа через МИЭМ используйте HTTPS reverse proxy и оставьте API на
`127.0.0.1`, если прокси работает на том же хосте. Compose запускает BM25
без Ollama и GPU. Для личных списков заполните настройки МИЭМ ниже и повторите
`bash scripts/deploy.sh`.

## Автоматическое обновление с GitHub

После push в `main` GitHub Actions запускает тесты на Ubuntu с Python 3.12
и при успехе обновляет ветку `production`. Для pull request выполняются только
тесты. Не отправляйте коммиты в `production` вручную. Ограничьте запись в обе
ветки доверенными участниками, поскольку код деплоя получает доступ к Docker.

Для первой установки на Ubuntu с Git, Docker и Compose v2 дождитесь успешного
задания `publish`. Войдите под обычным пользователем с домашним каталогом
`/home/ИМЯ`. Для публичного репозитория достаточно доступа к GitHub по HTTPS.

```bash
git clone --branch main https://github.com/yikilev/proj2697.git ~/proj2697
cd ~/proj2697
sudo install -m 644 scripts/systemd/proj2697-deploy@.* /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now "proj2697-deploy@$USER.timer"
```

Таймер запускает проверку через пять секунд и затем через минуту после
окончания предыдущей проверки. На получение изменений через `git fetch`
отводится 45 секунд. Если GitHub не ответил вовремя, таймер повторит проверку
через минуту. Сервер обновляет чистую копию `main` только
при совпадении удалённых `main` и `production`. После успешного завершения
`scripts/deploy.sh` он записывает коммит в `.git/deployed-commit`. При ошибке
проверка повторится. Автоматического отката нет. Успех `publish` означает,
что версия доступна для установки. Результат установки виден на сервере.

```bash
systemctl status "proj2697-deploy@$USER.timer" --no-pager
journalctl -u "proj2697-deploy@$USER.service" -n 50 --no-pager
cat ~/proj2697/.git/deployed-commit
curl -fsS http://127.0.0.1:8000/health
```

Для приостановки обновлений выполните
`sudo systemctl disable --now "proj2697-deploy@$USER.timer"`.
Уже начавшийся деплой при этом продолжится.

## Необязательный вход через МИЭМ

Поиск публичный. Кнопка «Войти через МИЭМ» запускает Authorization Code Flow
через Authlib и OIDC discovery. После входа показываются имя и кнопка выхода.
Вход не даёт прав администратора: импорт по-прежнему требует `ADMIN_TOKEN`.
Без полного набора настроек Keycloak вход недоступен с объяснением, поиск работает.

1. Попросите администратора Keycloak создать **отдельный OpenID Connect клиент**
   для этого проекта: Client authentication включена (confidential), Standard flow
   включён; Implicit flow, Direct access grants и Service accounts выключены.
   Не используйте client ID или секрет `3D-print` из старого проекта.
2. Получите issuer URL realm, client ID и client secret. В Valid redirect URIs
   зарегистрируйте точный `https://your-host/auth/callback` без wildcard.
   Для локальной разработки отдельно разрешите `http://localhost:8000/auth/callback`
   (или `127.0.0.1`; открывайте сайт на том же хосте). Нужны scopes `openid profile`
   и сведения `sub`, `name` либо `preferred_username` в ID token. `offline_access`
   не запрашивается, обновления токенов нет. Доступ браузера к API Keycloak через
   CORS и адрес глобального logout этому приложению не нужны.
3. Заполните в `.env` `KEYCLOAK_ISSUER_URL`, `KEYCLOAK_CLIENT_ID`,
   `KEYCLOAK_CLIENT_SECRET`, `KEYCLOAK_CALLBACK_URL` и собственный `SESSION_SECRET`.
   Секрет сессии сгенерируйте командой
   `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
   Issuer задаётся без `/.well-known/openid-configuration`; адрес из прежнего
   примера — `https://profile.miem.hse.ru/auth/realms/MIEM`, его актуальность
   подтвердите у администратора. Серверу нужен HTTPS-доступ к discovery, token
   endpoint и JWKS Keycloak.
4. Для HTTPS оставьте `SESSION_COOKIE_SECURE=true`. Только для локального HTTP
   явно задайте `false`. Перезапустите приложение; Compose также передаёт эти
   переменные. Callback всегда возвращает на `/`, параметр `next` не используется.

Сессия Starlette подписана, но не зашифрована: после входа она содержит только
`sub`, отображаемое имя и случайный CSRF-токен. На время перехода в Keycloak
Authlib хранит в ней служебные state/nonce; после callback они удаляются.
Access/refresh/ID tokens и client secret не сохраняются в cookie или localStorage.
Cookie имеет HttpOnly, SameSite=Lax, Secure по умолчанию и срок жизни 1 час.
`SESSION_SECRET` должен быть одинаковым у процессов
приложения; его смена сбрасывает сессии. Серверного хранилища и индивидуального
отзыва скопированных cookie нет: выход удаляет cookie текущего браузера.

Маршруты: `GET /auth/login`, `GET /auth/callback`, `GET /auth/me`
(`authenticated`, минимальный `user`, доступность входа, CSRF-токен) и
`POST /auth/logout`. Для выхода UI передаёт CSRF-токен из `/auth/me` заголовком
`X-CSRF-Token`. Выход завершает только локальную сессию, сессия МИЭМ сохраняется;
повторный вход может пройти без повторного запроса пароля. Ошибки и отмена
отображаются на главной без текста ответа провайдера и секретов.

Проверки интеграции с подменённым HTTP-провайдером:
`python -m pytest -q tests/test_auth.py`. Настоящий вход требует настроенного
клиента МИЭМ и отдельной ручной проверки в браузере.

**Нужен поиск с готовой моделью-эмбеддером?** Перейдите к разделу
[«Подключение Ollama и BGE-M3»](#подключение-ollama-и-bge-m3): там команды
установки, скачивания модели, проверки эмбеддингов и запуска hybrid.
Docker запускает только BM25.

## Локальный запуск Docker с ручным импортом JSON

Нужны установленный и запущенный Docker с актуальным **Docker Compose v2**,
свободный порт **8000** и браузер. В Windows/macOS подойдёт Docker Desktop
в режиме Linux-контейнеров; в Linux — Docker Engine с Compose plugin.
Ollama, GPU и веса моделей для BM25 не нужны. Создайте игнорируемый `.env`
и задайте `ADMIN_TOKEN` для административного импорта (см. ниже),
а также `POSTGRES_PASSWORD` — собственный случайный пароль из букв и цифр
(для прямой подстановки в URL Compose). Не публикуйте этот файл.
PostgreSQL доступна локально на `127.0.0.1:55432`.
Первичная сборка скачивает базовый образ и Python-зависимости; оформление Swagger
загружается из CDN, поэтому для него также нужен интернет.

Скачайте проект, откройте терминал в каталоге с этим README и выполните **одну команду**.

macOS/Linux (bash):

```bash
bash scripts/start.sh
```

Windows (PowerShell):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

`Bypass` действует только для этого процесса и не меняет системную политику.
Скрипт запускает PostgreSQL и API, применяет SQL-миграции и ждёт доступности API
не более **120 секунд после сборки** и открывает
[страницу поиска](http://localhost:8000/) системным браузером. Если браузер не открылся,
перейдите по ссылке вручную: API продолжает работать. При сбое запуска скрипт
показывает ошибку Compose и последние логи. Ожидание использует
[`compose up --wait --wait-timeout`](https://docs.docker.com/reference/cli/docker/compose/up/).

При первом запуске корпус пуст: `/health` возвращает 503. Загрузите карточки
через **PUT /theses** по разделу «Импорт и поиск», затем используйте
**страницу `/`** или `POST /theses/search`. Демокорпус автоматически не импортируется.
PUT **полностью заменяет** существующий корпус.

Логи остаются в терминале. **Ctrl+C** останавливает контейнер и сохраняет данные.
Повторный запуск — той же командой, в том числе после изменения исходников:
образ пересобирается, PostgreSQL остаётся в именованном volume `proj2697_postgres_data`.
Локальная `.env` не копируется в образ; контейнер использует
PostgreSQL и явно выключенную Ollama. По умолчанию API доступен на `127.0.0.1:8000`.
Если терминал был аварийно закрыт, остановите окружение из корня проекта:
`docker compose -p proj2697 -f compose.yaml stop`.
Не удаляйте volume, если хотите сохранить импортированный корпус.

## Обычный запуск через Python: требования

Следующие разделы описывают самостоятельный запуск без Docker. Для BM25 после
быстрого старта выше выполнять их не нужно; для подключения эмбеддера используйте
Python-окружение и раздел [про Ollama и BGE-M3](#подключение-ollama-и-bge-m3).

- Для воспроизведения проверенного окружения используйте **Python 3.12** с `pip`,
  `venv`. Код и метаданные закреплённых зависимостей
  допускают Python 3.11; исполнение на 3.11 и более новых версиях здесь не проверено.
- Зависимости перечислены в [requirements.txt](requirements.txt), тестовые —
  в [requirements-dev.txt](requirements-dev.txt). Первичная установка требует
  доступа к индексу Python-пакетов либо заранее подготовленных совместимых wheels.
  Не все сочетания ОС, архитектуры и Python имеют готовые wheels NumPy/Pydantic.
- Нужны права чтения проекта, доступ к PostgreSQL 17 и свободный порт
  8000 и память для корпуса и поисковых структур. BM25 не требует ускорителя.
- Команды ниже рассчитаны на bash/zsh в Linux/macOS и PowerShell в Windows.
  Для HTTP-примеров нужен настоящий cURL: `curl` в bash/zsh, `curl.exe` в PowerShell.
  Проверьте `curl --version` или `curl.exe --version`; установите cURL, если его нет.
- Для hybrid дополнительно нужны совместимая с вашей ОС Ollama и локальная
  `bge-m3:latest`. Скорость, доступность ускорения и потребление памяти зависят
  от установки Ollama и оборудования. Apple Silicon или CUDA не являются условием
  работы приложения. Установленные зависимости Python не скачивают модель.

Исполнением проверен Python 3.12 на macOS arm64. Инструкции Windows/Linux
проверены анализом; это не заявление о тестировании на всех платформах.

## Установка

Перенесите исходники, файлы зависимостей и `data/` в выбранный каталог.
Не переносите `.venv`, кэши и веса как часть Python-проекта: окружение создаётся
заново на целевом компьютере. Личная `.env` не входит в Git.
Рабочая PostgreSQL должна быть создана до запуска приложения.

Откройте терминал **в корне проекта** — каталоге с `main.py` и этим README.
Пути с пробелами и кириллицей допустимы; аргументы путей берите в кавычки.
Все дальнейшие команды выполняются из корня, если явно не указано иное.

bash/zsh:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install -r requirements.txt
python -m pip check
```

PowerShell (с установленным Python Launcher):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install -r requirements.txt
python -m pip check
```

Если Launcher отсутствует, используйте команду установленного Python 3.12
вместо `py -3.12`. Если политика PowerShell запрещает `Activate.ps1`, активация
не обязательна: во **всех** следующих командах замените `python` на
`.\.venv\Scripts\python.exe`, включая установку зависимостей. Аналогично в
bash/zsh можно использовать `./.venv/bin/python`. Не меняйте системную политику
ради активации. При открытии второго терминала повторите активацию или используйте
полный путь к интерпретатору окружения.

## Настройка

Для обоих режимов требуется `DATABASE_URL` в окружении или `.env`.
Создайте `.env` из [.env.example](.env.example). Одинаковая команда для обеих
оболочек; режим `xb` запрещает перезапись существующего файла:

```text
python -c "from pathlib import Path; Path('.env').open('xb').write(Path('.env.example').read_bytes())"
```

Если получили `FileExistsError`, файл уже есть: откройте его в редакторе
и проверьте значения, повторное копирование не нужно. Сохраняйте `.env` в UTF-8
без BOM. Для первого BM25-сценария задайте `OLLAMA_ENABLED=false` и URL
существующей PostgreSQL, например `postgresql://localhost:5432/proj2697`
с аутентификацией через `.pgpass`. Пароль в URL должен быть percent-encoded.
Если в выбранной БД уже есть корпус, HTTP-импорт полностью заменит его.
Перед первым запуском выполните `python -m scripts.migrate`.

| Переменная | Значение по умолчанию | Назначение |
| --- | --- | --- |
| `DATABASE_URL` | Обязательна | PostgreSQL URL; сервер, CLI индексации и миграции используют одну настройку |
| `ADMIN_TOKEN` | Не задан | Серверный Bearer-токен администратора, минимум 32 ASCII-символа без пробелов. Без него HTTP-импорт отключён |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`, `NOTSET`; регистр не важен |
| `OLLAMA_ENABLED` | `false` | `true` подключает Ollama при старте и включает вычисление векторов при HTTP-импорте; регистр не важен |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | HTTP loopback: `127.0.0.1`, `localhost` или `[::1]`, без учётных данных, пути API, query и fragment |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Конечный положительный таймаут сетевых операций отдельного HTTP-запроса к Ollama, в секундах; не общий срок всего импорта |

Настройки читаются при старте API или запуске CLI. **Окружение процесса имеет
приоритет над `.env`**, поэтому изменение файла не отменяет ранее экспортированную
переменную. После изменения перезапустите API. `.env` всегда ищется в корне
проекта; файл из текущего рабочего каталога не подхватывается. Подстановка
`${VARIABLE}` отключена.
Пароли не выводятся в сообщения приложения; не публикуйте `.env` или вывод
`docker compose config`, содержащий раскрытые переменные.

Для временного переопределения значения в терминале перед запуском:

```bash
export DATABASE_URL="postgresql://localhost:5432/proj2697"
export OLLAMA_ENABLED="false"
```

```powershell
$env:DATABASE_URL = "postgresql://localhost:5432/proj2697"
$env:OLLAMA_ENABLED = "false"
```

Чтобы снова использовать `.env`, удалите переопределения: в bash/zsh
`unset DATABASE_URL OLLAMA_ENABLED`, в PowerShell
`Remove-Item Env:DATABASE_URL, Env:OLLAMA_ENABLED -ErrorAction SilentlyContinue`.
По тому же правилу задаются и удаляются остальные настройки.

`SEARCH_MODE` не является настройкой процесса и игнорируется: используйте
`search_mode` в теле поиска. Модель, размерность и устройство не настраиваются
через `.env`: модель фиксирована, устройство выбирает Ollama. `LOG_LEVEL`
управляет логами приложения; собственные логи Uvicorn — его флагом `--log-level`.

## Миграции PostgreSQL

Новые зависимости — `psycopg[binary]` и `psycopg-pool`; ORM и pgvector не нужны.
[Пул Psycopg](https://www.psycopg.org/psycopg3/docs/advanced/pool.html) содержит
1–4 соединения и закрывается при остановке API/CLI. SQL-файлы находятся в
`infrastructure/migrations/`; применённые версии и SHA-256 записываются в
`schema_migrations`. Повторный запуск безопасен; изменённая или неизвестная
история отклоняется. Миграции выполняются транзакционно под блокировкой.

Для локальной PostgreSQL из Compose задайте `POSTGRES_PASSWORD` в `.env` и
запустите БД:

```text
docker compose -p proj2697 -f compose.yaml up -d --wait postgres
```

В `.env` укажите `DATABASE_URL` с пользователем `proj2697`, тем же паролем,
хостом `127.0.0.1`, портом `55432` и БД `proj2697`. Пароль задавайте в файле,
а не аргументом команды. Внутри Compose API использует хост `postgres:5432`.
Для импорта JSON выполните из корня проекта с активированной `.venv`:

```text
python -m scripts.migrate
```

После применения схемы запустите API и загрузите корпус через `PUT /theses`.
При старте hybrid модель и digest должны точно совпадать с метаданными индекса.

### Локальное восстановление каталога ВКР

Для `infrastructure/vkr_dump.sql` используйте **пустую отдельную БД**. Остановите
API, запустите только PostgreSQL и укажите эту БД в `DATABASE_URL`. Для новой БД
Compose выполните из корня проекта в bash/zsh:

```sh
docker compose -p proj2697 -f compose.yaml exec -T postgres psql -U proj2697 -d proj2697 -v ON_ERROR_STOP=1 < infrastructure/vkr_dump.sql
python -m scripts.migrate
python -m scripts.build_index --from-catalog bm25
```

Запустите API с `OLLAMA_ENABLED=false`. Для hybrid при запущенной Ollama
с BGE-M3 замените последний аргумент на `hybrid` и задайте `OLLAMA_ENABLED=true`.
В этом дампе `GET /stats` показывает 658 работ и 117 преподавателей.
Для повторной индексации остановите API, выполните только `build_index` и
запустите API снова. Каталог, избранное и сохранённые запросы остаются в БД.

## Запуск BM25

В первом терминале из корня проекта с выбранным Python окружения:

```text
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers
```

Оставьте терминал открытым; остановка — Ctrl+C. Используйте **один worker**:
поисковый снимок и блокировки принадлежат одному процессу. Несколько workers
могут отвечать по разным корпусам после импорта. `--reload` для этого сценария
не нужен. Сервер слушает только локальный интерфейс.

Во втором терминале откройте тот же корень проекта и активируйте окружение.
В bash/zsh:

```bash
curl --noproxy "*" -sS -i http://127.0.0.1:8000/health
```

В PowerShell:

```powershell
curl.exe --noproxy "*" -sS -i http://127.0.0.1:8000/health
```

Для пустого корпуса в подготовленной PostgreSQL ожидается **HTTP 503**:

```json
{"status":"not_ready","index_loaded":false,"documents_count":0,"search_mode":"bm25","embedding_model":null}
```

Это штатное ожидание импорта. `/`, `/docs` и `/openapi.json` доступны;
`PUT /theses` доступен только с настроенным серверным токеном администратора.
Если корпус уже сохранён, health сразу вернёт 200. `/health` проверяет готовность
поискового снимка, но не выполняет inference и не проверяет живую Ollama после старта.

## Доступ посетителей и администратора

Страница `/` получает размер каталога из `GET /stats` и готовность поиска из
`GET /health`. Гостю доступны `POST /theses/search` и `GET /theses/{id}`.
Оба ответа содержат упорядоченный список `supervisors` у каждой работы. По умолчанию
интерфейс сообщает о поиске по словам BM25. Переключатель «Искать также по смыслу»
появляется только при ответе health 200 с загруженным гибридным индексом.
Это проверка конфигурации, а не доступности inference: если Ollama перестала
отвечать, запрос показывает ошибку без автоматического перехода на BM25.
После изменения конфигурации или импорта обновите страницу.

Для административного импорта сгенерируйте секрет и сохраните его в локальной
`.env` как `ADMIN_TOKEN=...`, затем перезапустите сервер/Compose:

```text
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Секрет не попадает в HTML, JavaScript, публичную конфигурацию или репозиторий.
Пустое/отсутствующее значение закрывает административные HTTP-операции с 403.
При настроенном секрете `PUT /theses` без правильного `Authorization: Bearer <токен>`
получает 401 **до чтения и обработки тела**.
Личные операции и выход используют сессию МИЭМ и CSRF.
CLI требует локального доступа к БД и не использует
HTTP-токен. Для ротации замените секрет и перезапустите сервер.

Перед примерами cURL загрузите тот же секрет из `.env` в окружение второго
терминала (команды не печатают его). Если секрет уже задан через окружение,
пропустите этот шаг: на сервере окружение имеет приоритет над `.env`:

```bash
export ADMIN_TOKEN="$(python -c 'from dotenv import dotenv_values; print(dotenv_values(".env", interpolate=False).get("ADMIN_TOKEN") or "")')"
```

```powershell
$env:ADMIN_TOKEN = python -c "from dotenv import dotenv_values; print(dotenv_values('.env', interpolate=False).get('ADMIN_TOKEN') or '')"
```

Публичные обращения к `/health`, `/stats`, `/theses` и `/theses/*` имеют общий лимит
**30 запросов за 60 секунд на IP**, включая ошибочные поисковые запросы. Ответ 429
содержит `Retry-After` в секундах. Авторизованные административные клиенты не
расходуют публичный лимит. Статика и главная страница не ограничиваются этим счётчиком.
Поиск принимает до **4000 символов** после удаления крайних пробелов и не более
**32 КиБ тела HTTP** (413, в том числе для потока без Content-Length).

Лимитер хранится в памяти одного процесса, сбрасывается при перезапуске и
предназначен для текущего запуска с **одним worker**. Активных IP хранится не более
10 000; при заполнении новые IP получают 429 до освобождения окна. Для нескольких
процессов/реплик нужен общий лимит на reverse proxy. Прямой запуск использует
`--no-proxy-headers`, поэтому поддельный `X-Forwarded-For` не меняет IP клиента.
За reverse proxy настройте доверие только к его адресам и ограничение на нём;
иначе все посетители разделят лимит IP прокси. Для доступа через сеть используйте
HTTPS на reverse proxy и тот же origin для страницы и API; CORS здесь не включён.

## Проверка страницы в браузере

После административного импорта демокорпуса откройте `http://127.0.0.1:8000/`:

1. Найдите `Rasdaman`: появится карточка с описанием, автором, годом и ссылкой.
2. Найдите `несуществующийтермин987654`: появится «Ничего не найдено».
3. В DevTools включите Offline после открытия страницы и отправьте поиск:
   появится ошибка соединения; отключите Offline и повторите поиск для восстановления.
   Пока `/health` возвращает 503, кнопка поиска недоступна.
4. Выберите мобильный viewport 390 × 844: поле и кнопка доступны без горизонтальной
   прокрутки, карточки располагаются в одну колонку.
5. Для наблюдения загрузки включите сетевое замедление: кнопка меняется на «Ищем…»
   и блокируется до завершения запроса, область результатов сообщает о загрузке.

Проверено в Chrome на macOS: успешный BM25-поиск, пустая выдача, загрузка,
HTTP 503, viewport 390 × 844 и буквальное отображение HTML-тегов в карточке.
Для браузерной проверки использовался отдельный экземпляр с демокорпусом в памяти
и управляемой задержкой/ошибкой API; рабочая БД не изменялась. Авторизация
и сохранность корпуса проверены автоматическими тестами на отдельной PostgreSQL.
Реальная Ollama в этой проверке не запускалась.

Тексты корпуса выводятся через `textContent`, а не HTML; ссылки допускают только
HTTP(S), открываются с `noopener noreferrer`. На странице действует CSP с ресурсами
только своего origin. Если автора или года нет, карточка прямо сообщает об этом.

## Импорт и поиск на примере из репозитория

[data/sample_theses.json](data/sample_theses.json) содержит шесть карточек.
Это **JSON-массив** для программной индексации и CLI. HTTP принимает
**объект `{"cards": [...]}`**, а исходный JSONL — отдельный формат конвертера.

Подготовьте HTTP-файл и запрос поиска во втором терминале. Эти команды одинаковы
для bash/zsh и PowerShell; файлы записываются явно в UTF-8 без BOM. Каталог
`data/generated/` содержит воспроизводимые результаты и игнорируется Git.
Повторный запуск команд перезаписывает только указанные сгенерированные файлы:

```text
python -c "import json; from pathlib import Path; Path('data/generated').mkdir(parents=True, exist_ok=True); cards=json.loads(Path('data/sample_theses.json').read_text(encoding='utf-8')); Path('data/generated/sample_import.json').write_text(json.dumps({'cards': cards}, ensure_ascii=False, indent=2), encoding='utf-8')"
python -c "import json; from pathlib import Path; Path('data/generated/search.json').write_text(json.dumps(dict(query='Rasdaman', search_mode='bm25', top_k=10, debug=True)), encoding='utf-8')"
```

Загрузите корпус (**полная замена**, а не добавление):

```bash
curl --noproxy "*" -sS -i -X PUT http://127.0.0.1:8000/theses -H "Authorization: Bearer $ADMIN_TOKEN" -H "Content-Type: application/json" --data-binary "@data/generated/sample_import.json"
```

```powershell
curl.exe --noproxy "*" -sS -i -X PUT http://127.0.0.1:8000/theses -H "Authorization: Bearer $env:ADMIN_TOKEN" -H "Content-Type: application/json" --data-binary "@data/generated/sample_import.json"
```

Ожидается **200** и `{"status":"ok","documents_count":6,"search_mode":"bm25"}`.
Повторная проверка `/health` даст 200, `index_loaded=true`, `documents_count=6`.

Выполните поиск:

```bash
curl --noproxy "*" -sS -i -X POST http://127.0.0.1:8000/theses/search -H "Content-Type: application/json" --data-binary "@data/generated/search.json"
curl --noproxy "*" -sS -i http://127.0.0.1:8000/theses/hse-1162011207
```

```powershell
curl.exe --noproxy "*" -sS -i -X POST http://127.0.0.1:8000/theses/search -H "Content-Type: application/json" --data-binary "@data/generated/search.json"
curl.exe --noproxy "*" -sS -i http://127.0.0.1:8000/theses/hse-1162011207
```

Поиск вернёт **200**, `query="Rasdaman"`, `count=1` и работу
`hse-1162011207` («LLM для описания спутниковых данных»). В результате
`bm25_rank=1`, `score=1/61`, оба семантических поля равны `null`.
GET вернёт ту же карточку без score и диагностики.

Изменяйте `data/generated/search.json` редактором, сохраняя UTF-8:

```json
{"query":"Rasdaman","search_mode":"bm25","top_k":10,"debug":false}
```

При `debug=false` диагностических полей нет. Для запроса без общих токенов
будет 200 с `count=0` и `results=[]`. `top_k=0` даёт 422; `search_mode="hybrid"`
без подключённой Ollama — 503. Запрос неизвестного ID при загруженном корпусе — 404.
Остановите API и запустите той же командой: health и поиск снова дадут 200,
повторный импорт не нужен.

В PowerShell не используйте имя `curl` без `.exe`: в Windows PowerShell оно может
быть псевдонимом `Invoke-WebRequest` с другими аргументами. Передача JSON файлом
избегает различий экранирования кавычек и кодировки конвейера PowerShell 5.1/7.
Не используйте обычное перенаправление `>` в PowerShell 5.1 для создания JSON:
оно может записать UTF-16. `--data-binary "@путь с пробелами.json"` передаёт байты
файла без преобразования. `-i` показывает HTTP-статус; cURL без `--fail` не считает
HTTP 422/503 ошибкой процесса, поэтому смотрите сам статус.

Для импорта в Swagger сначала нажмите **Authorize** и введите только значение
`ADMIN_TOKEN`; оно передаётся как Bearer-токен. Не сохраняйте его на общем устройстве.
Можно работать через [Swagger UI](http://127.0.0.1:8000/docs): **Try it out** →
вставьте содержимое подготовленного HTTP-файла → **Execute**. Не передавайте
путь к файлу в теле HTTP-запроса. Swagger использует внешние ресурсы оформления;
для полностью автономной проверки используйте cURL и `/openapi.json`.

## Подключение Ollama и BGE-M3

Здесь разворачивается **готовая предобученная `bge-m3:latest`**. Обучать модель
не требуется: Ollama скачивает веса и обслуживает эмбеддинг-запросы на порту
**11434**, а FastAPI использует её для hybrid-поиска на порту **8000**.
Установка Python-зависимостей сама модель не скачивает.

Сценарий ниже — **Ollama и API на одном компьютере, без Docker**. Сначала
выполните [установку Python-окружения](#установка). Все команды проекта выполняйте
из каталога с этим README, с активированной `.venv`. Если API уже работает,
остановите его через Ctrl+C. Если запускали Docker, остановите его, чтобы
освободить порт 8000, оставив PostgreSQL работающей:

```text
docker compose -p proj2697 -f compose.yaml stop backend
```

В `compose.yaml` задано `OLLAMA_ENABLED=false`. Для hybrid запускайте API
командой Python из шага 4.

### 1. Установите и запустите Ollama

Если Ollama уже установлена и работает, переходите к шагу 2.

**macOS:** откройте страницу загрузки, установите приложение в `Applications`
по [официальной инструкции](https://docs.ollama.com/macos), затем запустите его:

```bash
open https://ollama.com/download/mac
# После установки приложения:
open -a Ollama
```

При первом запуске разрешите приложению добавить CLI `ollama` в PATH, если оно
это предложит. Откройте новый терминал.

**Linux:** установите Ollama [официальным скриптом](https://docs.ollama.com/linux).
На системе с systemd запустите установленную службу:

```bash
curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl start ollama
sudo systemctl status ollama --no-pager
```

**Windows (PowerShell):** откройте страницу загрузки и выполните установщик.
По [официальной инструкции](https://docs.ollama.com/windows) приложение после
установки работает в фоне. Затем откройте новый терминал.

```powershell
Start-Process "https://ollama.com/download/windows"
```

Проверьте установку командой, одинаковой для всех ОС:

```text
ollama --version
```

Если сервер не запущен приложением/службой (например, Linux без systemd),
откройте отдельный терминал и выполните:

```text
ollama serve
```

Команда занимает терминал; Ctrl+C останавливает именно этот сервер. Если порт
11434 уже занят работающей Ollama, второй экземпляр не нужен. Фоновое приложение
останавливается через его меню, служба — средствами ОС.

### 2. Скачайте готовую модель

В рабочем терминале выполните команды ниже. Если `ollama list` уже показывает
`bge-m3:latest`, повторять `pull` не нужно.

```text
ollama pull bge-m3:latest
ollama list
```

Ожидается `bge-m3:latest` в списке. Скачивается готовая
[BGE-M3](https://ollama.com/library/bge-m3); загрузка требует сети и дискового
пространства, после неё кодирование выполняется локально. Команды описаны в
[справке CLI Ollama](https://docs.ollama.com/cli). Не меняйте модель во время
индексации или работы API.

### 3. Проверьте, что эмбеддер действительно выдаёт вектор

Из корня проекта с активированной `.venv` выполните (одинаково для всех ОС):

```text
python -c "from external.embedder import OllamaEncoder; encoder=OllamaEncoder('http://127.0.0.1:11434', 120); vector=encoder.encode_query('Rasdaman'); print('model:', encoder.model.identifier); print('vector shape:', vector.shape)"
```

Команда обращается к настоящей модели через `/api/embed` и проверяет размерность
и нормализацию тем же адаптером, который использует API. Ожидается:

```text
model: bge-m3:latest
vector shape: (1024,)
```

Первый запрос загружает веса в память и может выполняться дольше последующих.
Отдельная команда `ollama run` для этого сценария не нужна: inference запускается
запросом к эмбеддеру.

### 4. Включите эмбеддер и запустите API

В рабочем терминале задайте настройки и запустите API. Команды используют
PostgreSQL из `DATABASE_URL` в `.env`; сначала примените миграции схемы.
Импорт в шаге 5 **полностью заменит её корпус**. Чтобы сохранить прежний корпус,
заранее создайте отдельную PostgreSQL БД и укажите её URL.

macOS/Linux (bash/zsh):

```bash
source .venv/bin/activate
export OLLAMA_ENABLED=true
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export OLLAMA_TIMEOUT_SECONDS=120
python -m scripts.migrate
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers
```

Windows (PowerShell):

```powershell
$env:OLLAMA_ENABLED = "true"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
$env:OLLAMA_TIMEOUT_SECONDS = "120"
.\.venv\Scripts\python.exe -m scripts.migrate
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers
```

Оставьте терминал открытым. Чтобы сохранить настройки для последующих запусков,
внесите эти значения в `.env` проекта (существующий файл целиком не заменяйте):

```dotenv
OLLAMA_ENABLED=true
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_TIMEOUT_SECONDS=120
```

Переменные терминала имеют приоритет над `.env`. При включённой интеграции startup обращается
к `/api/tags`; недоступность Ollama или отсутствие модели прерывает запуск.
При отсутствии полного индекса health вернёт 503, `search_mode="hybrid"`,
`embedding_model="bge-m3:latest"`. Существующая БД только с карточками также
ожидает повторного HTTP-импорта для построения векторов; автоматического кодирования
при старте нет, до импорта оба режима поиска недоступны.

### 5. Проиндексируйте карточки и выполните hybrid-поиск

Во **втором терминале** откройте корень проекта и активируйте `.venv`, как в разделе
[«Установка»](#установка). Подготовьте файлы импорта и hybrid-запроса; эти команды
одинаковы для bash/zsh и PowerShell и не требуют прохождения BM25-примера:

```text
python -c "import json; from pathlib import Path; Path('data/generated').mkdir(parents=True, exist_ok=True); cards=json.loads(Path('data/sample_theses.json').read_text(encoding='utf-8')); Path('data/generated/sample_import.json').write_text(json.dumps({'cards': cards}, ensure_ascii=False, indent=2), encoding='utf-8')"
python -c "import json; from pathlib import Path; Path('data/generated/search_hybrid.json').write_text(json.dumps(dict(query='Rasdaman', search_mode='hybrid', top_k=10, debug=True)), encoding='utf-8')"
```

macOS/Linux (bash/zsh):

```bash
curl --noproxy "*" -sS -i -X PUT http://127.0.0.1:8000/theses -H "Authorization: Bearer $ADMIN_TOKEN" -H "Content-Type: application/json" --data-binary "@data/generated/sample_import.json"
curl --noproxy "*" -sS -i http://127.0.0.1:8000/health
curl --noproxy "*" -sS -i -X POST http://127.0.0.1:8000/theses/search -H "Content-Type: application/json" --data-binary "@data/generated/search_hybrid.json"
```

Windows (PowerShell):

```powershell
curl.exe --noproxy "*" -sS -i -X PUT http://127.0.0.1:8000/theses -H "Authorization: Bearer $env:ADMIN_TOKEN" -H "Content-Type: application/json" --data-binary "@data/generated/sample_import.json"
curl.exe --noproxy "*" -sS -i http://127.0.0.1:8000/health
curl.exe --noproxy "*" -sS -i -X POST http://127.0.0.1:8000/theses/search -H "Content-Type: application/json" --data-binary "@data/generated/search_hybrid.json"
```

PUT вычисляет векторы документов; дождитесь его завершения перед поиском.
Ожидается **HTTP 200** и `{"status":"ok","documents_count":6,"search_mode":"hybrid"}`.
Затем `/health` должен вернуть 200, `index_loaded=true`, `documents_count=6`,
`search_mode="hybrid"`, `embedding_model="bge-m3:latest"`. POST поиска вернёт 200
с результатами и семантической диагностикой. Порядок реальной гибридной выдачи
зависит от модели. Вместо cURL можно открыть [Swagger](http://127.0.0.1:8000/docs)
и передать в `POST /theses/search` поле `"search_mode":"hybrid"`.

При следующем запуске достаточно запустить Ollama и повторить запуск API из
шага 4: веса уже скачаны, векторы документов читаются из PostgreSQL, повторный PUT
не нужен. BM25 на этом же индексе тоже доступен. Для hybrid Ollama должна оставаться
запущенной: каждый новый поисковый запрос кодируется моделью.

### Если запуск не удался

| Симптом | Что выполнить или проверить |
| --- | --- |
| Команда `ollama` не найдена | Завершите установку из шага 1 и откройте новый терминал |
| Нет соединения с `127.0.0.1:11434` | Запустите приложение/службу Ollama или `ollama serve` в отдельном терминале |
| Порт 11434 занят при `ollama serve` | Если Ollama уже работает, используйте её; проверьте `ollama list` |
| Модель отсутствует | Выполните `ollama pull bge-m3:latest`, затем повторите шаг 3 |
| Порт 8000 занят | Остановите прежний API через Ctrl+C или Docker командой в начале этого раздела |
| `/health` возвращает 503 до импорта | Выполните PUT из шага 5: скачивание модели само по себе не строит индекс карточек |
| `/health` показывает `bm25` | Перезапустите API с `OLLAMA_ENABLED=true` по шагу 4; проверьте, что запрос идёт в этот процесс |
| Таймаут Ollama | Для проверки в шаге 3 увеличьте аргумент `120`; для API увеличьте `OLLAMA_TIMEOUT_SECONDS`, перезапустите API и повторите запрос |

### Как модель используется в проекте

`OllamaEncoder` использует `bge-m3:latest`, 1024 компоненты и проверяет
L2-нормализацию. Digest модели из `/api/tags` сохраняется в метаданных индекса.
Префиксы текстам не добавляются. Для [`/api/embed`](https://docs.ollama.com/api/embed)
заданы `truncate=false` и `keep_alive="30m"`: превышение доступного контекста
вызывает ошибку, тексты не обрезаются. Размер реально доступного контекста зависит
от Ollama; приложение не считает токены и не разбивает текст на части.
`ollama stop bge-m3:latest` выгружает модель из памяти, сохраняя сервер и файлы;
следующий запрос снова загрузит её. Эти параметры Ollama не читаются из `.env`
проекта. HTTP-адаптер использует только loopback и не использует прокси окружения.

## CLI и предметный сценарий МИЭМ

### Полная индексация

Из корня проекта, при запущенной Ollama с загруженной BGE-M3 и **остановленном API**:

```text
python -m scripts.build_index --help
python -m scripts.build_index --input data/sample_theses.json --batch-size 32
```

`--input` строит гибридный индекс независимо от `OLLAMA_ENABLED`. Проверьте
`DATABASE_URL` перед запуском: индекс в выбранной PostgreSQL полностью заменяется.
`--input` принимает UTF-8 **массив карточек**, относительный путь разрешается
**от корня проекта**, абсолютный используется напрямую. `--batch-size` —
положительное целое, по умолчанию 32. Успех: код завершения 0 и
`Проиндексировано карточек: 6; обрезано текстов: 0`. Ошибка данных, Ollama или
хранилища даёт код 2 с диагностикой; прежний индекс сохраняется при сбое подготовки
или транзакции. После CLI запустите API с `OLLAMA_ENABLED=true` и той же БД.

Индексация из PostgreSQL описана в разделе
[«Локальное восстановление каталога ВКР»](#локальное-восстановление-каталога-вкр).

### Что находится в data/

| Файл | Формат и назначение |
| --- | --- |
| [sample_theses.json](data/sample_theses.json) | Шесть карточек, JSON-массив; основной пример и тестовый корпус. Аннотации — пересказы, ключевые слова подобраны по содержанию; URL ведут к оригиналам ВШЭ |
| [works_miem_2026_ver0-0-3.jsonl](data/works_miem_2026_ver0-0-3.jsonl) | Исходная предметная выгрузка работ МИЭМ, одна запись на строку; напрямую API/индексатором не принимается |
| [works_miem_2026_import.json](data/works_miem_2026_import.json) | Подготовленный объект `{"cards": [...]}` для HTTP-импорта |
| [supervisor_profiles_miem_ver0-0-3.jsonl](data/supervisor_profiles_miem_ver0-0-3.jsonl) | Исходные профили руководителей; текущий поиск и конвертер их не используют |
| `generated/` | Локальные производные JSON из инструкций; не исходные данные, игнорируются Git |

Выгрузка МИЭМ не нужна для основного запуска. Чтобы подготовить новый HTTP-файл,
не изменяя поставленный корпус, из корня проекта выполните:

```text
python -m scripts.prepare_miem_import --help
python -c "from pathlib import Path; Path('data/generated').mkdir(parents=True, exist_ok=True)"
python -m scripts.prepare_miem_import --input data/works_miem_2026_ver0-0-3.jsonl --output data/generated/miem_import.json
```

У конвертера **оба относительных пути отсчитываются от текущего рабочего каталога**.
Родительский каталог результата должен существовать. Выходной файл перезаписывается;
одинаковые входной и выходной пути запрещены. Код 0 означает успех, 2 — ошибку.

Конвертер проверяет карточки перед записью. ID — `hse-<номер страницы>` из ссылки
`www.hse.ru/edu/vkr/<номер>`. Поля `title`, `annotation`, `source_url`, `author_raw`,
`defense_year` преобразуются в название, описание, URL, автора и год. Явный список
ключевых слов извлекается из аннотации, оставшийся текст сохраняется; нормализуются
пробелы и мягкие переносы. Это правила для данной выгрузки, не универсальный парсер:
проверяйте результат при изменении формата аннотаций. Ключевые слова не генерируются.
Другие метаданные, включая руководителей и программу, остаются только в JSONL.

Для HTTP отправьте `data/generated/miem_import.json` тем же PUT, заменив имя файла
в предыдущем примере. Также можно отправить готовый `data/works_miem_2026_import.json`.
Ожидается 200 с количеством переданных карточек; весь прежний корпус будет заменён.

Если нужен **CLI**, сначала извлеките массив из созданного HTTP-объекта:

```text
python -c "import json; from pathlib import Path; payload=json.loads(Path('data/generated/miem_import.json').read_text(encoding='utf-8')); Path('data/generated/miem_cards.json').write_text(json.dumps(payload['cards'], ensure_ascii=False, indent=2), encoding='utf-8')"
python -m scripts.build_index --input data/generated/miem_cards.json --batch-size 32
```

Последняя команда требует работающей Ollama, модели и остановленного API,
как описано выше. Перед ней проверьте целевую БД.

### Запуск из другого рабочего каталога

Самый простой вариант — перейти в корень проекта. Для API можно использовать
абсолютный путь к Python окружения и `--app-dir "путь к корню проекта"` с `main:app`;
`.env` всё равно читается из корня проекта.
Для `python -m scripts...` корень должен быть доступен для импорта: либо перейдите
в него, либо добавьте его абсолютный путь в `PYTHONPATH` через `export` (bash/zsh)
или `$env:PYTHONPATH` (PowerShell). Прямой запуск `python scripts/build_index.py`
не является документированным способом запуска. Программные вызовы
`read_corpus(path)` разрешает относительный путь от CWD;
правило от корня относится к аргументу CLI `build_index`.

## Тесты

Из корня проекта, с Python выбранного окружения:

```text
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
```

Для полного прогона нужен работающий Docker. Фикстура сама создаёт отдельный
`postgres:17-alpine` контейнер с временным tmpfs и случайным локальным портом;
каждый тест получает новую БД, контейнер удаляется после сессии. Рабочий
`DATABASE_URL` и личная `.env` не используются. Сбой Docker — ошибка тестов,
а не скрытый пропуск интеграционных проверок. HTTP-контракты проверяются через
TestClient, hybrid — фиксированными векторами, транспорт Ollama — подменой.
Это не проверка настоящих весов или качества релевантности.

Проверяются валидация, ранжирование, порядок ID и векторов, транзакционный откат,
запуск без корпуса, HTTP-импорт, перезапуск, конкурентная публикация снимков, пути
с пробелами/кириллицей и различия CWD. Реальный HTTP-сценарий вручную воспроизводится
разделами «Запуск BM25» и «Импорт и поиск». Для проверки настоящей Ollama повторите
раздел её подключения; сеть и модель не являются условием unit-тестов.

## Контракты, ограничения и устранение ошибок

| Метод | Успех и ожидаемые ошибки |
| --- | --- |
| `PUT /theses` | 401 — неверный/отсутствующий токен; 403 — запись отключена; 200 — весь корпус сохранён и опубликован; 422 — неверное тело; 503 — ожидаемая недоступность хранилища/энкодера |
| `POST /theses/search` | 413 — тело больше 32 КиБ; 429 — лимит запросов; 200 — результаты, в том числе пустые; 422 — неверный запрос; 503 — нет корпуса или нужного энкодера |
| `GET /theses/{thesis_id}` | 200 — карточка; 404 — неизвестный ID при загруженном корпусе; 503 — поиск не готов |
| `GET /stats` | 200 — число строк в `works` (`works_count`) и `supervisors` (`supervisors_count`) даже без поискового индекса. При недоступности подключения к БД — 503 |
| `GET /health` | 200 — снимок готов; 503 — ожидается импорт; `search_mode` здесь обозначает тип индекса, а не выбор режима запроса |
| `GET /me/favorites/theses`, `GET /me/favorites/supervisors` | Избранные работы с руководителями и избранные преподаватели |
| `PUT` / `DELETE` для `/me/favorites/theses/{thesis_id}` и `/me/favorites/supervisors/{id}` | Добавить в избранное или убрать из него (204) |
| `GET /me/saved-searches`, `POST /me/saved-searches`, `DELETE /me/saved-searches/{id}` | Список от новых к старым, сохранение (201), удаление (204) |

Маршруты `/me/*` требуют сессии (401), изменения также требуют `X-CSRF-Token`
из `GET /auth/me` (403). «Сохранить поиск» берёт `query`, `search_mode` и
`top_k` показанной выдачи. «Повторить» отправляет их в `POST /theses/search`.

Карточка требует непустые строки `id`, `title`, `abstract` и HTTP(S)-ссылку `url`.
Крайние пробелы удаляются, ID уникальны после нормализации и не содержат `/`.
`keywords` — список строк (по умолчанию `[]`), `author` — строка или `null`,
`year` — целое или `null`. Неизвестные поля и неправильные типы отклоняются.
Поисковый `query` после strip содержит букву или цифру и имеет 1–4000 символов;
`top_k` — целое 1–100 (по умолчанию 10), `debug` — boolean (по умолчанию false).

Импорт готовит новый поиск до записи, одной PostgreSQL-транзакцией сохраняет корпус,
затем публикует снимок. Ошибка подготовки или записи оставляет прежние данные
и поиск. При BM25-импорте прежние векторы и метаданные удаляются; при включённой
Ollama документы кодируются батчами по 32. Импорты сериализованы; старый запрос
может закончиться на старом целом снимке. Hybrid-запросы и импорт разделяют одну
блокировку энкодера. Внешние изменения БД автоматически не отслеживаются:
после CLI требуется перезапуск, параллельные внешние индексаторы не поддерживаются.

PostgreSQL хранит карточки, метаданные и векторы как float32 little-endian BYTEA без pickle и связывает их
с ID. Проверяются набор ID, размерность, конечность, L2-нормы с допуском float32,
модельный digest и версия подготовки текста. Равная размерность разных моделей
не означает совместимость. Смена модели/digest требует полной переиндексации
и перезапуска. При переносе полного индекса установите ту же модель либо
перестройте индекс из карточек на целевой машине.

BM25 учитывает только название, ключевые слова и описание: нижний регистр,
`ё` → `е`, буквенно-цифровые Unicode-токены. Лемматизации нет. Автор, год, URL
и ID не участвуют в ранжировании. Общие токены являются условием BM25-кандидата,
даже когда его сырой score нулевой или отрицательный. Семантический поиск — точное
скалярное произведение L2-векторов. Итоговая оценка RRF — сумма
`1 / (60 + rank)` по присутствующим каналам; позиции начинаются с 1.
В каждом канале до `min(100, размер корпуса)` кандидатов. При равенстве оценок
используется строковый ID по возрастанию; округления перед сортировкой нет.
Score не является вероятностью. Порога релевантности нет: hybrid может вернуть
ближайшие работы даже для темы вне корпуса. Качество требует отдельной оценки.

Корпус и индексы находятся в памяти; ориентир MVP — до примерно 10 000 коротких
карточек и небольшой поток запросов, не гарантированный предел производительности.
Есть публичный UI и серверная токен-авторизация административных операций.
Нет генерации ответов, поиска по PDF/DOCX, чанкинга, CRUD отдельных карточек,
multipart, скачивания URL и фоновой синхронизации.

| Симптом | Что проверить |
| --- | --- |
| `No module named ...` | Корень проекта, интерпретатор `.venv`, установку requirements; запуск через `python -m` |
| Не устанавливается закреплённая зависимость | Версию Python, доступ к индексу пакетов и wheels для своей платформы; не подменяйте версии вслепую |
| Изменения `.env` не действуют | Перезапуск и приоритет переменных окружения |
| 503 до импорта | Загрузите непустой объект `{"cards": [...]}`; сначала примените миграции схемы |
| 401/403 при импорте | `ADMIN_TOKEN` на сервере и Bearer-заголовок в клиенте; перезапуск после изменения секрета |
| 429 при поиске | Подождите `Retry-After` секунд; за прокси проверьте настройки IP |
| 422 при импорте/поиске | Поле `detail`, формат массива/объекта, уникальность ID, типы и кодировку UTF-8 |
| Startup падает на PostgreSQL | `DATABASE_URL`, доступность сервера, права и `python -m scripts.migrate`; схема не создаётся сервером автоматически |
| Несовместим гибридный индекс | Остановите API, подготовьте исходный JSON-массив и выполните CLI на выбранной БД; смена digest требует новых векторов |
| БД повреждена | Сохраните резервную копию, создайте отдельную PostgreSQL БД, примените миграции и импортируйте исходный корпус |
| Ollama не найдена/не отвечает | `ollama --version`, запущенный локальный сервер, порт в `OLLAMA_BASE_URL`, наличие `bge-m3:latest` в `ollama list` |
| 503 при hybrid или импорте | Логи приложения, доступность Ollama, длину текста и таймаут; автоматического fallback нет |
| Длинный текст отклонён | Ограничение контекста Ollama при `truncate=false`; подготовьте более короткую карточку, автоматического чанкинга нет |
| Health 200, но hybrid возвращает 503 | Health не проверяет inference; восстановите Ollama. BM25 на загруженном снимке продолжает работать |
| BM25 ничего не находит | Совпадение токенов, включая форму слова; попробуйте точное слово из корпуса |

В логах приложения при INFO видны начало/итог импорта и запросов Ollama,
количество документов, длительность и безопасная категория ошибки. `status=ok`
батча ещё не означает сохранение корпуса; итог импорта `status=saved` означает
запись и публикацию. Тексты, векторы и тела ответов в этих логах отсутствуют.
Архитектурные инварианты и границы продукта описаны в
[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).
