import logging
import socket
from urllib.request import OpenerDirector

import pytest

import config.settings as settings_module


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    # Даже тесты значений по умолчанию читают только собственный корень.
    # Очистка окружения без подмены корня оставила бы доступ к личному .env и БД.
    project = tmp_path / 'проект с пробелами'
    project.mkdir()
    monkeypatch.setattr(settings_module, 'PROJECT_ROOT', project)
    for name in (
        'DATABASE_URL', 'LOG_LEVEL', 'OLLAMA_ENABLED', 'OLLAMA_BASE_URL',
        'OLLAMA_TIMEOUT_SECONDS', 'SEARCH_MODE', 'PYTHON_DOTENV_DISABLED', 'ADMIN_TOKEN',
        'KEYCLOAK_ISSUER_URL', 'KEYCLOAK_CLIENT_ID', 'KEYCLOAK_CLIENT_SECRET',
        'KEYCLOAK_CALLBACK_URL', 'SESSION_SECRET', 'SESSION_COOKIE_SECURE',
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('DATABASE_URL', 'postgresql://localhost/test_unused')
    # Дочерние CLI печатают русский help и пути; кодировка pipe не зависит от ОС.
    monkeypatch.setenv('PYTHONUTF8', '1')
    monkeypatch.setenv('PYTHONIOENCODING', 'utf-8')
    level = logging.getLogger().level
    yield project
    logging.getLogger().setLevel(level)


TEST_ADMIN_TOKEN = 'test-only-admin-token-0123456789abcdef'
ADMIN_HEADERS = {'Authorization': f'Bearer {TEST_ADMIN_TOKEN}'}


@pytest.fixture
def admin_token(isolated_settings, monkeypatch):
    monkeypatch.setenv('ADMIN_TOKEN', TEST_ADMIN_TOKEN)
    return ADMIN_HEADERS


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reject_http(*args, **kwargs):
        raise AssertionError('Подмените HTTP Ollama в тесте')

    monkeypatch.setattr(OpenerDirector, 'open', reject_http)
    # socket.connect не подменяем: Windows может использовать его внутри
    # socketpair для служебного канала event loop TestClient.
    monkeypatch.setattr(socket, 'create_connection', reject_http)


@pytest.fixture(scope='session')
def postgres_server():
    """Always creates its own container; never accepts a working DATABASE_URL."""
    import json
    import subprocess
    import time
    import uuid

    import psycopg

    name = 'proj2697-test-' + uuid.uuid4().hex
    try:
        subprocess.run([
            'docker', 'run', '--detach', '--rm', '--name', name,
            '--publish', '127.0.0.1::5432',
            '--env', 'POSTGRES_HOST_AUTH_METHOD=trust',
            '--tmpfs', '/var/lib/postgresql/data', 'postgres:17-alpine',
        ], check=True, capture_output=True, text=True, timeout=180)
        details = json.loads(subprocess.check_output(['docker', 'inspect', name], text=True))[0]
        port = details['NetworkSettings']['Ports']['5432/tcp'][0]['HostPort']
        url = f'postgresql://postgres@127.0.0.1:{port}/postgres'
        deadline = time.monotonic() + 60
        while True:
            try:
                with psycopg.connect(url, connect_timeout=2):
                    break
            except psycopg.OperationalError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.2)
        yield url
    finally:
        subprocess.run(['docker', 'rm', '--force', name], capture_output=True, timeout=30)


@pytest.fixture
def pg_url(postgres_server, monkeypatch, isolated_settings):
    import uuid
    import psycopg
    from psycopg import sql
    from infrastructure.storage import PostgresStorage
    from infrastructure.migrations import migrate

    name = 'test_' + uuid.uuid4().hex
    with psycopg.connect(postgres_server, autocommit=True) as connection:
        connection.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
    url = postgres_server.rsplit('/', 1)[0] + '/' + name
    monkeypatch.setenv('DATABASE_URL', url)
    pools = []
    original_init = PostgresStorage.__init__

    def tracked_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        pools.append(self)

    monkeypatch.setattr(PostgresStorage, '__init__', tracked_init)
    try:
        store = PostgresStorage(url)
        migrate(store)
        store.close()
        yield url
    finally:
        for store in pools:
            store.close()
        with psycopg.connect(postgres_server, autocommit=True) as connection:
            connection.execute(sql.SQL('DROP DATABASE {} WITH (FORCE)').format(sql.Identifier(name)))


@pytest.fixture
def postgres(pg_url):
    from infrastructure.storage import PostgresStorage
    storage = PostgresStorage(pg_url)
    yield storage
    storage.close()


def database_contents(storage):
    """Compare persisted values, not PostgreSQL physical files."""
    with storage.pool.connection() as connection:
        return tuple(connection.execute(f'SELECT * FROM {table} ORDER BY 1').fetchall()
                     for table in ('cards', 'vectors', 'index_state'))


def fail_publication(storage):
    with storage.pool.connection() as connection:
        connection.execute('''
            CREATE FUNCTION fail_publication() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN RAISE EXCEPTION 'publication failed' USING ERRCODE = '23514'; END $$;
            CREATE TRIGGER fail BEFORE INSERT ON index_state
            FOR EACH ROW EXECUTE FUNCTION fail_publication();
        ''')
