from threading import get_ident
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import main
from config.settings import load_settings
from infrastructure.storage import PostgresStorage
from tests.test_bm25_service import cards as cards, storage as storage


def test_settings_ignore_cwd_and_do_not_disclose_database_url(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / '.env').write_text('DATABASE_URL=file:///wrong\n', encoding='utf-8')
    monkeypatch.setenv('DATABASE_URL', 'postgresql://user:PRIVATE_PASSWORD@localhost/db')
    settings = load_settings()
    assert settings.database_url == 'postgresql://user:PRIVATE_PASSWORD@localhost/db'
    assert 'PRIVATE_PASSWORD' not in repr(settings)
    assert settings.log_level == 'INFO'


def test_project_dotenv_and_environment_priority(isolated_settings, monkeypatch):
    monkeypatch.delenv('DATABASE_URL')
    (isolated_settings / '.env').write_text(
        'DATABASE_URL=postgresql://localhost/from_file\nLOG_LEVEL=warning\n'
        'OLLAMA_ENABLED=true\nOLLAMA_BASE_URL=http://localhost:11435\nOLLAMA_TIMEOUT_SECONDS=12.5\n',
        encoding='utf-8',
    )
    assert load_settings().database_url.endswith('/from_file')
    assert load_settings().log_level == 'WARNING'
    assert load_settings().ollama_enabled is True
    assert load_settings().ollama_timeout_seconds == 12.5
    monkeypatch.setenv('DATABASE_URL', 'postgresql://localhost/from_environment')
    assert load_settings().database_url.endswith('/from_environment')


def test_dotenv_does_not_interpolate(isolated_settings, monkeypatch):
    monkeypatch.delenv('DATABASE_URL')
    monkeypatch.setenv('PASSWORD', 'private')
    (isolated_settings / '.env').write_text(
        "DATABASE_URL='postgresql://user:${PASSWORD}@localhost/db'\n", encoding='utf-8',
    )
    assert '${PASSWORD}' in load_settings().database_url


@pytest.mark.parametrize('name,value', [
    ('LOG_LEVEL', 'verbose'), ('LOG_LEVEL', ''),
    ('DATABASE_URL', ''), ('DATABASE_URL', '  '), ('DATABASE_URL', 'file:///data.db'),
    ('DATABASE_URL', 'postgresql://localhost/db?invalid_option=PRIVATE_SECRET'),
])
def test_invalid_settings_abort_before_storage(name, value, monkeypatch):
    monkeypatch.setenv(name, value)
    storage = Mock(side_effect=AssertionError('Storage must not be created'))
    monkeypatch.setattr(main, 'PostgresStorage', storage)
    with pytest.raises(ValueError, match=name) as error:
        with TestClient(main.create_app()):
            pytest.fail('Startup must fail')
    assert 'PRIVATE_SECRET' not in str(error.value)
    storage.assert_not_called()


def test_database_url_is_required(monkeypatch):
    monkeypatch.delenv('DATABASE_URL')
    with pytest.raises(ValueError, match='DATABASE_URL'):
        load_settings()


def test_bm25_lifespan_loads_once_outside_event_loop_and_closes_pool(storage, monkeypatch):
    monkeypatch.setenv('LOG_LEVEL', 'warning')
    threads = []
    original_load = PostgresStorage.load_cards

    def load_cards(self, **kwargs):
        threads.append(get_ident())
        return original_load(self, **kwargs)

    monkeypatch.setattr(PostgresStorage, 'load_cards', load_cards)
    app = main.create_app()
    with TestClient(app) as client:
        pool = app.state.storage.pool
        assert client.get('/health').json()['documents_count'] == 3
        response = client.post('/theses/search', json={'query': 'Поиск', 'debug': True})
        assert [hit['id'] for hit in response.json()['results']] == ['10', '2']
        assert len(threads) == 1
        assert threads[0] != client.portal.call(get_ident)
    assert pool.closed
    assert app.state.storage is app.state.search_service is None


def test_empty_database_starts_without_demo(postgres):
    with TestClient(main.create_app()) as client:
        assert client.get('/docs').status_code == 200
        assert client.get('/health').status_code == 503
        assert client.post('/theses/search', json={'query': 'Поиск'}).status_code == 503
        assert client.get('/theses/unknown').status_code == 503
    assert postgres.load_cards() is None


@pytest.mark.parametrize('damage', ['empty', 'schema'])
def test_invalid_existing_corpus_is_not_missing(storage, damage):
    with storage.pool.connection() as connection:
        connection.execute('DELETE FROM cards' if damage == 'empty' else 'DROP TABLE vectors')
    with pytest.raises(RuntimeError, match='PostgreSQL'):
        with TestClient(main.create_app()):
            pytest.fail('Startup must fail')


def test_failed_startup_closes_pool(postgres, monkeypatch):
    captured = []
    def fail(self, **kwargs):
        captured.append(self.pool)
        raise ValueError('PRIVATE_DATABASE_DETAILS')
    monkeypatch.setattr(PostgresStorage, 'load_cards', fail)
    with pytest.raises(RuntimeError) as error:
        with TestClient(main.create_app()):
            pass
    assert 'PRIVATE_' not in str(error.value)
    assert captured[0].closed
