"""Публичный поиск, закрытая запись и ограничения на HTTP-границе."""

from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient
import pytest

from api.access import PUBLIC_REQUEST_LIMIT, SEARCH_BODY_LIMIT
from config.settings import load_settings
from main import create_app
from tests.conftest import ADMIN_HEADERS, TEST_ADMIN_TOKEN, database_contents
from tests.test_http_import import card


def test_page_and_assets_are_public_without_lifespan():
    client = TestClient(create_app())
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert 'lang="ru"' in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    for path in ("/", "/static/search.js", "/static/search.css"):
        response = client.get(path)
        assert response.status_code == 200
        assert TEST_ADMIN_TOKEN not in response.text
    assert client.get("/static/../.env").status_code == 404


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer incorrect"},
    {"Authorization": "Basic " + TEST_ADMIN_TOKEN}])
def test_anonymous_or_wrong_token_cannot_replace_corpus(postgres, admin_token, headers):
    with TestClient(create_app()) as client:
        assert client.put("/theses", json={"cards": [card()]}, headers=admin_token).status_code == 200
        before = database_contents(postgres)
        service = client.app.state.search_service
        response = client.put("/theses", json={"cards": [card("replacement")]}, headers=headers)
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert database_contents(postgres) == before
        assert client.app.state.search_service is service
        assert client.post("/theses/search", json={"query": "Поиск"}).json()["results"][0]["id"] == "first"
        assert client.get("/theses/first").status_code == 200


@pytest.mark.parametrize("method,path", [("PUT", "/theses"), ("PUT", "/theses/"),
    ("DELETE", "/theses/first"), ("PATCH", "/theses"), ("POST", "/admin/reindex")])
def test_all_mutations_fail_closed_before_parsing(method, path):
    client = TestClient(create_app())
    response = client.request(method, path, content="invalid json", headers=ADMIN_HEADERS)
    assert response.status_code == 403


def test_no_token_disables_import_even_with_storage(postgres):
    with TestClient(create_app()) as client:
        response = client.put("/theses", json={"cards": [card()]}, headers=ADMIN_HEADERS)
        assert response.status_code == 403
        assert postgres.load_cards() is None


@pytest.mark.parametrize("value", ["short", "x" * 31, " " * 40, "я" * 40, "x" * 32 + "\n"])
def test_weak_or_invalid_admin_setting_rejected(monkeypatch, value):
    monkeypatch.setenv("ADMIN_TOKEN", value)
    with pytest.raises(ValueError, match="ADMIN_TOKEN"):
        load_settings()


def test_admin_secret_not_in_settings_repr(admin_token):
    assert TEST_ADMIN_TOKEN not in repr(load_settings())


def test_stats_counts_shared_supervisor_once_without_search_index(postgres):
    with postgres.pool.connection() as connection:
        connection.execute("""
            INSERT INTO universities (code, name) VALUES ('hse', 'ВШЭ');
            INSERT INTO works (university_id, source_work_id, title, defense_year, parser_version)
                VALUES (1, '42', 'Первая работа', 2026, '1'),
                       (1, '43', 'Вторая работа', 2026, '1');
            INSERT INTO supervisors (university_id, full_name, normalized_name)
                VALUES (1, 'Анна Волкова', 'анна волкова');
            INSERT INTO work_supervisors (work_id, supervisor_id, raw_name)
                VALUES (1, 1, 'Волкова'), (2, 1, 'Волкова');
        """)
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 503
        response = client.get("/stats")
        assert response.status_code == 200
        assert response.json() == {"works_count": 2, "supervisors_count": 1}


def test_stats_returns_503_when_database_is_unavailable(pg_url):
    with TestClient(create_app()) as client:
        client.app.state.storage.close()
        assert client.get("/stats").status_code == 503


def test_rate_limit_shared_by_public_api_and_recovers(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("api.access.monotonic", lambda: clock[0])
    app = create_app()
    client = TestClient(app, client=("192.0.2.1", 1234))
    paths = ["/health", "/stats", "/theses/missing"]
    for index in range(PUBLIC_REQUEST_LIMIT):
        assert client.get(paths[index % len(paths)]).status_code == 503
    response = client.post("/theses/search", json={"query": "Поиск"}, headers={"X-Forwarded-For": "192.0.2.2"})
    assert response.status_code == 429
    assert response.headers["retry-after"] == "60"
    assert client.get("/").status_code == 200
    other = TestClient(app, client=("192.0.2.2", 1234))
    assert other.get("/health").status_code == 503
    clock[0] += 60
    assert client.get("/health").status_code == 503


def test_concurrent_requests_cannot_exceed_public_limit():
    client = TestClient(create_app())
    with ThreadPoolExecutor(max_workers=8) as pool:
        statuses = list(pool.map(lambda _: client.get("/health").status_code, range(40)))
    assert statuses.count(503) == PUBLIC_REQUEST_LIMIT
    assert statuses.count(429) == 40 - PUBLIC_REQUEST_LIMIT


def test_limits_reject_search_before_service_call():
    client = TestClient(create_app())
    assert client.post("/theses/search", json={"query": "я" * 4001}).status_code == 422
    assert client.post("/theses/search", content=b"x" * (SEARCH_BODY_LIMIT + 1)).status_code == 413
    # Поток без Content-Length также ограничен.
    chunks = iter([b"x" * 16384, b"y" * 16384, b"z"])
    assert client.post("/theses/search", content=chunks).status_code == 413
    # 4000 кириллических символов допустимы даже с JSON unicode escaping.
    import json
    response = client.post("/theses/search", content=json.dumps({"query": "я" * 4000}), headers={"Content-Type": "application/json"})
    assert response.status_code == 503
