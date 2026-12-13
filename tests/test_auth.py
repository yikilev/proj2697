"""Реальный Authlib, подменены только HTTP-ответы OIDC-провайдера."""

from base64 import b64decode
import json
from time import time
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient
import httpx2 as httpx
from itsdangerous import TimestampSigner
from joserfc import jwt
from joserfc.jwk import RSAKey
import pytest

from config.settings import load_auth_settings
from domain.models import Thesis
from main import create_app
from services.search import BM25SearchService
from tests.conftest import ADMIN_HEADERS, TEST_ADMIN_TOKEN
from tests.test_http_import import card


ISSUER = "https://keycloak.example/realms/miem"
CALLBACK = "https://testserver/auth/callback"
SESSION_SECRET = "test-session-secret-0123456789abcdef"
CLIENT_SECRET = "test-client-secret-not-for-production"


@pytest.fixture
def auth_settings(monkeypatch):
    for name, value in {
        "KEYCLOAK_ISSUER_URL": ISSUER, "KEYCLOAK_CLIENT_ID": "test-search",
        "KEYCLOAK_CLIENT_SECRET": CLIENT_SECRET, "KEYCLOAK_CALLBACK_URL": CALLBACK,
        "SESSION_SECRET": SESSION_SECRET,
    }.items():
        monkeypatch.setenv(name, value)


@pytest.fixture(scope="module")
def signing_key():
    return RSAKey.generate_key(2048, parameters={"kid": "test-key"})


class Provider:
    def __init__(self, key):
        self.key = key
        self.nonce = None
        self.claims = {}
        self.failure = None
        self.calls = []

    def respond(self, request):
        self.calls.append(str(request.url))
        if request.url.path.endswith("/openid-configuration"):
            if self.failure == "discovery":
                return httpx.Response(503, text="PRIVATE_PROVIDER_ERROR")
            return httpx.Response(200, json={
                "issuer": ISSUER, "authorization_endpoint": ISSUER + "/authorize",
                "token_endpoint": ISSUER + "/token", "jwks_uri": ISSUER + "/certs",
                "id_token_signing_alg_values_supported": ["RS256"],
            })
        if request.url.path.endswith("/certs"):
            return httpx.Response(200, json={"keys": [self.key.as_dict(private=False)]})
        assert str(request.url) == ISSUER + "/token"
        assert request.method == "POST"
        payload = parse_qs(request.content.decode())
        assert payload["grant_type"] == ["authorization_code"]
        assert payload["redirect_uri"] == [CALLBACK]
        if self.failure == "network":
            raise httpx.ConnectError("PRIVATE_PROVIDER_ERROR", request=request)
        if self.failure == "token":
            return httpx.Response(400, json={"error": "invalid_grant", "error_description": "PRIVATE_PROVIDER_ERROR"})
        if self.failure == "json":
            return httpx.Response(200, text="not json PRIVATE_PROVIDER_ERROR")
        claims = {
            "iss": ISSUER, "aud": "test-search", "sub": "user-123", "name": "Анна Иванова",
            "iat": int(time()), "exp": int(time()) + 300, "nonce": self.nonce,
            **self.claims,
        }
        key = RSAKey.generate_key(2048) if self.failure == "signature" else self.key
        token = jwt.encode({"alg": "RS256", "kid": "test-key"}, claims, key)
        response = {"access_token": "PRIVATE_ACCESS_TOKEN", "refresh_token": "PRIVATE_REFRESH_TOKEN",
                    "token_type": "Bearer", "id_token": token}
        if self.failure == "missing_id_token":
            del response["id_token"]
            response["userinfo"] = {"sub": "unvalidated", "name": "Unvalidated"}
        return httpx.Response(200, json=response)


@pytest.fixture
def auth_client(auth_settings, signing_key):
    app = create_app()
    provider = Provider(signing_key)
    app.state.oidc.client_kwargs["transport"] = httpx.MockTransport(provider.respond)
    # Без БД/lifespan: проверяем HTTP-границу и реальный BM25 на маленьком корпусе.
    app.state.storage = Mock()
    app.state.storage.load_supervisors.return_value = {}
    app.state.search_service = BM25SearchService.from_cards([Thesis.model_validate(card())])
    client = TestClient(app, base_url="https://testserver", follow_redirects=False)
    yield client, provider
    client.close()


def begin_login(client, provider):
    response = client.get("/auth/login?next=https://untrusted.example")
    assert response.status_code == 302
    url = urlsplit(response.headers["location"])
    assert url.scheme == "https" and url.netloc == "keycloak.example"
    params = parse_qs(url.query)
    assert params["response_type"] == ["code"]
    assert params["client_id"] == ["test-search"]
    assert params["redirect_uri"] == [CALLBACK]
    assert set(params["scope"][0].split()) == {"openid", "profile"}
    provider.nonce = params["nonce"][0]
    assert provider.nonce
    return params["state"][0], response


def finish_login(client, provider):
    state, _ = begin_login(client, provider)
    return client.get("/auth/callback", params={"code": "provider-code", "state": state})


def test_login_uses_discovery_and_stores_only_minimal_session(auth_client):
    client, provider = auth_client
    assert client.get("/auth/me").json()["authenticated"] is False
    state, response = begin_login(client, provider)
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie and "secure" in cookie
    assert "max-age=3600" in cookie
    response = client.get("/auth/callback", params={"state": state, "code": "provider-code", "next": "https://evil.example"})
    assert response.status_code == 303 and response.headers["location"] == "/"
    me = client.get("/auth/me")
    assert me.headers["cache-control"] == "no-store"
    assert me.json()["authenticated"] is True
    assert me.json()["user"] == {"sub": "user-123", "name": "Анна Иванова"}
    session = json.loads(b64decode(TimestampSigner(SESSION_SECRET).unsign(client.cookies["miem_session"])))
    assert session == {"user": me.json()["user"], "csrf_token": me.json()["csrf_token"]}
    assert all(value not in json.dumps(session) for value in (CLIENT_SECRET, "PRIVATE_ACCESS_TOKEN", "PRIVATE_REFRESH_TOKEN"))
    assert provider.calls == [ISSUER + "/.well-known/openid-configuration", ISSUER + "/token", ISSUER + "/certs"]
    # Повторный callback не создаёт новую сессию из использованного state.
    replay = client.get("/auth/callback", params={"state": state, "code": "provider-code"})
    assert replay.headers["location"] == "/"
    assert len(provider.calls) == 3


@pytest.mark.parametrize("state", ["wrong-state", None])
def test_wrong_or_missing_state_never_exchanges_code(auth_client, state):
    client, provider = auth_client
    begin_login(client, provider)
    params = {"code": "provider-code"}
    if state is not None:
        params["state"] = state
    response = client.get("/auth/callback", params=params)
    assert response.headers["location"] == "/?auth_error=failed"
    assert client.get("/auth/me").json()["authenticated"] is False
    assert provider.calls == [ISSUER + "/.well-known/openid-configuration"]


@pytest.mark.parametrize("error,expected", [("access_denied", "cancelled"), ("server_error", "failed")])
def test_callback_error_is_safe_and_clears_state(auth_client, error, expected, caplog):
    client, provider = auth_client
    state, _ = begin_login(client, provider)
    response = client.get("/auth/callback", params={"state": state, "error": error,
                                                  "error_description": "PRIVATE_PROVIDER_ERROR"})
    assert response.headers["location"] == "/?auth_error=" + expected
    assert "PRIVATE_PROVIDER_ERROR" not in response.text
    assert "PRIVATE_PROVIDER_ERROR" not in caplog.text
    assert "miem_session" not in client.cookies
    assert client.get("/auth/me").json()["authenticated"] is False


@pytest.mark.parametrize("claims", [
    {"nonce": "wrong"}, {"iss": "https://evil.example"}, {"aud": "another-client"},
    {"exp": 1}, {"sub": ""},
])
def test_invalid_id_token_claims_cannot_create_session(auth_client, claims):
    client, provider = auth_client
    provider.claims = claims
    response = finish_login(client, provider)
    assert response.headers["location"] == "/?auth_error=failed"
    assert client.get("/auth/me").json()["authenticated"] is False


@pytest.mark.parametrize("failure", ["network", "token", "json", "signature", "missing_id_token"])
def test_provider_failures_cannot_create_session(auth_client, failure, caplog):
    client, provider = auth_client
    provider.failure = failure
    response = finish_login(client, provider)
    assert response.headers["location"] == "/?auth_error=failed"
    assert "PRIVATE_PROVIDER_ERROR" not in response.text + caplog.text
    assert client.get("/auth/me").json()["authenticated"] is False


def test_discovery_failure_keeps_search_public(auth_client):
    client, provider = auth_client
    provider.failure = "discovery"
    response = client.get("/auth/login")
    assert response.headers["location"] == "/?auth_error=failed"
    assert client.post("/theses/search", json={"query": "Поиск"}).status_code == 200


def test_logout_requires_csrf_but_not_admin_and_stays_local(auth_client):
    client, provider = auth_client
    assert finish_login(client, provider).headers["location"] == "/"
    csrf = client.get("/auth/me").json()["csrf_token"]
    assert client.get("/auth/logout").status_code == 405
    for path in ("/auth/login", "/auth/callback?error=access_denied", "/auth/callback?state=wrong&code=fake"):
        assert client.get(path).headers["location"] == "/"
        assert client.get("/auth/me").json()["authenticated"] is True
    for headers in ({}, {"X-CSRF-Token": "wrong"}, ADMIN_HEADERS):
        assert client.post("/auth/logout", headers=headers).status_code == 403
        assert client.get("/auth/me").json()["authenticated"] is True
    calls = provider.calls.copy()
    response = client.post("/auth/logout", headers={"X-CSRF-Token": csrf})
    assert response.status_code == 204
    assert "miem_session" not in client.cookies
    assert client.get("/auth/me").json()["authenticated"] is False
    assert provider.calls == calls
    assert client.post("/theses/search", json={"query": "Поиск"}).status_code == 200


def test_csrf_from_another_session_is_rejected(auth_client):
    client, provider = auth_client
    finish_login(client, provider)
    old_csrf = client.get("/auth/me").json()["csrf_token"]
    assert client.post("/auth/logout", headers={"X-CSRF-Token": old_csrf}).status_code == 204
    finish_login(client, provider)
    assert client.post("/auth/logout", headers={"X-CSRF-Token": old_csrf}).status_code == 403


def test_miem_login_does_not_grant_import_rights(auth_client):
    client, provider = auth_client
    app = client.app
    payload = {"cards": [card("replacement")]}
    finish_login(client, provider)
    assert client.put("/theses", json=payload).status_code == 403
    app.state.admin_token = TEST_ADMIN_TOKEN
    for headers in ({}, {"Authorization": "Bearer wrong"}):
        assert client.put("/theses", json=payload, headers=headers).status_code == 401
    app.state.storage.replace_cards.assert_not_called()
    assert client.post("/theses/search", json={"query": "Поиск"}).json()["results"][0]["id"] == "first"
    assert client.put("/theses", json=payload, headers=ADMIN_HEADERS).status_code == 200
    app.state.storage.replace_cards.assert_called_once()
    assert client.post("/theses/search", json={"query": "Поиск"}).json()["results"][0]["id"] == "replacement"
    csrf = client.get("/auth/me").json()["csrf_token"]
    assert client.post("/auth/logout", headers={"X-CSRF-Token": csrf}).status_code == 204


@pytest.mark.parametrize("partial", [False, True])
def test_unconfigured_login_is_explicit_and_search_stays_public(monkeypatch, partial):
    if partial:
        monkeypatch.setenv("KEYCLOAK_CLIENT_ID", "incomplete-config")
    app = create_app()
    app.state.storage = Mock()
    app.state.storage.load_supervisors.return_value = {}
    app.state.search_service = BM25SearchService.from_cards([Thesis.model_validate(card())])
    client = TestClient(app, follow_redirects=False)
    me = client.get("/auth/me").json()
    assert me["authenticated"] is False and me["login_available"] is False
    assert "не настроил" in me["message"]
    assert client.get("/auth/login").status_code == 503
    assert client.get("/auth/callback?code=fake&state=fake").headers["location"] == "/?auth_error=unavailable"
    assert client.post("/auth/logout").status_code == 403
    assert client.post("/theses/search", json={"query": "Поиск"}).status_code == 200
    assert client.put("/theses", json={"cards": [card()]}).status_code == 403


def test_local_http_requires_explicit_cookie_setting(auth_settings, monkeypatch):
    monkeypatch.setenv("KEYCLOAK_CALLBACK_URL", "http://localhost:8000/auth/callback")
    with pytest.raises(ValueError, match="KEYCLOAK_CALLBACK_URL"):
        create_app()
    monkeypatch.setenv("SESSION_COOKIE_SECURE", "false")
    app = create_app()
    app.state.oidc.client_kwargs["transport"] = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"authorization_endpoint": ISSUER + "/authorize"}))
    response = TestClient(app, follow_redirects=False).get("/auth/login")
    cookie = response.headers["set-cookie"].lower()
    assert "secure" not in cookie and "httponly" in cookie and "samesite=lax" in cookie
    assert CLIENT_SECRET not in repr(load_auth_settings())
    assert SESSION_SECRET not in repr(load_auth_settings())


def test_tampered_and_expired_cookies_are_anonymous(auth_client, monkeypatch):
    client, provider = auth_client
    finish_login(client, provider)
    cookie = client.cookies["miem_session"]
    client.cookies.clear()
    client.cookies.set("miem_session", "tampered" + cookie)
    assert client.get("/auth/me").json()["authenticated"] is False
    client.cookies.clear()
    client.cookies.set("miem_session", cookie)
    monkeypatch.setattr(TimestampSigner, "get_timestamp", lambda self: int(time()) + 3601)
    assert client.get("/auth/me").json()["authenticated"] is False
