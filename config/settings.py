"""Настройки процесса поверх .env из корня проекта."""

import os
import math
from dataclasses import dataclass, field

from psycopg.conninfo import conninfo_to_dict
from psycopg import ProgrammingError
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL", "NOTSET")


@dataclass(frozen=True)
class AuthSettings:
    issuer_url: str
    client_id: str
    client_secret: str = field(repr=False)
    callback_url: str
    session_secret: str = field(repr=False)
    cookie_secure: bool


def load_auth_settings() -> AuthSettings | None:
    values = {**dotenv_values(PROJECT_ROOT / ".env", interpolate=False), **os.environ}
    required = ("KEYCLOAK_ISSUER_URL", "KEYCLOAK_CLIENT_ID", "KEYCLOAK_CLIENT_SECRET",
                "KEYCLOAK_CALLBACK_URL", "SESSION_SECRET")
    if not all(values.get(name) for name in required):
        return None
    secure = values.get("SESSION_COOKIE_SECURE", "true")
    if secure is None or secure.lower() not in ("true", "false"):
        raise ValueError("SESSION_COOKIE_SECURE: допустимы true или false")
    cookie_secure = secure.lower() == "true"
    for name in ("KEYCLOAK_ISSUER_URL", "KEYCLOAK_CALLBACK_URL"):
        url = urlsplit(values[name])
        local_http = (name == "KEYCLOAK_CALLBACK_URL" and not cookie_secure
                      and url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1"))
        if (not url.hostname or url.username or url.password or url.query or url.fragment
                or (url.scheme != "https" and not local_http)):
            raise ValueError(f"{name}: требуется HTTPS URL; локальный callback допускает HTTP при SESSION_COOKIE_SECURE=false")
    if len(values["SESSION_SECRET"]) < 32:
        raise ValueError("SESSION_SECRET: требуется случайный секрет не менее 32 символов")
    return AuthSettings(
        issuer_url=values["KEYCLOAK_ISSUER_URL"].rstrip("/"),
        client_id=values["KEYCLOAK_CLIENT_ID"], client_secret=values["KEYCLOAK_CLIENT_SECRET"],
        callback_url=values["KEYCLOAK_CALLBACK_URL"], session_secret=values["SESSION_SECRET"],
        cookie_secure=cookie_secure,
    )


@dataclass(frozen=True)
class Settings:
    database_url: str = field(repr=False)
    log_level: str
    admin_token: str | None = field(default=None, repr=False)
    ollama_enabled: bool = False
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_timeout_seconds: float = 120.0


def load_settings() -> Settings:
    values = {**dotenv_values(PROJECT_ROOT / ".env", interpolate=False), **os.environ}
    log_level = values.get("LOG_LEVEL", "INFO")
    if log_level is None:
        raise ValueError("LOG_LEVEL: требуется значение")
    log_level = log_level.upper()
    if log_level not in LOG_LEVELS:
        raise ValueError(f"LOG_LEVEL: допустимы {', '.join(LOG_LEVELS)}")

    database_url = values.get("DATABASE_URL")
    if not database_url or not database_url.startswith(("postgresql://", "postgres://")):
        raise ValueError("DATABASE_URL: требуется PostgreSQL URL")
    try:
        conninfo_to_dict(database_url)
    except ProgrammingError:
        raise ValueError("DATABASE_URL: некорректный PostgreSQL URL") from None
    enabled = values.get("OLLAMA_ENABLED", "false")
    if enabled is None or enabled.lower() not in ("true", "false"):
        raise ValueError("OLLAMA_ENABLED: допустимы true или false")
    base_url = values.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    if not base_url:
        raise ValueError("OLLAMA_BASE_URL: требуется локальный HTTP-адрес Ollama")
    try:
        timeout = float(values.get("OLLAMA_TIMEOUT_SECONDS", "120"))
    except (ValueError, TypeError) as error:
        raise ValueError("OLLAMA_TIMEOUT_SECONDS: требуется число") from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("OLLAMA_TIMEOUT_SECONDS: требуется конечное положительное число")
    admin_token = values.get("ADMIN_TOKEN") or None
    if admin_token is not None and (len(admin_token) < 32 or not admin_token.isascii() or any(c.isspace() for c in admin_token)):
        raise ValueError("ADMIN_TOKEN: требуется не менее 32 ASCII-символов без пробелов")
    return Settings(
        database_url=database_url, log_level=log_level, ollama_enabled=enabled.lower() == "true",
        ollama_base_url=base_url, ollama_timeout_seconds=timeout,
        admin_token=admin_token,
    )
