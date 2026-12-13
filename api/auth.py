"""Вход МИЭМ через OIDC; локальная сессия не даёт прав администратора."""

import hmac
import secrets
from typing import Annotated

from authlib.common.errors import AuthlibBaseError
from authlib.integrations.starlette_client import OAuth, OAuthError
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from httpx2 import HTTPError
from joserfc.errors import JoseError
from starlette.middleware.sessions import SessionMiddleware
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from config.settings import load_auth_settings


router = APIRouter(prefix="/auth", tags=["auth"])
AUTH_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
UNAVAILABLE = "Вход через МИЭМ недоступен: администратор ещё не настроил Keycloak. Поиск работает без входа."


def configure_auth(app: FastAPI) -> None:
    settings = load_auth_settings()
    app.state.oidc = None
    app.state.auth_settings = settings
    if settings is None:
        return
    app.state.oidc = OAuth().register(
        name="miem", client_id=settings.client_id, client_secret=settings.client_secret,
        server_metadata_url=settings.issuer_url + "/.well-known/openid-configuration",
        client_kwargs={"scope": "openid profile", "timeout": 10.0},
    )
    app.add_middleware(
        SessionMiddleware, secret_key=settings.session_secret, session_cookie="miem_session",
        max_age=3600, same_site="lax", https_only=settings.cookie_secure,
    )


@router.get("/login")
async def login(request: Request):
    if request.app.state.oidc is None:
        return HTMLResponse(f'<p>{UNAVAILABLE}</p><a href="/">Вернуться к поиску</a>',
                            status_code=503, headers=AUTH_HEADERS)
    if request.session.get("user"):
        return RedirectResponse("/", status_code=303, headers=AUTH_HEADERS)
    request.session.clear()
    try:
        response = await request.app.state.oidc.authorize_redirect(
            request, request.app.state.auth_settings.callback_url,
        )
    except (AuthlibBaseError, HTTPError, ValueError):
        request.session.clear()
        return RedirectResponse("/?auth_error=failed", status_code=303, headers=AUTH_HEADERS)
    response.headers.update(AUTH_HEADERS)
    return response


@router.get("/callback")
async def callback(request: Request):
    if request.app.state.oidc is None:
        return RedirectResponse("/?auth_error=unavailable", status_code=303, headers=AUTH_HEADERS)
    # Сторонний GET на callback не должен завершать уже существующую сессию.
    if request.session.get("user"):
        return RedirectResponse("/", status_code=303, headers=AUTH_HEADERS)
    try:
        # Authlib проверяет state, подпись, issuer, audience, срок ID token и nonce.
        token = await request.app.state.oidc.authorize_access_token(
            request, claims_options={"iss": {"essential": True,
                                           "value": request.app.state.auth_settings.issuer_url}},
        )
        userinfo = token.get("userinfo")
        if (not token.get("id_token") or not userinfo
                or not isinstance(userinfo.get("sub"), str) or not userinfo["sub"]):
            raise OAuthError(error="invalid_userinfo")
        name = userinfo.get("name") or userinfo.get("preferred_username") or userinfo["sub"]
        if not isinstance(name, str) or len(userinfo["sub"]) > 255:
            raise OAuthError(error="invalid_userinfo")
        user = {"sub": userinfo["sub"], "name": name[:200]}
    except (AuthlibBaseError, JoseError, HTTPError, ValueError) as error:
        request.session.clear()
        code = "cancelled" if isinstance(error, OAuthError) and error.error == "access_denied" else "failed"
        return RedirectResponse(f"/?auth_error={code}", status_code=303, headers=AUTH_HEADERS)
    # Удаляем временные state/nonce Authlib. Никакие токены провайдера не сохраняются.
    request.session.clear()
    request.session.update(user=user, csrf_token=secrets.token_urlsafe(32))
    return RedirectResponse("/", status_code=303, headers=AUTH_HEADERS)


@router.get("/me")
async def me(request: Request):
    enabled = request.app.state.oidc is not None
    user = request.session.get("user") if enabled else None
    return JSONResponse({
        "authenticated": user is not None, "user": user, "login_available": enabled,
        "message": None if enabled else UNAVAILABLE,
        "csrf_token": request.session.get("csrf_token") if user else None,
    }, headers=AUTH_HEADERS)


def session_owner(request: Request) -> str:
    user = request.session.get("user") if request.app.state.oidc is not None else None
    if user is None:
        raise HTTPException(401, "Требуется вход", headers=AUTH_HEADERS)
    return user["sub"]


def valid_csrf(request: Request) -> bool:
    expected = request.session.get("csrf_token") if request.app.state.oidc is not None else None
    supplied = request.headers.get("x-csrf-token", "")
    return bool(expected) and hmac.compare_digest(expected.encode(), supplied.encode())


Owner = Annotated[str, Depends(session_owner)]


def write_owner(request: Request, owner: Owner) -> str:
    if not valid_csrf(request):
        raise HTTPException(403, "Требуется CSRF-токен текущей сессии", headers=AUTH_HEADERS)
    return owner


WriteOwner = Annotated[str, Depends(write_owner)]


@router.post("/logout")
async def logout(request: Request):
    if not valid_csrf(request):
        return JSONResponse({"detail": "Не удалось подтвердить выход. Обновите страницу и повторите."},
                            status_code=403, headers=AUTH_HEADERS)
    request.session.clear()
    return Response(status_code=204, headers=AUTH_HEADERS)
