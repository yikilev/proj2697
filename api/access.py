"""HTTP-граница: закрытая запись, ограничение публичного трафика и тела поиска."""

from collections import OrderedDict
import hmac
import math
import re
from time import monotonic

from starlette.requests import Request
from starlette.responses import JSONResponse

SEARCH_BODY_LIMIT = 32 * 1024
PUBLIC_REQUEST_LIMIT = 30
WINDOW_SECONDS = 60
MAX_CLIENTS = 10_000
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class PublicAccessMiddleware:
    def __init__(self, app):
        self.app = app
        self.clients = OrderedDict()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        path = request.url.path
        is_search = request.method == "POST" and path == "/theses/search"
        is_logout = request.method == "POST" and path == "/auth/logout"
        is_favorite = request.method in {"PUT", "DELETE"} and re.fullmatch(
            r"/me/favorites/(?:theses|supervisors)/[^/]+", path,
        )
        is_saved_search = (
            request.method == "POST" and path == "/me/saved-searches"
            or request.method == "DELETE" and re.fullmatch(r"/me/saved-searches/[^/]+", path)
        )
        secret = request.app.state.admin_token
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        authenticated = bool(secret) and scheme.lower() == "bearer" and hmac.compare_digest(token.encode(), secret.encode())

        async def reject(status, detail, headers=None):
            await JSONResponse({"detail": detail}, status_code=status, headers=headers)(scope, receive, send)

        # Личные изменения проверяют сессию и CSRF в маршруте.
        if request.method not in SAFE_METHODS and not (is_search or is_logout or is_favorite or is_saved_search):
            if not secret:
                await reject(403, "Административные операции отключены")
                return
            if not authenticated:
                await reject(401, "Требуется авторизация администратора", {"WWW-Authenticate": "Bearer"})
                return

        if not authenticated and (path in {"/health", "/stats", "/theses"} or path.startswith("/theses/")):
            now = monotonic()
            while self.clients and next(iter(self.clients.values()))[0] <= now:
                self.clients.popitem(last=False)
            host = request.client.host if request.client else "unknown"
            if host not in self.clients:
                if len(self.clients) >= MAX_CLIENTS:
                    await reject(429, "Слишком много запросов. Повторите через минуту.", {"Retry-After": "60"})
                    return
                self.clients[host] = [now + WINDOW_SECONDS, 0]
            bucket = self.clients[host]
            if bucket[1] >= PUBLIC_REQUEST_LIMIT:
                await reject(429, "Слишком много запросов. Повторите позже.",
                             {"Retry-After": str(max(1, math.ceil(bucket[0] - now)))})
                return
            bucket[1] += 1

        if is_search:
            # Считаем реально полученные байты, включая chunked без Content-Length.
            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                body.extend(message.get("body", b""))
                if len(body) > SEARCH_BODY_LIMIT:
                    await reject(413, "Тело поискового запроса не должно превышать 32 КиБ")
                    return
                if not message.get("more_body", False):
                    break

            async def buffered_receive():
                return {"type": "http.request", "body": bytes(body), "more_body": False}

            await self.app(scope, buffered_receive, send)
            return
        await self.app(scope, receive, send)
