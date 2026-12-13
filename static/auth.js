"use strict";

const loginButton = document.querySelector("#login-button");
const logoutButton = document.querySelector("#logout-button");
const userName = document.querySelector("#user-name");
const authNote = document.querySelector("#auth-note");
let csrfToken = null;

const authMessages = {
  cancelled: "Вход через МИЭМ отменён. Можно повторить попытку или продолжить поиск без входа.",
  failed: "Не удалось войти через МИЭМ. Повторите вход; если ошибка сохраняется, обратитесь к администратору.",
  unavailable: "Вход через МИЭМ пока не настроен. Поиск работает без входа.",
};
const pageUrl = new URL(window.location.href);
const callbackMessage = authMessages[pageUrl.searchParams.get("auth_error")];
if (pageUrl.searchParams.has("auth_error")) {
  pageUrl.searchParams.delete("auth_error");
  window.history.replaceState(null, "", pageUrl);
}

async function checkAuth(message = "") {
  try {
    const response = await fetch("/auth/me", { cache: "no-store", signal: AbortSignal.timeout(10000) });
    if (!response.ok) throw new Error("auth_unavailable");
    const auth = await response.json();
    csrfToken = auth.csrf_token;
    userName.textContent = auth.user ? auth.user.name : "";
    userName.hidden = !auth.authenticated;
    logoutButton.hidden = !auth.authenticated;
    loginButton.hidden = auth.authenticated;
    loginButton.disabled = !auth.login_available;
    authNote.textContent = message || auth.message || "";
    if (auth.authenticated) loadPersonalLists();
  } catch {
    loginButton.disabled = true;
    authNote.textContent = "Не удалось проверить вход. Обновите страницу. Поиск доступен без входа.";
  }
}

loginButton.addEventListener("click", () => window.location.assign("/auth/login"));
logoutButton.addEventListener("click", async () => {
  logoutButton.disabled = true;
  try {
    const response = await fetch("/auth/logout", {
      method: "POST", headers: { "X-CSRF-Token": csrfToken || "" },
      signal: AbortSignal.timeout(10000),
    });
    if (!response.ok) throw new Error("logout_failed");
    csrfToken = null;
    clearPersonalLists();
    await checkAuth("Вы вышли из этого приложения.");
  } catch {
    authNote.textContent = "Не удалось выйти. Обновите страницу и повторите попытку.";
  } finally {
    logoutButton.disabled = false;
  }
});

checkAuth(callbackMessage);
