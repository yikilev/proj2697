"use strict";

const personal = document.querySelector("#personal");
const personalError = document.querySelector("#personal-error");
const savedList = document.querySelector("#saved-searches");
const saveButton = document.querySelector("#save-search");
const favorites = { theses: null, supervisors: null };
const pendingFavorites = new Set();
let savedSearches = null;
let savingSearch = false;

async function personalRequest(path, method = "GET", body) {
  const headers = {};
  if (method !== "GET") headers["X-CSRF-Token"] = csrfToken;
  if (body) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    method, headers, body: JSON.stringify(body), cache: "no-store", signal: AbortSignal.timeout(10000),
  });
  if (!response.ok) {
    if (response.status === 401 || response.status === 403) {
      throw new Error("Не удалось подтвердить сессию. Обновите страницу и войдите снова.");
    }
    if (response.status === 404) throw new Error("Объект не найден в каталоге.");
    throw new Error(`Ошибка личного списка (HTTP ${response.status}). Повторите попытку позже.`);
  }
  if (response.status !== 204) return response.json();
}

function showPersonalError(failure) {
  personalError.textContent = failure.name === "TimeoutError" ? "Сервер не ответил вовремя." :
    failure instanceof TypeError ? "Не удалось связаться с сервером." : failure.message;
  personalError.hidden = false;
  personalError.scrollIntoView({ block: "nearest" });
}

async function loadPersonalLists() {
  try {
    const [theses, supervisors, searches] = await Promise.all([
      personalRequest("/me/favorites/theses"),
      personalRequest("/me/favorites/supervisors"),
      personalRequest("/me/saved-searches"),
    ]);
    if (!csrfToken) return;
    favorites.theses = new Map(theses.map(work => [work.id, work]));
    favorites.supervisors = new Map(supervisors.map(person => [String(person.id), person]));
    savedSearches = searches;
    renderFavorites("theses");
    renderFavorites("supervisors");
    updateFavoriteButtons();
    savedList.replaceChildren(...searches.map(renderSavedSearch));
    updateReplayButtons();
    updateSaveButton();
    personal.hidden = false;
  } catch (failure) {
    if (csrfToken) showPersonalError(failure);
  }
}

function clearPersonalLists() {
  personal.hidden = true;
  personalError.hidden = true;
  favorites.theses = null;
  favorites.supervisors = null;
  savedSearches = null;
  for (const list of personal.querySelectorAll("ul.results")) list.replaceChildren();
  updateFavoriteButtons();
  updateSaveButton();
}

function renderFavorites(kind) {
  const list = document.querySelector(`#favorite-${kind}`);
  list.replaceChildren();
  for (const item of favorites[kind].values()) {
    if (kind === "supervisors") {
      list.append(renderSupervisor(item));
    } else {
      const row = document.createElement("li");
      row.append(renderCard(item));
      list.append(row);
    }
  }
}

function updateFavoriteButton(control) {
  const list = favorites[control.dataset.kind];
  control.hidden = !list;
  if (!list) return;
  const saved = list.has(control.dataset.id);
  control.disabled = pendingFavorites.has(`${control.dataset.kind}/${control.dataset.id}`);
  control.setAttribute("aria-pressed", String(saved));
  control.textContent = saved ? "Убрать из избранного" : "В избранное";
}

function updateFavoriteButtons() {
  for (const control of document.querySelectorAll(".favorite")) updateFavoriteButton(control);
}

function favoriteButton(kind, item) {
  const control = document.createElement("button");
  control.className = "secondary favorite";
  control.dataset.kind = kind;
  control.dataset.id = item.id;
  updateFavoriteButton(control);
  control.addEventListener("click", async () => {
    const list = favorites[kind];
    const id = control.dataset.id;
    const key = `${kind}/${id}`;
    const saved = list.has(id);
    personalError.hidden = true;
    pendingFavorites.add(key);
    updateFavoriteButtons();
    try {
      await personalRequest(`/me/favorites/${kind}/${encodeURIComponent(id)}`, saved ? "DELETE" : "PUT");
      if (!csrfToken) return;
      if (saved) list.delete(id);
      else list.set(id, item);
      renderFavorites(kind);
    } catch (failure) {
      if (detail.open) detail.close();
      showPersonalError(failure);
    } finally {
      pendingFavorites.delete(key);
      updateFavoriteButtons();
    }
  });
  return control;
}

function updateSaveButton() {
  saveButton.hidden = !displayedSearch || !savedSearches;
  if (saveButton.hidden) return;
  const saved = savedSearches.some(item => item.query === displayedSearch.query &&
    item.search_mode === displayedSearch.search_mode && item.top_k === displayedSearch.top_k);
  saveButton.textContent = saved ? "Поиск сохранён" : "Сохранить поиск";
  saveButton.disabled = saved || savingSearch;
}

saveButton.addEventListener("click", async () => {
  personalError.hidden = true;
  savingSearch = true;
  updateSaveButton();
  try {
    const saved = await personalRequest("/me/saved-searches", "POST", displayedSearch);
    if (!csrfToken) return;
    savedSearches.unshift(saved);
    savedList.prepend(renderSavedSearch(saved));
    updateReplayButtons();
  } catch (failure) {
    showPersonalError(failure);
  } finally {
    savingSearch = false;
    updateSaveButton();
  }
});

function updateReplayButtons() {
  for (const replay of savedList.querySelectorAll(".replay")) {
    replay.disabled = button.disabled || (replay.dataset.mode === "hybrid" && hybridControl.hidden);
  }
}

function renderSavedSearch(saved) {
  const row = document.createElement("li");
  row.className = "card-row";
  const label = document.createElement("span");
  label.textContent = `${saved.query} · ${saved.search_mode} · до ${saved.top_k}`;
  const replay = document.createElement("button");
  replay.className = "secondary replay";
  replay.dataset.mode = saved.search_mode;
  replay.textContent = "Повторить";
  replay.addEventListener("click", () => {
    query.value = saved.query;
    query.dispatchEvent(new Event("input"));
    hybrid.checked = saved.search_mode === "hybrid";
    search({ query: saved.query, search_mode: saved.search_mode, top_k: saved.top_k });
    section.scrollIntoView({ block: "start" });
  });
  const remove = document.createElement("button");
  remove.className = "secondary";
  remove.textContent = "Удалить";
  remove.addEventListener("click", async () => {
    personalError.hidden = true;
    remove.disabled = true;
    try {
      await personalRequest(`/me/saved-searches/${saved.id}`, "DELETE");
      if (!csrfToken) return;
      savedSearches = savedSearches.filter(item => item.id !== saved.id);
      row.remove();
      updateSaveButton();
    } catch (failure) {
      remove.disabled = false;
      showPersonalError(failure);
    }
  });
  row.append(label, replay, remove);
  return row;
}
