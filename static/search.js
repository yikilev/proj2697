"use strict";

const form = document.querySelector("#search-form");
const query = document.querySelector("#query");
const button = document.querySelector("#search-button");
const results = document.querySelector("#results");
const section = document.querySelector("#results-section");
const status = document.querySelector("#status");
const error = document.querySelector("#error");
const count = document.querySelector("#result-count");
const hybrid = document.querySelector("#hybrid");
const hybridControl = document.querySelector("#hybrid-control");
const serviceNote = document.querySelector("#service-note");
const detail = document.querySelector("#detail");
const detailContent = document.querySelector("#detail-content");
let displayedSearch = null;

query.addEventListener("input", () => {
  document.querySelector("#counter").textContent = `${query.value.length} / 4000`;
  query.setCustomValidity("");
});

async function loadStats() {
  const stats = document.querySelector("#catalog-stats");
  try {
    const response = await fetch("/stats", { signal: AbortSignal.timeout(10000), cache: "no-store" });
    if (!response.ok) throw new Error("Статистика недоступна");
    const data = await response.json();
    stats.textContent = `Работ: ${data.works_count} · Преподавателей: ${data.supervisors_count}`;
  } catch {
    stats.textContent = "Не удалось загрузить статистику библиотеки.";
  }
}

async function checkService() {
  try {
    const response = await fetch("/health", { signal: AbortSignal.timeout(10000), cache: "no-store" });
    const health = await response.json();
    if (!response.ok || !health.index_loaded) {
      serviceNote.textContent = "Поиск пока недоступен. Обновите страницу позже.";
      return;
    }
    button.disabled = false;
    hybridControl.hidden = health.search_mode !== "hybrid";
    serviceNote.textContent = hybridControl.hidden ?
      "BM25 ищет совпадающие слова без учёта их форм. Попробуйте несколько формулировок." :
      "Доступен поиск по словам и по смыслу. Выберите нужный режим.";
    updateReplayButtons();
  } catch {
    serviceNote.textContent = "Не удалось проверить библиотеку. Обновите страницу.";
  }
}

function showStatus(title, hint) {
  status.hidden = false;
  status.replaceChildren();
  const heading = document.createElement("p");
  heading.textContent = title;
  const description = document.createElement("span");
  description.textContent = hint;
  status.append(heading, description);
}

function externalLink(address, label) {
  if (!address || !URL.canParse(address)) return null;
  const url = new URL(address);
  if (!["https:", "http:"].includes(url.protocol)) return null;
  const link = document.createElement("a");
  link.href = url.href;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.textContent = label;
  return link;
}

function renderSupervisor(supervisor) {
  const row = document.createElement("li");
  row.className = "card-row";
  const name = document.createElement("span");
  name.append(externalLink(supervisor.profile_url, supervisor.full_name) || supervisor.full_name);
  row.append(name, favoriteButton("supervisors", supervisor));
  return row;
}

function renderCard(work, showDetails = false) {
  const card = document.createElement("article");
  card.className = "card";
  const title = document.createElement("h3");
  title.textContent = work.title;
  const meta = document.createElement("p");
  meta.className = "card-meta";
  meta.textContent = [work.author || "Автор не указан", work.year == null ? "Год не указан" : `${work.year} г.`].join(" · ");
  card.append(title, meta);
  if (work.supervisors.length) {
    const label = document.createElement("strong");
    label.textContent = work.supervisors.length === 1 ? "Научный руководитель" : "Научные руководители";
    const supervisors = document.createElement("ul");
    supervisors.className = "supervisors";
    supervisors.append(...work.supervisors.map(renderSupervisor));
    card.append(label, supervisors);
  }
  if (work.abstract) {
    const abstract = document.createElement("p");
    abstract.className = "card-abstract";
    abstract.textContent = work.abstract;
    card.append(abstract);
  }
  const actions = document.createElement("div");
  actions.className = "card-row";
  if (showDetails) {
    const more = document.createElement("button");
    more.className = "secondary";
    more.textContent = "Подробнее";
    more.addEventListener("click", () => openDetail(work.id));
    actions.append(more);
  } else if (work.keywords.length) {
    const keywords = document.createElement("p");
    keywords.className = "card-meta";
    keywords.textContent = `Ключевые слова: ${work.keywords.join(", ")}`;
    card.append(keywords);
  }
  const link = externalLink(work.url, "Открыть оригинал работы");
  if (link) actions.append(link);
  actions.append(favoriteButton("theses", work));
  card.append(actions);
  return card;
}

async function openDetail(id) {
  detailContent.textContent = "Загружаем карточку…";
  detail.showModal();
  const controller = new AbortController();
  detail.addEventListener("close", () => controller.abort(), { once: true });
  try {
    const response = await fetch(`/theses/${encodeURIComponent(id)}`, {
      signal: AbortSignal.any([controller.signal, AbortSignal.timeout(10000)]),
    });
    if (!response.ok) throw new Error(`Не удалось загрузить карточку работы (HTTP ${response.status}).`);
    detailContent.replaceChildren(renderCard(await response.json()));
  } catch (failure) {
    if (controller.signal.aborted) return;
    detailContent.textContent = failure.name === "TimeoutError" ? "Сервер не ответил вовремя." :
      failure instanceof TypeError ? "Не удалось связаться с сервером." : failure.message;
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (button.disabled) return;
  const text = query.value.trim();
  if (!/[\p{L}\p{N}]/u.test(text)) {
    query.setCustomValidity("Введите тему: хотя бы одну букву или цифру.");
    query.reportValidity();
    return;
  }
  const mode = !hybridControl.hidden && hybrid.checked ? "hybrid" : "bm25";
  search({ query: text, search_mode: mode, top_k: 10 });
});

async function search(params) {
  button.disabled = true;
  button.textContent = "Ищем…";
  displayedSearch = null;
  updateSaveButton();
  updateReplayButtons();
  section.setAttribute("aria-busy", "true");
  results.replaceChildren();
  count.textContent = "";
  error.hidden = true;
  showStatus("Ищем подходящие работы…", "Пожалуйста, подождите.");
  try {
    const response = await fetch("/theses/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
      signal: AbortSignal.timeout(150000),
    });
    if (!response.ok) {
      if (response.status === 429) throw new Error("Слишком много запросов. Подождите минуту и попробуйте снова.");
      if ([413, 422].includes(response.status)) throw new Error("Проверьте запрос: от 1 до 4000 символов, включая хотя бы одну букву или цифру.");
      throw new Error("Сервис поиска временно недоступен. Попробуйте ещё раз позже.");
    }
    const data = await response.json();
    if (!Array.isArray(data.results)) throw new Error("Не удалось прочитать ответ поиска. Попробуйте ещё раз.");
    count.textContent = `Найдено: ${data.count}`;
    if (data.results.length === 0) {
      showStatus("Ничего не найдено", "Попробуйте другие ключевые слова или более короткое описание темы.");
    } else {
      status.hidden = true;
      for (const work of data.results) {
        const item = document.createElement("li");
        item.append(renderCard(work, true));
        results.append(item);
      }
    }
    displayedSearch = params;
    updateSaveButton();
  } catch (failure) {
    status.hidden = true;
    results.replaceChildren();
    count.textContent = "";
    error.textContent = failure.name === "TimeoutError" ? "Поиск занял слишком много времени. Попробуйте ещё раз позже." :
      failure instanceof TypeError ? "Не удалось связаться с сервером. Проверьте соединение и повторите поиск." : failure.message;
    error.hidden = false;
  } finally {
    button.disabled = false;
    button.textContent = "Найти работы";
    updateReplayButtons();
    section.setAttribute("aria-busy", "false");
  }
}

document.addEventListener("DOMContentLoaded", () => {
  checkService();
  loadStats();
});
