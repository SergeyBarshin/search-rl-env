"use strict";

const $ = (id) => document.getElementById(id);
let settings = null;
let runId = null;
let stream = null;
let busy = false;
let startedAt = 0;
let waitingAt = 0;
let elapsedTimer = null;
let tokens = 0;
let searches = 0;
let sqlCalls = 0;
let lastSequence = 0;
let cancelRequested = false;
const toolRows = new Map();
const modelRows = new Map();

function element(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value !== undefined) node.textContent = String(value);
  return node;
}

function mode() { return document.querySelector('input[name="mode"]:checked').value; }
function seconds(value) { return `${value.toFixed(1)} с`; }
function clock(value) { return `${Math.floor(value / 60).toString().padStart(2, "0")}:${Math.floor(value % 60).toString().padStart(2, "0")}`; }
function formatNumber(value) { return value == null ? "—" : new Intl.NumberFormat("ru-RU").format(value); }
function timing(value) { return value == null ? 'нет данных' : value < 1 ? `${(value * 1000).toFixed(1)} мс` : `${value.toFixed(3)} с`; }

function setStatus(text, kind) {
  $("status").className = `status ${kind}`;
  $("status").replaceChildren(element("span", "dot"), document.createTextNode(text));
}

function setBusy(value) {
  busy = value;
  $("start-button").disabled = value;
  $("stop-button").hidden = !value;
  $("stop-button").disabled = false;
  $("stop-button").replaceChildren(element("span", "", "■"), document.createTextNode("Остановить"));
  for (const input of $("run-form").querySelectorAll("input, textarea, select")) input.disabled = value;
  if (!value) {
    clearInterval(elapsedTimer);
    $("waiting").hidden = true;
    updateMode();
  }
}

function waitFor(label) {
  $("waiting-label").textContent = label;
  $("waiting-time").textContent = "";
  $("waiting").hidden = false;
  waitingAt = Date.now();
}

function row(title, marker, meta = "", kind = "") {
  const wrapper = element("div", `activity-row ${kind}`);
  wrapper.append(element("span", "event-marker", marker));
  const top = element("div", "event-top");
  const heading = element("span", "event-title", title);
  const metadata = element("span", "event-meta", meta);
  top.append(heading, metadata);
  wrapper.append(top);
  $("activity").append(wrapper);
  return { wrapper, heading, metadata };
}

function documentCard(hit, compact = false) {
  const card = element("div", compact ? "corpus-document" : "hit");
  const header = element("div", "hit-header");
  const id = element("span", "document-id");
  id.append(element("i", "document-icon"), document.createTextNode(hit.doc_id));
  header.append(id);
  if (!compact && hit.rank) header.append(element("span", "rank", `#${hit.rank}`));
  card.append(header, element("p", "", hit.snippet || ""));
  return card;
}

function sqlTable(columns, rows, truncated = false) {
  const wrapper = element('div', 'table-scroll');
  const table = element('table', 'sql-table');
  const head = element('thead');
  const headings = element('tr');
  for (const column of columns) headings.append(element('th', '', column));
  head.append(headings);
  const body = element('tbody');
  for (const values of rows) {
    const tr = element('tr');
    for (const value of values) tr.append(element('td', '', value === null ? 'NULL' : String(value)));
    body.append(tr);
  }
  table.append(head, body);
  wrapper.append(table);
  wrapper.append(element('p', 'field-hint', `${rows.length} строк${truncated ? ' · результат обрезан' : ''}`));
  return wrapper;
}

function showToolCounts() { $('searches-value').textContent = `${searches} / ${sqlCalls}`; }

function renderProfile(profile) {
  if (!profile) return;
  $('profile-section').hidden = false;
  $('profile-total').textContent = timing(profile.wall_seconds);
  $('profile-bar').replaceChildren();
  $('profile-breakdown').replaceChildren();
  const phases = [
    ['setup_seconds', 'Запуск среды', 'setup'], ['model_seconds', 'Запросы модели', 'model'],
    ['tools_seconds', 'Инструменты', 'tools'], ['finalize_seconds', 'Финализация', 'finalize'],
    ['scoring_seconds', 'Оценка', 'scoring'], ['other_seconds', 'Обвязка и завершение', 'other'],
  ];
  for (const [key, label, color] of phases) {
    const segment = element('span', `profile-segment ${color}`);
    segment.style.width = `${Math.min(100, 100 * profile[key] / Math.max(profile.wall_seconds, 0.000001))}%`;
    segment.title = `${label}: ${timing(profile[key])}`;
    $('profile-bar').append(segment);
    const item = element('div', 'profile-value');
    item.append(element('span', `profile-key ${color}`, label), element('strong', '', timing(profile[key])));
    $('profile-breakdown').append(item);
  }
}

function renderHttp(entry, profile, live = false) {
  if (!entry || !profile) return;
  if (!live) { entry.latestHttp = profile; entry.httpAt = Date.now(); }
  if (!entry.http) {
    entry.http = element('details', 'http-profile');
    entry.wrapper.append(entry.http);
  }
  entry.http.replaceChildren(element('summary', '', `HTTP-профиль · ${profile.status_code || 'ожидание ответа'} · ${timing(profile.duration_seconds)}`));
  const values = element('div', 'http-values');
  for (const [label, value] of [
    ['Подготовка запроса', profile.request_prepare_seconds], ['До транспорта (HTTPX / пул)', profile.time_to_transport_seconds],
    ['До заголовков', profile.time_to_headers_seconds], ['До первого байта тела', profile.time_to_first_body_byte_seconds],
    ['Чтение тела', profile.body_read_seconds], ['Разбор JSON', profile.decode_seconds],
  ]) {
    const line = element('div');
    line.append(element('span', '', label), element('strong', '', timing(value)));
    values.append(line);
  }
  for (const phase of profile.phases) {
    const line = element('div', 'http-phase');
    line.append(element('code', '', phase.name), element('span', '', `${timing(phase.duration_seconds)} · ${phase.status}`));
    values.append(line);
  }
  for (const [name, value] of Object.entries(profile.provider_timing_seconds || {})) {
    const line = element('div', 'http-phase');
    line.append(element('code', '', `Server-Timing: ${name}`), element('span', '', timing(value)));
    values.append(line);
  }
  values.append(element('p', 'profile-note', `${profile.connection_reused === true ? 'Соединение переиспользовано' : profile.connection_reused === false ? 'Новое соединение' : 'Нет транспортных данных о соединении'} · отправлено ${formatNumber(profile.request_bytes)} Б · декодированное тело ${formatNumber(profile.response_bytes)} Б`));
  values.append(element('code', 'request-id', `request_id: ${profile.request_id}${profile.provider_request_id ? ' · provider: ' + profile.provider_request_id : ''}`));
  values.append(element('p', 'profile-note', 'Первый байт готового JSON — не TTFT. Очередь и генерация отдельно видны только если API сообщает Server-Timing.'));
  entry.http.append(values);
}

function renderMessage(entry, message) {
  if (!message || entry.hasMessage) return;
  entry.hasMessage = true;
  const parts = message.reasoning_details || [];
  const reasoning = message.reasoning || message.reasoning_content ||
    parts.filter(part => part.type === "reasoning.text").map(part => part.text).join("\n");
  const summary = parts.filter(part => part.type === "reasoning.summary").map(part => part.summary).join("\n");
  for (const [label, text] of [["Reasoning модели", reasoning], ["Сводка reasoning", summary], ["Сообщение модели", message.content]]) {
    if (typeof text === "string" && text.length) {
      entry.wrapper.append(element("p", "event-description", label), element("pre", "tool-arguments", text));
    }
  }
}

function renderProgress(event) {
  const { kind, step, details } = event;
  if (kind === 'episode_phase') {
    const names = { boot: 'Запускаем runtime…', setup: 'Подготавливаем среду…',
      agent: 'Запускаем программу агента…', finalize: 'Завершаем эпизод…', scoring: 'Вычисляем оценку…' };
    if (details.status === 'started') waitFor(names[details.phase] || details.phase);
  } else if (kind === 'episode_finished') {
    renderProfile(details.profile);
  } else if (kind === 'model_progress') {
    renderHttp(modelRows.get(step), details.http_profile);
    if (details.status === 'started') {
      const phase = details.phase.split('.').pop();
      const names = { request: 'Готовим HTTP-запрос…', connect_tcp: 'Открываем TCP-соединение (включая DNS)…',
        start_tls: 'Устанавливаем TLS…', send_request_headers: 'Отправляем заголовки…',
        send_request_body: 'Отправляем запрос модели…', receive_response_headers: 'Ждём заголовки ответа API…',
        receive_response_body: 'Читаем ответ API…', response_closed: 'Закрываем HTTP-ответ…' };
      waitFor(names[phase] || `HTTP: ${phase}…`);
    }
    if (details.http_profile.status === 'failed' || details.http_profile.status === 'cancelled') {
      const entry = modelRows.get(step);
      if (entry) entry.wrapper.classList.add('problem');
    }
  } else if (kind === "model_started") {
    $("steps-value").textContent = step;
    modelRows.set(step, row(`Шаг ${step} · запрос к модели`, String(step), `max_tokens ${details.max_output_tokens}`));
    waitFor("Ожидаем ответ модели…");
  } else if (kind === "model_finished") {
    const entry = modelRows.get(step);
    if (entry) {
      entry.heading.textContent = `Шаг ${step} · модель ответила`;
      entry.metadata.textContent = seconds(details.duration_seconds);
      const counts = [`${formatNumber(details.usage.prompt_tokens)} входных`, `${formatNumber(details.usage.completion_tokens)} выходных`];
      if (details.usage.prompt_tokens_details?.cached_tokens != null) counts.push(`${formatNumber(details.usage.prompt_tokens_details.cached_tokens)} из кеша`);
      if (details.usage.completion_tokens_details?.reasoning_tokens != null) counts.push(`${formatNumber(details.usage.completion_tokens_details.reasoning_tokens)} reasoning`);
      entry.wrapper.append(element("p", "event-description", `${details.model || "Модель"} · ${counts.join(' · ')} токенов`));
      renderMessage(entry, details.message);
      renderHttp(entry, details.http_profile);
    }
    if (details.usage.completion_tokens != null) tokens += details.usage.completion_tokens;
    $("tokens-value").textContent = formatNumber(tokens);
  } else if (kind === "tool_started") {
    const entry = row("Вызов инструмента", "↗", "", "tool");
    entry.heading.replaceChildren(element("span", "tool-name", details.name));
    let argumentsText = details.arguments;
    try {
      const args = JSON.parse(details.arguments);
      argumentsText = details.name === "search" && typeof args?.query === "string" ? args.query : JSON.stringify(args, null, 2);
    } catch { /* Сохраняем исходные аргументы ошибочного вызова. */ }
    entry.wrapper.append(element("code", "tool-arguments", argumentsText));
    const key = `${step}:${details.name}`;
    if (!toolRows.has(key)) toolRows.set(key, []);
    toolRows.get(key).push(entry);
    waitFor(`Выполняем ${details.name}…`);
  } else if (kind === "tool_finished") {
    const key = `${step}:${details.name}`;
    const entry = toolRows.get(key)?.shift() || row(details.name, "↗", "", "tool");
    const result = details.result;
    entry.metadata.textContent = timing(details.duration_seconds);
    if (result.ok === false) {
      entry.wrapper.classList.add("problem");
      entry.wrapper.append(element("p", "error-message", `${result.error?.code || "tool_error"}: ${result.error?.message || "Ошибка инструмента"}`));
    } else if (details.name === "search") {
      searches += 1;
      showToolCounts();
      const hits = element("div", "tool-result");
      for (const hit of result.hits || []) hits.append(documentCard(hit));
      if (!result.hits?.length) hits.append(element("p", "event-description", "Поиск не вернул документов."));
      entry.wrapper.append(hits);
    } else if (details.name === 'sql') {
      sqlCalls += 1;
      showToolCounts();
      entry.wrapper.append(sqlTable(result.columns || [], result.rows || [], result.truncated));
    } else if (details.name === "python") {
      entry.wrapper.append(element("pre", "tool-arguments", JSON.stringify({
        value: result.value,
        stdout: result.stdout,
      }, null, 2)));
    } else {
      entry.wrapper.append(element("p", "tool-finished", "Выбор принят. Эпизод завершён."));
    }
  }
}

function finish(data) {
  const result = data.result;
  setBusy(false);
  const cancelled = result.error?.code === "interrupted";
  if (cancelled) setStatus("Остановлен", "cancelled");
  else if (result.stop_reason === "finished") setStatus("Завершён", "finished");
  else if (result.truncated) setStatus("Бюджет исчерпан", "limited");
  else setStatus("Ошибка эпизода", "error");
  $("steps-value").textContent = result.trajectory.length;
  searches = result.search_calls; sqlCalls = result.sql_calls || 0; showToolCounts();
  $("tokens-value").textContent = formatNumber(result.usage.completion_tokens);
  $("time-value").textContent = clock(result.duration_seconds);
  renderProfile(result.profile);
  const replies = result.history.filter(message => message.role === "assistant");
  for (const step of result.trajectory) {
    const entry = modelRows.get(step.step);
    if (entry && step.step > 0) renderMessage(entry, replies[step.step - 1]);
    renderHttp(entry, step.http_profile);
  }
  $("result-section").hidden = false;
  $("result-heading").textContent = cancelled ? "Эпизод остановлен" : result.truncated ? "Остановка по бюджету" : "Выбранные документы";
  $("result-count").textContent = result.selected_document_ids.length;
  if (result.answer !== null && result.answer !== undefined) {
    $('answer-section').hidden = false;
    for (const value of result.answer) $('answer-values').append(element('span', 'answer-chip', value));
    if (!result.answer.length) $('answer-values').append(element('p', 'empty-result', 'Подходящих заказов нет.'));
    $('result-heading').textContent = 'Документы из траектории';
  }
  const discovered = new Map((selectedScenario()?.hits || settings?.hits || []).map((hit) => [hit.doc_id, hit]));
  for (const turn of result.trajectory) for (const action of turn.actions) for (const hit of action.result.hits || []) discovered.set(hit.doc_id, hit);
  for (const [index, id] of result.selected_document_ids.entries()) $("result-documents").append(documentCard({ ...discovered.get(id), doc_id: id, rank: index + 1 }));
  if (!result.selected_document_ids.length) $("result-documents").append(element("p", "empty-result", cancelled ? "Частичная траектория сохранена." : "Финальный список пуст. Полученные документы доступны в траектории."));
  if (result.error) {
    $("result-error").textContent = `${result.error.code}: ${result.error.message}`;
    $("result-error").hidden = false;
  }
  $("save-label").textContent = cancelled ? "Частичный результат сохранён" : "Результат сохранён";
  $("saved-path").textContent = data.saved_to;
  $("download").href = data.download_url;
  $('download-events').hidden = !data.events_url || Boolean(data.logging_error);
  if (data.events_url) $('download-events').href = data.events_url;
  $("result-footer").hidden = false;
  $("json-section").hidden = false;
  $("result-json").textContent = JSON.stringify(result, null, 2);
  const cost = result.usage.cost;
  $("cost-label").textContent = result.model_metadata.adapter === "mock" ? "Мок · токены условные, стоимость $0" : cost == null ? "Стоимость не указана провайдером" : `Стоимость по usage: $${cost.toFixed(5)}`;
}

function handleEvent(event) {
  if (event.seq <= lastSequence) return;
  lastSequence = event.seq;
  if (event.type === "progress") renderProgress(event.data);
  else if (event.type === "complete") {
    stream.close();
    finish(event.data);
  } else if (event.type === "error" || event.type === "cancelled") {
    stream.close();
    setBusy(false);
    setStatus(event.type === "cancelled" ? "Остановлен" : "Ошибка запуска", event.type === "cancelled" ? "cancelled" : "error");
    row(event.data.message, "!", "", "problem");
  }
}

function reset() {
  if (stream) stream.close();
  runId = null;
  cancelRequested = false;
  lastSequence = 0; tokens = 0; searches = 0; sqlCalls = 0;
  toolRows.clear(); modelRows.clear();
  $("activity").replaceChildren();
  $("result-documents").replaceChildren();
  $('answer-values').replaceChildren();
  $('answer-section').hidden = true;
  for (const id of ["empty-state", "result-section", "result-footer", "json-section", "form-error", "result-error", 'profile-section', 'download-events']) $(id).hidden = true;
  $("json-section").open = false;
  $("activity").hidden = false;
  $("steps-value").textContent = "0";
  showToolCounts();
  $("tokens-value").textContent = "—";
  $("time-value").textContent = "00:00";
}

async function jsonRequest(url, body) {
  const response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Ошибка запроса: ${response.status}`);
  return data;
}

$("run-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) return;
  const optionalNumber = (id) => $(id).value.trim() ? Number($(id).value) : null;
  const body = { question: $("question").value, scenario: $('scenario').value, mode: mode(), model_id: $("model-id").value.trim(), max_steps: optionalNumber("max-steps"), max_output_tokens: optionalNumber("max-tokens"), max_tokens_per_step: Number($("per-step").value), request_timeout: Number($("timeout").value) };
  reset(); setBusy(true); setStatus("Выполняется", "running"); waitFor("Запускаем среду…");
  startedAt = Date.now();
  elapsedTimer = setInterval(() => {
    $("time-value").textContent = clock((Date.now() - startedAt) / 1000);
    $("waiting-time").textContent = `${Math.floor((Date.now() - waitingAt) / 1000)} с`;
    for (const entry of modelRows.values()) {
      const profile = entry.latestHttp;
      if (profile?.status !== 'running') continue;
      const elapsed = (Date.now() - entry.httpAt) / 1000;
      renderHttp(entry, { ...profile, duration_seconds: profile.duration_seconds + elapsed,
        phases: profile.phases.map((phase) => phase.status === 'running' ? { ...phase, duration_seconds: phase.duration_seconds + elapsed } : phase) }, true);
    }
  }, 500);
  try {
    const data = await jsonRequest("/api/runs", body);
    runId = data.id;
    history.replaceState(null, "", "?run=" + runId);
    stream = new EventSource(`/api/runs/${runId}/events`);
    stream.onmessage = (message) => handleEvent(JSON.parse(message.data));
    stream.onerror = () => {
      if (!busy) return;
      if (stream.readyState === EventSource.CLOSED) {
        setBusy(false);
        setStatus("Связь прервана", "error");
        $("form-error").textContent = "Поток событий закрыт. Проверьте сервер UI в терминале.";
        $("form-error").hidden = false;
      } else waitFor("Восстанавливаем поток событий…");
    };
    if (cancelRequested) await jsonRequest(`/api/runs/${runId}/cancel`, {});
  } catch (error) {
    setBusy(false); setStatus("Ошибка запуска", "error");
    $("form-error").textContent = error.message;
    $("form-error").hidden = false;
  }
});

$("stop-button").addEventListener("click", async () => {
  if (!busy) return;
  cancelRequested = true;
  $("stop-button").disabled = true;
  $("stop-button").textContent = "Останавливаем…";
  waitFor("Сохраняем частичную траекторию…");
  if (!runId) return;
  try { await jsonRequest(`/api/runs/${runId}/cancel`, {}); }
  catch (error) {
    $("stop-button").disabled = false;
    $("form-error").textContent = error.message;
    $("form-error").hidden = false;
  }
});

$("run-form").addEventListener("invalid", (event) => {
  const details = event.target.closest("details");
  if (details) details.open = true;
}, true);

function updateMode() {
  const realData = Boolean(selectedScenario()?.real_data);
  const mock = document.querySelector('input[name="mode"][value="mock"]');
  mock.disabled = busy || realData;
  if (realData) document.querySelector('input[name="mode"][value="api"]').checked = true;
  const api = mode() === "api";
  $("api-fields").hidden = !api;
  $("mode-hint").textContent = realData ? "Поиск по локальному KILT, SQL по хоккейной базе. Нажатие «Запустить эпизод» вызывает API модели." : api ? "Модель выбирает запросы и момент завершения. Инструменты используют тестовые данные." : $('scenario').value === 'sql_rag' ? "Мок выполняет search → sql → ответ. Usage условный." : "Мок выполняет search → ответ. Usage условный.";
}

function selectedScenario() { return settings?.scenarios?.find((scenario) => scenario.id === $('scenario').value); }
function updateScenario(changeQuestion = true) {
  const scenario = selectedScenario();
  if (!scenario) return;
  if (changeQuestion) $('question').value = scenario.question;
  $('corpus-title').textContent = scenario.real_data ? "Wikipedia / KILT" : "Тестовый корпус";
  $('corpus-hint').textContent = scenario.real_data ? "Небольшой локальный снимок. Некоторые статьи отсутствуют." : "Выдача фиксирована для любого запроса.";
  $('corpus-count').textContent = scenario.documents ?? scenario.hits.length;
  $('corpus-documents').replaceChildren(...scenario.hits.map((hit) => documentCard(hit, true)));
  $('database-section').hidden = !scenario.sql_schema;
  if (scenario.sql_schema) {
    $('database-schema').textContent = scenario.sql_schema;
    $('database-title').textContent = scenario.real_data ? "Хоккейная SQLite-база" : "Тестовая SQL-база";
    $('database-hint').textContent = scenario.real_data ? "Локальный снимок · только чтение" : "SQLite в памяти · только чтение";
    $('database-count').hidden = !scenario.rows;
    $('database-rows').replaceChildren();
    if (scenario.rows) $('database-rows').append(sqlTable(scenario.columns, scenario.rows));
  }
  updateMode();
}
$('scenario').addEventListener('change', () => updateScenario());
for (const radio of document.querySelectorAll('input[name="mode"]')) radio.addEventListener("change", updateMode);
document.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter" && !busy) $("run-form").requestSubmit();
});

async function initialize() {
  try {
    const response = await fetch("/api/settings");
    if (!response.ok) throw new Error("Не удалось загрузить настройки UI.");
    settings = await response.json();
    $("model-id").value = settings.model_id;
    const realScenario = settings.scenarios.find(scenario => scenario.real_data);
    if (realScenario) {
      const option = element("option", "", realScenario.label);
      option.value = realScenario.id;
      $("scenario").append(option);
      $("scenario").value = realScenario.id;
      $("max-steps").value = "6";
      $("max-tokens").value = "4096";
    }
    updateScenario(Boolean(realScenario));
    const saved = new URLSearchParams(location.search).get("run");
    if (/^[a-f0-9]{32}$/.test(saved || "")) {
      reset();
      const base = "/api/runs/" + saved;
      const response = await fetch(base + "/result");
      if (response.ok) {
        const result = await response.json();
        $("question").value = result.task.question;
        const replies = result.history.filter(message => message.role === "assistant");
        for (const turn of result.trajectory) {
          if (turn.step > 0) {
            renderProgress({kind:"model_started", step:turn.step, details:{max_output_tokens:turn.request_max_output_tokens}});
            if (turn.usage) renderProgress({kind:"model_finished", step:turn.step, details:{...turn,
              duration_seconds:turn.model_duration_seconds, message:replies[turn.step - 1]}});
          }
          for (const action of turn.actions) {
            renderProgress({kind:"tool_started", step:turn.step, details:action});
            renderProgress({kind:"tool_finished", step:turn.step, details:action});
          }
        }
        finish({result, download_url:base + "/result", events_url:base + "/events-log", saved_to:saved});
      } else {
        runId = saved;
        setBusy(true);
        stream = new EventSource(base + "/events");
        stream.onmessage = message => handleEvent(JSON.parse(message.data));
        stream.onerror = () => { if (stream.readyState === EventSource.CLOSED) setBusy(false); };
      }
    }
    if (settings.api_error) {
      $("api-note").textContent = settings.api_error;
      $("api-note").hidden = false;
    }
  } catch (error) {
    $("form-error").textContent = error.message;
    $("form-error").hidden = false;
  }
}
initialize();
