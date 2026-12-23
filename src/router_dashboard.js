'use strict';
const $ = id => document.getElementById(id);
const SVG = 'http://www.w3.org/2000/svg';
const PATHS = [['core', 'Core router'], ['cli', 'CLI proxy'], ['gateway', 'Gateway']];
const OUTCOMES = { success: ['good', '✓', 'First try'], fallback: ['warn', '↪', 'Used fallback'], failed: ['bad', '✕', 'Failed'], unrecorded: ['', '–', 'Not recorded'] };
const STATES = { healthy: ['good', '✓', 'Healthy'], degraded: ['warn', '!', 'Degraded'], down: ['bad', '✕', 'Down'] };
const SOURCES = { 'raw-user': 'Chat messages', standalone: 'Standalone calls', studio: 'Studio', coordinator: 'Coordinator', telegram: 'Telegram', 'compiled-prompt': 'Compiled prompts', 'cli-proxy': 'CLI proxy', gateway: 'Gateway' };
const TASKS = { MAIN_PLANNING: 'planning', MAIN_EXECUTION: 'execution', STATELESS_HOUSEKEEPING: 'housekeeping', SUBAGENT_WORKER: 'subagent' };

let token = '', data = null, generation = 0, searching = 0, cursor = null, asTable = false;
const filters = { days: '7', caller: '', baseline: '' };

// Every value from the server goes through textContent or setAttribute, never markup.
function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value == null) continue;
    if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (key === 'width') node.style.width = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter(child => child != null));
  return node;
}
function s(tag, props, ...children) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(props)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

const count = value => value.toLocaleString('en');
const percent = value => value == null ? '–' : `${(value * 100).toFixed(value > 0 && value < 0.1 ? 1 : 0)}%`;
function money(value) {
  if (value == null) return '–';
  const size = Math.abs(value);
  return '$' + size.toFixed(size === 0 || size >= 1 ? 2 : size >= 0.01 ? 3 : 5);
}
function duration(ms) {
  if (ms == null) return '–';
  return ms < 1000 ? `${ms} ms` : ms < 90000 ? `${(ms / 1000).toFixed(1)} s` : `${(ms / 60000).toFixed(1)} min`;
}
function ago(iso) {
  if (!iso) return 'never';
  const minutes = Math.round((Date.parse(data.generated_at) - Date.parse(iso)) / 60000);
  if (minutes < 1) return 'just now';
  const [n, unit] = minutes < 90 ? [minutes, 'minute'] : minutes < 2880 ? [Math.round(minutes / 60), 'hour'] : [Math.round(minutes / 1440), 'day'];
  return `${n} ${unit}${n === 1 ? '' : 's'} ago`;
}
const task = name => TASKS[name] || (name || 'none').replaceAll('_', ' ');
const source = name => SOURCES[name] || name;
const state = ([tone, icon, label]) => h('span', { class: `state ${tone}` }, h('b', { 'aria-hidden': 'true' }, icon), label);
const empty = text => h('p', { class: 'empty' }, text);
function table(columns, rows) {
  return h('table', {}, h('thead', {}, h('tr', {}, ...columns.map(([label, kind, title]) => h('th', { scope: 'col', class: kind, title }, label)))), h('tbody', {}, ...rows));
}

async function request(path, params = {}) {
  const query = new URLSearchParams(Object.entries(params).filter(([, value]) => value));
  const response = await fetch(`${path}?${query}`, { credentials: 'same-origin', cache: 'no-store', headers: token ? { Authorization: `Bearer ${token}` } : {} });
  const body = await response.json();
  if (!response.ok) throw Object.assign(new Error(body.error || `Request failed (${response.status})`), { status: response.status });
  return body;
}

// ── Overview ──────────────────────────────────────────────────────────────────
function figures() {
  const { totals: t, savings: v } = data;
  const model = v.baseline.split('/').pop();
  const saved = v.saved_usd == null ? ['–', 'No turn has both tokens and a known price']
    : [money(v.saved_usd), `${v.saved_usd < 0 ? 'more' : 'less'} than always using ${model}, on ${count(v.turns)} of ${count(t.turns)} turns`];
  const items = [
    ['Turns', count(t.turns), t.shadow ? `plus ${count(t.shadow)} shadow, not counted` : 'core router and CLI proxy'],
    ['First-try success', percent(t.first_try_rate), t.outcomes ? `${percent(t.answered_rate)} after fallback, ${count(t.outcomes)} recorded` : 'No outcomes recorded'],
    ['Fallback rate', percent(t.fallback_rate), 'of recorded outcomes'],
    ['Median turn time', duration(t.median_ms), 'whole turn, tools included'],
    ['Estimated cost', money(t.cost_usd), `${count(t.priced_turns)} of ${count(t.turns)} turns have a known price`],
    ['Estimated difference', ...saved],
  ];
  $('figures').replaceChildren(...items.map(([label, value, sub]) => h('div', {}, h('dt', {}, label), h('dd', { class: 'value' }, value), h('dd', { class: 'sub' }, sub))));
}

const bucket = start => {
  const date = new Date(start.length > 10 ? start.replace('Z', ':00Z') : `${start}T00:00:00Z`);
  return date.toLocaleString('en', start.length > 10 ? { hour: '2-digit', minute: '2-digit', hour12: false, timeZone: 'UTC' } : { day: 'numeric', month: 'short', timeZone: 'UTC' });
};
function traffic() {
  const rows = data.timeline, box = $('traffic'), shown = PATHS.filter(([key]) => data.totals.paths[key]);
  $('legend').replaceChildren(...(shown.length > 1 ? shown.map(([key, label]) => h('li', {}, h('i', { class: key }), label)) : []));
  $('traffic-note').textContent = `${rows.length === 24 ? 'Hours' : 'Days'} are in UTC.` + PATHS.filter(([key]) => !data.totals.paths[key]).map(([, label]) => ` ${label}: no turns in this view.`).join('');
  $('traffic-toggle').textContent = asTable ? 'Show chart' : 'Show table';
  if (asTable) {
    box.replaceChildren(table([[rows.length === 24 ? 'Hour' : 'Day'], ...PATHS.map(([, label]) => [label, 'num'])],
      rows.map(row => h('tr', {}, h('td', {}, bucket(row.start)), ...PATHS.map(([key]) => h('td', { class: 'num' }, count(row[key])))))));
    return;
  }
  const width = Math.max(280, box.clientWidth), height = 220, left = 40, bottom = 26, top = 8;
  const total = row => row.core + row.cli + row.gateway;
  const peak = Math.max(1, ...rows.map(total));
  const unit = 10 ** Math.floor(Math.log10(peak / 2 || 1));
  const step = Math.max(1, [1, 2, 5, 10].map(n => n * unit).find(n => peak / n <= 4) || unit * 10);
  const limit = Math.ceil(peak / step) * step, y = value => top + (height - top - bottom) * (1 - value / limit);
  const slot = (width - left) / rows.length, bar = Math.min(24, Math.max(2, slot - 2));
  const svg = s('svg', { viewBox: `0 0 ${width} ${height}`, role: 'group', 'aria-label': 'Turns routed over time' });
  for (let value = 0; value <= limit; value += step) {
    svg.append(s('line', { class: value ? 'grid' : 'axis', x1: left, x2: width, y1: y(value), y2: y(value) }), s('text', { x: left - 8, y: y(value) + 4, 'text-anchor': 'end' }, count(value)));
  }
  const every = Math.ceil(rows.length / Math.max(2, Math.floor((width - left) / 70)));
  rows.forEach((row, index) => {
    const x = left + slot * index + (slot - bar) / 2, parts = PATHS.filter(([key]) => row[key]);
    let base = 0;
    parts.forEach(([key], n) => {
      const low = y(base) - (n ? 2 : 0), high = Math.min(low - 1, y(base + row[key])), r = n === parts.length - 1 ? Math.min(4, bar / 2, low - high) : 0;
      svg.append(s('path', { class: key, d: `M${x},${low}V${high + r}q0,${-r} ${r},${-r}H${x + bar - r}q${r},0 ${r},${r}V${low}Z` }));
      base += row[key];
    });
    if (index % every === 0) svg.append(s('text', { x: x + bar / 2, y: height - 6, 'text-anchor': 'middle' }, bucket(row.start)));
    const label = `${bucket(row.start)}: ${PATHS.map(([key, name]) => `${name} ${row[key]}`).join(', ')}`;
    const hit = s('rect', { class: 'slot', x: left + slot * index, y: top, width: slot, height: height - top - bottom, tabindex: 0, role: 'img', 'aria-label': label });
    for (const event of ['pointermove', 'focus']) hit.addEventListener(event, () => tip(hit, row));
    for (const event of ['pointerleave', 'blur']) hit.addEventListener(event, () => { $('tip').hidden = true; });
    svg.append(hit);
  });
  box.replaceChildren(total(rows.reduce((a, b) => ({ core: a.core + b.core, cli: a.cli + b.cli, gateway: a.gateway + b.gateway }))) ? svg : empty('No turns in this period.'));
}
function tip(target, row) {
  const box = $('tip'), at = target.getBoundingClientRect();
  box.replaceChildren(h('p', {}, `${bucket(row.start)} UTC`), ...PATHS.filter(([key]) => row[key] || data.totals.paths[key]).map(([key, label]) => h('div', {}, h('i', { class: key }), h('strong', {}, count(row[key])), h('span', {}, label))));
  box.hidden = false;
  box.style.left = `${Math.min(innerWidth - box.offsetWidth - 8, Math.max(8, at.left + at.width / 2 - box.offsetWidth / 2))}px`;
  box.style.top = `${Math.max(8, at.top - box.offsetHeight + 24)}px`;
}

function breakdown(target, rows, label, name) {
  if (!rows.length) return $(target).replaceChildren(empty('No turns in this period.'));
  const top = rows.slice(0, 10), most = top[0].turns, rest = rows.slice(10);
  $(target).replaceChildren(table(
    [[label], ['Turns', 'num'], ['First try', 'num', 'Share of recorded outcomes that succeeded without a fallback'], ['Fallback', 'num', 'Share of recorded outcomes that another model answered'], ['Median', 'num', 'Median time of the whole turn'], ['Cost', 'num', 'Turns with recorded tokens and a known price only']],
    top.map(row => h('tr', {}, h('td', { class: 'name' }, name(row.name), h('span', { class: 'bar', width: `${Math.max(1, row.turns / most * 100)}%` })),
      h('td', { class: 'num' }, count(row.turns)), h('td', { class: 'num', title: `${row.outcomes} recorded` }, percent(row.first_try_rate)), h('td', { class: 'num' }, percent(row.fallback_rate)),
      h('td', { class: 'num' }, duration(row.median_ms)), h('td', { class: 'num', title: `${row.priced_turns} of ${row.turns} turns priced` }, money(row.cost_usd))))));
  if (rest.length) $(target).append(h('p', { class: 'note' }, `${rest.length} more with ${count(rest.reduce((sum, row) => sum + row.turns, 0))} turns.`));
}

function providers() {
  const { enabled, disabled } = data.providers;
  $('providers').replaceChildren(enabled.length ? table([['Provider'], ['State'], ['Sign-in'], ['Quota left'], ['Checked']], enabled.map(p => h('tr', {},
    h('td', { class: 'name' }, p.provider, p.fallback_only ? h('small', {}, 'fallback only') : null),
    h('td', {}, state(STATES[p.state]), p.cooldown_until ? h('small', {}, `cooling down until ${new Date(p.cooldown_until).toLocaleTimeString()}`) : null),
    h('td', {}, p.auth), h('td', {}, p.quota_remaining_ratio == null ? p.quota : percent(p.quota_remaining_ratio), p.quota_remaining_ratio == null ? null : h('span', { class: 'meter', 'aria-hidden': 'true' }, h('i', { width: percent(p.quota_remaining_ratio) }))),
    h('td', {}, ago(p.last_check_at), p.stale ? h('small', {}, 'out of date') : null)))) : empty('No provider is enabled.'));
  $('providers-note').textContent = `State comes from the last check, so an out-of-date row may be wrong. ${disabled} disabled providers are not listed.`;
}

function lists() {
  $('fallbacks').replaceChildren(data.fallbacks.length ? table([['Chosen'], ['Answered by'], ['Turns', 'num']], data.fallbacks.map(f => h('tr', {}, h('td', { class: 'name' }, f.from), h('td', { class: 'name' }, f.to), h('td', { class: 'num' }, count(f.count))))) : empty('No turn was answered by a fallback.'));
  $('cooldowns').replaceChildren(data.cooldowns.length ? table([['Model'], ['For'], ['Until', 'num']], data.cooldowns.map(c => h('tr', {}, h('td', { class: 'name' }, c.model), h('td', {}, c.scope === '*' ? 'All tasks' : task(c.scope)), h('td', { class: 'num' }, new Date(c.cooldown_until).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }))))) : empty('None.'));
  $('alerts').hidden = !data.alerts.length;
  $('alerts').replaceChildren(...data.alerts.map(text => h('li', {}, text)));
}

function choices() {
  const total = data.callers.reduce((sum, c) => sum + c.turns, 0), known = data.callers.some(c => c.name === filters.caller);
  $('caller').replaceChildren(h('option', { value: '' }, `All (${count(total)})`), ...data.callers.map(c => h('option', { value: c.name }, `${source(c.name)} (${count(c.turns)})`)), ...(filters.caller && !known ? [h('option', { value: filters.caller }, `${source(filters.caller)} (0)`)] : []));
  $('caller').value = filters.caller;
  $('baseline').replaceChildren(...data.baselines.map(id => h('option', { value: id }, id)));
  $('baseline').value = data.savings.baseline;
}

function render() {
  const bad = data.providers.enabled.filter(p => p.state === 'down').map(p => p.provider);
  $('status').textContent = `${bad.length ? `${bad.length} of ${data.providers.enabled.length} enabled providers down: ${bad.join(', ')}.` : 'All enabled providers are up.'} Updated ${new Date(data.generated_at).toLocaleTimeString()}.`;
  choices(); figures(); traffic(); lists(); providers();
  breakdown('models', data.models, 'Model', name => name);
  breakdown('tasks', data.tasks, 'Task', task);
}

async function load(withHistory = true) {
  const started = ++generation;
  $('content').setAttribute('aria-busy', 'true');
  try {
    const next = await request('/dashboard/data', filters);
    if (started !== generation) return;
    data = next;
    $('login').hidden = true; $('content').hidden = false;
    render();
    if (withHistory) await search();
  } catch (error) {
    if (started !== generation) return;
    if (error.status === 401) { token = ''; data = null; $('content').hidden = true; $('login').hidden = false; $('status').textContent = 'This router needs a token.'; $('token').focus(); }
    else $('status').textContent = `Could not load: ${error.message}. Showing the last data, if any.`;
  } finally {
    if (started === generation) $('content').removeAttribute('aria-busy');
  }
}

// ── History ───────────────────────────────────────────────────────────────────
async function search(older = false) {
  const started = ++searching;
  try {
    const page = await request('/dashboard/history', { days: filters.days, caller: filters.caller, q: $('q').value.trim(), outcome: $('outcome').value, before: older ? cursor : '' });
    if (started !== searching) return;
    cursor = page.next_before;
    $('more').hidden = !cursor;
    const rows = page.items.map(turn);
    if (older) $('history').querySelector('tbody').append(...rows);
    else $('history').replaceChildren(rows.length ? table([['When'], ['Source'], ['Task'], ['Model'], ['Outcome'], ['Time', 'num'], ['Tokens', 'num'], ['Cost', 'num']], rows) : empty('No turns match.'));
  } catch (error) {
    if (started === searching) { $('more').hidden = true; $('history').replaceChildren(empty(`Could not load history: ${error.message}`)); }
  }
}
function turn(item) {
  const tokens = item.input_tokens == null && item.output_tokens == null ? '–' : count((item.input_tokens || 0) + (item.output_tokens || 0));
  const when = new Date(item.at).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
  const open = h('button', { type: 'button', 'aria-expanded': 'false', title: item.at }, when);
  const row = h('tr', { class: 'row' }, h('td', {}, open), h('td', {}, source(item.caller)), h('td', {}, task(item.task), item.complexity ? h('small', {}, `${item.complexity} complexity`) : null),
    h('td', { class: 'name' }, item.model || 'none', item.ran && item.ran !== item.model ? h('small', {}, `answered by ${item.ran}`) : null),
    h('td', {}, state(OUTCOMES[item.outcome])), h('td', { class: 'num' }, duration(item.latency_ms)), h('td', { class: 'num' }, tokens), h('td', { class: 'num' }, money(item.cost_usd)));
  row.addEventListener('click', () => { if (!String(getSelection())) detail(item.id, row, open); });
  return row;
}
async function detail(id, row, open) {
  if (open.getAttribute('aria-expanded') === 'true') { open.setAttribute('aria-expanded', 'false'); row.nextElementSibling.remove(); return; }
  open.setAttribute('aria-expanded', 'true');
  const cell = h('td', { colspan: 8 }, 'Loading');
  row.after(h('tr', { class: 'detail' }, cell));
  try {
    const d = await request('/dashboard/decision', { id });
    const part = (title, items) => items.length ? [h('h3', {}, title), h('ul', {}, ...items.map(text => h('li', {}, text)))] : [];
    cell.replaceChildren(...part('Why this model', d.reasons),
      ...part('Best scores', d.scores.map(x => `${x.model}: ${x.total ?? 'no score'}`)),
      ...part('Planned fallbacks', d.planned_fallbacks), ...part('Skipped or failed first', d.skipped.map(x => `${x.model}: ${x.reason}`)),
      ...part('Models left out', Object.entries(d.excluded || {}).map(([why, n]) => `${why.replaceAll('_', ' ')}: ${n}`)),
      ...part('Feedback', d.feedback.map(f => [f.verdict, f.corrected_task && `should be ${task(f.corrected_task)}`, f.preferred_model && `prefer ${f.preferred_model}`].filter(Boolean).join(', '))),
      h('p', { class: 'note' }, `Decision ${id}`));
  } catch (error) { cell.replaceChildren(`Could not load this decision: ${error.message}`); }
}

// ── Controls ──────────────────────────────────────────────────────────────────
function changed() {
  const query = new URLSearchParams(Object.entries(filters).filter(([, value]) => value));
  history.replaceState(null, '', `?${query}`);
  load();
}
for (const [key, value] of new URLSearchParams(location.search)) if (key in filters) filters[key] = value;
const chosen = document.querySelector(`[name="days"][value="${CSS.escape(filters.days)}"]`);
if (chosen) chosen.checked = true; else filters.days = '7';
$('filters').addEventListener('change', event => { filters[event.target.name || event.target.id] = event.target.value; changed(); });
$('filters').addEventListener('submit', event => event.preventDefault());
$('search').addEventListener('submit', event => { event.preventDefault(); search(); });
let typing;
$('q').addEventListener('input', () => { clearTimeout(typing); typing = setTimeout(search, 250); });
$('outcome').addEventListener('change', () => search());
$('more').addEventListener('click', () => search(true));
$('refresh').addEventListener('click', () => load());
$('login').addEventListener('submit', event => { event.preventDefault(); token = $('token').value; $('token').value = ''; load(); });
$('traffic-toggle').addEventListener('click', () => { asTable = !asTable; $('traffic-toggle').setAttribute('aria-pressed', asTable); traffic(); });
let width = 0;
new ResizeObserver(([entry]) => { const next = Math.round(entry.contentRect.width); if (data && !asTable && next !== width) { width = next; traffic(); } }).observe($('traffic'));
// Totals refresh by themselves. The history stays put so an open row is not lost.
setInterval(() => { if (data && !document.hidden) load(false); }, 60000);
load();
