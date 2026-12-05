// Pi runs dashboard: a run list grouped by harness, a call-by-call viewer that ties each game
// call to the model step that caused it, and a score table. Data comes from meta/dashboard.py.
"use strict";

const $ = id => document.getElementById(id);
const api = path => fetch(path, {cache: "no-store"}).then(r => r.ok ? r.json() : Promise.reject(r.status));
const runPath = name => encodeURIComponent(name);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v); else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null && c !== false) node.append(c instanceof Node ? c : String(c));
  return node;
}
const svg = (tag, attrs = {}) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
};

// ---- formatting
const clock = ms => { const s = Math.floor((ms || 0) / 1000); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
const money = v => v == null ? "–" : v >= 100 ? `$${v.toFixed(0)}` : `$${v.toFixed(2)}`;
const count = v => v == null ? "–" : v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : v >= 1e4 ? `${Math.round(v / 1e3)}k` : String(v);
const wall = s => s == null ? "–" : s >= 3600 ? `${(s / 3600).toFixed(1)} h` : `${Math.round(s / 60)} min`;
const shortModel = m => (m || "–").replace(/^claude-/, "");
const statusPill = s => el("span", {class: `status ${(s || "").replace(" ", "-")}`}, s || "–");
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

// ---- persisted per-viewer conveniences (folds, theme); the page works without them
const store = {
  get(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private window */ } },
};
const folds = store.get("pi-dash-folds", {});

const S = {runs: [], selected: null, timeline: null, cursor: 0, playing: null, live: false, view: "runs", texts: {}};

// ---- run list
function runsByHarness(runs) {
  const order = [], by = {};
  for (const r of runs) { if (!by[r.harness]) { by[r.harness] = []; order.push(r.harness); } by[r.harness].push(r); }
  return order.map(h => [h, by[h]]);
}
const isFolded = (h, open) => h in folds ? folds[h] : !open;
function toggleFold(h, open) { folds[h] = !isFolded(h, open); store.set("pi-dash-folds", folds); renderRunList(); renderGroups(); }

function renderRunList() {
  const list = $("run-list"), q = $("filter").value.trim().toLowerCase();
  const runs = S.runs.filter(r => !q || `${r.name} ${r.model} ${r.thinking} seed${r.seed}`.toLowerCase().includes(q));
  $("no-runs").hidden = S.runs.length > 0;
  list.replaceChildren();
  runsByHarness(runs).forEach(([h, rs], i) => {
    const running = rs.filter(r => r.status === "running").length;
    const done = rs.filter(r => r.status === "game over");
    const avg = done.length ? Math.round(done.reduce((a, r) => a + r.deliveries, 0) / done.length) : null;
    const open = i === 0 || running > 0 || rs.some(r => r.name === S.selected) || !!q;
    const folded = isFolded(h, open) && !q;
    list.append(el("button", {type: "button", class: "group-head", "aria-expanded": String(!folded), onclick: () => toggleFold(h, open)},
      el("span", {class: "chev"}, folded ? "▸" : "▾"), h,
      el("span", {class: "meta"}, [plural(rs.length, "game"), running ? `${running} live` : null, avg != null ? `mean ${avg}` : null].filter(Boolean).join(" · "))));
    if (folded) return;
    for (const r of rs) {
      list.append(el("button", {type: "button", class: "run-row", role: "listitem", "aria-current": String(r.name === S.selected), title: r.name, onclick: () => selectRun(r.name)},
        el("span", {class: "model"}, `${shortModel(r.model)}${r.thinking ? ` · ${r.thinking}` : ""}`),
        el("span", {class: "score"}, r.deliveries),
        el("span", {class: "sub"}, statusPill(r.status), `${r.split} · seed ${r.seed ?? "–"}`, el("span", {class: "cost"}, money(r.cost_usd)))));
    }
  });
  const running = S.runs.filter(r => r.status === "running").length;
  $("live-count").replaceChildren(running ? statusPill(`${running} running`) : "");
  $("live-count").firstChild?.classList?.add("running");
}

async function refreshRuns() {
  try { S.runs = await api("/api/runs"); } catch { $("updated").textContent = "server not reachable"; return; }
  $("updated").textContent = `updated ${new Date().toLocaleTimeString()}`;
  renderRunList();
  if (S.view === "scores") renderGroups();
  if (!S.selected && S.runs.length) {
    const {run, call} = readHash();
    return selectRun(S.runs.some(r => r.name === run) ? run : S.runs[0].name, call, true);
  }
  const was = S.run?.status, fresh = S.runs.find(r => r.name === S.selected);
  if (fresh) S.run = fresh;
  // A live run is re-read each refresh; one that just ended is read once more for its last calls.
  if (fresh && (fresh.status === "running" || was === "running")) await loadTimeline();
}

// ---- selecting and loading a run
async function selectRun(name, call = null, quiet = false) {
  if (S.selected === name && call == null) return;
  stop();
  const changed = S.selected !== name;
  S.selected = name;
  if (changed) { S.timeline = null; S.texts = {}; }
  if (S.view !== "runs" && !quiet) setView("runs");
  renderRunList();
  await loadTimeline(call);
  if (!quiet) window.scrollTo(0, 0);
}

async function loadTimeline(call = null) {
  const name = S.selected;
  let data;
  try { data = await api(`/api/runs/${runPath(name)}/timeline`); } catch { return; }
  if (name !== S.selected) return;
  const first = !S.timeline;
  S.timeline = data;
  S.run = data.run;
  const n = data.calls.length;
  if (call != null) S.cursor = Math.max(0, data.calls.findIndex(c => c.call === call));
  else if (first) { S.live = S.run?.status === "running"; S.cursor = S.live ? n - 1 : 0; }
  else if (S.live) S.cursor = n - 1;
  S.cursor = Math.min(Math.max(S.cursor, 0), Math.max(n - 1, 0));
  renderRun();
}

// ---- the run view
function tile(label, value, small) { return el("div", {class: "tile"}, el("div", {class: "label"}, label), el("div", {class: "value"}, value, small ? el("small", {}, small) : null)); }

function renderRun() {
  const r = S.run, t = S.timeline;
  $("pick").hidden = !!r; $("run").hidden = !r;
  if (!r || !t) return;
  const [tag] = r.name.split("/");
  $("run-title").textContent = `${r.harness} · ${shortModel(r.model)}${r.thinking ? ` · ${r.thinking}` : ""}`;
  $("run-sub").textContent = `${r.split} · seed ${r.seed ?? "–"} · ${r.map ?? "map ?"}${r.rules_preset ? ` · ${r.rules_preset}` : ""} · ${tag}`;
  $("run-status").replaceChildren(statusPill(r.status));
  $("run-aborted").hidden = !r.aborted;
  $("run-aborted").textContent = r.aborted ? `Aborted: ${r.aborted}` : "";
  const steps = t.steps.length;
  $("tiles").replaceChildren(
    tile("Delivered", r.deliveries), tile("Game time", clock(r.sim_time_ms)),
    tile("Model steps", steps), tile("Game calls", t.calls.length), tile("Rejected actions", r.rejected),
    tile("Cost", money(r.cost_usd)), tile("Tokens", count(r.tokens)), tile("Wall time", wall(r.wall_seconds)));
  $("scrub").max = Math.max(t.calls.length - 1, 0);
  $("steps-count").textContent = `· ${steps}`;
  renderStepsTable();
  showCall();
}

function current() { return S.timeline?.calls[S.cursor]; }
function stepOf(call) { return call?.step != null ? S.timeline.steps[call.step] : null; }

function showCall() {
  const t = S.timeline, call = current();
  $("live").setAttribute("aria-pressed", String(S.live));
  $("scrub").value = S.cursor;
  $("pos").textContent = call ? `call ${call.call} / ${t.calls.length}` : "no calls yet";
  const img = $("frame");
  if (call?.frame) {
    img.src = `/frames/${runPath(S.selected)}/${call.frame}`;
    img.hidden = false; $("no-frame").hidden = true;
    for (const c of t.calls.slice(S.cursor + 1, S.cursor + 4)) if (c.frame) new Image().src = `/frames/${runPath(S.selected)}/${c.frame}`;
  } else { img.hidden = true; $("no-frame").hidden = false; $("no-frame").textContent = call ? "No picture saved for this call." : "Waiting for the first game call."; }
  $("stage-badge").textContent = call ? `${clock(call.sim_time_ms)} · ${call.deliveries} delivered${call.game_over ? " · game over" : ""}` : "";
  renderPanel();
  drawChart();
  for (const row of document.querySelectorAll("#steps tbody tr")) row.setAttribute("aria-current", String(Number(row.dataset.step) === call?.step));
}

function go(index, keepLive = false) {
  const n = S.timeline?.calls.length || 0;
  if (!n) return;
  S.cursor = Math.min(Math.max(index, 0), n - 1);
  if (!keepLive) S.live = S.cursor === n - 1 && S.run?.status === "running" && S.live;
  showCall();
}
const goCall = num => go(S.timeline.calls.findIndex(c => c.call === num));
function goStep(delta) {
  const t = S.timeline, cur = current();
  if (!t) return;
  const owned = t.steps.filter(s => s.tools.some(x => x.calls));
  const now = cur?.step ?? -1;
  const target = delta > 0 ? owned.find(s => s.index > now) : [...owned].reverse().find(s => s.index < now);
  const range = target?.tools.find(x => x.calls)?.calls;
  if (range) goCall(range[0]);
}

// ---- the step panel: what the model thought and did, and what the current game call returned
function fullText(button, url, key) {
  button.addEventListener("click", async () => {
    const box = button.nextElementSibling;
    if (!box.hidden) { box.hidden = true; button.textContent = button.dataset.label; return; }
    button.dataset.label ??= button.textContent;
    box.hidden = false; box.textContent = "loading…";
    try { S.texts[key] ??= await api(url); box.textContent = S.texts[key].text ?? S.texts[key].state_text; } catch (e) { box.textContent = `Could not load (${e}).`; }
    button.textContent = "Hide";
  });
  return [button, el("div", {class: "fulltext", hidden: true})];
}

function describeArgs(tool) {
  const a = tool.arguments || {};
  if (tool.name === "act" && Array.isArray(a.actions)) {
    return [a.plan ? el("div", {class: "plan"}, a.plan) : null,
      el("div", {class: "args"}, a.actions.map(x => JSON.stringify(x)).join("\n"))];
  }
  const text = JSON.stringify(a);
  return text && text !== "{}" ? el("div", {class: "args"}, text) : null;
}

function renderPanel() {
  const panel = $("step-panel"), call = current(), step = stepOf(call), t = S.timeline;
  panel.replaceChildren();
  if (!call) { panel.append(el("section", {}, el("div", {class: "empty"}, "No game calls yet."))); return; }
  if (step) {
    const head = el("section", {},
      el("div", {class: "panel-head"}, el("h3", {}, `Model step ${step.index + 1}`), el("span", {class: "muted"}, `of ${t.steps.length}`),
        el("span", {class: "meta"}, [count(step.tokens) + " tok", money(step.cost_usd)].join(" · "))));
    panel.append(head);
    if (step.error) panel.append(el("section", {}, el("div", {class: "banner"}, step.error)));
    if (step.thinking) {
      const box = el("p", {class: "thinking clamped"}, step.thinking);
      const more = el("button", {type: "button", class: "link", onclick: () => { more.textContent = box.classList.toggle("clamped") ? "Show all" : "Show less"; }}, "Show all");
      panel.append(el("section", {}, el("div", {class: "kicker"}, "Thinking"), box, step.thinking.length > 420 ? more : null));
    }
    if (step.text) panel.append(el("section", {}, el("div", {class: "kicker"}, "Said"), el("p", {class: "say"}, step.text)));
    const tools = el("section", {}, el("div", {class: "kicker"}, step.tools.length > 1 ? "Tool calls" : "Tool call"));
    step.tools.forEach((tool, j) => {
      const owned = tool.calls ? t.calls.filter(c => c.call >= tool.calls[0] && c.call <= tool.calls[1]) : [];
      const viaHarness = owned.length > 1 || (owned.length === 1 && owned[0].name !== tool.name);
      tools.append(el("div", {class: "tool"},
        el("div", {class: "tool-head"}, el("span", {class: `chip${tool.is_error ? " err" : ""}`}, tool.name),
          el("span", {class: "muted"}, tool.pending ? "running…" : owned.length ? `${plural(owned.length, "game call")}${viaHarness ? " by the harness" : ""}` : "no game call")),
        describeArgs(tool),
        tool.summary ? el("div", {class: "result"}, tool.summary) : null,
        tool.pending ? null : fullText(el("button", {type: "button", class: "link"}, "Full result"), `/api/runs/${runPath(S.selected)}/steps/${step.index}/tools/${j}`, `s${step.index}.${j}`),
        owned.length > 1 ? el("div", {class: "calls"}, owned.map(c => el("button", {
          type: "button", class: c.feedback.some(f => !f.ok) || c.error ? "bad" : null, "aria-current": String(c.call === call.call),
          title: `${c.name} at ${clock(c.sim_time_ms)}, ${c.deliveries} delivered`, onclick: () => goCall(c.call)}, `${c.call} ${c.name}`))) : null));
    });
    panel.append(tools);
  } else {
    panel.append(el("section", {}, el("div", {class: "empty"},
      "No model step is tied to this call yet: its tool call is still running, or the trace has no matching result.")));
  }
  const fb = call.feedback;
  panel.append(el("section", {},
    el("div", {class: "panel-head"}, el("div", {class: "kicker"}, `Game call ${call.call} · ${call.name}`),
      el("span", {class: "meta"}, [call.wait_ms != null ? `waited ${(call.wait_ms / 1000).toFixed(1)} s` : null, `${clock(call.sim_time_ms)}`].filter(Boolean).join(" · "))),
    call.error ? el("div", {class: "banner"}, call.error) : null,
    // The model's own direct call already shows its arguments above; an act's outcomes list its actions.
    step?.tools.some(x => x.calls && x.calls[0] === call.call && x.calls[1] === call.call && x.name === call.name) ? null
      : call.name === "act" && fb.length ? (call.arguments?.plan ? el("div", {class: "plan"}, call.arguments.plan) : null) : describeArgs(call),
    fb.length ? el("ul", {class: "feedback"}, fb.map(f => el("li", {class: f.ok ? "ok" : "no"}, el("span", {class: "mark"}, f.ok ? "✓" : "✗"), f.text))) : null,
    fullText(el("button", {type: "button", class: "link"}, "State the game returned"), `/api/runs/${runPath(S.selected)}/calls/${call.call}`, `c${call.call}`)));
}

// ---- steps table
function renderStepsTable() {
  const t = S.timeline, body = document.querySelector("#steps tbody"), byCall = new Map(t.calls.map(c => [c.call, c]));
  body.replaceChildren();
  for (const s of [...t.steps].reverse()) {
    const ranges = s.tools.filter(x => x.calls).map(x => x.calls);
    const owned = ranges.flatMap(([a, b]) => Array.from({length: b - a + 1}, (_, k) => byCall.get(a + k)).filter(Boolean));
    const last = owned.at(-1), rejected = owned.reduce((n, c) => n + c.feedback.filter(f => !f.ok).length + (c.error ? 1 : 0), 0);
    const said = s.text || s.tools.map(x => x.arguments?.plan).find(Boolean) || s.thinking || "";
    body.append(el("tr", {"data-step": s.index, onclick: () => ranges.length && goCall(ranges[0][0])},
      el("td", {class: "num"}, s.index + 1), el("td", {class: "num"}, last ? clock(last.sim_time_ms) : "–"),
      el("td", {class: "num"}, last ? last.deliveries : "–"),
      el("td", {}, s.tools.map(x => el("span", {class: `chip${x.is_error ? " err" : ""}`}, x.name)).reduce((a, b) => a.length ? [...a, " ", b] : [b], [])),
      el("td", {class: "said", title: said}, said.split("\n")[0]), el("td", {class: "num"}, owned.length || "–"),
      el("td", {class: `num${rejected ? " bad" : ""}`}, rejected || "–"), el("td", {class: "num"}, money(s.cost_usd))));
  }
}

// ---- chart: deliveries over game time; ticks at calls with a rejected action; the current step shaded
let chartGeom = null;
function drawChart() {
  const svgEl = document.querySelector("#chart svg"), calls = S.timeline?.calls || [];
  const W = svgEl.clientWidth || 600, H = svgEl.clientHeight || 150, m = {l: 40, r: 10, t: 8, b: 22};
  svgEl.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svgEl.replaceChildren();
  if (!calls.length) { chartGeom = null; return; }
  const maxT = Math.max(...calls.map(c => c.sim_time_ms), 1000), maxD = Math.max(...calls.map(c => c.deliveries), 10);
  const mag = Math.pow(10, Math.floor(Math.log10(maxD)));
  const niceD = mag * [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find(f => f * mag >= maxD);
  const x = ms => m.l + (ms / maxT) * (W - m.l - m.r), y = d => H - m.b - (d / niceD) * (H - m.t - m.b);
  for (let k = 0; k <= 2; k++) {
    const v = niceD * k / 2;
    svgEl.append(svg("line", {class: "grid", x1: m.l, x2: W - m.r, y1: y(v), y2: y(v)}));
    const label = svg("text", {x: m.l - 6, y: y(v) + 4, "text-anchor": "end"}); label.textContent = v; label.classList.add("axis");
    const g = svg("g", {class: "axis"}); g.append(label); svgEl.append(g);
  }
  const ticks = 5, g = svg("g", {class: "axis"});
  for (let k = 0; k <= ticks; k++) {
    const ms = maxT * k / ticks, label = svg("text", {x: x(ms), y: H - 6, "text-anchor": k === 0 ? "start" : k === ticks ? "end" : "middle"});
    label.textContent = clock(ms); g.append(label);
  }
  svgEl.append(g);
  const step = stepOf(current());
  const range = step?.tools.filter(t => t.calls).flatMap(t => t.calls);
  if (range?.length) {
    const a = calls.find(c => c.call === Math.min(...range)), b = calls.find(c => c.call === Math.max(...range));
    const prev = calls[calls.indexOf(a) - 1];
    const x0 = x(prev ? prev.sim_time_ms : 0), x1 = Math.max(x(b.sim_time_ms), x0 + 2);
    svgEl.append(svg("rect", {class: "band", x: x0, y: m.t, width: x1 - x0, height: H - m.t - m.b}));
  }
  const pts = calls.map(c => `${x(c.sim_time_ms).toFixed(1)},${y(c.deliveries).toFixed(1)}`);
  svgEl.append(svg("path", {class: "area", d: `M${x(0)},${y(0)} L${pts.join(" L")} L${x(calls.at(-1).sim_time_ms)},${y(0)} Z`}));
  svgEl.append(svg("path", {class: "series", d: `M${x(0)},${y(0)} L${pts.join(" L")}`}));
  for (const c of calls) if (c.error || c.feedback.some(f => !f.ok)) svgEl.append(svg("line", {class: "reject", x1: x(c.sim_time_ms), x2: x(c.sim_time_ms), y1: H - m.b, y2: H - m.b - 7}));
  const cur = current();
  svgEl.append(svg("line", {class: "cursor", x1: x(cur.sim_time_ms), x2: x(cur.sim_time_ms), y1: m.t, y2: H - m.b}));
  svgEl.append(svg("circle", {class: "dot", cx: x(cur.sim_time_ms), cy: y(cur.deliveries), r: 4.5}));
  chartGeom = {x, y, m, W, H, maxT};
}

function chartCallAt(evt) {
  const svgEl = document.querySelector("#chart svg"), box = svgEl.getBoundingClientRect(), calls = S.timeline?.calls || [];
  if (!chartGeom || !calls.length) return null;
  const {m, W, maxT} = chartGeom, px = (evt.clientX - box.left) * (W / box.width);
  const ms = Math.min(Math.max((px - m.l) / (W - m.l - m.r), 0), 1) * maxT;
  let idx = 0;
  for (let k = 0; k < calls.length; k++) if (calls[k].sim_time_ms <= ms) idx = k; else break;
  return {idx, px, ms};
}
function chartHover(evt) {
  const hit = chartCallAt(evt), tip = document.querySelector("#chart .tooltip"), svgEl = document.querySelector("#chart svg");
  svgEl.querySelector(".hair")?.remove();
  if (!hit) { tip.hidden = true; return; }
  const c = S.timeline.calls[hit.idx], box = svgEl.getBoundingClientRect();
  svgEl.append(svg("line", {class: "hair", x1: chartGeom.x(c.sim_time_ms), x2: chartGeom.x(c.sim_time_ms), y1: chartGeom.m.t, y2: chartGeom.H - chartGeom.m.b}));
  const bad = c.feedback.filter(f => !f.ok).length + (c.error ? 1 : 0);
  tip.replaceChildren(el("strong", {}, `${c.deliveries} delivered`), el("br"), `${clock(c.sim_time_ms)} · call ${c.call} ${c.name}`, bad ? el("div", {}, `${plural(bad, "rejection")}`) : null);
  tip.hidden = false;
  const left = Math.min(evt.clientX - box.left + 14, box.width - tip.offsetWidth);
  tip.style.left = `${left + 12}px`; tip.style.top = `${evt.clientY - box.top + 10}px`;
}

// ---- playback
function stop() { clearInterval(S.playing); S.playing = null; $("play").textContent = "▶"; $("play").setAttribute("aria-label", "Play"); }
function play() {
  if (S.playing) return stop();
  if (S.cursor >= (S.timeline?.calls.length || 0) - 1) go(0);
  $("play").textContent = "❚❚"; $("play").setAttribute("aria-label", "Pause");
  S.playing = setInterval(() => {
    if (S.cursor >= S.timeline.calls.length - 1) { if (S.run?.status !== "running") stop(); return; }
    go(S.cursor + 1);
  }, 1000 / Number($("speed").value));
}

// ---- scores
function renderGroups() {
  api("/api/groups").then(groups => {
    const body = document.querySelector("#groups tbody"), order = runsByHarness(S.runs).map(([h]) => h);
    const rank = h => { const i = order.indexOf(h); return i < 0 ? order.length : i; };
    const by = {};
    for (const g of groups) (by[g.harness] ??= []).push(g);
    const top = Math.max(1, ...groups.map(g => g.mean || 0));
    body.replaceChildren();
    Object.keys(by).sort((a, b) => rank(a) - rank(b)).forEach((h, i) => {
      const gs = by[h], open = i === 0 || gs.some(g => g.games.some(x => x.status === "running")), folded = isFolded(h, open);
      const finished = gs.reduce((a, g) => a + g.finished, 0), total = gs.reduce((a, g) => a + g.games.length, 0);
      body.append(el("tr", {class: "harness", onclick: () => toggleFold(h, open)},
        el("td", {colspan: 8}, `${folded ? "▸" : "▾"} ${h}`, el("span", {class: "meta"}, `${plural(gs.length, "setup")} · ${finished}/${total} finished`))));
      if (folded) return;
      for (const g of gs) {
        body.append(el("tr", {},
          el("td", {}, shortModel(g.model)), el("td", {}, g.thinking ?? "–"), el("td", {}, g.split),
          el("td", {}, el("div", {class: "seeds"}, g.games.map(x => el("button", {type: "button", class: "seed", title: `${x.name} · ${x.status}`, onclick: () => selectRun(x.name)}, statusPill(x.status), `s${x.seed}: ${x.deliveries}`)))),
          el("td", {class: "num"}, `${g.finished}/${g.games.length}`),
          el("td", {}, g.mean == null ? "–" : el("div", {class: "bar"}, el("div", {class: "track"}, el("div", {class: "fill", style: `width:${(100 * g.mean / top).toFixed(1)}%`})), el("span", {}, g.mean))),
          el("td", {class: "num"}, money(g.cost_usd)), el("td", {class: "num"}, g.cost_usd == null ? "–" : money(g.cost_usd / g.games.length))));
      }
    });
  }).catch(() => {});
}

// ---- view, theme, hash, keys
function setView(view) {
  S.view = view;
  for (const b of document.querySelectorAll(".tabs button")) b.setAttribute("aria-pressed", String(b.dataset.view === view));
  $("view-runs").hidden = view !== "runs"; $("view-scores").hidden = view !== "scores";
  if (view === "scores") renderGroups(); else drawChart();
}
function writeHash() {
  const call = current();
  const hash = S.view === "scores" ? "#view=scores"
    : S.selected ? `#run=${encodeURIComponent(S.selected)}${call ? `&call=${call.call}` : ""}` : "";
  if (location.hash !== hash) history.replaceState(null, "", hash || location.pathname);
}
function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  return {run: p.get("run"), call: p.has("call") ? Number(p.get("call")) : null, view: p.get("view")};
}

const theme = store.get("pi-dash-theme", null);
if (theme) document.documentElement.dataset.theme = theme;
$("theme").addEventListener("click", () => {
  const dark = matchMedia("(prefers-color-scheme: dark)").matches;
  const now = document.documentElement.dataset.theme || (dark ? "dark" : "light"), next = now === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next; store.set("pi-dash-theme", next); drawChart();
});
for (const b of document.querySelectorAll(".tabs button")) b.addEventListener("click", () => setView(b.dataset.view));
$("filter").addEventListener("input", renderRunList);
$("first").addEventListener("click", () => go(0));
$("last").addEventListener("click", () => go(Infinity));
$("prev").addEventListener("click", () => go(S.cursor - 1));
$("next").addEventListener("click", () => go(S.cursor + 1));
$("prev-step").addEventListener("click", () => goStep(-1));
$("next-step").addEventListener("click", () => goStep(1));
$("play").addEventListener("click", play);
$("speed").addEventListener("change", () => { if (S.playing) { stop(); play(); } });
$("scrub").addEventListener("input", e => go(Number(e.target.value)));
$("live").addEventListener("click", () => { S.live = !S.live; if (S.live) go(Infinity, true); else showCall(); });
const chartSvg = document.querySelector("#chart svg");
chartSvg.addEventListener("pointermove", chartHover);
chartSvg.addEventListener("pointerleave", () => { document.querySelector("#chart .tooltip").hidden = true; chartSvg.querySelector(".hair")?.remove(); });
chartSvg.addEventListener("click", e => { const hit = chartCallAt(e); if (hit) go(hit.idx); });
window.addEventListener("resize", () => drawChart());
document.addEventListener("keydown", e => {
  if (S.view !== "runs" || !S.timeline || ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  const keys = {ArrowLeft: () => e.shiftKey ? goStep(-1) : go(S.cursor - 1), ArrowRight: () => e.shiftKey ? goStep(1) : go(S.cursor + 1),
    Home: () => go(0), End: () => go(Infinity), " ": play};
  if (keys[e.key]) { e.preventDefault(); keys[e.key](); }
});
setInterval(writeHash, 500);

// ---- start
if (readHash().view === "scores") setView("scores");
refreshRuns();
setInterval(refreshRuns, 4000);
