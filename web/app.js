"use strict";
const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...children) => { const e = Object.assign(document.createElement(tag), props); e.append(...children); return e; };
const clock = t => { t = Math.max(0, t); return `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`; };
const COLORS = { chorus: "var(--chorus)", verse: "var(--verse)", intro: "var(--edge)", outro: "var(--edge)", start: "var(--edge)", end: "var(--edge)" };
const LATE = 12;  // seconds before an exit when it is no longer offered
const AFTER = 4;  // seconds of the playing song that stay untouched while a switch is prepared

let lang = localStorage.lang || (navigator.language.startsWith("tr") ? "tr" : "en");
let T = LANGUAGES[lang];
let songs = {}, order = [], bestOnly = true;
let current = null;    // {name, start, clean}: start = bar it is heard from, clean = first bar a switch may still change
let next = null;       // name of the song on the lower strip
let spots = null;      // {exits, entries, pairs}: where current can end, where next can start, how well each pair fits
let picked = null;     // {out, in, pair, style}; pair.styles lists the ways to switch, best first
let byHand = {};       // {out, in, style}: which of the three the user has set
let phase = "choose";  // "choose", "preparing" or "armed"
let ranking = [], misfit = {}, tempo = [], played = new Set(), loading = null, over = false, request = 0;
let auto = false, autoBusy = false, autoWait = 0, stuck = null, encore = null, mixing = false, mixes = [];  // playing on its own, and the mixes the agent wrote
let partners = [], found = null;  // songs that go with the playing one, and what was looked up: {title, songs}
let agent = null, asking = false, answer = "";   // the AI agent on this Mac, if there is one

/* ---- helpers ---- */
class ApiError extends Error { constructor(body) { super(body.code); const m = T.error[body.code] || T.error.unknown; this.text = typeof m === "function" ? m(body.file) : m; } }
async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", body: JSON.stringify(body) }), j = await r.json();
  if (!r.ok) throw new ApiError(j);
  return j;
}
let toastTimer;
function toast(text) { $("toast").textContent = text; $("toast").classList.remove("hidden"); clearTimeout(toastTimer); toastTimer = setTimeout(() => $("toast").classList.add("hidden"), 5000); }
const guard = f => async (...a) => { try { await f(...a); } catch (e) { console.warn(e); toast(e.text || (e instanceof TypeError ? T.error.offline : T.error.unknown)); } };
const data = name => songs[name].data, timeOf = (name, bar) => data(name).bars[bar].t;
const isBusy = s => s.state === "queued" || s.state === "working";

function setLanguage(l) {
  lang = localStorage.lang = l; T = LANGUAGES[l]; document.documentElement.lang = l;
  document.querySelectorAll("[data-t]").forEach(e => e.textContent = T[e.dataset.t]);
  document.querySelectorAll("[data-aria]").forEach(e => e.ariaLabel = T[e.dataset.aria]);
  $("wish").placeholder = T.wish; $("query").placeholder = $("query").ariaLabel = T.find; $("seam").dataset.label = T.seam; $("waiting").textContent = T.waiting; document.body.dataset.drop = T.drop; draw();
}

/* ---- search and suggestions ---- */
const plain = s => s.toLowerCase().replaceAll("ı", "i").normalize("NFKD").replace(/[^a-z0-9 ]/g, "");
const matches = name => { const q = plain($("query").value).trim(), s = songs[name]; return !q || q.split(" ").every(w => plain(`${s.title} ${s.artist}`).includes(w)); };
let lookups = 0, showAll = false;
async function lookUp(title, path, body) {
  const id = ++lookups; found = { title, songs: null }; drawFound();
  try { const r = await api(path, { ...body, from: current?.name, lang }); if (id === lookups) { found = { title, songs: r.songs }; drawFound(); } }
  catch (e) { if (id === lookups) { found = null; drawFound(); } throw e; }
}
function listen(song) {
  const p = $("preview"); if (!p.paused && p.dataset.of === song.preview) return p.pause();
  p.src = p.dataset.of = song.preview; p.play().catch(() => toast(T.error.no_internet));
}
for (const event of ["play", "pause", "ended"]) $("preview").addEventListener(event, () => { live.duck(!$("preview").paused); drawFound(); });
function drawFound() {
  $("found").classList.toggle("hidden", !found); if (!found) return $("preview").pause();
  $("foundTitle").textContent = found.title; const p = $("preview");
  $("results").replaceChildren(...(!found.songs ? [el("p", { textContent: T.searching })] : !found.songs.length ? [el("p", { textContent: T.nothing })] : found.songs.map(s => {
    const on = !p.paused && p.dataset.of === s.preview, play = el("button", { textContent: on ? T.stop_listening : T.listen, disabled: !s.preview }); play.onclick = () => listen(s);
    const link = el("a", { textContent: T.store, href: /^https:/.test(s.link || "") ? s.link : "https://music.apple.com", target: "_blank", rel: "noopener" });
    return el("div", { className: "result" }, play, el("div", {}, el("b", { textContent: s.title }), el("span", { textContent: s.artist }), ...(s.why ? [el("span", { className: "because", textContent: s.why })] : [])), el("small", { className: s.fits ? "good" : "", textContent: s.have ? T.have : T.speed[s.fits](s.bpm) }), link);
  })));
}
let ideasBusy = false;
function drawTips() {
  const show = current && !next && phase === "choose" && !auto; $("tips").classList.toggle("hidden", !show); if (!show) return;
  const title = songs[current.name].title, list = partners.filter(p => !played.has(p.name) && songs[p.name]).slice(0, 3);
  $("tipsTitle").textContent = list.length ? T.tips(title) : T.tips_none(title);
  $("partners").replaceChildren(...list.map(p => { const b = el("button", { className: "how" }, el("strong", { textContent: songs[p.name].title }), el("span", { textContent: sentence(p.reasons.map(r => T.reason[r])) })); b.onclick = guard(() => choose(p.name)); return b; }));
  $("ideas").classList.toggle("hidden", !agent); $("ideas").disabled = ideasBusy; $("ideas").textContent = ideasBusy ? T.thinking_ideas : T.ideas;
}

/* ---- song list ---- */
let fingerprint = "";
async function poll() {
  const list = await api("/api/songs"), print = JSON.stringify(list.map(s => [s.name, s.state]));
  if (print === fingerprint) return;
  fingerprint = print; songs = Object.fromEntries(list.map(s => [s.name, s])); order = list.map(s => s.name);
  if (current) await getRanking(); else draw();
}
async function getRanking() { misfit = {}; const from = current.name, r = await api("/api/rank", { from, start: current.start, best_only: bestOnly }); if (current?.name !== from) return; ranking = r.order; misfit = r.misfit; tempo = r.tempo; partners = r.partners; draw(); }

function drawSongs() {
  const best = partners.find(p => !played.has(p.name))?.name;
  const goes = new Set(partners.map(p => p.name)), short = current && !showAll && !$("query").value.trim() && partners.length > 0;  // while music plays, the songs that go with it are enough
  const rankOf = n => n === current?.name ? -2 : n === next ? -1 : played.has(n) ? 2 : goes.has(n) ? 0 : isBusy(songs[n]) ? 1 : 3;
  const shown = order.filter(n => rankOf(n) < 0 || (short ? rankOf(n) < 2 : matches(n)));
  if (current) shown.sort((x, y) => rankOf(x) - rankOf(y) || (rankOf(x) === 0 ? ranking.indexOf(x) - ranking.indexOf(y) : 0));
  $("all").classList.toggle("hidden", !current || !partners.length || !!$("query").value.trim()); $("all").textContent = showAll ? T.show_fitting : T.show_all(order.length);
  $("songs").replaceChildren(...shown.map(name => {
    const s = songs[name], ready = s.state === "ready", isCurrent = current?.name === name, used = played.has(name) && !isCurrent && name !== next, off = ready && current && !isCurrent && name !== next && misfit[name];
    const note = s.state === "queued" ? T.s_queued : s.state === "working" ? T.s_working : s.state === "error" ? T.error[s.error] || T.error.unknown
      : isCurrent ? T.playing : name === next ? T.up_next : name === loading ? T.s_loading : off ? T.misfit[off] : used ? T.s_used : current && name === best ? T.s_best : s.artist || clock(s.data.length);
    const pick = el("button", { disabled: !ready || isCurrent || !!off && !ranking.includes(name), title: s.artist ? `${s.title}, ${s.artist}` : s.title }, el("b", { textContent: s.title }), el("small", { textContent: note }));
    pick.onclick = guard(() => current ? choose(name) : begin(name));
    const card = el("div", { className: "song" + (isCurrent ? " playing" : name === next ? " next" : off ? " off" : used ? " used" : "") + (s.state === "working" ? " working" : "") }, pick);
    if (s.state !== "working") {
      const x = el("button", { className: "remove", textContent: "×", ariaLabel: T.remove(s.title), hidden: isCurrent || name === next });
      x.onclick = guard(async () => { await api("/api/remove", { name }); await poll(); }); card.append(x);
    }
    return card;
  }));
}

/* ---- the set ---- */
async function begin(name) {
  const id = ++request; await live.open(); loading = name; drawSongs();
  try {
    const r = await api("/api/start", { name, played: [...played], best_only: bestOnly }); loading = r.name; drawSongs(); await live.track(r.name); if (id !== request) return;
    await live.start(r.name, r.in ? timeOf(r.name, r.in) : 0); current = { name: r.name, start: r.in, clean: r.in }; over = false; phase = "choose";
  } finally { if (id === request) loading = null; }
  await getRanking();
}
async function choose(name) {
  if (!live.cancel()) return;
  const id = ++request; next = name; answer = ""; spots = picked = null; byHand = {}; phase = "choose"; draw(); live.track(name).catch(() => {});
  const found = await api("/api/spots", { from: current.name, start: current.start, to: name, best_only: bestOnly });
  if (id !== request || !current) return;
  spots = found; suggest(); draw();
}
const possible = bar => bar > current.clean + 2 && timeOf(current.name, bar) > live.position() + LATE;
const noneFit = () => !next && Object.keys(misfit).length > 0 && !partners.length;
const fits = () => spots.pairs.some(row => row.some(p => p.styles.length));  // whether these two songs can be joined at all
const pairAt = (out, into) => spots.pairs[spots.exits.findIndex(x => x.i === out)]?.[spots.entries.findIndex(e => e.i === into)];
/* The best pair that is still possible, keeping what the user has set by hand. */
function bestPair(out, into) {
  let best = null;
  spots.exits.forEach((x, i) => spots.entries.forEach((e, k) => {
    const pair = spots.pairs[i][k]; if (pair.styles.length && (out === undefined ? possible(x.i) : x.i === out) && (into === undefined || e.i === into) && !(best?.pair.score >= pair.score)) best = { out: x.i, in: e.i, pair, style: picked?.style };
  }));
  return best && withStyle(best);
}
/* Keep the way to switch that the user has set if it works here, otherwise take the best one. */
function withStyle(p) { if (p.pair && !p.pair.styles.length) p.style = null; else if (p.pair && !(byHand.style && p.pair.styles.some(s => s.style === p.style))) p.style = p.pair.styles[0].style; return p; }
function suggest() {
  const keep = byHand.in ? picked?.in : undefined; byHand.out = false; picked = bestPair(undefined, keep) || bestPair();
  if (picked && keep !== undefined && picked.in !== keep) setPicked(picked.out, keep);
}
let pairTimer;
function setPicked(out, into) {
  const mine = picked = withStyle({ out, in: into, pair: pairAt(out, into) || null, style: picked.style }); clearTimeout(pairTimer);
  if (!mine.pair) pairTimer = setTimeout(guard(async () => { const pair = await api("/api/pair", { from: current.name, start: current.start, out, to: next, in: into, best_only: bestOnly }); if (picked === mine) { mine.pair = pair; withStyle(mine); draw(true); } }), 150);
}
function setOut(bar) { byHand.out = true; setPicked(bar, byHand.in ? picked.in : bestPair(bar)?.in ?? picked.in); }
function setIn(bar) { byHand.in = true; setPicked(picked.out, bar); }

/* The agent writes how the music of these two songs changes over. */
async function agentMix(onItsOwn) {
  if (mixing || !next || !spots || !picked) return;
  const from = current.name, to = next; mixing = true; draw(true);
  try {
    const r = await api("/api/mix", { from, start: current.start, clean: current.clean, position: live.position(), to, out: byHand.out ? picked.out : null, in: byHand.in ? picked.in : null, text: $("wish").value, mixes, ...(onItsOwn === true ? { played: [...played] } : {}), lang, best_only: bestOnly });
    if (current?.name !== from || next !== to || phase !== "choose") return;
    if (!possible(r.out)) throw new ApiError({ code: "no_place" });
    picked = { out: r.out, in: r.in, pair: pairAt(r.out, r.in), style: "vocals", sheet: r.sheet, why: r.why }; mixes = [...mixes, r.note].slice(-3); answer = r.why ? T.says(r.agent, r.why) : "";
  } finally { mixing = false; draw(true); }
}

/* On its own: choose the next song, mix it, confirm it. The user can change everything in between. */
async function playOn() {
  autoBusy = true; const from = current.name, same = () => auto && current?.name === from && phase === "choose";
  try {
    if (!next) {
      const r = await api("/api/next", { from, start: current.start, position: live.position(), played: [...played], text: $("wish").value, lang, best_only: bestOnly });
      if (!same() || next) return;
      if (!r.song) { stuck = from; toast(T.auto_none); encore = (await api("/api/start", { played: [...played, from], best_only: bestOnly })).name; live.track(encore).catch(() => {}); return; }
      await choose(r.song); if (same() && picked && possible(r.out)) setPicked(r.out, r.in); if (r.why) answer = T.says(r.agent, r.why);
    }
    if (agent && same() && picked && !picked.sheet && !byHand.style) await agentMix(true).catch(e => console.warn(e));
    if (Date.now() < autoWait) return;  // the user has stepped in meanwhile
    if (same() && picked) await confirmSwitch(); else if (same()) stuck = from;
  } catch (e) { autoWait = Date.now() + 8000; throw e; } finally { autoBusy = false; }
}
/* Whoever touches something gets time to finish it before the app goes on by itself. */
const HOLD = 30000; for (const id of ["songs", "tips", "choose", "stripA", "stripB", "ask"]) for (const type of ["pointerdown", "keydown"]) $(id).addEventListener(type, () => { if (auto) autoWait = Date.now() + HOLD; });
const setAuto = guard(async on => { auto = on; stuck = null; autoWait = 0; $("auto").ariaPressed = on; draw(true); if (on && !current && order.some(n => songs[n].state === "ready")) await begin(null); });

/* The agent only fills in the choices, the user still confirms. */
async function askAgent() {
  if (asking || !current) return;
  const from = current.name, to = next; asking = true; answer = ""; drawAsk();
  try {
    const r = await api("/api/ask", { from, start: current.start, clean: current.clean, position: live.position(), to, played: [...played], text: $("wish").value, lang, best_only: bestOnly });
    if (current?.name !== from || next !== to || phase !== "choose") return; // the set has moved on
    if (r.song && r.song !== next) await choose(r.song);
    else if (r.out !== null && spots && possible(r.out)) { byHand = { out: true, in: true, style: true }; picked.style = r.style; setPicked(r.out, r.in); }
    if (r.mix && next) await agentMix(); else answer = r.why ? T.says(r.agent, r.why) : "";
    $("wish").value = ""; draw(true);
  } finally { asking = false; drawAsk(); }
}
function drawAsk() {
  $("ask").classList.toggle("hidden", !(agent && current && phase === "choose")); if (!agent) return;
  $("askLabel").textContent = T.ask_agent(agent); $("send").textContent = asking ? T.thinking : T.send; $("send").disabled = asking; $("answer").textContent = answer;
}

async function confirmSwitch() {
  const id = ++request, p = picked, to = next; phase = "preparing"; draw();
  try {
    const track = live.track(to), r = await fetch("/api/switch", { method: "POST", body: JSON.stringify({ from: current.name, first: current.clean, after: live.position() + AFTER, out: p.out, to, in: p.in, style: p.style, sheet: p.sheet }) });
    if (!r.ok) throw new ApiError(await r.json());
    const info = JSON.parse(r.headers.get("X-Switch")), clip = await live.ctx.decodeAudioData(await r.arrayBuffer()), whole = await track;
    if (id !== request) return;
    if (!live.lineUp(to, clip, whole, info)) throw new ApiError({ code: "too_late" });
    phase = "armed"; draw();
  } catch (e) { if (id === request) { phase = "choose"; if (current && spots) suggest(); draw(); } throw e; }
}
function change() { if (live.cancel()) { if (auto) { autoWait = Date.now() + HOLD; toast(T.hold); } request++; phase = "choose"; draw(); } }
function finish() { request++; live.stop(); current = next = spots = picked = loading = null; played.clear(); auto = false; $("auto").ariaPressed = false; mixes = []; stuck = null; ranking = []; partners = []; misfit = {}; over = false; phase = "choose"; draw(); }

function onSwap(bar) {
  const height = $("stripB").offsetTop - $("stripA").offsetTop;
  played.add(current.name); current = { name: next, start: picked.in, clean: bar }; next = spots = picked = null; answer = ""; byHand = {}; phase = "choose"; request++; draw();
  if (!matchMedia("(prefers-reduced-motion:reduce)").matches) $("stripA").animate([{ transform: `translateY(${height}px)` }, { transform: "none" }], { duration: 550, easing: "cubic-bezier(.3,.8,.3,1)" });
  guard(getRanking)();
}
setInterval(() => {
  if (!live.song) return;
  const bar = live.plan?.info.bar, event = live.tick();
  if (event === "swapped") return onSwap(bar);
  if (event === "ended") { played.add(current.name); request++; current = next = spots = picked = null; phase = "choose"; over = true; draw(); if (auto) { if (order.every(n => played.has(n) || songs[n].state !== "ready")) played.clear(); guard(() => begin(songs[encore] ? encore : null))(); encore = null; } return; }
  if (auto && !autoBusy && !loading && phase === "choose" && stuck !== current.name && Date.now() > autoWait && live.position() > timeOf(current.name, current.clean)) guard(playOn)();
  if (phase === "choose" && picked && !possible(picked.out)) { if (byHand.out) toast(T.passed); suggest(); draw(); }
  if (picked && phase === "choose") document.querySelectorAll("#outs button").forEach(b => { if (!possible(+b.dataset.bar)) b.remove(); });
  drawClock();
}, 100);

/* ---- strips: one bar of music is one block, height is loudness, colour is the section ---- */
const scale = () => innerWidth < 640 ? 4 : 6.5; // pixels per second
function drawStrip(box, name) {
  const d = data(name), k = scale(), H = box.clientHeight - 38, svg = box.querySelector("svg"), nodes = [];
  const make = (tag, attrs) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const a in attrs) e.setAttribute(a, attrs[a]); return e; };
  d.bars.forEach((b, i) => {
    const end = i + 1 < d.bars.length ? d.bars[i + 1].t : Math.min(d.length, b.t + 2.5), s = d.segments.find(s => b.t + .5 >= s.start && b.t + .5 < s.end), h = 8 + b.power ** 1.6 * (H - 8);
    nodes.push(make("rect", { x: b.t * k + .5, width: Math.max(1, (end - b.t) * k - 1.5), y: H - h + 4, height: h, rx: 1.5, fill: s ? COLORS[s.label] || "var(--instrumental)" : "var(--edge)" }));
  });
  d.segments.forEach((s, i) => {
    if (i && d.segments[i - 1].label === s.label) return;
    let z = i; while (d.segments[z + 1]?.label === s.label) z++;
    if ((d.segments[z].end - s.start) * k < 48) return;
    const e = make("text", { x: s.start * k + 2, y: H + 22 }); e.textContent = s.label === "chorus" ? T.chorus(s.n) : T.label[s.label] || ""; nodes.push(e);
  });
  svg.replaceChildren(...nodes); svg.setAttribute("width", d.length * k); svg.style.width = d.length * k + "px";
}
const slide = (box, t) => box.querySelector("svg").style.transform = `translateX(${-t * scale()}px)`;
function spotName(name, bar, isExit) {
  const d = data(name), known = [...(spots?.[isExit ? "exits" : "entries"] || []), ...d[isExit ? "exits" : "entries"]].find(p => p.i === bar), t = d.bars[bar].t, say = p => isExit ? T.exit(p) : T.entry(p);
  if (known) return say(known);
  const edge = d.segments.find(s => Math.abs(s[isExit ? "end" : "start"] - t) < 1.2); if (edge) return say(edge);
  const inside = d.segments.find(s => t >= s.start && t < s.end); return inside ? T.middle(inside) : isExit ? T.exit({}) : "";
}
const nearestBar = (name, t) => data(name).bars.reduce((best, b, i, L) => Math.abs(b.t - t) < Math.abs(L[best].t - t) ? i : best, 0);
function moveTo(side, bar) {
  const bars = data(side === "out" ? current.name : next).bars, last = bars.length - (side === "out" ? 1 : 12);
  const first = side === "out" ? bars.findIndex((b, i) => i > current.clean + 1 && possible(i)) : 0; if (first < 0) return;
  bar = Math.max(first, Math.min(last, bar)); if (picked[side] === bar) return;
  if (side === "out") { byHand.out = true; setPicked(bar, picked.in); } else setIn(bar);
  draw(true);
}
for (const [id, side] of [["stripA", "out"], ["stripB", "in"]]) {
  const box = $(id), name = () => side === "out" ? current.name : next, free = () => picked && phase === "choose"; let x0 = null, t0;
  box.onpointerdown = e => { if (!free() || e.button) return; box.setPointerCapture(e.pointerId); x0 = e.clientX; t0 = timeOf(name(), picked[side]); box.classList.add("dragging"); };
  box.onpointermove = e => { if (x0 === null || !free() || Math.abs(e.clientX - x0) < 3) return; const t = t0 - (e.clientX - x0) / scale(); moveTo(side, nearestBar(name(), t)); slide(box, Math.max(0, Math.min(data(name()).length, t))); };
  box.onpointerup = box.onpointercancel = () => { if (x0 === null) return; x0 = null; box.classList.remove("dragging"); if (picked) slide(box, timeOf(name(), picked[side])); };
  box.onkeydown = e => { const step = { ArrowLeft: -1, ArrowRight: 1, PageDown: -8, PageUp: 8 }[e.key]; if (step && free()) { e.preventDefault(); moveTo(side, picked[side] + step); } };
}

/* ---- drawing ---- */
const spot = (word, name, bar, isExit) => [word, el("b", { textContent: clock(timeOf(name, bar)) }), `(${spotName(name, bar, isExit)})`];
const howOf = p => p.pair?.styles.find(s => s.style === p.style);
const sentence = parts => { const s = parts.join(", "); return s ? s[0].toLocaleUpperCase(lang) + s.slice(1) : ""; };
function drawDecks(keepStrips) {
  const a = current.name; $("pair").classList.toggle("alone", !picked); $("rowB").classList.toggle("hidden", !next); $("dragHint").classList.toggle("hidden", !picked);
  $("nameA").textContent = songs[a].title; $("nameB").textContent = next ? songs[next].title : ""; $("spotA").replaceChildren(); $("spotB").replaceChildren();
  if (!keepStrips) { drawStrip($("stripA"), a); if (next) drawStrip($("stripB"), next); }
  if (!picked) return;
  if (!$("stripA").classList.contains("dragging")) slide($("stripA"), timeOf(a, picked.out));
  if (!$("stripB").classList.contains("dragging")) slide($("stripB"), timeOf(next, picked.in));
  let { before = 0, after = 0 } = howOf(picked) || {}; if (picked.sheet) after = timeOf(a, Math.min(data(a).bars.length - 1, picked.out + picked.sheet.bars)) - timeOf(a, picked.out); $("stripB").style.setProperty("--before", before * scale() + "px"); $("stripA").style.setProperty("--after", after * scale() + "px");
  $("spotA").replaceChildren(...spot(T.end_at, a, picked.out, true)); $("spotB").replaceChildren(...spot(T.start_at, next, picked.in, false));
  for (const [id, name, bar, isExit] of [["stripA", a, picked.out, true], ["stripB", next, picked.in, false]]) Object.assign($(id), { ariaValueMin: 0, ariaValueMax: data(name).bars.length - 1, ariaValueNow: bar, ariaValueText: `${clock(timeOf(name, bar))}, ${spotName(name, bar, isExit)}` });
}
function drawPlaces() {
  $("choose").classList.toggle("hidden", !(picked && phase === "choose")); if (!picked || phase !== "choose") return $("outs").replaceChildren();
  $("askOut").textContent = T.ask_out(songs[current.name].title); $("askIn").textContent = T.ask_in(songs[next].title);
  const list = (known, bar, score) => { known = known.sort((x, y) => score(y) - score(x)).slice(0, 5); return (known.includes(bar) ? known : [...known, bar]).sort((x, y) => x - y); }, bestOut = bestPair()?.out, bestIn = bestPair(picked.out)?.in ?? bestPair()?.in;
  const place = (name, bar, isExit, best, set) => {
    const b = el("button", { ariaPressed: bar === picked[isExit ? "out" : "in"] }, el("b", { textContent: clock(timeOf(name, bar)) }), el("span", { textContent: spotName(name, bar, isExit) }), ...(bar === best ? [el("i", { textContent: T.suggested })] : []), ...(isExit ? [el("small")] : []));
    b.dataset.bar = bar; b.onclick = () => { set(bar); draw(true); }; return b;
  };
  $("outs").replaceChildren(...list(spots.exits.map(x => x.i).filter(i => possible(i) && bestPair(i)), picked.out, i => bestPair(i)?.pair.score ?? -1).map(bar => place(current.name, bar, true, bestOut, setOut)));
  $("ins").replaceChildren(...list(spots.entries.map(e => e.i).filter(i => bestPair(undefined, i)), picked.in, i => pairAt(picked.out, i)?.score ?? bestPair(undefined, i)?.pair.score ?? 0).map(bar => place(next, bar, false, bestIn, setIn)));
  const ways = picked.pair?.styles || [], sings = agent && ways.some(s => s.style === "vocals");
  $("choose").classList.toggle("one", !(ways.length > 1 || sings));  // nothing to choose if there is one way
  const byAgent = sings ? [el("button", { className: "how", disabled: mixing, ariaPressed: !!picked.sheet }, el("strong", { textContent: mixing ? T.thinking : T.how.agent[0] }), el("span", { textContent: T.how.agent[1] }))] : [];
  if (sings) byAgent[0].onclick = guard(() => agentMix());
  $("hows").replaceChildren(...byAgent, ...ways.map((s, i) => {
    const [title, about] = T.how[s.style], b = el("button", { className: "how", ariaPressed: s.style === picked.style && !picked.sheet }, el("strong", {}, title, ...(i ? [] : [el("i", { textContent: T.suggested })])), el("span", { textContent: about }));
    b.onclick = () => { byHand.style = true; picked.style = s.style; picked.sheet = null; answer = ""; draw(true); }; return b;
  }));
  drawClock();
}
function drawDock() {
  $("dock").classList.toggle("hidden", !current); if (!current) return;
  $("pause").textContent = live.paused ? T.resume : T.pause;
  const ok = $("ok"), p = picked?.pair; ok.classList.toggle("hidden", !picked || live.switching); ok.disabled = phase === "preparing" || !!p && !p.styles.length;
  ok.textContent = phase === "armed" ? T.change : T.confirm; ok.className = phase === "armed" ? "" : "primary"; if (!picked || live.switching) ok.classList.add("hidden");
  $("why").textContent = !picked ? (next && spots ? (fits() ? T.no_exit_p : T.no_way_p) : noneFit() ? T.none_fit(songs[current.name].title, ...tempo) : "") : phase === "armed" ? (live.switching ? T.switching_p(songs[current.name].title, songs[next].title) : picked.why || T.ready_p(songs[next].title))
    : p && !p.styles.length ? T.no_way_here : p ? sentence([...(howOf(picked)?.together ? [T.together(howOf(picked).together)] : []), ...(howOf(picked)?.reasons || p.reasons).map(r => T.reason[r])]) : "";
  drawClock();
}
/* Everything that moves with the music. */
let shownSwitching = false;
function drawClock() {
  if (!current || !live.song) return;
  const at = live.position(), length = data(current.name).length; $("time").textContent = `${clock(at)} / ${clock(length)}`;
  if (live.switching !== shownSwitching) { shownSwitching = live.switching; return drawDock(); }
  $("say").textContent = phase === "armed" ? (live.switching ? T.switching : T.countdown(clock(live.plan.enter - live.time + .9))) : phase === "preparing" ? T.preparing : picked ? T.question : next && spots ? (fits() ? T.no_exit : T.no_way) : T.left(clock(length - at));
  if (picked && phase === "choose") document.querySelectorAll("#outs button").forEach(b => { const t = T.from_now(clock(timeOf(current.name, +b.dataset.bar) - at)), s = b.querySelector("small"); if (s.textContent !== t) s.textContent = t; });
}
(function frame() {
  if (current && live.song) {
    const half = $("pair").clientWidth / 2, at = live.position(); let x = half;
    const other = live.entering; $("pair").classList.toggle("both", other !== null);
    if (other !== null) { slide($("stripA"), at); slide($("stripB"), other); }
    else if (picked) x = Math.max(4, half + (at - timeOf(current.name, picked.out)) * scale()); else slide($("stripA"), at);
    $("needle").style.left = x + "px"; $("past").style.width = x + "px";
  }
  requestAnimationFrame(frame);
})();
function draw(keepStrips) {
  drawSongs(); $("decks").classList.toggle("hidden", !current); $("empty").classList.toggle("hidden", !!current); drawDock(); drawAsk(); drawTips(); $("auto").textContent = T.auto(agent);
  if (current) { drawDecks(keepStrips === true); return drawPlaces(); }
  $("choose").classList.add("hidden");
  const ready = order.filter(n => songs[n].state === "ready"), busy = order.some(n => isBusy(songs[n])), [title, text, button] = $("empty").children;
  const say = (a, b, c, f) => { title.textContent = a; text.textContent = b; button.classList.toggle("hidden", !c); button.textContent = c || ""; button.onclick = f; };
  if (ready.length > 1) over ? say(T.over, T.over_p) : say(T.pick_first, T.pick_first_p, T.you_pick, guard(() => begin(null)));
  else if (busy) say(T.working, T.working_p);
  else say(T.drop_songs, ready.length ? T.need_two : T.drop_songs_p, T.choose_files, () => $("file").click());
}

/* ---- buttons ---- */
$("auto").onclick = () => setAuto(!auto); $("closeFound").onclick = () => { lookups++; found = null; drawFound(); };
$("query").oninput = () => drawSongs(); $("all").onclick = () => { showAll = !showAll; drawSongs(); };
$("find").onsubmit = e => { e.preventDefault(); const q = $("query").value.trim(); if (q) guard(lookUp)(T.results(q), "/api/search", { text: q }); };
$("ideas").onclick = guard(async () => { ideasBusy = true; drawTips(); try { await lookUp(T.ideas_title(songs[current.name].title), "/api/ideas", { text: $("wish").value }); } finally { ideasBusy = false; drawTips(); } });
$("ask").onsubmit = e => { e.preventDefault(); guard(askAgent)(); };
const togglePause = guard(async () => { if (!current) return; await (live.paused ? live.ctx.resume() : live.ctx.suspend()); drawDock(); });
$("pause").onclick = togglePause; $("finish").onclick = finish;
$("ok").onclick = guard(() => phase === "armed" ? change() : confirmSwitch());
addEventListener("keydown", e => { if (e.key === " " && e.target === document.body) { e.preventDefault(); togglePause(); } });
const setMode = best => guard(async () => {
  if (bestOnly === best) return;
  bestOnly = best; $("best").ariaPressed = best; $("long").ariaPressed = !best;
  if (current) { await getRanking(); if (next && phase === "choose") await choose(next); }
});
$("best").onclick = setMode(true); $("long").onclick = setMode(false); $("lang").onclick = () => setLanguage(T.other);

/* ---- files ---- */
const upload = guard(async files => {
  for (const f of files) { const r = await fetch("/api/songs/" + encodeURIComponent(f.name), { method: "PUT", body: f }); if (!r.ok) toast(new ApiError(await r.json()).text); await poll(); }
});
$("add").onclick = () => $("file").click(); $("file").onchange = e => { upload([...e.target.files]); e.target.value = ""; };
let depth = 0; const dropping = on => document.body.classList.toggle("dropping", on);
addEventListener("dragenter", e => { if (e.dataTransfer?.types.includes("Files")) { depth++; dropping(true); } });
addEventListener("dragleave", () => { if (depth && !--depth) dropping(false); });
addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", e => { e.preventDefault(); depth = 0; dropping(false); if (e.dataTransfer.files.length) upload([...e.dataTransfer.files]); });
addEventListener("resize", () => { if (current) draw(); });

setLanguage(lang);
api("/api/agent").then(r => { agent = r.name; draw(true); }).catch(() => {});
(function loop() { poll().catch(() => {}).finally(() => setTimeout(loop, Object.values(songs).some(isBusy) ? 1200 : 4000)); })();
