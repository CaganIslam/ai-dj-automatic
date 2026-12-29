"use strict";
const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...children) => { const e = Object.assign(document.createElement(tag), props); e.append(...children); return e; };
const clock = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const COLORS = { chorus: "var(--chorus)", verse: "var(--verse)", intro: "var(--edge)", outro: "var(--edge)", start: "var(--edge)", end: "var(--edge)" };
const VOCAL_RISK = 0.33;
const audio = $("audio");

let lang = localStorage.lang || (navigator.language.startsWith("tr") ? "tr" : "en");
let T = LANGUAGES[lang];
let songs = {}, order = [], bestOnly = true;
let mix = [];          // [{name, in, out, style}] bars; out is null for the song that is playing now
let suggestions = [];  // per next song: up to 3 options
let next = null;       // name of the song shown on the lower strip
let picked = null;     // {out, in, overlap, custom}; overlap is [seconds before, after] the switch, or null
let wanted = "blend";  // "blend" or "cut", used when the songs allow it
let sounding = null;   // key of the option being played, or "all"
let request = 0;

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
const playing = () => mix[mix.length - 1], data = name => songs[name].data, timeOf = (name, bar) => data(name).bars[bar].t;
const isBusy = s => s.state === "queued" || s.state === "working";

function setLanguage(l) {
  lang = localStorage.lang = l; T = LANGUAGES[l]; document.documentElement.lang = l;
  document.querySelectorAll("[data-t]").forEach(e => e.textContent = T[e.dataset.t]);
  document.querySelectorAll("[data-aria]").forEach(e => e.ariaLabel = T[e.dataset.aria]);
  $("seam").dataset.label = T.seam; document.body.dataset.drop = T.drop; draw();
}

/* ---- song list ---- */
let fingerprint = "";
async function poll() {
  const list = await api("/api/songs"), print = JSON.stringify(list.map(s => [s.name, s.state]));
  if (print === fingerprint) return;
  const readyBefore = Object.values(songs).filter(s => s.state === "ready").length;
  fingerprint = print; songs = Object.fromEntries(list.map(s => [s.name, s])); order = list.map(s => s.name);
  if (mix.length && list.filter(s => s.state === "ready").length !== readyBefore) await getSuggestions(next); else draw();
}

function drawSongs() {
  $("songs").replaceChildren(...order.map(name => {
    const s = songs[name], ready = s.state === "ready", used = mix.some(m => m.name === name), current = mix.length && playing().name === name;
    const note = s.state === "queued" ? T.s_queued : s.state === "working" ? T.s_working : s.state === "error" ? T.error[s.error] || T.error.unknown
      : current ? T.playing : used ? T.s_used : name === next ? T.up_next : s.artist || clock(s.data.length);
    const pick = el("button", { disabled: !ready || used, title: s.artist ? `${s.title}, ${s.artist}` : s.title }, el("b", { textContent: s.title }), el("small", { textContent: note }));
    pick.onclick = guard(() => mix.length ? showNext(name) : begin(name));
    const card = el("div", { className: "song" + (current ? " playing" : name === next ? " next" : used ? " used" : "") + (s.state === "working" ? " working" : "") }, pick);
    if (!used && name !== next && s.state !== "working") {
      const x = el("button", { className: "remove", textContent: "×", ariaLabel: T.remove(s.title) });
      x.onclick = guard(async () => { await api("/api/remove", { name }); await poll(); }); card.append(x);
    }
    return card;
  }));
}

/* ---- flow ---- */
async function begin(name) { const r = await api("/api/start", { name, best_only: bestOnly }); mix = [{ name: r.name, in: r.in, out: null, style: null }]; await getSuggestions(); }
async function getSuggestions(keep) {
  const id = ++request, p = playing();
  const r = await api("/api/suggest", { name: p.name, in: p.in, best_only: bestOnly, exclude: mix.map(m => m.name) });
  if (id !== request) return;
  suggestions = r;
  const i = Math.max(0, keep ? r.findIndex(o => o[0].to === keep) : 0);
  if (!r.length) { next = picked = null; return draw(); }
  if (!(keep && picked && next === keep)) { next = r[i][0].to; picked = pick(r[i][0]); }
  draw();
}
function showNext(name) { const o = suggestions.find(o => o[0].to === name); if (!o) return; stop(); next = name; picked = pick(o[0]); draw(); }
const pick = o => ({ out: o.out, in: o.in, overlap: o.overlap }), styleOf = o => o.overlap && wanted === "blend" ? "blend" : "cut";
function accept(o) { stop(); Object.assign(playing(), { out: o.out, style: wanted }); mix.push({ name: next, in: o.in, out: null, style: null }); next = picked = null; return getSuggestions(); }
const optionsForNext = () => suggestions.find(o => o[0].to === next);

/* ---- strips: one bar of music is one block, height is loudness, colour is the section ---- */
const scale = () => innerWidth < 640 ? 4 : 6.5; // pixels per second
function drawStrip(box, name, from) {
  const d = data(name), k = scale(), H = box.clientHeight - 38, svg = box.querySelector("svg"), nodes = [];
  const make = (tag, attrs) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const a in attrs) e.setAttribute(a, attrs[a]); return e; };
  d.bars.forEach((b, i) => {
    const end = i + 1 < d.bars.length ? d.bars[i + 1].t : Math.min(d.length, b.t + 2.5), s = d.segments.find(s => b.t + .5 >= s.start && b.t + .5 < s.end), h = 8 + b.power ** 1.6 * (H - 8);
    nodes.push(make("rect", { x: b.t * k + .5, width: Math.max(1, (end - b.t) * k - 1.5), y: H - h + 4, height: h, rx: 1.5, fill: s ? COLORS[s.label] || "var(--instrumental)" : "var(--edge)", opacity: i < from ? .3 : 1 }));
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
  const d = data(name), known = d[isExit ? "exits" : "entries"].find(p => p.i === bar), t = d.bars[bar].t, say = p => isExit ? T.exit(p) : T.entry(p);
  if (known) return say(known);
  const edge = d.segments.find(s => Math.abs(s[isExit ? "end" : "start"] - t) < 1.2); if (edge) return say(edge);
  const inside = d.segments.find(s => t >= s.start && t < s.end); return inside ? T.middle(inside) : isExit ? T.exit({}) : "";
}
const clamp = (side, bar) => side === "out" ? Math.max(playing().in + 4, Math.min(data(playing().name).bars.length - 1, bar)) : Math.max(0, Math.min(data(next).bars.length - 5, bar));
const nearestBar = (name, t) => data(name).bars.reduce((best, b, i, L) => Math.abs(b.t - t) < Math.abs(L[best].t - t) ? i : best, 0);
function moveTo(side, bar) {
  bar = clamp(side, bar); if (picked[side] === bar) return;
  stop(); picked = { ...picked, [side]: bar }; const known = optionsForNext().find(o => o.out === picked.out && o.in === picked.in);
  picked.custom = !known; if (known) picked.overlap = known.overlap; else checkOverlap(); drawSpots(); drawOptions();
}
let overlapTimer;
function checkOverlap() { // ask the engine how long the songs can play together at a spot the user picked
  clearTimeout(overlapTimer); const mine = picked, p = playing();
  overlapTimer = setTimeout(guard(async () => { const o = await api("/api/overlap", { from: p.name, start: p.in, out: mine.out, to: next, in: mine.in }); if (picked === mine) { mine.overlap = o; drawSpots(); drawOptions(); } }), 150);
}
for (const [id, side] of [["stripA", "out"], ["stripB", "in"]]) {
  const box = $(id), name = () => side === "out" ? playing().name : next; let x0 = null, t0;
  box.onpointerdown = e => { if (!picked || e.button) return; box.setPointerCapture(e.pointerId); x0 = e.clientX; t0 = timeOf(name(), picked[side]); box.classList.add("dragging"); };
  box.onpointermove = e => { if (x0 === null || Math.abs(e.clientX - x0) < 3) return; const t = t0 - (e.clientX - x0) / scale(); moveTo(side, nearestBar(name(), t)); slide(box, Math.max(0, Math.min(data(name()).length, t))); };
  box.onpointerup = box.onpointercancel = () => { if (x0 === null) return; x0 = null; box.classList.remove("dragging"); slide(box, timeOf(name(), picked[side])); };
  box.onkeydown = e => { const step = { ArrowLeft: -1, ArrowRight: 1, PageDown: -8, PageUp: 8 }[e.key]; if (step && picked) { e.preventDefault(); moveTo(side, picked[side] + step); } };
}

/* ---- drawing ---- */
const spot = (word, name, bar, isExit) => [word, el("b", { textContent: clock(timeOf(name, bar)) }), `(${spotName(name, bar, isExit)})`];
function drawSpots() {
  const a = playing().name; $("nameA").textContent = songs[a].title; $("nameB").textContent = songs[next].title;
  slide($("stripA"), timeOf(a, picked.out)); slide($("stripB"), timeOf(next, picked.in));
  const [before, after] = styleOf(picked) === "blend" ? picked.overlap : [0, 0]; $("stripB").style.setProperty("--before", before * scale() + "px"); $("stripA").style.setProperty("--after", after * scale() + "px");
  $("spotA").replaceChildren(...spot(T.end_at, a, picked.out, true)); $("spotB").replaceChildren(...spot(T.start_at, next, picked.in, false));
  for (const [id, name, bar, isExit] of [["stripA", a, picked.out, true], ["stripB", next, picked.in, false]]) Object.assign($(id), { ariaValueMin: 0, ariaValueMax: data(name).bars.length - 1, ariaValueNow: bar, ariaValueText: `${clock(timeOf(name, bar))}, ${spotName(name, bar, isExit)}` });
}
const keyOf = o => `${o.out}-${o.in}`, sentence = parts => { const s = parts.join(", "); return s[0].toLocaleUpperCase(lang) + s.slice(1); };
function drawOptions() {
  const together = o => styleOf(o) === "blend" ? [T.together(Math.round(o.overlap[0] + o.overlap[1]))] : [];
  const list = optionsForNext().map(o => ({ ...o, why: sentence([...together(o), ...o.reasons.map(r => T.reason[r])]) })), a = playing().name, top = suggestions[0][0].to;
  if (picked.custom) { const clean = Math.min(data(a).bars[picked.out].out_clean, data(next).bars[picked.in].in_clean); list.unshift({ ...pick(picked), custom: true, why: sentence([T.your_spot, ...together(picked), ...(clean < VOCAL_RISK ? [T.reason.vocal_risk] : [])]) }); }
  $("heading").textContent = T.from_to(songs[a].title, songs[next].title);
  $("sub").textContent = suggestions.length > 1 ? (top === next ? T.best_next : T.also_ok(songs[top].title)) : "";
  const canBlend = !!picked.overlap, blending = styleOf(picked) === "blend"; $("blend").disabled = !canBlend; $("blend").ariaPressed = blending; $("cut").ariaPressed = !blending;
  $("styleNote").textContent = !canBlend ? T.style_none : blending ? T.style_blend : T.style_cut;
  $("options").replaceChildren(...list.map(o => {
    const on = sounding === keyOf(o), selected = o.out === picked.out && o.in === picked.in;
    const listen = el("button", { textContent: on ? T.stop : T.listen }), use = el("button", { textContent: T.choose, className: selected ? "primary" : "" });
    listen.onclick = guard(async () => { if (on) return stop(); if (!selected) { picked = pick(o); drawSpots(); } await preview(o); });
    use.onclick = guard(() => accept(o));
    return el("div", { className: "option" + (selected ? " selected" : "") },
      el("div", { className: "spots" }, el("span", {}, ...spot(T.end_at, a, o.out, true)), el("span", {}, ...spot(T.start_at, next, o.in, false))),
      el("div", { className: "reason", textContent: o.why }), el("div", { className: "buttons" }, listen, use));
  }));
}
function drawMix() {
  $("mixPart").classList.toggle("hidden", !mix.length); if (!mix.length) return;
  $("mix").replaceChildren(...mix.map(m => {
    const from = m.in ? timeOf(m.name, m.in) : 0, to = m.out === null ? null : timeOf(m.name, m.out);
    return el("li", { className: to === null ? "current" : "", style: `flex:${Math.max(20, to === null ? 35 : to - from)} 1 0` }, el("b", { textContent: songs[m.name].title }), el("small", { textContent: to === null ? T.from_time(clock(from)) : `${clock(from)} - ${clock(to)}` }));
  }));
  const single = mix.length < 2; $("playAll").disabled = $("download").disabled = single; $("undo").classList.toggle("hidden", single); $("playAll").textContent = sounding === "all" ? T.stop : T.play_all;
}
function draw() {
  drawSongs(); drawMix();
  const ready = order.filter(n => songs[n].state === "ready"), busy = order.some(n => isBusy(songs[n])), show = mix.length && next && picked;
  $("decks").classList.toggle("hidden", !show); $("suggestions").classList.toggle("hidden", !show); $("empty").classList.toggle("hidden", !!show);
  if (show) { drawStrip($("stripA"), playing().name, playing().in); drawStrip($("stripB"), next, 0); drawSpots(); drawOptions(); return; }
  const [title, text, button] = $("empty").children, choose = () => $("file").click();
  const say = (a, b, c, f) => { title.textContent = a; text.textContent = b; button.classList.toggle("hidden", !c); button.textContent = c || ""; button.onclick = f; };
  if (mix.length) busy ? say(T.new_song, T.new_song_p) : say(T.no_more, T.no_more_p, T.add, choose);
  else if (ready.length > 1) say(T.pick_first, T.pick_first_p, T.you_pick, guard(() => begin(null)));
  else if (busy) say(T.working, T.working_p);
  else say(T.drop_songs, ready.length ? T.need_two : T.drop_songs_p, T.choose_files, choose);
}

/* ---- sound ---- */
let needleFrame;
function stop() { audio.pause(); sounding = null; cancelAnimationFrame(needleFrame); $("needle").classList.add("hidden"); if (mix.length) { drawMix(); if (next && picked) drawOptions(); } }
async function preview(o) {
  stop(); const mine = sounding = keyOf(o), p = playing(); drawOptions(); let r;
  try { r = await api("/api/render", { items: [[p.name, p.in, o.out, wanted], [next, o.in, null, "cut"]], preview: true }); } catch (e) { stop(); throw e; }
  if (sounding !== mine) return;
  audio.src = r.url; await audio.play(); $("needle").classList.remove("hidden");
  (function move() { $("needle").style.left = `calc(50% + ${(audio.currentTime - r.starts[1]) * scale()}px)`; needleFrame = requestAnimationFrame(move); })();
}
audio.onended = stop;
const renderAll = () => api("/api/render", { items: mix.map(m => [m.name, m.in, m.out, m.style]), best_only: bestOnly });
$("playAll").onclick = guard(async () => {
  if (sounding === "all") return stop();
  stop(); sounding = "all"; $("playAll").textContent = T.preparing; let r;
  try { r = await renderAll(); } catch (e) { stop(); throw e; }
  if (sounding !== "all") return; audio.src = r.url; await audio.play(); drawMix();
});
$("download").onclick = guard(async () => {
  const b = $("download"); b.disabled = true; b.textContent = T.preparing;
  try { const r = await renderAll(); el("a", { href: r.url + "?download", download: "my-mix.mp3" }).click(); } finally { b.textContent = T.download; b.disabled = false; }
});
$("undo").onclick = guard(async () => { stop(); const last = mix.pop(); playing().out = null; next = picked = null; await getSuggestions(last.name); });
$("restart").onclick = () => { stop(); mix = []; next = picked = null; draw(); };
const setMode = best => guard(async () => {
  if (bestOnly === best) return;
  stop(); bestOnly = best; $("best").ariaPressed = best; $("long").ariaPressed = !best;
  if (mix.length === 1) await begin(mix[0].name); else if (mix.length) { picked = null; await getSuggestions(next); }
});
const setStyle = s => () => { if (wanted === s) return; stop(); wanted = s; drawSpots(); drawOptions(); };
$("blend").onclick = setStyle("blend"); $("cut").onclick = setStyle("cut");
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
addEventListener("resize", () => { if (next && picked) draw(); });

setLanguage(lang);
(function loop() { poll().catch(() => {}).finally(() => setTimeout(loop, Object.values(songs).some(isBusy) ? 1200 : 4000)); })();
