"""AI DJ Automatic: a small server that only this computer can reach. Run: python app.py"""
import hashlib
import io
import json
import pathlib
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unicodedata
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import mutagen
import numpy as np
import soundfile as sf

import agent
import discover
import engine
from engine import DATA, ROOT, STEMS, TIME_TO_LEAVE, SongError

PORT = 8799
URL = f"http://127.0.0.1:{PORT}"
SONGS = DATA / "songs"
REMOVED = DATA / "removed"
TITLES = DATA / "titles.json"  # titles of songs without tags, the files have simpler names
INBOX = pathlib.Path.home() / "Music" / "AI DJ"  # songs put in this folder are added on their own
FORMATS = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac", ".aiff", ".aif"}
MAX_UPLOAD = 400_000_000
LOOK_AHEAD = 5  # songs that are planned ahead when the app plays on its own
MIX_TIME, MIX_PLACES, MIX_TRIES = 25, 5, 3  # seconds an agent may need to write a mix, how many places it sees, how often it may correct itself
ANALYZER = pathlib.Path(sys.executable).parent / "allin1-mlx"

songs = {}  # name -> analysis
states = {}  # name -> title, artist, state
jobs = queue.Queue()
render_lock = threading.Lock()
add_lock = threading.Lock()


# ---------- songs ----------
def read_tags(path):
    try:
        tags = mutagen.File(path, easy=True) or {}
        return (tags.get("title") or [""])[0], (tags.get("artist") or [""])[0]
    except Exception:
        return "", ""


def safe_name(title):
    ascii_title = unicodedata.normalize("NFKD", title.replace("ı", "i")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", ascii_title).strip("-")[:60] or "song"


def run_analyzer(wav, demix_dir, cwd):
    return subprocess.run(
        [str(ANALYZER), str(wav), "--out-dir", str(cwd / "struct"), "--keep-byproducts", "--demix-dir", str(demix_dir), "--spec-dir", str(cwd / "spec")],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, cwd=cwd)


def process(name):
    """Split the song into stems and find beats and sections. About 15 seconds per song."""
    source = next(p for p in SONGS.iterdir() if p.stem == name)
    target = STEMS / name / f"{name}.json"
    if not target.exists():
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp).resolve()
            try:
                sf.write(tmp / f"{name}.wav", engine.load_audio(source), engine.SR)
            except SongError:
                raise
            except Exception:
                raise SongError("unreadable_file")
            run = run_analyzer(tmp / f"{name}.wav", DATA / "demix", tmp)
            found = next((p for p in (target, tmp / "struct" / f"{name}.json") if p.exists()), None)
            if not found:
                print(run.stdout[-1500:], run.stderr[-3000:], file=sys.stderr)
                raise SongError("analysis_failed")
            if found != target:
                shutil.copy(found, target)
    song = engine.analyze(name)
    engine.activity(song)  # keep it ready, the first suggestions need it
    return song


def worker():
    while True:
        name = jobs.get()
        if name not in states:
            continue
        states[name]["state"] = "working"
        try:
            songs[name] = process(name)
            states[name]["state"] = "ready"
        except Exception as e:
            traceback.print_exc()
            if name in states:
                states[name].update(state="error", error=str(e) if isinstance(e, SongError) else "analysis_failed")


def titles():
    return json.loads(TITLES.read_text()) if TITLES.exists() else {}


def add_song(path, title=None):
    tag_title, artist = read_tags(path)
    title = title or titles().get(path.stem)
    states[path.stem] = dict(name=path.stem, title=tag_title or title or path.stem.replace("-", " "), artist=artist, state="queued")
    jobs.put(path.stem)


def take(data, title, suffix):
    """Keep a copy of a new song and queue it for analysis. Returns its name."""
    with add_lock:
        base = name = safe_name(title)
        i = 2
        while name in states or (STEMS / name).exists() or any(p.stem == name for p in SONGS.iterdir()):
            name, i = f"{base}-{i}", i + 1
        path = SONGS / f"{name}{suffix}"
        path.write_bytes(data)
        TITLES.write_text(json.dumps(titles() | {name: title}, ensure_ascii=False))
        add_song(path, title)
    return name


def look_in_folder(checked):
    """Add the songs in INBOX that are not in the app yet. Songs that were removed on the page stay removed.
    checked: files that need no second look."""
    digest = lambda p: hashlib.sha1(p.read_bytes()).digest()
    new = []
    for path in sorted(INBOX.iterdir()) if INBOX.is_dir() else []:
        info = path.stat()
        key = (path.name, info.st_size, info.st_mtime)
        if path.suffix.lower() in FORMATS and key not in checked and 0 < info.st_size < MAX_UPLOAD and time.time() - info.st_mtime > 4:  # not while it downloads
            checked.add(key)
            new.append(path)
    if new:
        known = {digest(p) for folder in (SONGS, REMOVED) if folder.is_dir() for p in folder.iterdir()}
        for path in new:
            if digest(path) not in known:
                known.add(digest(path))
                take(path.read_bytes(), path.stem, path.suffix.lower())


def watch_folder():
    checked = set()
    while True:
        try:
            look_in_folder(checked)
        except Exception:
            traceback.print_exc()
        time.sleep(3)


# ---------- audio ----------
def wav(y):
    data = io.BytesIO()
    sf.write(data, y, engine.SR, format="WAV", subtype="PCM_16")
    return data.getvalue()


# ---------- http ----------
def api_start(body):
    """Start with the given song, or with the song that has the best possible first transition."""
    best_only = bool(body.get("best_only", True))
    name = body.get("name")
    if not name:
        ready = [s for n, s in list(songs.items()) if n not in body.get("played", [])] or list(songs.values())
        played = set(songs) - {s["name"] for s in ready}

        def best(a):
            start = engine.start_bar(a, best_only)
            return chain(a["name"], start, played, best_only), max((p["score"] for p in engine.partners(a, start, [b for b in ready if b is not a], best_only)), default=0)
        name = max(ready, key=best)["name"]
    return {"name": name, "in": engine.start_bar(songs[name], best_only)}


def api_rank(body):
    """The songs that could follow the playing one, best first."""
    others = [s for n, s in list(songs.items()) if n != body["from"]]
    a = songs[body["from"]]
    order, misfit = engine.rank(a, int(body["start"]), others, bool(body.get("best_only", True)))
    fitting = [dict(p, reasons=p["reasons"][:2]) for p in engine.partners(a, int(body["start"]), others, bool(body.get("best_only", True)))]
    return dict(order=order, misfit=misfit, partners=fitting, tempo=[round(a["bpm"] * (1 - engine.MAX_GAP)), round(a["bpm"] * (1 + engine.MAX_GAP))])


def api_spots(body):
    return engine.spots(songs[body["from"]], int(body["start"]), songs[body["to"]], bool(body.get("best_only", True)))


def api_pair(body):
    """How well a pair of places fits that the user found by dragging."""
    point = lambda key: dict(i=int(body[key]), score=0.35)
    return engine.score_pair(songs[body["from"]], int(body["start"]), point("out"), songs[body["to"]], point("in"), bool(body.get("best_only", True)))


def api_ask(body):
    """Let the user's own AI agent choose the next song or the switch."""
    helper = agent.find()
    if not helper:
        raise SongError("no_agent")
    best_only, a, b, position = bool(body.get("best_only", True)), songs[body["from"]], songs.get(body.get("to")), float(body["position"])
    ready = {n: s for n, s in list(songs.items()) if n != a["name"]}
    fitting = [p["name"] for p in engine.partners(a, int(body["start"]), list(ready.values()), best_only)]
    names = [n for n in fitting + ([b["name"]] if b and b["name"] not in fitting else []) if n not in body.get("played", []) or n == body.get("to")][:20]
    found = engine.spots(a, int(body["start"]), b, best_only) if b else None
    if b:  # the answer takes a few seconds, so leave out the exits that will be over
        keep = [i for i, x in enumerate(found["exits"]) if x["i"] > int(body["clean"]) + 2 and a["bars"][x["i"]]["t"] > position + 25]
        found = dict(exits=[found["exits"][i] for i in keep], entries=found["entries"], pairs=[found["pairs"][i] for i in keep])
    titles = {n: s["title"] + (f" by {s['artist']}" if s["artist"] else "") for n, s in list(states.items())}
    text = agent.brief(a, position, b, found, [ready[n] for n in names], titles, str(body.get("text", "")))
    try:
        answer = agent.ask(helper, text, "Turkish" if body.get("lang") == "tr" else "English")
    except Exception as e:
        print("The agent did not answer:", e, file=sys.stderr)
        raise SongError("agent_failed")
    return dict(agent.check(answer, body.get("to"), found, names), agent=helper[0])


def api_mix(body):
    """Let the user's own AI agent write how the music changes over, check it, and let it correct what does not work.
    Returns the places and the sheet for /api/switch."""
    helper = agent.find()
    if not helper:
        raise SongError("no_agent")
    best_only, a, b = bool(body.get("best_only", True)), songs[body["from"]], songs[body["to"]]
    start, clean, soonest = int(body["start"]), int(body["clean"]), float(body["position"]) + MIX_TIME
    found = engine.spots(a, start, b, best_only)
    offers = []
    for x, row in zip(found["exits"], found["pairs"]):
        for e, pair in zip(found["entries"], row):
            fits = next((s for s in pair["styles"] if s["style"] == "vocals"), None)
            if fits and x["i"] > clean + 2 and a["bars"][x["i"]]["t"] > soonest and (body.get("out") in (None, x["i"])) and (body.get("in") in (None, e["i"])):
                offers.append((pair["score"], x, e, fits["fit"]))
    if body.get("played") is not None:  # the set goes on without the user, so the next song needs a way out as well
        ahead = {e["i"]: chain(b["name"], e["i"], set(body["played"]) | {a["name"]}, best_only) for _, _, e, _ in offers}
        offers = [o for o in offers if ahead[o[2]["i"]] >= min(max(ahead.values()), LOOK_AHEAD - 1)]
    offers = [(*o, when) for o in sorted(offers, key=lambda o: -o[0])[: 2 * MIX_PLACES] if (when := engine.possible_changes(a, start, o[1]["i"], b, o[2]["i"]))][:MIX_PLACES]
    if not offers:
        raise SongError("no_place")
    places = []
    for _, x, e, fit, when in offers:
        say = "; ".join(f"first change on bar {k} ({k * a['bar']:.0f} s): gone by bar {', '.join(map(str, ends))}" for k, ends in when.items())
        rows = engine.bar_rows(a, b, engine.plan_vocals(a, start, x["i"], b, e["i"]), x["i"], e["i"])
        digit = lambda part, v: "".join("-" if y is None else str(round(9 * y)) if part == "voice" else agent.digits([y]) for y in v)
        old = {part: digit(part, v[:4]) + " | " + digit(part, v[4:]) for part, v in rows["old"].items()}
        places.append(dict(out=x["i"], into=e["i"], exit=agent.place(x), entry=agent.place(e), fit=fit, seconds=a["bar"], when=say, old=old, new={part: digit(part, v) for part, v in rows["new"].items()}))
    title = {n: s["title"] + (f" by {s['artist']}" if s["artist"] else "") for n, s in list(states.items())}
    text = agent.mix_brief(a, b, places, title, str(body.get("text", "")), [str(m)[:300] for m in body.get("mixes", [])][-3:])
    language, wrong, began = "Turkish" if body.get("lang") == "tr" else "English", "", time.time()
    for turn in range(MIX_TRIES):
        if turn and time.time() - began > MIX_TIME - 10:
            break
        try:
            answer = agent.ask(helper, text + wrong, language, agent.MIX_RULES)
        except Exception as e:
            print("The agent did not answer:", e, file=sys.stderr)
            raise SongError("agent_failed")
        try:
            place = places[int(answer["switch"]) - 1] if 1 <= int(answer["switch"]) <= len(places) else places[0]
            sheet = engine.read_sheet(answer)
            if not engine.plan_vocals(a, start, place["out"], b, place["into"], sheet):
                raise ValueError("the new song does not sing enough before your first change, or its own beat is missing where you end. Use another switch or other bars")
            y, info = engine.render_switch(a, max(start, place["out"] - 4 * engine.RAMP_BARS), place["out"], b, place["into"], "vocals", sheet)
            heard = engine.listen(y, info, a["bar"])
            normal = min(np.median(heard["before"]), np.median(heard["after"]))
            quiet = [k for k, v in enumerate(heard["during"][:-1]) if v < normal - 5]
            if heard["hole"] is not None:
                raise ValueError(f"I played it and there is a silent hole around bar {heard['hole']:.1f}, because the new singer pauses there. Keep the music on in that place")
            if quiet:
                raise ValueError(f"I played it and measured: bars {', '.join(map(str, quiet))} are much quieter than both songs. Keep more of the music there")
        except (ValueError, KeyError, TypeError) as e:
            print("The mix needs another try:", e, file=sys.stderr)
            wrong = f"\n\nYour last answer was {json.dumps(answer, ensure_ascii=False)}\nIt does not work: {e}. Answer again with the whole JSON."
            continue
        return {"out": place["out"], "in": place["into"], "sheet": dict(bars=sheet["bars"], moves=sheet["moves"]), "note": agent.note(sheet), "why": str(answer.get("why") or "")[:240], "agent": helper[0]}
    raise SongError("agent_failed")


_after = {}


def after(name, into, best_only):
    """The songs that could follow this one if it starts at bar `into`, as [(name, bar where it would start)]. Remembered until the song list changes."""
    key = (name, into, best_only, frozenset(songs))
    if key not in _after:
        if len(_after) > 3000:
            _after.clear()
        a = songs[name]
        soonest = a["bars"][into]["t"] + TIME_TO_LEAVE
        _after[key] = [(p["name"], p["into"]) for p in engine.partners(a, into, [s for n, s in list(songs.items()) if n != name], best_only, soonest)]
    return _after[key]


def chain(name, into, played, best_only, most=LOOK_AHEAD):
    """How many songs in a row could follow this one."""
    longest = 0
    for n, start in after(name, into, best_only)[:5] if most else []:
        if n not in played:
            longest = max(longest, 1 + chain(n, start, played | {name}, best_only, most - 1))
        if longest == most:
            break
    return longest


def api_next(body):
    """Choose the next song without the user: by the agent if there is one, otherwise by the numbers."""
    a, best_only = songs[body["from"]], bool(body.get("best_only", True))
    played = set(body.get("played", [])) | {a["name"]}
    rest = [s for n, s in list(songs.items()) if n not in played]
    found = engine.partners(a, int(body["start"]), rest, best_only, float(body.get("position", 0)) + MIX_TIME)[:12]
    if not found:
        return dict(song=None, why="", agent=None)
    then = {p["name"]: chain(p["name"], p["into"], played, best_only) for p in found}
    far = max(then.values())  # do not walk into a dead end
    names = [p["name"] for p in found if then[p["name"]] >= min(far, LOOK_AHEAD - 1)][:6]
    choice = dict(song=names[0], why="", agent=None)
    place = {p["name"]: {"out": p["out"], "in": p["into"]} for p in found}
    helper = agent.find() if body.get("agent", True) else None
    if helper and len(names) > 1:
        title = lambda n: states[n]["title"] + (f" by {states[n]['artist']}" if states[n]["artist"] else "")
        about = lambda s: f"{title(s['name'])}, {s['bpm']} BPM"
        text = "\n".join([f"Playing: {about(a)}", "Played before: " + (", ".join(title(n) for n in body.get("played", []) if n in states) or "nothing"), "Songs that fit, best first (id: title, tempo):"]
                         + [f"{n}: {about(songs[n])}" for n in names] + [f"The user says: {str(body.get('text', '')).strip()[:300] or 'you decide'}"])
        try:
            answer = agent.ask(helper, text, "Turkish" if body.get("lang") == "tr" else "English", agent.NEXT_RULES)
            if answer.get("song") in names:
                choice = dict(song=answer["song"], why=str(answer.get("why") or "")[:240], agent=helper[0])
        except Exception as e:
            print("The agent did not answer:", e, file=sys.stderr)
    return choice | place[choice["song"]]


def country(body):
    return "TR" if body.get("lang") == "tr" else "US"


def owned(song):
    """The name of this song in the app if the user has it already."""
    title, artist = discover.plain(song["title"]), discover.plain(song["artist"])
    for n, s in list(states.items()):
        mine = f" {discover.plain(s['title'])} {discover.plain(s['artist'])} "
        if title and f" {title} " in mine and (not s["artist"] and len(title) > 5 or any(w in mine for w in artist.split())):
            return n
    return None


def api_search(body):
    """Find songs on the internet that the user could get, and say which of them fit the playing song."""
    a = songs.get(body.get("from"))
    try:
        found = discover.look_up(str(body["text"]), country(body), a and a["bpm"])
    except (OSError, ValueError):
        raise SongError("no_internet")
    return dict(songs=[dict(s, have=owned(s)) for s in found])


def api_ideas(body):
    """New songs that would go well with the playing one: the agent has the ideas, the measured speed decides."""
    helper = agent.find()
    if not helper:
        raise SongError("no_agent")
    a = songs[body["from"]]
    title = lambda n: states[n]["title"] + (f" by {states[n]['artist']}" if states[n]["artist"] else "")
    text = "\n".join([f"Playing: {title(a['name'])}, {a['bpm']} BPM", "The user has: " + "; ".join(title(n) for n in list(states))[:3000], f"The user says: {str(body.get('text', '')).strip()[:300] or 'surprise me'}"])
    try:
        ideas = agent.ask(helper, text, "Turkish" if body.get("lang") == "tr" else "English", agent.IDEA_RULES)["songs"]
    except Exception as e:
        print("The agent did not answer:", e, file=sys.stderr)
        raise SongError("agent_failed")
    found = discover.confirm([i for i in ideas if isinstance(i, dict)][:14], country(body), a["bpm"], 8)
    return dict(songs=[s for s in found if not owned(s)][:5], agent=helper[0])


def api_switch(body):
    """Prepare the audio of a switch. `first` is the first bar and `after` the first second of the playing song that may still change."""
    a, b, out, into = songs[body["from"]], songs[body["to"]], int(body["out"]), int(body["in"])
    first = next((i for i, bar in enumerate(a["bars"]) if i >= int(body["first"]) and bar["t"] >= float(body["after"])), len(a["bars"]))
    if out - first < 2:
        raise SongError("too_late")
    if not (out < len(a["bars"]) and 0 <= into < len(b["bars"]) - 8):
        raise SongError("no_room")
    style = body.get("style")
    if style != "cut" and style not in engine.PLANS:
        raise SongError("render_failed")
    try:
        sheet = engine.read_sheet(body["sheet"]) if style == "vocals" and body.get("sheet") else None
    except ValueError:
        raise SongError("render_failed")
    with render_lock:
        y, info = engine.render_switch(a, first, out, b, into, style, sheet)
    if style == "vocals" and info.get("style", style) != style:  # there is no longer enough music before the exit
        raise SongError("too_late")
    return wav(y), "audio/wav", [("X-Switch", json.dumps(info))]


def api_remove(body):
    """Take a song off the list. The file is moved aside, not deleted."""
    name = body["name"]
    states.pop(name)
    songs.pop(name, None)
    REMOVED.mkdir(exist_ok=True)
    for path in [p for p in SONGS.iterdir() if p.stem == name]:
        shutil.move(str(path), str(REMOVED / path.name))
    return {}


ACTIONS = {"/api/start": api_start, "/api/rank": api_rank, "/api/spots": api_spots, "/api/pair": api_pair, "/api/switch": api_switch, "/api/ask": api_ask, "/api/mix": api_mix, "/api/next": api_next, "/api/search": api_search, "/api/ideas": api_ideas, "/api/remove": api_remove}
PAGES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/web/style.css": ("style.css", "text/css; charset=utf-8"),
    "/web/i18n.js": ("i18n.js", "text/javascript; charset=utf-8"),
    "/web/live.js": ("live.js", "text/javascript; charset=utf-8"),
    "/web/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send(self, status, data, kind="application/json; charset=utf-8", headers=()):
        body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def refuse(self, status, code, **extra):
        self.close_connection = True
        self.send(status, dict(code=code, **extra))

    def is_local(self):
        """Other websites must not reach this server through the browser."""
        allowed = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in allowed and (not origin or origin.split("//")[-1] in allowed):
            return True
        self.refuse(403, "local_only")
        return False

    def do_GET(self):
        if not self.is_local():
            return
        path = unquote(self.path.split("?")[0])
        if path in PAGES:
            file, kind = PAGES[path]
            return self.send(200, (ROOT / "web" / file).read_bytes(), kind, [("Cache-Control", "no-store")])
        if path == "/api/songs":
            fields = ("length", "bars", "segments", "entries", "exits")
            return self.send(200, [dict(s, data={k: songs[n][k] for k in fields} if s["state"] == "ready" else None) for n, s in list(states.items())])
        if path == "/api/agent":
            return self.send(200, dict(name=(agent.find() or [None])[0]))
        name = path.removeprefix("/live/").removesuffix(".wav")
        if path == f"/live/{name}.wav" and name in songs:
            return self.send(200, wav(engine.track(songs[name])), "audio/wav", [("Cache-Control", "no-store")])
        self.send(404, dict(code="not_found"))

    def do_PUT(self):
        if not self.is_local():
            return
        size = int(self.headers.get("Content-Length", 0))
        original = pathlib.PurePosixPath(unquote(self.path.removeprefix("/api/songs/"))).name
        title, suffix = pathlib.PurePosixPath(original).stem, pathlib.PurePosixPath(original).suffix.lower()
        if suffix not in FORMATS or not 0 < size < MAX_UPLOAD:
            return self.refuse(400, "unsupported_file", file=original)
        data = self.rfile.read(size)
        self.send(200, dict(name=take(data, title, suffix)))

    def do_POST(self):
        if not self.is_local():
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            action = ACTIONS.get(self.path)
            if not action:
                return self.send(404, dict(code="not_found"))
            result = action(body)
            self.send(200, *(result if isinstance(result, tuple) else (result,)))
        except SongError as e:
            self.send(400, dict(code=str(e)))
        except KeyError:
            self.send(400, dict(code="song_missing"))
        except Exception:
            traceback.print_exc()
            self.send(500, dict(code="render_failed"))


def warm_up():
    """Download the model weights during setup so the first song is quick."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp).resolve()
        t = np.arange(engine.SR * 30) / engine.SR
        clicks = np.sin(2 * np.pi * 110 * t) * np.exp(-12 * (t % 0.5)) * 0.5
        sf.write(tmp / "warmup.wav", np.stack([clicks, clicks], 1), engine.SR)
        run = run_analyzer(tmp / "warmup.wav", tmp / "demix", tmp)
        if not list(tmp.glob("demix/**/vocals.wav")):
            sys.exit("Could not prepare the models:\n" + run.stderr[-2000:])


def main():
    if "--setup" in sys.argv:
        return warm_up()
    for folder in (SONGS, STEMS, INBOX):
        folder.mkdir(parents=True, exist_ok=True)
    show = lambda: "--no-browser" in sys.argv or webbrowser.open(URL)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        print("Already running, opening it in the browser.")
        return show()
    for path in sorted(SONGS.iterdir(), key=lambda p: p.stat().st_mtime):
        if path.suffix.lower() in FORMATS:
            add_song(path)
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=watch_folder, daemon=True).start()
    server.daemon_threads = True
    print(f"AI DJ Automatic is running at {URL}\nKeep this window open. Close it to quit.", flush=True)
    show()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
