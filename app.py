"""AI DJ Automatic: a small server that only this computer can reach. Run: python app.py"""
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
import traceback
import unicodedata
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import mutagen
import numpy as np
import soundfile as sf

import agent
import engine
from engine import DATA, ROOT, STEMS, SongError

PORT = 8799
URL = f"http://127.0.0.1:{PORT}"
SONGS = DATA / "songs"
REMOVED = DATA / "removed"
FORMATS = {".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac", ".aiff", ".aif"}
MAX_UPLOAD = 400_000_000
ANALYZER = pathlib.Path(sys.executable).parent / "allin1-mlx"

songs = {}  # name -> analysis
states = {}  # name -> title, artist, state
jobs = queue.Queue()
render_lock = threading.Lock()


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


def add_song(path, title=None):
    tag_title, artist = read_tags(path)
    states[path.stem] = dict(name=path.stem, title=tag_title or title or path.stem.replace("-", " "), artist=artist, state="queued")
    jobs.put(path.stem)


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
        ready = list(songs.values())
        def best(a):
            others = [engine.spots(a, engine.start_bar(a, best_only), b, best_only) for b in ready if b is not a]
            return max((pair["score"] for o in others for row in o["pairs"] for pair in row), default=0)
        name = max(ready, key=best)["name"]
    return {"name": name, "in": engine.start_bar(songs[name], best_only)}


def api_rank(body):
    """The songs that could follow the playing one, best first."""
    others = [s for n, s in list(songs.items()) if n != body["from"]]
    return engine.rank(songs[body["from"]], int(body["start"]), others, bool(body.get("best_only", True)))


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
    names = [n for n in engine.rank(a, int(body["start"]), list(ready.values()), best_only) if n not in body.get("played", []) or n == body.get("to")][:20]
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
    with render_lock:
        y, info = engine.render_switch(a, first, out, b, into, style)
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


ACTIONS = {"/api/start": api_start, "/api/rank": api_rank, "/api/spots": api_spots, "/api/pair": api_pair, "/api/switch": api_switch, "/api/ask": api_ask, "/api/remove": api_remove}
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
        base = name = safe_name(title)
        i = 2
        while name in states or (STEMS / name).exists() or any(p.stem == name for p in SONGS.iterdir()):
            name, i = f"{base}-{i}", i + 1
        path = SONGS / f"{name}{suffix}"
        path.write_bytes(data)
        add_song(path, title)
        self.send(200, dict(name=name))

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
    for folder in (SONGS, STEMS):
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
    server.daemon_threads = True
    print(f"AI DJ Automatic is running at {URL}\nKeep this window open. Close it to quit.", flush=True)
    show()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
