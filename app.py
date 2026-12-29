"""AI DJ Automatic: a small server that only this computer can reach. Run: python app.py"""
import hashlib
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

import engine
from engine import AUDIO, DATA, ROOT, STEMS, SongError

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
    return engine.analyze(name)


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
def render(items, preview):
    """items: [[name, entry bar, exit bar or None, "blend" or "cut"], ...]. Results are cached by content."""
    checked = []
    for name, a, b, style in items:
        song = songs[name]
        a, b = int(a), None if b is None else int(b)
        if not 0 <= a < len(song["bars"]) or (b is not None and not a < b < len(song["bars"])):
            raise SongError("exit_before_entry")
        checked.append((song, a, b, "blend" if style == "blend" else "cut"))
    if not checked:
        raise SongError("empty_mix")
    identity = json.dumps([engine.VERSION, engine.RENDER_VERSION, preview, [(s["name"], s["length"], s["bars"][a]["t"], b, style) for s, a, b, style in checked]])
    key = hashlib.sha1(identity.encode()).hexdigest()[:16]
    path, info = AUDIO / f"{key}.mp3", AUDIO / f"{key}.json"
    with render_lock:
        if not (path.exists() and info.exists()):
            y, starts = engine.render_mix(checked, preview)
            engine.save_mp3(y, path)
            info.write_text(json.dumps(dict(starts=starts, seconds=round(len(y) / engine.SR, 2))))
            for old in sorted(AUDIO.glob("*.mp3"), key=lambda p: -p.stat().st_mtime)[60:]:
                old.unlink()
                old.with_suffix(".json").unlink(missing_ok=True)
    return dict(url=f"/audio/{path.name}", **json.loads(info.read_text()))


# ---------- http ----------
def api_start(body):
    """Start with the given song, or with the song that has the best possible first transition."""
    best_only = bool(body.get("best_only", True))
    name = body.get("name")
    if not name:
        ready = list(songs.values())
        def best(a):
            options = engine.suggest(a, engine.start_bar(a, best_only), [b for b in ready if b is not a], best_only)
            return options[0][0]["score"] if options else 0
        name = max(ready, key=best)["name"]
    return {"name": name, "in": engine.start_bar(songs[name], best_only)}


def api_suggest(body):
    skip = {*body.get("exclude", []), body["name"]}
    others = [s for n, s in list(songs.items()) if n not in skip]
    return engine.suggest(songs[body["name"]], int(body["in"]), others, bool(body.get("best_only", True)))


def api_overlap(body):
    """How two songs play together at a spot the user picked: [seconds before, seconds after, tempos too far apart]."""
    a, b = songs[body["from"]], songs[body["to"]]
    return engine.overlap(engine.plan_blend(a, int(body["start"]), int(body["out"]), b, int(body["in"])))


def api_render(body):
    items = [list(i) for i in body["items"]]
    preview = bool(body.get("preview"))
    if not preview and items and items[-1][2] is None:
        items[-1][2] = engine.end_bar(songs[items[-1][0]], int(items[-1][1]), bool(body.get("best_only", True)))
    return render(items, preview)


def api_remove(body):
    """Take a song off the list. The file is moved aside, not deleted."""
    name = body["name"]
    states.pop(name)
    songs.pop(name, None)
    REMOVED.mkdir(exist_ok=True)
    for path in [p for p in SONGS.iterdir() if p.stem == name]:
        shutil.move(str(path), str(REMOVED / path.name))
    return {}


ACTIONS = {"/api/start": api_start, "/api/suggest": api_suggest, "/api/overlap": api_overlap, "/api/render": api_render, "/api/remove": api_remove}


PAGES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/web/style.css": ("style.css", "text/css; charset=utf-8"),
    "/web/i18n.js": ("i18n.js", "text/javascript; charset=utf-8"),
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
        match = re.fullmatch(r"/audio/([0-9a-f]{16}\.mp3)", path)
        if match and (AUDIO / match[1]).exists():
            return self.send_audio(AUDIO / match[1])
        self.send(404, dict(code="not_found"))

    def send_audio(self, path):
        data = path.read_bytes()
        headers = [("Accept-Ranges", "bytes")]
        if self.path.endswith("?download"):
            headers.append(("Content-Disposition", 'attachment; filename="my-mix.mp3"'))
        r = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if not r or not (r[1] or r[2]):
            return self.send(200, data, "audio/mpeg", headers)
        first = int(r[1]) if r[1] else max(0, len(data) - int(r[2]))
        last = min(int(r[2]), len(data) - 1) if r[1] and r[2] else len(data) - 1
        if first > last:
            return self.send(416, b"", "audio/mpeg", [("Content-Range", f"bytes */{len(data)}")])
        self.send(206, data[first : last + 1], "audio/mpeg", headers + [("Content-Range", f"bytes {first}-{last}/{len(data)}")])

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
            self.send(200, action(body)) if action else self.send(404, dict(code="not_found"))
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
    for folder in (SONGS, STEMS, AUDIO):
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
