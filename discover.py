"""Look up songs on the internet: names, covers of the store and previews from iTunes, speeds from ReccoBeats. Both are free and need no account.
Only the words that were typed or suggested are sent. Previews are streamed from the store and never saved."""
import json
import re
import unicodedata
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

STORE = "https://itunes.apple.com/search?"
SPEEDS = "https://api.reccobeats.com/v1/"
KEPT = 500  # how many answers are remembered while the app runs
_answers = {}


def _get(url):
    if url not in _answers:
        request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
        with urllib.request.urlopen(request, timeout=8) as reply:
            answer = json.load(reply)
        if len(_answers) > KEPT:
            _answers.clear()
        _answers[url] = answer
    return _answers[url]


def plain(text):
    """Lower case letters and digits only, so that the same song is found however it is written."""
    text = re.sub(r"\(.*?\)|\[.*?\]", " ", text.lower().replace("ı", "i"))
    return re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()).strip()


def same_artist(a, b):
    a, b = plain(a), plain(b)
    return bool(a and b) and (a in b or b in a)


def search(text, country="US", limit=6):
    """Songs in the store: [{title, artist, seconds, preview, link}]"""
    query = urllib.parse.urlencode(dict(term=text[:120], country=country, media="music", entity="song", limit=limit * 3))
    found, seen = [], set()
    for song in _get(STORE + query).get("results", []):
        name = (plain(song.get("trackName", "")), plain(song.get("artistName", "")))
        if song.get("trackName") and name not in seen:
            seen.add(name)
            found.append(dict(title=song["trackName"], artist=song.get("artistName", ""), seconds=round(song.get("trackTimeMillis", 0) / 1000), preview=song.get("previewUrl"), link=song.get("trackViewUrl")))
    return found[:limit]


def tempo(title, artist):
    """Speed of a song in BPM, or None if nobody measured it. Versions of the same song may differ, so take the most common one."""
    try:
        name = re.sub(r"\(.*?\)|\[.*?\]", "", title).strip()
        songs = _get(SPEEDS + "track/search?" + urllib.parse.urlencode(dict(searchText=name, size=50))).get("content", [])
        ids = [s["id"] for s in songs if plain(s.get("trackTitle", "")) == plain(title) and any(same_artist(artist, a["name"]) for a in s.get("artists", []))][:5]
        if not ids:
            return None
        speeds = [s["tempo"] for s in _get(SPEEDS + "audio-features?ids=" + ",".join(ids)).get("content", []) if s.get("tempo")]
        return max(speeds, key=lambda t: sum(abs(t - other) < 2 for other in speeds), default=None)
    except (OSError, ValueError, KeyError):
        return None


def gap(a, b):
    """How far two speeds are apart, where half and double time count as the same."""
    return min(max(a * m / b, b / (a * m)) - 1 for m in (0.5, 1, 2))


def look_up(text, country, playing, limit=6):
    """Songs for a search. playing: speed of the playing song, to tell which of them fit."""
    found = search(text, country, limit)
    with ThreadPoolExecutor(6) as pool:
        for song, speed in zip(found, pool.map(lambda s: tempo(s["title"], s["artist"]), found)):
            song["bpm"] = round(speed) if speed else None
            song["fits"] = None if not (speed and playing) else gap(speed, playing) <= 0.06
    return found


def confirm(ideas, country, playing, limit=5):
    """Keep the suggested songs that exist, and that are measured to be fast enough for the playing song."""
    def real(idea):
        title, artist = str(idea.get("title", ""))[:100], str(idea.get("artist", ""))[:100]
        speed = tempo(title, artist)
        if not speed or gap(speed, playing) > 0.06:
            return None
        try:
            match = next((s for s in search(f"{title} {artist}", country) if plain(title) in plain(s["title"]) and same_artist(artist, s["artist"])), None)
        except (OSError, ValueError):
            match = None
        return match and dict(match, bpm=round(speed), fits=True, why=str(idea.get("why", ""))[:160])

    with ThreadPoolExecutor(6) as pool:
        return [song for song in pool.map(real, ideas) if song][:limit]
