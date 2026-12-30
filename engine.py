"""Find the best parts of a song, suggest transitions between two songs, render the switch from one to the other."""
import itertools
import json
import pathlib
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore")
import librosa  # noqa: E402
import pyloudnorm as pyln  # noqa: E402
from pedalboard import HighpassFilter, PeakFilter, Pedalboard, Reverb, time_stretch  # noqa: E402
from pedalboard.io import AudioFile  # noqa: E402
from scipy.ndimage import minimum_filter1d, uniform_filter1d  # noqa: E402

ROOT = pathlib.Path(__file__).parent
DATA = ROOT / "data"
STEMS = DATA / "demix/htdemucs"
ALL_WAYS = (DATA / "all-ways").exists()  # create this file to also get the other ways to switch

VERSION = 1  # bump when the analysis output changes
SR = 44100
FPS = 100  # frames per second used to track vocals
MIN_PART, MAX_PART, IDEAL_PART = 20.0, 50.0, 35.0  # length of a "best part" in seconds
TIME_TO_CHOOSE = 100.0  # seconds the next song should have left, to pick the one after it without a rush
TIME_TO_LEAVE = 50.0  # with less than this there is hardly time to prepare the switch after it
VOCAL_RISK = 0.33  # below this cleanliness we warn that a sung line may be cut
MAX_STRETCH = 0.12  # a direct switch between songs further apart in tempo uses an echo
MAX_MEET = 1.25  # songs up to this far apart in tempo meet in the middle, others overlap without the old song's drums
RAMP_BARS = 8  # how gradually a song moves to the shared tempo and back
TAIL_BARS = 4  # how long the old song lingers after the switch
SUNG = 0.12  # vocals louder than this part of the loudest singing count as singing
JOIN = 0.012  # seconds before a bar line where a new part comes in, to leave its first hit intact
SING_BARS = (8, 4)  # bars that the old song sings over the beat of the new one
SING_SECONDS = 10.0  # about how long the new song sings over the old music
CHANGE_BARS = 2  # and then in how many bars its own music takes over
MAX_GAP = 0.06  # songs further apart in tempo do not fit together
KEY_SHIFT = 3  # half steps the old music may move to fit the new voice
NEAR_BARS = 32  # how far from its exit the old song may take the music that goes on
FITS = 0.25  # chords this alike sound right together. 0 is chance, a song with itself is about 0.6
MAX_SING_SECONDS = 17.0
VOICE_FASTER, VOICE_SLOWER = 0.95, 1.05  # how much shorter or longer the bars of a voice may get while it is in front
VOICE_OVER_BEAT = 1.0  # decibels a voice sits above the beat of the other song at least
NON_MUSIC = ("start", "intro", "outro", "end")


class SongError(ValueError):
    """An expected problem with a song. The message is a code the page translates."""


# ---------- reading ----------
def read_stem(name, stem, t0=None, t1=None):
    path = STEMS / name / f"{stem}.wav"
    if t0 is None:
        return sf.read(path, dtype="float32", always_2d=True)[0]
    with sf.SoundFile(path) as f:
        a, b = int(round(t0 * SR)), int(round(t1 * SR))
        f.seek(min(max(a, 0), len(f)))
        x = f.read(max(0, b - max(a, 0)), dtype="float32", always_2d=True)
    return np.pad(x, ((max(0, -a), max(0, b - a - len(x) - max(0, -a))), (0, 0)))


def read_instruments(name, t0=None, t1=None):
    return sum(read_stem(name, s, t0, t1) for s in ("drums", "bass", "other"))


def level_db(x):
    return float(10 * np.log10(np.mean(x**2) + 1e-10)) if len(x) else -100.0


# ---------- analysis ----------
def detect_key(chroma):
    """Krumhansl key estimate: (pitch class 0-11, 1 if minor)."""
    major = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
    minor = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
    return max(
        ((n, m) for n in range(12) for m in (0, 1)),
        key=lambda k: np.corrcoef(np.roll((major, minor)[k[1]], k[0]), chroma)[0, 1],
    )


def keys_match(a, b):
    """Same key, relative key, or a direct neighbour on the circle of fifths."""
    wheel = lambda k: ((k[0] + (3 if k[1] else 0)) * 7 % 12, k[1])
    (p, m), (q, n) = wheel(a), wheel(b)
    distance = min((p - q) % 12, (q - p) % 12)
    return distance == 0 or (distance == 1 and m == n)


def singing(vocals):
    """Loudness of the vocals in every frame, 1 = the loudest singing."""
    hop = SR // FPS
    n = len(vocals) // hop
    voice = np.sqrt((vocals[: n * hop].mean(1).reshape(n, hop) ** 2).mean(1))
    voice = np.convolve(voice, np.ones(5) / 5, "same")
    return voice / (np.percentile(voice, 95) + 1e-9)


def phrase_gap(vocals, t, before, after):
    """Where the singing pauses around t: (time, cleanliness 0-1). `vocals` is loudness, 1 = the loudest singing."""
    a, b = int(max(0, t - before) * FPS), min(len(vocals), int((t + after) * FPS) + 1)
    best = (t, 0.0)
    if b - a < 5:
        return best
    edges = np.flatnonzero(np.diff(np.r_[0, (vocals[a:b] < 0.12).astype(int), 0]))
    for x, y in zip(edges[::2], edges[1::2]):
        if y - x >= 0.15 * FPS:
            x, y = (a + x) / FPS, (a + y) / FPS
            at = min(max(t, x + 0.05), y - 0.05)
            clean = (1 - 0.5 * abs(at - t) / max(before, after)) * min(1, (y - x) / 0.5)
            if clean > best[1]:
                best = (at, clean)
    if best[1] == 0:  # no real pause: take the quietest moment and mark it as risky
        i = a + int(np.argmin(vocals[a:b] + 0.1 * np.abs(np.arange(a, b) / FPS - t)))
        best = (i / FPS, max(0.0, 0.3 * (1 - vocals[i] / 0.5)))
    return best


def _number_sections(segments):
    """Consecutive choruses count as rounds of the same chorus."""
    groups = [list(g) for _, g in itertools.groupby(segments, key=lambda s: s["label"])]
    choruses = [g for g in groups if g[0]["label"] == "chorus"]
    for s in segments:
        s.update(n=0, turn=1, turns=1)
    for n, group in enumerate(choruses, 1):
        for turn, s in enumerate(group, 1):
            s.update(n=n if len(choruses) > 1 else 0, turn=turn, turns=len(group))


def analyze(name):
    """Turn beats, sections and stems into possible entries and exits. Cached in dj.json."""
    folder = STEMS / name
    cache = folder / "dj.json"
    if cache.exists():
        song = json.loads(cache.read_text())
        if song.get("version") == VERSION:
            return song

    raw = json.loads((folder / f"{name}.json").read_text())
    segments = [dict(label=s["label"], start=s["start"], end=s["end"]) for s in raw["segments"] if s["end"] - s["start"] > 1.5]
    downbeats = np.array(raw["downbeats"])
    if len(downbeats) < 16:
        raise SongError("no_beat")
    if not segments:
        raise SongError("no_sections")
    _number_sections(segments)

    vocals, instruments = read_stem(name, "vocals"), read_instruments(name)
    mix = vocals + instruments
    length = len(mix) / SR
    gain = float(10 ** ((-14 - pyln.Meter(SR).integrated_loudness(mix)) / 20))
    gain_db = 20 * np.log10(gain)
    bar = float(np.median(np.diff(downbeats)))
    downbeats = downbeats[downbeats < length - 0.5]
    cut = lambda x, a, b: x[int(max(0, a) * SR) : int(b * SR)]

    voice = singing(vocals)

    def sung(a, b):
        a = int(max(0, a) * FPS)
        return float((voice[a : max(a + 1, int(b * FPS))] > 0.12).mean())

    bar_db = np.array([level_db(cut(mix, a, b)) for a, b in zip(downbeats, np.r_[downbeats[1:], min(length, downbeats[-1] + bar)])])
    low, high = np.percentile(bar_db, [15, 95])

    chroma = librosa.feature.chroma_cqt(y=librosa.resample(instruments.mean(1), orig_sr=SR, target_sr=22050), sr=22050, hop_length=2048)
    frames = librosa.time_to_frames(downbeats, sr=22050, hop_length=2048)
    tones = np.stack([chroma[:, a : max(a + 1, b)].mean(1) for a, b in zip(frames[:-1], frames[1:])])
    tones -= tones.mean(0)
    tones /= np.linalg.norm(tones, axis=1, keepdims=True) + 1e-9

    def repetition(i, k):
        """How closely bars i..k return somewhere else in the song."""
        m = k - i
        scores = [float((tones[i:k] * tones[q : q + m]).sum(1).mean()) for q in range(len(tones) - m + 1) if abs(q - i) >= m]
        return max(0.0, max(scores)) if scores else 0.0

    bars = []
    for i, t in enumerate(downbeats):
        in_at, in_clean = phrase_gap(voice, t, 0.9, 0.35)
        out_at, out_clean = phrase_gap(voice, t, 0.9, 0.6)
        bars.append(dict(
            t=round(float(t), 3),
            in_at=round(float(in_at), 3), in_clean=round(float(in_clean), 2),
            out_at=round(float(out_at), 3), out_clean=round(float(out_clean), 2),
            power=round(float(np.clip((bar_db[i] - low + 3) / (high - low + 3), 0.06, 1)), 2),
            db_after=round(float(bar_db[i : i + 4].mean() + gain_db), 1),
            db_before=round(float(bar_db[max(0, i - 4) : i].mean() + gain_db), 1) if i else -60,
        ))

    nearest = lambda t: int(np.argmin(abs(downbeats - t)))

    def cleanest(k, options, field):
        return max((q for q in options if 0 <= q < len(downbeats)), key=lambda q: bars[q][field] - 0.05 * abs(q - k))

    def describe(s, i, where, main):
        return dict(i=i, label=s["label"], n=s["n"], turn=s["turn"], turns=s["turns"], where=where, main=main)

    entries, exits = {}, {}
    main_parts = [s for s in segments if s["label"] == "chorus"] or [s for s in segments if s["label"] not in NON_MUSIC] or segments
    for s in main_parts:
        k = nearest(s["start"])
        q = cleanest(k, (k, k - 1, k + 1, k - 2, k + 2), "in_clean")
        entries.setdefault(q, describe(s, q, "start", True))
        k = nearest(s["end"])
        q = cleanest(k, (k, k + 1, k - 1, k + 2, k + 3), "out_clean")
        exits[q] = describe(s, q, "end", True)
    for s in main_parts:  # for longer listening: enter a little before the chorus
        k = nearest(s["start"]) - 8
        if k > 1:
            q = cleanest(k, (k, k - 1, k + 1), "in_clean")
            if all(abs(q - x) > 3 for x in entries):
                entries[q] = describe(s, q, "before", False)
    verse = next((s for s in segments if s["label"] == "verse"), None)
    if verse:
        k = nearest(verse["start"])
        q = cleanest(k, (k, k - 1), "in_clean")
        entries.setdefault(q, describe(verse, q, "first", False))
    entries.setdefault(0, describe(segments[0], 0, "top", False))

    # an entry or exit is worth as much as the best 20-50 second part it belongs to
    for a in entries:
        for b in exits:
            seconds = float(downbeats[b] - downbeats[a])
            if b <= a or not MIN_PART <= seconds <= MAX_PART:
                continue
            in_chorus = sum(max(0, min(downbeats[b], s["end"]) - max(downbeats[a], s["start"])) for s in segments if s["label"] == "chorus")
            score = round(
                0.25 * in_chorus / seconds
                + 0.15 * repetition(a, b)
                + 0.20 * float(np.clip((bar_db[a:b].mean() - low) / (high - low + 1e-9), 0, 1))
                + 0.10 * min(1.0, sung(downbeats[a], downbeats[b]) / 0.6)
                + 0.22 * (bars[a]["in_clean"] + bars[b]["out_clean"]) / 2
                + 0.08 * max(0, 1 - abs(seconds - IDEAL_PART) / 25), 3)
            for point in (entries[a], exits[b]):
                if score > point.get("score", 0):
                    point.update(score=score, in_part=True)
    if not exits:
        raise SongError("no_sections")
    for point in [*entries.values(), *exits.values()]:
        point.setdefault("score", 0.35)

    song = dict(
        version=VERSION, name=name, length=round(length, 2), bar=bar, bpm=round(240 / bar), gain=gain,
        key=[int(k) for k in detect_key(chroma.mean(1))], bars=bars,
        entries=sorted(entries.values(), key=lambda p: p["i"]), exits=sorted(exits.values(), key=lambda p: p["i"]),
        segments=[dict(s, start=round(s["start"], 2), end=round(s["end"], 2)) for s in segments],
    )
    cache.write_text(json.dumps(song))
    return song


# ---------- suggestions ----------
def tempo_ratio(a, b):
    """Bar length of b relative to a, allowing half and double time."""
    return min((b["bar"] * m / a["bar"] for m in (0.5, 1, 2)), key=lambda r: abs(np.log(r)))


def start_bar(song, best_only):
    """Where the first song of a mix starts: a strong moment that leaves enough time to choose the next song."""
    if not best_only:
        return 0
    rush = lambda e: max(0.0, 1 - (song["length"] - song["bars"][e["i"]]["t"]) / TIME_TO_CHOOSE)
    return max((e for e in song["entries"] if e.get("in_part")), key=lambda e: e["score"] - 2 * rush(e), default=dict(i=0))["i"]


def bar_time(song, i):
    """Time of bar i, which may be a fraction or lie after the last bar."""
    t = [bar["t"] for bar in song["bars"]]
    last = len(t) - 1
    return float(np.interp(i, range(len(t)), t)) if i <= last else t[last] + (i - last) * song["bar"]


_activity = {}


def activity(song):
    """How much of each bar is sung (0-1), and how loud its drums, its music and all of it are (decibels). Read once per song and kept in memory."""
    key = (song["name"], song["length"])
    if key not in _activity:
        stem = read_stem(song["name"], "vocals")
        voice, vocals = singing(stem), stem.mean(1)
        drums, bass, melody = (read_stem(song["name"], s).mean(1) for s in ("drums", "bass", "other"))
        music = drums + bass + melody
        full = music + vocals
        t = [bar["t"] for bar in song["bars"]] + [song["length"]]
        spans = list(zip(t, t[1:]))
        _activity[key] = dict(
            chords=_tones(music, t), tune=_tones(vocals, t),
            voice=voice,
            sung=np.array([float((voice[int(x * FPS) : max(int(x * FPS) + 1, int(y * FPS))] > SUNG).mean()) for x, y in spans]),
            **{part: np.array([level_db(y[int(t0 * SR) : int(t1 * SR)]) for t0, t1 in spans])
               for part, y in dict(drums=drums, bass=bass, melody=melody, music=music, loud=full).items()})
    return _activity[key]


def _tones(y, t):
    """Which of the 12 notes sound in every quarter of the bars that begin at t, as unit vectors."""
    sr = 22050
    y = librosa.resample(y, orig_sr=SR, target_sr=sr, res_type="soxr_mq")
    quarters = np.append(np.concatenate([np.linspace(x, z, 5)[:4] for x, z in zip(t, t[1:])]), t[-1])
    at = librosa.time_to_frames(quarters, sr=sr, hop_length=512)
    c = np.sqrt(librosa.feature.chroma_stft(y=y, sr=sr, n_fft=4096, hop_length=512, norm=None, tuning=0))
    c = np.stack([c[:, i : max(i + 1, j)].mean(1) for i, j in zip(at, at[1:])])
    c -= c.mean(1, keepdims=True)
    return (c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-6)).astype(np.float32)


_harmony = {}


def harmony(a, b, into, bars, per_bar):
    """How well the music of a fits under b from bar `into` on, for every first bar in a and every move in half steps:
    array [bar, move + KEY_SHIFT]. Compares the chords of both songs, and the melody of b's voice with the chords of a."""
    key = (a["name"], b["name"], into, bars, a["length"], b["length"])
    if key not in _harmony:
        chords, n = activity(a)["chords"], bars * 4
        spot = np.minimum((into * 4 + np.arange(n) * per_bar).astype(int), len(activity(b)["chords"]) - 1)
        want = activity(b)["chords"][spot] + activity(b)["tune"][spot]
        starts = max(0, len(chords) // 4 - bars + 1)
        parts = np.stack([chords[i * 4 : i * 4 + n] for i in range(starts)]) if starts else np.zeros((0, n, 12))
        if len(_harmony) > 20000:
            _harmony.clear()
        _harmony[key] = np.stack([np.einsum("ibt,bt->i", np.roll(parts, k, 2), want) for k in range(-KEY_SHIFT, KEY_SHIFT + 1)], 1) / (2 * n)
    return _harmony[key]


def _steady(song, i, n, below=6.0):
    """Whether bars i to i + n have a beat all the way: drums close to the loud half of the song."""
    drums = activity(song)["drums"]
    return i >= 0 and i + n < len(drums) and drums[i : i + n].min() > np.percentile(drums, 70) - below


def _hole(song, i, n):
    """Decibels by which the quietest of these bars drops out of the song, beyond what is normal."""
    loud = activity(song)["loud"]
    return max(0.0, float(np.median(loud) - loud[i : i + n].min()) - 4) if len(loud[i : i + n]) else 0.0


def _cut_words(a, b, out, into):
    """Seconds of singing that are lost if a ends and b starts here: a line of a that is not over yet, a line of b
    that has already begun, or lines of both that would be sung at the same time."""
    x, y = a["bars"][out], b["bars"][into]
    sung = lambda song, t0, t1: activity(song)["voice"][int(max(0, t0) * FPS) : int(max(0, t1) * FPS)] > SUNG
    run = lambda v: (len(v) if v.all() else int(np.argmin(v))) / FPS  # how long the singing goes on without a pause
    lost = 0.0
    if x["out_clean"] < VOCAL_RISK:
        lost += run(sung(a, x["out_at"], x["out_at"] + 2))
    if y["in_clean"] < VOCAL_RISK:
        lost += run(sung(b, y["in_at"] - 2, y["in_at"])[::-1])
    both = x["out_at"] - x["t"] + y["t"] - y["in_at"]
    if both > 0:
        lost += float(min(sung(a, x["out_at"] - both, x["out_at"]).sum(), sung(b, y["in_at"], y["in_at"] + both).sum())) / FPS
    return lost


def _pair(a, b):
    ratio = float(tempo_ratio(a, b))
    return dict(speed=ratio**0.5, per_bar=a["bar"] * ratio / b["bar"], match=keys_match(a["key"], b["key"]), far=False,
                lead=0, first=None, tail=0, over=0, before=0.0, after=0.0), max(ratio, 1 / ratio)


def plan_blend(a, start, out, b, into):
    """How two songs play together around the switch.
    Normally the new song fades in under the last bars of the old one, so its chorus lands when the old one ends.
    Both move gradually to a tempo halfway between them. `speed` is how much longer the old song's bars get,
    `per_bar` how many bars of b fit in one bar of a: 0.5, 1 or 2.
    If the new song has nothing before its entry, the old one keeps playing under its first bars instead.
    If the tempos are too far apart (`far`), the switch uses an echo."""
    plan, gap = _pair(a, b)
    if gap > MAX_MEET:
        return plan_echo(a, start, out, b, into)
    t = lambda song, i: song["bars"][i]["t"]
    played = t(a, out) - t(a, start)
    # bars of the old song after its exit, until it goes quiet or ends
    tail = len(list(itertools.takewhile(lambda bar: bar["power"] >= 0.1, a["bars"][out : out + 8])))
    after = lambda bars: round(bars * a["bar"] * plan["speed"], 2)
    for lead in (8, 4, 2) if plan["match"] else (4, 2):
        first = into - round(lead * plan["per_bar"])
        seconds = t(a, out) - t(a, out - lead) if out - lead > start else played
        if first >= 0 and lead * plan["per_bar"] >= 1 and seconds <= 0.5 * played:
            tail = min(tail, TAIL_BARS)
            return dict(plan, style="blend", lead=lead, first=first, tail=tail, before=round(seconds * plan["speed"], 2), after=after(tail))
    if tail >= 2:
        return dict(plan, style="blend", first=into, tail=tail, after=after(tail))
    return plan_echo(a, start, out, b, into)


def plan_echo(a, start, out, b, into):
    """The old song's drums stop at its exit, an echo of its last melody and words stays while the new beat starts. Fits any two songs."""
    t = lambda i: b["bars"][i]["t"]
    lead = next((n for n in (4, 2, 1) if into >= n and t(into) - t(into - n) <= 9.5), 0)
    before = round(t(into) - t(into - lead), 2)
    return dict(_pair(a, b)[0], style="echo", far=True, speed=1.0, lead=lead, first=into - lead, before=before, after=0.0 if lead else 4.0)


def misfit(a, b):
    """Whether the songs are too far apart in tempo to play together: "tempo" or None."""
    ratio = float(tempo_ratio(a, b))
    return "tempo" if max(ratio, 1 / ratio) > 1 + MAX_GAP else None


def _music_under(a, out, b, into, alone, over, per_bar):
    """The music of the old song that fits best under the new voice: (fit, first bar, bars until it repeats, move in half steps).
    It can simply play on, or repeat 4 or 8 bars from around its exit, as long as they are as full as the music before the exit."""
    active = activity(a)
    level = np.median(active["music"][max(0, out - 8) : out]) - 4
    best = None
    for size in dict.fromkeys((over, 8, 4)):
        fit = harmony(a, b, into, min(size, alone), per_bar)
        for i in range(max(out % 4, out - NEAR_BARS), out + NEAR_BARS + 1, 4) if size != over else (out,):
            if i + size >= len(a["bars"]) or i >= len(fit) or not _steady(a, i, size) or active["music"][i : i + size].min() < level:
                continue
            worth = fit[i] - 0.03 * np.abs(np.arange(-KEY_SHIFT, KEY_SHIFT + 1)) + 0.05 * (size == over) + 0.02 * (size == 8) - 0.001 * abs(i - out)
            k = int(np.argmax(worth))
            if best is None or worth[k] > best[0]:
                best = (float(worth[k]), float(fit[i, k]), i, size, k - KEY_SHIFT)
    return best and best[1:]


def plan_vocals(a, start, out, b, into, sheet=None):
    """The old song stops singing but its music goes on as loud as before, and the new song sings over it for `alone` bars,
    as if both were one song. Then its own music takes over, and after `over` bars only the new song is left.
    sheet: how to change over, from read_sheet, if it should not be the usual way.
    None if it does not work: tempos too far apart, no singing at the entry, or no music to sing over."""
    if misfit(a, b) or out - start < 3:
        return None
    plan, _ = _pair(a, b)
    active, bar, per_bar = activity(b), a["bar"] * plan["speed"], plan["per_bar"]
    sung, best = active["sung"], None
    for alone in [sheet["alone"]] if sheet else (4, 8, 12):
        over = sheet["bars"] if sheet else alone + CHANGE_BARS
        n, end = round(alone * per_bar), round(over * per_bar)
        if into + end + 4 >= len(b["bars"]) or sung[into] < 0.3 or sung[into : into + n].mean() < 0.45 or not _steady(b, into + end, 4, 8.0) or (not sheet and alone * bar > MAX_SING_SECONDS):
            continue
        music = _music_under(a, out, b, into, alone, over, per_bar)
        if not music:
            continue
        lands = active["music"][into + n : into + n + 2].mean() - np.median(active["music"])  # its beat should come in where it is strong
        worth = -abs(alone * bar - SING_SECONDS) / SING_SECONDS + min(0.0, float(lands)) / 6
        if best is None or worth > best[0]:
            fit, source, size, shift = music
            best = worth, dict(plan, style="vocals", alone=alone, over=over, source=source, size=size, shift=shift, fit=round(fit, 2), sheet=sheet, after=round(over * bar, 2))
    return best and best[1]


def _usual_sheet(b, into, alone, per_bar):
    """The hi-hats of the new song announce it, then its drums and bass take over at once, and the old melody fades under them."""
    bars, bass = alone + CHANGE_BARS, activity(b)["bass"]
    at = into + round(alone * per_bar)
    hollow = bass[at : at + 2].max() < np.percentile(bass, 90) - 12  # no bass of its own yet: the old one lets go slowly
    move = lambda bar, song, part, level, over=0: dict(bar=bar, song=song, part=part, level=level, over=over)
    return read_sheet(dict(bars=bars, moves=[
        move(alone - 1, "new", "drums", 0.5, 1), move(alone, "new", "drums", 1), move(alone, "old", "drums", 0),
        move(alone, "old", "bass", 0, CHANGE_BARS if hollow else 0), move(bars if hollow else alone, "new", "bass", 1),
        move(alone, "new", "melody", 1, 1), move(alone, "old", "melody", 0, CHANGE_BARS)]))


PARTS = {"drums": "drums", "bass": "bass", "melody": "other"}
SHEET_BARS = (4, 16)  # how long both songs may be mixed


def read_sheet(sheet):
    """Check a change-over that somebody wrote as {"bars": n, "moves": [...]}. A move is one of
    {"bar": 4, "song": "old" or "new", "part": "drums", "bass" or "melody", "level": 0 to 1, "over": bars it takes, 0 = at once}
    {"bar": 8, "do": "break", "beats": 1 or 2}: all music stops for the beats before this bar, the voice goes on
    {"bar": 8, "do": "echo"}: the old music ends here and echoes away
    {"bar": 4, "do": "sweep", "over": 4}: the old music gets thinner and thinner
    Bars count from the moment the new voice starts. Old parts begin at level 1 and new ones at 0, and at the end it is the other way round.
    Returns {"bars", "alone": first bar where something changes, "moves", "levels": {(song, part): [(bar, level)]}}, or raises ValueError with what is wrong."""
    number = lambda move, key, low, high, default=None: min(high, max(low, float(move.get(key, default))))
    try:
        bars, moves = int(sheet["bars"]), []
        for move in sheet["moves"]:
            m = dict(bar=round(number(move, "bar", 0, bars) * 4) / 4)
            if move.get("do"):
                m.update(do=str(move["do"]))
                if m["do"] == "break":
                    m.update(beats=round(number(move, "beats", 1, 2, 1)))
                elif m["do"] == "sweep":
                    m.update(over=number(move, "over", 1, bars, 4))
                elif m["do"] != "echo":
                    raise ValueError(f'"do" cannot be {m["do"]}')
            else:
                m.update(song=move["song"], part=move["part"], level=number(move, "level", 0, 1), over=number(move, "over", 0, bars, 0))
                if m["song"] not in ("old", "new") or m["part"] not in PARTS:
                    raise ValueError("song must be old or new, part must be drums, bass or melody")
            moves.append(m)
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"a move is incomplete: {e}")
    if not SHEET_BARS[0] <= bars <= SHEET_BARS[1]:
        raise ValueError(f"bars must be between {SHEET_BARS[0]} and {SHEET_BARS[1]}")
    if not moves:
        raise ValueError("there are no moves")
    moves.sort(key=lambda m: m["bar"])
    echo = next((m["bar"] for m in moves if m.get("do") == "echo"), None)
    levels = {}
    for song in ("old", "new"):
        for part in PARTS:
            points = [(0.0, 1.0 if song == "old" else 0.0)]
            for m in moves:
                if m.get("song") == song and m.get("part") == part:
                    now = _level(points, m["bar"])
                    points = [p for p in points if p[0] < m["bar"]] + [(m["bar"], now), (min(bars, m["bar"] + m["over"]), m["level"])]
            if song == "old" and echo is not None:
                points = [p for p in points if p[0] < echo] + [(echo, _level(points, echo)), (echo, 0.0)]
            goal = 0.0 if song == "old" else 1.0
            if points[-1][1] != goal:  # finish in the last bar what the moves left open
                last = max(points[-1][0], bars - 1)
                points += [(last, points[-1][1]), (bars, goal)] if last < bars else [(bars, goal)]
            levels[song, part] = points + [(bars, goal)]
    grid = np.arange(0, bars, 0.25) + 0.125
    level = {key: np.array([_level(points, k) for k in grid]) for key, points in levels.items()}
    if (np.minimum(level["old", "melody"], level["new", "melody"]) > 0.75).sum() > 8:
        raise ValueError("both melodies are loud for more than two bars, turn one of them down")
    beat = np.maximum(level["old", "drums"], level["new", "drums"])
    rest = np.maximum.reduce([level[song, part] for song in ("old", "new") for part in ("bass", "melody")])
    if ((beat < 0.4) & (rest < 0.4)).sum() > 4:
        raise ValueError("there is hardly any music for more than a bar")
    if (beat < 0.4).sum() > 16:
        raise ValueError("there are no drums for more than four bars")
    alone = min([m["bar"] - (m["beats"] / 4 if m.get("do") == "break" else 0) for m in moves] + [bars - 1])
    return dict(bars=bars, alone=int(alone), moves=moves, levels=levels)


def _level(points, bar):
    """The level at a bar, after everything that happens at once there."""
    x, y = zip(*points)
    i = int(np.searchsorted(x, bar, side="right"))
    if i == len(x) or not i:
        return y[min(i, len(y) - 1)]
    return y[i - 1] + (y[i] - y[i - 1]) * (bar - x[i - 1]) / (x[i] - x[i - 1])


def plan_beat(a, start, out, b, into):
    """The old song sings its last lines over the new song's beat. The new song starts to sing when the old one is done.
    None if it does not work: tempos too far apart, no singing at the exit, or no beat to put under it."""
    plan, _ = _pair(a, b)
    if not VOICE_FASTER <= plan["speed"] <= VOICE_SLOWER:
        return None
    sung = activity(a)["sung"]
    for lead in SING_BARS:
        n, seconds = round(lead * plan["per_bar"]), (a["bars"][out]["t"] - a["bars"][max(0, out - lead)]["t"]) * plan["speed"]
        if n < 1 or seconds > MAX_SING_SECONDS or out - lead < start + 3:
            continue
        first = next((i for i in (into - n, into) if _steady(b, i, n)), None)
        if first is not None and sung[out - lead : out].mean() >= 0.5:
            return dict(plan, style="beat", lead=lead, first=first, before=round(seconds, 2))
    return None


PLANS = {"blend": plan_blend, "vocals": plan_vocals, "beat": plan_beat, "echo": plan_echo}


def score_pair(a, start, out, b, into, best_only):
    """Score leaving song a at `out` and entering song b at `into`, with reasons a beginner understands."""
    x, y = a["bars"][out["i"]], b["bars"][into["i"]]
    seconds = x["t"] - a["bars"][start]["t"]
    gap = abs(tempo_ratio(a, b) - 1)
    match = keys_match(a["key"], b["key"])
    blend = plan_blend(a, start, out["i"], b, into["i"])
    change = y["db_after"] - x["db_before"]
    clean = min(x["out_clean"], y["in_clean"])
    reasons = ["tempo_same" if gap <= 0.02 else "tempo_close" if gap <= 0.08 else "tempo_far" if blend["far"] else "tempo_near"]
    if match:
        reasons.append("keys_match")
    reasons.append("energy_same" if abs(change) <= 2 else "energy_up" if change > 0 else "energy_down")
    if clean < VOCAL_RISK:
        reasons.append("vocal_risk")
    length_fit = max(0, 1 - abs(seconds - IDEAL_PART) / 35) if best_only else max(0, 1 - max(0, seconds - 150) / 120)
    fit = (
        0.18 * max(0, 1 - gap / 0.08) + 0.10 * match + 0.13 * max(0, 1 - abs(change) / 8)
        + 0.24 * into["score"] + 0.10 * out["score"] + 0.15 * clean + 0.10 * length_fit
    )
    styles = _styles(a, start, out["i"], b, into["i"], blend, gap, reasons)
    sings = next((s for s in styles if s["style"] == "vocals"), None)
    score = fit + (0 if blend["far"] else 0.12 if gap <= 0.12 else 0.08) + (0.15 + 0.8 * (sings["fit"] - FITS) if sings else 0) - 2 * (not styles)
    return dict(score=round(float(score), 3), reasons=reasons, together=round(blend["before"] + blend["after"]), far=blend["far"],
                before=blend["before"], after=blend["after"], styles=styles)


def _styles(a, start, out, b, into, blend, gap, reasons):
    """The ways to make this switch that work for these two songs, best first."""
    found = []
    for style, plan in PLANS.items():
        plan = blend if style == "blend" else plan(a, start, out, b, into)
        if plan is None or plan["style"] != style:  # does not fit, or a blend that would be an echo anyway
            continue
        if style == "vocals" and plan["fit"] < FITS:
            continue
        why = list(reasons)
        if style in ("vocals", "beat"):
            if style == "vocals":  # the best way whenever it works
                sung = activity(b)["sung"][into : into + round(plan["alone"] * plan["per_bar"])]
                score = 0.75 + 0.1 * float(sung.mean()) - gap + 0.8 * (plan["fit"] - FITS)
            else:
                sung = activity(a)["sung"][out - plan["lead"] : out]
                score = 0.57 + 0.2 * float(sung.mean()) + 0.12 * plan["match"] - 1.2 * max(0, gap - 0.04)
            if style == "vocals":
                why = [r for r in why if r != "keys_match"]
                why.insert(1, "chords_great" if plan["fit"] >= 0.4 else "chords_fit")
            elif not plan["match"]:
                why.insert(1, "drums_only")
        elif style == "blend":
            score = 0.7 + 0.06 * plan["match"] - 0.5 * max(0, gap - 0.04) - 0.1 * (not plan["lead"])
        else:
            score = 0.5
        skip = round((plan["alone"] + plan["over"]) / 2 * plan["per_bar"]) if style == "vocals" else 0  # bars until its own beat counts
        found.append(dict(style=style, fit=plan.get("fit"), skip=skip, score=round(score, 3), together=round(plan["before"] + plan["after"]), before=plan["before"], after=plan["after"], reasons=why))
    clean = min(a["bars"][out]["out_clean"], b["bars"][into]["in_clean"])
    found.append(dict(style="cut", skip=0, score=round(0.3 + 0.2 * clean, 3), together=0, before=0.0, after=0.0, reasons=list(reasons)))
    return sorted((s for s in found if ALL_WAYS or s["style"] == "vocals"), key=lambda s: -s["score"])


def spots(a, start, b, best_only=True):
    """Every place where song a can end and song b can start, and how well each pair fits.
    start is the bar where a began to play. Returns dict(exits, entries, pairs), pairs[exit][entry]."""
    at = lambda song, i: song["bars"][i]["t"]
    exits = {e["i"]: e for e in a["exits"]}
    for s in a["segments"]:  # ends of the other sections, for more choice
        near = [i for i, bar in enumerate(a["bars"]) if abs(bar["t"] - s["end"]) < 1.1 * a["bar"]]
        if near and all(abs(i - k) > 3 for i in near for k in exits):
            i = max(near, key=lambda i: a["bars"][i]["out_clean"])
            exits[i] = dict(i=i, label=s["label"], n=s["n"], turn=s["turn"], turns=s["turns"], score=0.3)
    last = len(a["bars"]) - 1
    if all(last - i > 3 for i in exits):
        exits[last] = dict(i=last, label=None, score=0.3)
    exits = [exits[i] for i in sorted(exits) if i > start + 1]
    entries = [e for e in b["entries"] if e["i"] < len(b["bars"]) - 12] or b["entries"][:1]

    def rate(x, e):
        pair = score_pair(a, start, x, b, e, best_only)
        seconds, left = at(a, x["i"]) - at(a, start), max((at(b, k["i"]) for k in b["exits"]), default=0) - at(b, e["i"])
        quiet = _hole(b, e["i"] + (pair["styles"][0]["skip"] if pair["styles"] else 0), 12)
        pair["score"] = round(pair["score"] - min(0.3, 0.6 * _cut_words(a, b, x["i"], e["i"])) - min(0.3, 0.04 * quiet) - 0.5 * (seconds < (MIN_PART if best_only else 45)) - 0.5 * (left < TIME_TO_LEAVE) - 0.4 * max(0, 1 - left / TIME_TO_CHOOSE)
                              - (0.15 * (not e["main"]) if best_only else 0.3 * (at(b, e["i"]) > 0.6 * b["length"])), 3)
        return pair

    return dict(exits=exits, entries=entries, pairs=[[rate(x, e) for e in entries] for x in exits])


def bar_rows(a, b, plan, out, into, n=16):
    """What sings and plays around a switch, for every bar of the old song: sung 0-1, and decibels below the loudest bar of that part."""
    rows = {"old": {}, "new": {}}
    for side, song, bars in (("old", a, [out + k for k in range(-4, 0)] + [plan["source"] + k % plan["size"] for k in range(n)]), ("new", b, [into + int(k * plan["per_bar"]) for k in range(n)])):
        active = activity(song)
        for part in ("voice", *PARTS):
            values = active["sung" if part == "voice" else part]
            top = 0 if part == "voice" else np.percentile(values, 95)
            rows[side][part] = [None if i >= len(values) else float(values[i]) if part == "voice" else float(min(0, values[i] - top)) for i in bars]
    return rows


def possible_changes(a, start, out, b, into):
    """When the music can change over at these places: {first bar where something changes: [bars where the old song can be gone]}"""
    found = {}
    for alone in range(3, 13):
        if 6.5 <= alone * a["bar"] <= 15:
            ends = [bars for bars in range(max(alone, SHEET_BARS[0]), min(alone + 4, SHEET_BARS[1]) + 1) if plan_vocals(a, start, out, b, into, dict(alone=alone, bars=bars))]
            if ends:
                found[alone] = ends
    return found


def listen(y, info, seconds):
    """What can be heard in a rendered switch, as decibels per bar of that many seconds: before, during and after it. hole: bar where it falls silent, or None."""
    n = int(seconds * SR)
    level = lambda t0, t1: [level_db(y[i : i + n]) for i in range(int(t0 * SR), int(t1 * SR) - n // 2, n)]
    part, short = y[int(info["at"] * SR) : int(info["gone"] * SR)], SR // 8
    hush = np.array([level_db(part[i : i + short]) for i in range(0, len(part) - short, short)])
    holes = [i for i in range(len(hush) - 2) if hush[i : i + 3].max() < np.median(hush) - 14]  # nothing for 3/8 of a second
    return dict(hole=holes[0] / 8 / seconds if holes else None, before=level(max(0, info["at"] - 4 * seconds), info["at"]), during=level(info["at"], info["gone"]), after=level(info["gone"], min(len(y) / SR, info["gone"] + 4 * seconds)))


def partners(a, start, others, best_only=True, soonest=0.0):
    """The songs that can sing over the music of a, best first: [{name, score, fit, reasons, out, into}]. Unlike rank, only the ones that really fit.
    soonest: earliest second of a where it may end."""
    found = []
    for b in others:
        if misfit(a, b):
            continue
        near = spots(a, start, b, best_only)
        ways = [(pair["score"], x["i"], e["i"], s) for x, row in zip(near["exits"], near["pairs"]) for e, pair in zip(near["entries"], row) for s in pair["styles"] if s["style"] == "vocals" and a["bars"][x["i"]]["t"] >= soonest]
        if ways:
            score, out, into, way = max(ways, key=lambda w: w[0])
            found.append(dict(name=b["name"], score=score, fit=way["fit"], reasons=way["reasons"], out=out, into=into))
    return sorted(found, key=lambda f: -f["score"])


def _best_fit(a, start, b, best_only):
    """How well b could sing over a at the best places, or None if there is no place."""
    found = spots(a, start, b, best_only)
    plans = (plan_vocals(a, start, x["i"], b, e["i"]) for x in found["exits"] for e in found["entries"])
    return max((plan["fit"] + 1 for plan in plans if plan), default=None)  # above 0, so that it counts as true


def rank(a, start, others, best_only=True):
    """Which songs can follow song a: (names, the best first, and for the songs that cannot sing over it why: "tempo", "key" or "place").
    With ALL_WAYS the second kind can follow too, in another way."""
    best, why, usable = {}, {}, set()
    for b in others:
        pairs = [pair for row in spots(a, start, b, best_only)["pairs"] for pair in row]
        best[b["name"]] = max((pair["score"] for pair in pairs), default=0)
        if any(pair["styles"] for pair in pairs):
            usable.add(b["name"])
        if not any(way["style"] == "vocals" for pair in pairs for way in pair["styles"]):
            why[b["name"]] = misfit(a, b) or ("key" if _best_fit(a, start, b, best_only) else "place")
    return sorted(usable, key=best.get, reverse=True), why


# ---------- audio ----------
def fade(y, fade_in=0.006, fade_out=0.006):
    y = y.copy()
    a, b = min(len(y), int(fade_in * SR)), min(len(y), int(fade_out * SR))
    y[:a] *= np.linspace(0, 1, a, dtype=np.float32)[:, None]
    y[len(y) - b :] *= np.linspace(1, 0, b, dtype=np.float32)[:, None]
    return y


def stretch(y, seconds):
    """Fit y into exactly this many seconds without changing its pitch."""
    n = int(round(seconds * SR))
    if len(y) != n:
        y = time_stretch(np.ascontiguousarray(y.T, dtype=np.float32), SR, stretch_factor=len(y) / n, use_long_fft_window=False).T  # keeps drum hits sharp
    return np.pad(y, ((0, max(0, n - len(y))), (0, 0)))[:n]


def timeline(song, t0, a, b, begin=1.0, finish=1.0, hold=0):
    """Where each bar from a to b lands in the mix, as (song times, mix times) starting at t0 and 0.
    begin or finish is how much longer the first or last bars get, and `hold` how many of them stay like that."""
    end = b if b is not None else len(song["bars"])
    src = np.array([t0] + [song["bars"][i]["t"] for i in range(a + 1, end)] + [song["bars"][b]["t"] if b is not None else song["length"]])
    n = len(src) - 1
    factor = np.ones(n)
    if begin != 1:  # back to normal speed, at the latest for the last bar
        r = min(RAMP_BARS, n - hold - 1)
        factor[:hold] = begin
        factor[hold : hold + r] = begin ** np.linspace(1, 0, r, endpoint=False)
    if finish != 1:  # away from normal speed, after one normal bar
        q = max(0, min(RAMP_BARS, n - hold - 1))
        factor[n - hold - q : n - hold] = finish ** (np.arange(1, q + 1) / (q + 1))
        factor[n - hold :] = finish
    return src, np.concatenate([[0], np.cumsum(np.diff(src) * factor)])


def at(line, t):
    """Mix time of song time t. Before the first and after the last bar their speed goes on."""
    src, dst = line
    if t < src[0]:
        return float(dst[0] + (t - src[0]) * (dst[1] - dst[0]) / (src[1] - src[0]))
    if t > src[-1]:
        return float(dst[-1] + (t - src[-1]) * (dst[-1] - dst[-2]) / (src[-1] - src[-2]))
    return float(np.interp(t, src, dst))


def play(song, stems, t0, t1, line):
    """These stems of a song from t0 to t1 at its own volume, with every bar where the timeline puts it.
    Bars at normal speed are copied. The others are stretched one by one, so the beat cannot drift."""
    pad, early = 0.01, 0.015  # pieces are joined just before the bar line, to leave the first beat intact
    cuts = [t0] + [s - early for s in line[0] if t0 + 0.1 < s - early < t1 - 0.1] + [t1]
    pieces = []
    for s0, s1 in zip(cuts, cuts[1:]):
        same = abs(at(line, s1) - at(line, s0) - (s1 - s0)) < 5e-4
        if same and pieces and pieces[-1][2]:
            pieces[-1] = (pieces[-1][0], s1, True)
        else:
            pieces.append((s0, s1, same))
    x = sum(read_stem(song["name"], s, t0 - pad, t1 + pad) for s in stems) * song["gain"]
    base = at(line, t0)
    p = int(pad * SR)

    def render(piece):
        s0, s1, same = piece
        y = x[int(round((s0 - t0) * SR)) : int(round((s1 - t0 + 2 * pad) * SR))]
        return y if same else stretch(y, at(line, s1) - at(line, s0) + 2 * pad)

    out = np.zeros((int(round((at(line, t1) - base) * SR)) + 2 * p + 2, 2), np.float32)
    with ThreadPoolExecutor(6) as pool:
        for (s0, s1, same), y in zip(pieces, pool.map(render, pieces)):
            y = y.copy()
            if s0 > t0:
                y[: 2 * p] *= np.linspace(0, 1, 2 * p, dtype=np.float32)[:, None]
            if s1 < t1:
                y[-2 * p :] *= np.linspace(1, 0, 2 * p, dtype=np.float32)[:, None]
            i = int(round((at(line, s0) - base) * SR))
            if same and s0 > t0:  # copied audio must end exactly in place, so that the song itself can take over there
                i = int(round((at(line, s1) - base) * SR)) - int(round((s1 - t0) * SR)) + int(round((s0 - t0) * SR))
            y = y[: len(out) - i]
            out[i : i + len(y)] += y
    return out[p : p + int(round((at(line, t1) - base) * SR))]


def high_pass(y, hz):
    return Pedalboard([HighpassFilter(hz), HighpassFilter(hz)])(np.ascontiguousarray(y.T, dtype=np.float32), SR).T


def curve(n, *points):
    """Volume curve of n samples through (position 0-1, volume) points."""
    x, y = zip(*points)
    return np.interp(np.linspace(0, 1, n), x, y).astype(np.float32)[:, None]


def limit(y, ceiling=0.93):
    """Turn down only the moments that are too loud, so an overlap does not make the whole mix quieter."""
    hop = SR // 200
    n = -(-len(y) // hop)
    peaks = np.abs(np.pad(y, ((0, n * hop - len(y)), (0, 0)))).reshape(n, -1).max(1)
    if peaks.max() <= ceiling:
        return y
    gain = uniform_filter1d(minimum_filter1d(np.minimum(1, ceiling / np.maximum(peaks, 1e-9)), 25), 21)
    return np.clip(y * np.interp(np.arange(len(y)), np.arange(n) * hop + hop / 2, gain).astype(np.float32)[:, None], -ceiling, ceiling)


def _boost(y, target_db, most=8.0):
    """Volume factor that brings y up to target_db, by at most `most` decibels. Never turns down."""
    return 10 ** (min(most, max(0.0, target_db - level_db(y))) / 20)


def _lead_in(b, blend, into, when):
    """The new song before its entry, without vocals. when: mix time of each of these bars, starting at 0.
    Uses the drums of the entry's own bars if the bars before it are much quieter."""
    first, n = blend["first"], len(when) - 1
    line = lambda i: (np.array([b["bars"][k]["t"] for k in range(i, i + n + 1)]), when)
    get = lambda stem, i: play(b, [stem], line(i)[0][0], line(i)[0][-1], line(i))
    drums, bass, other = (get(stem, first) for stem in ("drums", "bass", "other"))
    if into + n < len(b["bars"]):
        t = line(into)[0]
        if level_db(read_stem(b["name"], "drums", t[0], t[-1]) * b["gain"]) > level_db(drums) + 6:
            drums = get("drums", into)
    size = int(round(when[-1] * SR))
    return [np.pad(y, ((0, max(0, size - len(y))), (0, 0)))[:size] for y in (drums, bass, other)]


def _beat_offset(x, y, reach=0.05):
    """Seconds that the drums y are behind the drums x, searched within `reach`. 0 if unclear."""
    hop = 128
    onsets = [librosa.onset.onset_strength(y=np.ascontiguousarray(d.mean(1)), sr=SR, hop_length=hop) for d in (x, y)]
    n = min(map(len, onsets))
    p, q = (o[:n] - o[:n].mean() for o in onsets)
    scale = np.linalg.norm(p) * np.linalg.norm(q) + 1e-9
    k = int(reach * SR / hop)
    scores = [float((p[max(0, -g) : n - max(0, g)] * q[max(0, g) : n - max(0, -g)]).sum() / scale) for g in range(-k, k + 1)]
    best = int(np.argmax(scores))
    return (best - k) * hop / SR if scores[best] > 0.15 and 0 < best < 2 * k else 0.0


def _overlap(a, b, blend, out, into, line, body):
    """Mix the last bars of the old song with the new one coming in underneath, without its vocals.
    Halfway the new song takes over the drums, and the bass too if the keys match.
    Changes the end of `body` in place. Returns (lead-in of the new song, seconds it is behind the beat)."""
    lead, t0, t1 = blend["lead"], bar_time(a, out - blend["lead"]), bar_time(a, out)
    bars = np.arange(into - blend["first"] + 1) / blend["per_bar"]
    when = np.array([at(line, bar_time(a, out - lead + k)) for k in bars]) - at(line, t0)
    new_drums, bass, other = _lead_in(b, blend, into, when)
    n = len(new_drums)
    old = [np.pad(y, ((0, max(0, n - len(y))), (0, 0)))[:n] for y in (play(a, [s], t0, t1, line) for s in ("drums", "bass", "other"))]
    old_drums, old_bass, old_other = old
    late = _beat_offset(old_drums, new_drums)
    new_drums = new_drums * _boost(new_drums[n // 2 :], level_db(old_drums[n // 2 :]))
    first, second = curve(n, (0, 1), (0.49, 1), (0.51, 0), (1, 0)), curve(n, (0, 0), (0.49, 0), (0.51, 1), (1, 1))
    rise = curve(n, (0, 0.35), (0.5, 1), (1, 1))
    if level_db(new_drums[n // 2 :]) > level_db(old_drums[n // 2 :]) - 6:
        y = high_pass(new_drums, 150) * first * rise + new_drums * second
        old_drums = old_drums * first + high_pass(old_drums, 400) * second * 0.35
    else:  # the new song has hardly any drums here, so the old one keeps the beat until the switch
        y = high_pass(new_drums, 150) * rise
    if blend["match"]:
        other = other * _boost(other, level_db(old_other) - 2, 6.0)
        y = y + other * curve(n, (0, 0.3), (0.5, 0.8), (1, 1)) + bass * second
        if level_db(bass[n // 2 :]) > level_db(old_bass[n // 2 :]) - 12:  # only hand over the bass if there is one
            old_bass = old_bass * first
        old_other = old_other * curve(n, (0, 1), (0.5, 0.9), (1, 0.7))
    else:
        old_other = old_other * curve(n, (0, 1), (0.5, 1), (1, 0.8))
    rest = old_drums + old_bass + old_other
    lift = _boost((rest + y)[n // 2 :], level_db(body[-n:][n // 2 :]), 5.0)  # do not get quieter just before the switch
    lift = curve(n, (0, 1), (0.4, 1), (0.6, lift), (1, lift))
    body[-n:] = rest * lift
    return y * lift, late


def _blend_tail(a, b, blend, out, into, line):
    """The old song after the switch: on the beat of the new one, no vocals, fading away. line: timeline of the new song."""
    if not blend["tail"]:
        return np.zeros((0, 2), np.float32)
    bars = range(blend["tail"] + 1)
    src = np.array([bar_time(a, out + k) for k in bars])
    when = np.array([at(line, bar_time(b, into + k * blend["per_bar"])) for k in bars])
    y = high_pass(play(a, ["drums", "other"] if blend["match"] else ["drums"], src[0], src[-1], (src, when - when[0])), 150)
    return fade(y * curve(len(y), (0, 0.75), (0.5, 0.55), (1, 0)), 0.004, 0.02)


def _echo(a, t1, seconds):
    """The last melody and words of the old song, held as a long echo without a beat."""
    x = (read_stem(a["name"], "vocals", t1 - 2 * a["bar"], t1) + read_stem(a["name"], "other", t1 - 2 * a["bar"], t1)) * a["gain"]
    n = int(round(seconds * SR))
    y = Reverb(room_size=0.97, damping=0.3, wet_level=1.0, dry_level=0.0)(np.pad(x, ((0, n), (0, 0))).T.copy(), SR).T[len(x) :]
    y = high_pass(y, 200)
    level = np.sqrt(uniform_filter1d((y**2).mean(1), SR // 3))
    even = 10 ** (level_db(x) / 20) / np.maximum(level, level.max() * 1e-3 + 1e-9)  # keep it from dying out too soon
    return fade(y * even.astype(np.float32)[:, None] * curve(n, (0, 0.8), (0.5, 0.5), (1, 0)), 0.02, 0.02)


def _enter_alone(b, blend, into):
    """The new song's bars before its entry, at its own speed, under the echo of the old one."""
    t = np.array([b["bars"][k]["t"] for k in range(blend["first"], into + 1)])
    drums, bass, other = _lead_in(b, blend, into, t - t[0])
    n = len(drums)
    entry = lambda read: level_db(read(t[-1], 2 * t[-1] - t[0]) * b["gain"])
    y = drums * _boost(drums, entry(lambda *span: read_stem(b["name"], "drums", *span)) - 1) * curve(n, (0, 0.6), (0.3, 1), (1, 1)) + bass * curve(n, (0, 0), (0.25, 0), (0.35, 1), (1, 1))
    y = y + other * (curve(n, (0, 0.2), (0.5, 0.8), (1, 1)) if blend["match"] else curve(n, (0, 0), (0.25, 0), (0.6, 0.8), (1, 1)))
    return y * _boost(y, entry(lambda *span: read_instruments(b["name"], *span)) - 3)


def _voice_db(y):
    """Loudness of the sung moments only."""
    level = np.sqrt(uniform_filter1d((y**2).mean(1), SR // 10)[:: SR // 100])
    active = level[level > 0.15 * level.max()] if len(level) and level.max() > 1e-4 else level
    return float(20 * np.log10(np.sqrt((active**2).mean()) + 1e-9)) if len(active) else -100.0


def _balance(beat, voice, loud):
    """Volume factors for a beat and the voice of the other song: the voice sits on top, and together
    they are nearly as loud as the full song before (`loud`, decibels)."""
    voice = _fit(voice, len(beat))
    missing = level_db(beat) + VOICE_OVER_BEAT - _voice_db(voice)
    down = -min(4.0, max(0.0, missing) / 2)
    up = min(7.0, max(0.0, missing + down))
    total = level_db(beat * 10 ** (down / 20) + voice * 10 ** (up / 20))
    lift = min(max(0.0, loud - 2.0 - total), 7.0 - up, 2.0 - down)
    return 10 ** ((down + lift) / 20), 10 ** ((up + lift) / 20)


def _open_middle(y):
    """Leave room for a voice where words are understood."""
    return Pedalboard([PeakFilter(3000, -2.0, 0.5), PeakFilter(300, -1.5, 0.7)])(np.ascontiguousarray(y.T, dtype=np.float32), SR).T


def _move_key(y, steps):
    """Move music by this many half steps. Its length stays the same."""
    if not steps:
        return y
    moved = time_stretch(np.ascontiguousarray(y.T, dtype=np.float32), SR, stretch_factor=1.0, pitch_shift_in_semitones=steps)
    return _fit(moved.T, len(y))


def _music_goes_on(a, b, plan, into, line, voice):
    """The old song's music after its exit, on the grid of the new song: as loud as before, until the sheet of the plan changes it over.
    Returns (old music, new music, seconds the new song is behind this beat, volume factor for the voice).
    Both begin JOIN before the exit, and the new music ends at its own volume."""
    when = np.array([at(line, bar_time(b, into + k * plan["per_bar"])) for k in range(plan["over"] + 1)]) + JOIN
    when -= at(line, bar_time(b, into))
    n = int(round(when[-1] * SR))

    def old(stem):
        y = np.zeros((n, 2), np.float32)
        for k in range(0, plan["over"], plan["size"]):
            stop = min(k + plan["size"], plan["over"])
            src = np.array([bar_time(a, plan["source"] + j) for j in range(stop - k + 1)])
            part = fade(play(a, [stem], src[0] - JOIN, src[-1], (src, when[k : stop + 1] - when[k])), JOIN, JOIN)
            i = int(round((when[k] - JOIN) * SR))
            y[i : i + len(part)] += part[: n - i]
        return y

    def new(stem):
        return _fit(play(b, [stem], b["bars"][into]["t"] - JOIN, bar_time(b, into + plan["over"] * plan["per_bar"]), line), n)

    with ThreadPoolExecutor(3) as pool:
        (drums, bass, other), (new_drums, new_bass, new_other) = (list(pool.map(f, ("drums", "bass", "other"))) for f in (old, new))
        if plan["shift"]:
            bass, other = pool.map(lambda y: _move_key(y, plan["shift"]), (bass, other))
    late = _beat_offset(drums, new_drums)
    music, fresh = _follow(plan["sheet"] or _usual_sheet(b, into, plan["alone"], plan["per_bar"]), when, n, dict(drums=drums, bass=bass, melody=other), dict(drums=new_drums, bass=new_bass, melody=new_other))
    from_begin = int(when[plan["alone"]] * SR)
    louder = level_db(music[:from_begin]) + VOICE_OVER_BEAT - _voice_db(voice[:from_begin])
    return music, fresh, late, 10 ** (min(7.0, max(0.0, louder)) / 20)


def _follow(sheet, when, n, old, new):
    """Play the old and the new music the way a sheet says. when: seconds of every bar. Returns (old music, new music)."""
    second = lambda bar: float(np.interp(bar, range(len(when)), when))
    t = np.arange(n) / SR

    def volume(points):
        x, y = [0.0], [points[0][1]]
        for (k0, v0), (k1, v1) in zip(points, points[1:]):
            if k1 > k0:
                x += [second(k0), second(k1)]
                y += [v0, v1]
            elif v1 != v0:  # at once, just before the beat
                x += [second(k1) - JOIN, second(k1)]
                y += [v0, v1]
        x = np.maximum.accumulate(x)
        return np.interp(t, x, y).astype(np.float32)

    level = {key: volume(points) for key, points in sheet["levels"].items()}
    ahead = lambda part: uniform_filter1d((level["old", part] >= level["new", part]).astype(np.float32), int(JOIN * SR))[:, None]
    kick, low = ahead("drums"), ahead("bass")  # only one kick drum and one bass at a time, whatever the sheet says
    mixed = []
    for song, parts, kick, low in (("old", old, kick, low), ("new", new, 1 - kick, 1 - low)):
        drums = parts["drums"] * kick + high_pass(parts["drums"], 200) * (1 - kick)
        mixed.append([drums * level[song, "drums"][:, None], parts["bass"] * low * level[song, "bass"][:, None], parts["melody"] * level[song, "melody"][:, None]])
    music, fresh = (sum(parts) for parts in mixed)
    for move in sheet["moves"]:
        if move.get("do") == "sweep":
            at_ = np.clip((t - second(move["bar"])) / max(0.1, second(min(sheet["bars"], move["bar"] + move["over"])) - second(move["bar"])), 0, 1) * 3
            steps = [music, *(high_pass(music, hz) for hz in (150, 350, 800))]
            music = sum(y * np.clip(1 - np.abs(at_ - i), 0, 1).astype(np.float32)[:, None] for i, y in enumerate(steps))
    for move in sheet["moves"]:
        i = int(second(move["bar"]) * SR)
        if move.get("do") == "echo":
            beat = int((second(1) - second(0)) / 4 * SR)
            last = fade(high_pass(sum(old.values())[max(0, i - beat) : i], 250), 0.01, 0.03)
            for k in range(1, 7):
                j = i + (k - 1) * beat
                part = last[: max(0, n - j)]
                music[j : j + len(part)] += part * 0.6**k
        elif move.get("do") == "break":
            j = int(second(max(0, move["bar"] - move["beats"] / 4)) * SR)
            hush = np.interp(np.arange(n), [j - JOIN * SR, j, i - JOIN * SR, i], [1, 0, 0, 1]).astype(np.float32)[:, None]
            music, fresh = music * hush, fresh * hush
    return music, fresh


def _fit(y, n):
    return np.pad(y, ((0, max(0, n - len(y))), (0, 0)))[:n]


def _new_beat(a, b, plan, out, into, line, body, voice, loud):
    """Put the new song's beat under the old song's last lines. Changes the end of `body` in place.
    With clashing keys only the drums change, and the old song keeps its bass and melody.
    Returns (beat of the new song, seconds it is behind, volume factor for the voice)."""
    lead, t0, t1 = plan["lead"], bar_time(a, out - plan["lead"]), bar_time(a, out)
    count = round(lead * plan["per_bar"])
    when = np.array([at(line, bar_time(a, out - lead + k / plan["per_bar"])) for k in range(count + 1)]) - at(line, t0)
    src = np.array([bar_time(b, plan["first"] + k) for k in range(count + 1)])
    get = lambda *stems: play(b, stems, src[0] - JOIN, src[-1], (src, when))
    n = int(round((when[-1] + JOIN) * SR))
    old = lambda *stems: _fit(play(a, stems, t0 - JOIN, t1, line), n)
    drums = _fit(get("drums"), n)
    late = _beat_offset(old("drums"), drums)
    gone = JOIN * SR / n
    out_quick = curve(n, (0, 1), (gone, 0), (1, 0))
    if plan["match"]:
        y = drums + _fit(get("bass"), n) + _open_middle(_fit(get("other"), n))
        rest = old("drums", "bass", "other") * out_quick + old("other") * curve(n, (0, 0), (gone, 0.5), (0.25, 0), (1, 0))
    else:
        y = drums
        rest = old("drums") * out_quick + old("bass", "other") * curve(n, (0, 1), (0.9, 0.85), (1, 0.6))
    volume, voice_volume = _balance(y + rest, voice, loud)
    body[-n:] = rest * curve(n, (0, 1), (0.06, volume), (1, volume))
    return y * volume, late, voice_volume


def _cut_tail(a, b, t1, last_part):
    """A direct switch leaves one quiet bar of drums behind, or an echo if the tempos are far apart."""
    ratio = float(tempo_ratio(a, b))
    if abs(ratio - 1) <= MAX_STRETCH:
        y = high_pass(stretch(read_stem(a["name"], "drums", t1, t1 + a["bar"]), a["bar"] * ratio), 180)
        y = y * curve(len(y), (0, 0.6), (1, 0)) * a["gain"]
    else:
        hit = high_pass(last_part[-int(a["bar"] / 4 * SR) :], 300)
        y = np.concatenate([hit * 0.5**k for k in range(1, 6)])
    return fade(y.astype(np.float32), 0.004, 0.02)


def track(song):
    """The whole song at its volume in the set, the way it sounds between two switches."""
    return limit(sum(read_stem(song["name"], s) for s in ("drums", "bass", "other", "vocals")) * song["gain"])


def _change_singer(a, b, leave, arrive, start, line_a, line_b, switch):
    """Song times where a stops and b starts to sing, so that they never sing at the same time.
    leave and arrive are their own pauses. If those overlap in the mix, change over where the least is lost."""
    (src, dst), mix_b = line_a, lambda t: switch + at(line_b, t) - at(line_b, line_b[0][0])
    slope_a = (dst[-1] - dst[-2]) / (src[-1] - src[-2])
    slope_b = (line_b[1][1] - line_b[1][0]) / (line_b[0][1] - line_b[0][0])
    end, begin = start + at(line_a, leave), mix_b(arrive)
    if end <= begin:
        return leave, arrive
    sung = lambda song, t0, t1: float(np.maximum(0, activity(song)["voice"][int(max(0, t0) * FPS) : int(max(0, t1) * FPS)] - SUNG).sum())
    song_a, song_b = lambda m: leave - (end - m) / slope_a, lambda m: arrive + (m - begin) / slope_b
    best = min(np.linspace(begin, end, 25), key=lambda m: sung(a, song_a(m), leave) + sung(b, arrive, song_b(m)))
    return song_a(best), song_b(best)


def render_switch(a, first, out, b, into, style="blend", sheet=None):
    """The music from the last moment song a plays alone to the first moment song b does.
    a may change from bar `first` on, ends at bar `out`, and b starts at bar `into`. style is one of PLANS or "cut",
    and a style that does not work for these places becomes a blend. sheet: how to change over with the style "vocals", see read_sheet.
    Both ends of the audio are identical to track(a) and track(b), so a player can join them without a gap.
    Returns (audio, info): leave and out = times in a where it begins and where a ends, at = seconds until b takes over, gone = until nothing of a is left,
    into and enter = times in b where b starts and where the audio ends, bar = the bar of b at that time."""
    if style == "cut":
        plan = dict(_pair(a, b)[0], style="cut", speed=1.0)
    else:
        plan = (sheet and plan_vocals(a, first, out, b, into, sheet)) or PLANS[style](a, first, out, b, into) or plan_blend(a, first, out, b, into)
    style, speed, hold = plan["style"], plan["speed"], 0 if plan["far"] else plan["lead"]
    over = round(plan["over"] * plan["per_bar"])
    begin = max(first, out - (hold + RAMP_BARS + 1 if speed != 1 else hold + 2))
    end = min(len(b["bars"]) - 1, into + over + max(RAMP_BARS, int(np.ceil(plan["tail"] * plan["per_bar"]))) + 1)
    t0, t1, u0, u1 = a["bars"][begin]["t"], a["bars"][out]["t"], b["bars"][into]["t"], b["bars"][end]["t"]
    old = timeline(a, t0, begin, out, 1.0, speed, hold)
    new = timeline(b, u0, into, end, 1 / speed, 1.0, over)
    instruments = ["drums", "bass", "other"]
    body, entry = play(a, instruments, t0, t1, old), play(b, instruments, u0, u1, new)
    samples = lambda seconds: int(round(seconds * SR))

    music = np.zeros((len(body) + len(entry) + samples(12), 2), np.float32)

    def add(y, i):
        y, i = y[max(0, -i) :], max(0, i)
        music[i : i + len(y)] += y[: len(music) - i]

    switch, voice, old_voice = len(body), play(b, ["vocals"], u0, u1, new), play(a, ["vocals"], t0, t1, old)
    recent = samples(4 * a["bar"])
    loud, old_volume = level_db(body[-recent:] + old_voice[-recent:]), None
    if style == "cut":
        add(_cut_tail(a, b, t1, body), switch)
    elif style == "echo":
        seconds = plan["before"] or plan["after"]
        add(_echo(a, t1, seconds if plan["match"] else 0.6 * seconds), switch)  # shorter if the keys clash
        if plan["lead"]:
            lead = _enter_alone(b, plan, into)
            add(fade(lead, 0.006, JOIN), switch)
            switch += len(lead)
    elif style == "vocals":
        drop = samples(at(new, bar_time(b, into + over)) - at(new, u0))
        music_on, fresh, late, volume = _music_goes_on(a, b, plan, into, new, voice[:drop])
        body[-samples(JOIN) :] = fade(body[-samples(JOIN) :], 0, JOIN)
        add(fade(music_on, JOIN, JOIN), switch - samples(JOIN))
        switch -= samples(late)  # nudge the new song onto the beat
        add(fade(fresh, JOIN, JOIN), switch - samples(JOIN))
        entry[: drop - samples(JOIN)] = 0
        entry[drop - samples(JOIN) :] = fade(entry[drop - samples(JOIN) :], JOIN, 0)
        thin = high_pass(voice[: drop + samples(0.02)], 100)[: drop]
        mix = np.clip((drop - np.arange(drop)) / samples(0.02), 0, 1).astype(np.float32)[:, None]
        voice[:drop] = thin * mix + voice[:drop] * (1 - mix)
        change = samples(at(new, bar_time(b, into + plan["alone"] * plan["per_bar"])) - at(new, u0))
        voice[:drop] *= np.interp(np.arange(drop), [0, change, drop], [volume, volume, 1]).astype(np.float32)[:, None]  # back to its own volume with its own music
    elif style == "beat":
        sung_from = samples(at(old, bar_time(a, out - plan["lead"])))
        lead, late, volume = _new_beat(a, b, plan, out, into, old, body, old_voice[sung_from:], loud)
        old_volume = [0, sung_from, sung_from + samples(a["bar"])], [1, 1, volume]
        switch -= samples(late)
        add(fade(lead, JOIN, JOIN), switch - len(lead))
    else:
        add(_blend_tail(a, b, plan, out, into, new), switch)
        if plan["lead"]:
            lead, late = _overlap(a, b, plan, out, into, old, body)
            switch -= samples(late)
            add(fade(lead, 0.02, JOIN), switch - len(lead))
        else:  # the old song still plays: come in gently
            n = min(len(entry), samples(plan["after"]))
            entry[:n] *= curve(n, (0, 0.5), (0.5, 1), (1, 1))
    if style != "vocals":
        approach = play(b, instruments, u0 - JOIN, u0, new)
        add(fade(approach, JOIN, 0) * (0.5 if style == "blend" and not plan["lead"] else 1), switch - len(approach))
    add(fade(body, 0, JOIN if style != "vocals" else 0), 0)
    add(entry, switch)

    # the singers leave and enter in their own pauses, slightly off the bar line if needed
    leave, arrive = _change_singer(a, b, max(a["bars"][out]["out_at"], t0 + 0.1), b["bars"][into]["in_at"], 0.0, old, new, switch / SR)
    old_voice = play(a, ["vocals"], t0, leave, old)
    if old_volume:
        old_voice = old_voice * np.interp(np.arange(len(old_voice)), *old_volume).astype(np.float32)[:, None]
    add(fade(old_voice, 0, 0.03), 0)
    late_voice = samples(max(0.0, at(new, arrive) - at(new, u0)))
    voice[:late_voice] = 0
    voice[late_voice:] = fade(voice[late_voice:], 0.02, 0)
    add(voice, switch)
    if arrive < u0:
        early_voice = fade(play(b, ["vocals"], arrive, u0 + 0.02, new), 0.02, 0.02)
        if style == "vocals":
            early_voice = early_voice * volume  # as loud as the line it belongs to
        add(early_voice, switch + samples(0.02) - len(early_voice))
    return limit(music[: switch + len(entry)]), dict(leave=t0, out=t1, at=switch / SR, gone=switch / SR + (drop / SR if style == "vocals" else 0), into=u0, enter=u1, bar=end, style=style)


def load_audio(path):
    """Decode any supported file to 44.1 kHz stereo."""
    with AudioFile(str(path)).resampled_to(SR) as f:
        x = f.read(f.frames)
    if x.shape[1] < SR * 20:
        raise SongError("too_short")
    return (np.repeat(x, 2, axis=0) if x.shape[0] == 1 else x[:2]).T
