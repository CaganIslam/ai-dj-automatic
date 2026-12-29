"""Find the best parts of a song, suggest transitions between two songs, render the mix."""
import itertools
import json
import pathlib
import warnings

import numpy as np
import soundfile as sf

warnings.filterwarnings("ignore")
import librosa  # noqa: E402
import pyloudnorm as pyln  # noqa: E402
from pedalboard import HighpassFilter, Pedalboard, time_stretch  # noqa: E402
from pedalboard.io import AudioFile  # noqa: E402

ROOT = pathlib.Path(__file__).parent
DATA = ROOT / "data"
STEMS = DATA / "demix/htdemucs"
AUDIO = DATA / "audio"

VERSION = 1  # bump when the analysis output changes
SR = 44100
FPS = 100  # frames per second used to track vocals
MIN_PART, MAX_PART, IDEAL_PART = 20.0, 50.0, 35.0  # length of a "best part" in seconds
VOCAL_RISK = 0.33  # below this cleanliness we warn that a sung line may be cut
MAX_STRETCH = 0.08  # larger tempo gaps use an echo instead of a beat-matched tail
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

    hop = SR // FPS
    n = len(vocals) // hop
    voice = np.sqrt((vocals[: n * hop].mean(1).reshape(n, hop) ** 2).mean(1))
    voice = np.convolve(voice, np.ones(5) / 5, "same")
    voice = voice / (np.percentile(voice, 95) + 1e-9)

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
    """Where the first song of a mix starts."""
    if not best_only:
        return 0
    return max((e for e in song["entries"] if e.get("in_part")), key=lambda e: e["score"], default=dict(i=0))["i"]


def end_bar(song, start, best_only):
    """Where the last song of a mix ends. None means play to the end."""
    if not best_only:
        return None
    seconds = lambda e: song["bars"][e["i"]]["t"] - song["bars"][start]["t"]
    options = [e for e in song["exits"] if seconds(e) >= MIN_PART]
    return max(options, key=lambda e: e["score"] - 0.012 * max(0, seconds(e) - MAX_PART))["i"] if options else None


def score_pair(a, start, out, b, into, best_only):
    """Score leaving song a at `out` and entering song b at `into`, with reasons a beginner understands."""
    x, y = a["bars"][out["i"]], b["bars"][into["i"]]
    seconds = x["t"] - a["bars"][start]["t"]
    gap = abs(tempo_ratio(a, b) - 1)
    match = keys_match(a["key"], b["key"])
    change = y["db_after"] - x["db_before"]
    clean = min(x["out_clean"], y["in_clean"])
    reasons = ["tempo_same" if gap <= 0.02 else "tempo_close" if gap <= MAX_STRETCH else "tempo_far"]
    if match:
        reasons.append("keys_match")
    reasons.append("energy_same" if abs(change) <= 2 else "energy_up" if change > 0 else "energy_down")
    if clean < VOCAL_RISK:
        reasons.append("vocal_risk")
    length_fit = max(0, 1 - abs(seconds - IDEAL_PART) / 35) if best_only else max(0, 1 - max(0, seconds - 150) / 120)
    score = (
        0.18 * max(0, 1 - gap / MAX_STRETCH) + 0.10 * match + 0.13 * max(0, 1 - abs(change) / 8)
        + 0.24 * into["score"] + 0.10 * out["score"] + 0.15 * clean + 0.10 * length_fit
    )
    return {"score": round(float(score), 3), "from": a["name"], "to": b["name"], "out": out["i"], "in": into["i"], "reasons": reasons}


def suggest(a, start, others, best_only=True):
    """Up to 3 different transitions from song a to every other song, best song first."""
    at = lambda song, p: song["bars"][p["i"]]["t"]
    began = a["bars"][start]["t"]
    outs = [e for e in a["exits"] if at(a, e) - began >= (MIN_PART if best_only else 45)]
    if best_only:
        outs = [e for e in outs if at(a, e) - began <= 75] or outs[:1]
    if not outs and len(a["bars"]) - 1 > start:
        outs = [dict(i=len(a["bars"]) - 1, score=0.35)]
    result = []
    for b in others:
        ins = [e for e in b["entries"] if (e["main"] or not best_only) and any(at(b, x) - at(b, e) >= MIN_PART for x in b["exits"])] or b["entries"]
        if not best_only:
            ins = [e for e in ins if at(b, e) < 0.6 * b["length"]] or ins
        picked = []
        for c in sorted((score_pair(a, start, o, b, e, best_only) for o in outs for e in ins), key=lambda c: -c["score"]):
            same_out, same_in = sum(c["out"] == p["out"] for p in picked), sum(c["in"] == p["in"] for p in picked)
            if same_out < (2 if len(outs) > 1 else 3) and same_in < (1 if len(ins) > 2 else 2):
                picked.append(c)
            if len(picked) == 3:
                break
        if picked:
            result.append(picked)
    return sorted(result, key=lambda options: -options[0]["score"])


# ---------- audio ----------
def fade(y, fade_in=0.006, fade_out=0.006):
    y = y.copy()
    a, b = min(len(y), int(fade_in * SR)), min(len(y), int(fade_out * SR))
    y[:a] *= np.linspace(0, 1, a, dtype=np.float32)[:, None]
    y[len(y) - b :] *= np.linspace(1, 0, b, dtype=np.float32)[:, None]
    return y


def _tail(a, b, t1, last_part):
    """What is left of song a while song b starts: a beat-matched instrumental tail, or an echo."""
    ratio = float(tempo_ratio(a, b))
    if abs(ratio - 1) <= MAX_STRETCH:
        end = t1 + 4 * a["bar"]
        tail = read_stem(a["name"], "drums", t1, end)
        if keys_match(a["key"], b["key"]):
            tail = tail + read_stem(a["name"], "other", t1, end)
        tail = time_stretch(np.ascontiguousarray(tail.T, dtype=np.float32), SR, stretch_factor=1 / ratio)
        tail = Pedalboard([HighpassFilter(180)])(tail, SR).T * a["gain"]
        tail = tail * (0.75 * np.cos(np.linspace(0, np.pi / 2, len(tail))))[:, None]
    else:
        beat = int(a["bar"] / 4 * SR)
        hit = Pedalboard([HighpassFilter(300)])(np.ascontiguousarray(last_part[-beat:].T), SR).T
        tail = np.concatenate([hit * 0.5**k for k in range(1, 6)])
    return fade(tail.astype(np.float32), 0.004, 0.02)


def render_mix(items, around=None):
    """items: [(song, entry bar, exit bar or None)]. Songs always play at their own speed.
    around=(before, after) renders only the first transition. Returns (audio, start time of each song)."""
    parts = []
    for k, (song, a, b) in enumerate(items):
        first, last = song["bars"][a], song["bars"][b] if b is not None else None
        t0, t1 = (first["t"] if a else 0.0), (last["t"] if last else song["length"])
        v0, v1 = (first["in_at"] if a else 0.0), (last["out_at"] if last else t1)
        if around and k == 0 and t1 - around[0] > t0:
            t0 = v0 = t1 - around[0]
        if around and k == 1 and t0 + around[1] < t1:
            t1 = v1 = t0 + around[1]
        parts.append((song, t0, t1, v0, v1))

    out = np.zeros((int((sum(p[2] - p[1] for p in parts) + 30) * SR), 2), np.float32)

    def add(y, at):
        y, at = y[max(0, -at) :], max(0, at)
        out[at : at + len(y)] += y[: len(out) - at]

    cursor, starts = 0, []
    for k, (song, t0, t1, v0, v1) in enumerate(parts):
        body = read_instruments(song["name"], t0, t1) * song["gain"]
        add(fade(body), cursor)
        starts.append(round(cursor / SR, 2))
        # vocals enter and leave in their own pauses, slightly off the bar line if needed
        add(fade(read_stem(song["name"], "vocals", v0, v1) * song["gain"], 0.02, 0.03), cursor + int(round((v0 - t0) * SR)))
        cursor += len(body)
        if k + 1 < len(parts):
            add(_tail(song, parts[k + 1][0], t1, body), cursor)
    out = fade(out[:cursor], 0.02, 1.0 if around else 2.5)
    peak = float(np.abs(out).max())
    return (out * (0.93 / peak) if peak > 0.93 else out), starts


def load_audio(path):
    """Decode any supported file to 44.1 kHz stereo."""
    with AudioFile(str(path)).resampled_to(SR) as f:
        x = f.read(f.frames)
    if x.shape[1] < SR * 20:
        raise SongError("too_short")
    return (np.repeat(x, 2, axis=0) if x.shape[0] == 1 else x[:2]).T


def save_mp3(y, path):
    with AudioFile(str(path), "w", SR, 2, quality=192) as f:
        f.write(np.ascontiguousarray(y.T, dtype=np.float32))
