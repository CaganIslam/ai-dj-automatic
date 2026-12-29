import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import agent  # noqa: E402
import app  # noqa: E402
import engine  # noqa: E402


def song(name, bar=2.0, key=(0, 0), choruses=((10, 25), (40, 55)), clean=1.0, count=80):
    bars = [dict(t=i * bar, in_at=i * bar, in_clean=clean, out_at=i * bar, out_clean=clean, power=0.8, db_before=-14, db_after=-14) for i in range(count)]
    point = lambda i, n, where: dict(i=i, label="chorus", n=n, turn=1, turns=1, where=where, main=True, score=0.8, in_part=True)
    return dict(name=name, length=count * bar, bar=bar, key=list(key), bars=bars, segments=[],
                entries=[point(a, n, "start") for n, (a, _) in enumerate(choruses, 1)], exits=[point(b, n, "end") for n, (_, b) in enumerate(choruses, 1)])


def test_keys_match():
    assert engine.keys_match((0, 0), (0, 0))  # C major, C major
    assert engine.keys_match((0, 0), (9, 1))  # C major, A minor
    assert engine.keys_match((0, 0), (7, 0))  # C major, G major
    assert not engine.keys_match((0, 0), (6, 0))  # C major, F sharp major


def test_phrase_gap_finds_the_pause():
    vocals = np.ones(1000)
    vocals[480:540] = 0  # silence from 4.8 s to 5.4 s
    at, clean = engine.phrase_gap(vocals, 5.0, 0.9, 0.6)
    assert at == 5.0 and clean > 0.9
    at, _ = engine.phrase_gap(vocals, 4.6, 0.9, 0.6)
    assert 4.8 < at < 4.9


def test_phrase_gap_without_a_pause_is_risky():
    _, clean = engine.phrase_gap(np.ones(1000), 5.0, 0.9, 0.6)
    assert clean < engine.VOCAL_RISK


def test_tempo_ratio_allows_double_time():
    assert abs(engine.tempo_ratio(song("a", 2.0), song("b", 1.0)) - 1) < 1e-9


def test_rank_prefers_similar_songs():
    a, same, far = song("a"), song("same"), song("far", bar=2.7, key=(6, 0))
    assert engine.rank(a, 10, [far, same]) == ["same", "far"]
    assert "tempo_same" in engine.spots(a, 10, same)["pairs"][0][0]["reasons"]
    assert "tempo_far" in engine.spots(a, 10, far)["pairs"][0][0]["reasons"]


def test_spots_offer_later_exits_and_the_end_of_the_song():
    found = engine.spots(song("a"), 30, song("b"))
    assert [x["i"] for x in found["exits"]] == [55, 79]  # not the chorus that is already over
    assert len(found["pairs"]) == 2 and all(len(row) == len(found["entries"]) for row in found["pairs"])


def test_risky_cut_is_flagged():
    assert "vocal_risk" in engine.spots(song("a"), 10, song("b", clean=0.1))["pairs"][0][0]["reasons"]


def test_switch_joins_both_songs_without_a_gap(monkeypatch):
    noise = {name: np.random.default_rng(i).normal(0, 0.05, (160 * engine.SR, 2)).astype(np.float32) for i, name in enumerate(("a", "b"))}

    def read(name, stem, t0=None, t1=None):
        if t0 is None:
            return noise[name]
        i, j = round(t0 * engine.SR), round(t1 * engine.SR)
        return np.pad(noise[name][max(i, 0) : j], ((max(0, -i), 0), (0, 0)))

    monkeypatch.setattr(engine, "read_stem", read)
    for bar, style in ((2.0, "blend"), (2.2, "blend"), (2.7, "blend"), (2.2, "cut")):
        a, b = dict(song("a"), gain=0.8), dict(song("b", bar=bar, count=int(160 / bar)), gain=0.9)
        y, info = engine.render_switch(a, 12, 40, b, 25, style)
        i, j, n = round(info["leave"] * engine.SR), round(info["enter"] * engine.SR), 2000
        same = lambda x, whole, k: min(np.abs(x - whole[k + d : k + d + n]).max() for d in (-1, 0, 1)) < 2e-3
        assert same(y[:n], engine.track(a), i) and same(y[-n:], engine.track(b), j - n)
        assert 0 < info["at"] < len(y) / engine.SR and info["bar"] > 25


def test_safe_name():
    assert app.safe_name("Çığlık Ğüşİ (live)") == "ciglik-gusi-live"
    assert app.safe_name("../../etc") == "etc"
    assert app.safe_name("???") == "song"


def test_blend_lands_on_the_entry():
    plan = engine.plan_blend(song("a"), 10, 40, song("b"), 40)
    assert plan["lead"] == 8 and plan["first"] == 32 and plan["before"] == 16.0
    double = engine.plan_blend(song("a"), 10, 40, song("b", bar=1.0), 40)  # b counts two bars for each bar of a
    assert double["first"] == 40 - 2 * double["lead"]


def test_blend_never_covers_most_of_the_old_song():
    plan = engine.plan_blend(song("a"), 10, 20, song("b"), 40)
    assert plan["before"] <= 10


def test_songs_meet_at_the_middle_tempo():
    a, b = song("a"), song("b", bar=2.42)
    plan = engine.plan_blend(a, 10, 40, b, 40)
    assert not plan["far"] and abs(plan["speed"] - 1.1) < 1e-9
    old = np.diff(engine.timeline(a, 20.0, 10, 40, 1.0, plan["speed"], plan["lead"])[1])
    new = np.diff(engine.timeline(b, 40 * 2.42, 40, 70, 1 / plan["speed"])[1])
    assert np.allclose(old[-plan["lead"] :], 2.2) and np.isclose(new[0], 2.2)  # both at the shared tempo
    assert np.allclose(old[:14], 2.0) and np.allclose(new[8:], 2.42)  # and at their own elsewhere
    assert np.abs(np.diff(old) / 2).max() < 0.02 and np.abs(np.diff(new) / 2).max() < 0.02  # no sudden change


def test_very_different_tempos_overlap_without_the_old_drums():
    plan = engine.plan_blend(song("a"), 10, 40, song("far", bar=2.7), 40)
    assert plan["far"] and plan["speed"] == 1 and 0 < plan["before"] <= 9.5
    assert engine.plan_blend(song("a"), 10, 40, song("far", bar=2.7), 0)["after"] > 0


def test_play_puts_every_bar_in_its_place(monkeypatch):
    clicks = np.zeros((engine.SR * 30, 2), np.float32)
    for i in range(0, 30, 2):
        clicks[i * engine.SR : i * engine.SR + 300] = np.random.default_rng(i).normal(0, 0.3, (300, 1))
    read = lambda name, stem, t0, t1: np.pad(clicks, ((engine.SR, 0), (0, 0)))[int(round((t0 + 1) * engine.SR)) : int(round((t1 + 1) * engine.SR))]
    monkeypatch.setattr(engine, "read_stem", read)
    a = dict(song("a", count=15), gain=1.0)
    line = engine.timeline(a, 0.0, 0, 12, 1.0, 1.12, 4)
    y = np.abs(engine.play(a, ["drums"], 0.0, 24.0, line)).mean(1)
    assert abs(len(y) / engine.SR - line[1][-1]) < 0.001
    for t in line[1][1:-1]:
        i = int(t * engine.SR)
        assert abs(np.argmax(y[i - 2000 : i + 2000] > 0.05) - 2000) < 0.006 * engine.SR


def test_blend_without_room_before_the_entry_uses_the_old_songs_ending():
    plan = engine.plan_blend(song("a"), 10, 40, song("b"), 0)
    assert plan["lead"] == 0 and plan["before"] == 0 and plan["after"] > 0


def test_overlap_does_not_count_silence_after_the_old_song():
    a = song("a")
    for bar in a["bars"][40:]:
        bar["power"] = 0.06
    plan = engine.plan_blend(a, 10, 40, song("b"), 40)
    assert plan["before"] == 16.0 and plan["after"] == 0


def test_limit_only_touches_loud_moments():
    y = np.full((engine.SR * 2, 2), 0.5, np.float32)
    y[engine.SR : engine.SR + 2000] = 1.8
    out = engine.limit(y)
    assert np.abs(out).max() <= 0.93
    assert np.allclose(out[: engine.SR // 2], 0.5)


def test_beat_offset():
    clicks = np.zeros((engine.SR * 4, 2), np.float32)
    clicks[:: engine.SR // 2] = 1
    clicks = np.apply_along_axis(lambda c: np.convolve(c, np.exp(-np.arange(800) / 100), "same"), 0, clicks).astype(np.float32)
    assert abs(engine._beat_offset(clicks, np.roll(clicks, int(0.02 * engine.SR), 0)) - 0.02) < 0.004


def test_agent_answer_is_limited_to_what_the_app_offered():
    a, b = song("a"), song("b")
    found = engine.spots(a, 10, b)
    out, into = found["exits"][0]["i"], found["entries"][0]["i"]
    good = agent.check({"song": "b", "out": out, "in": into, "style": "cut", "why": "ok"}, "b", found, ["b", "c"])
    assert (good["out"], good["in"], good["style"]) == (out, into, "cut")
    bad = agent.check({"song": "../x", "out": 3, "in": 999, "style": "rm"}, "b", found, ["b", "c"])
    assert bad["song"] == "b" and bad["out"] is None and bad["style"] is None
    assert agent.check({"song": "c", "out": out, "in": into}, "b", found, ["b", "c"])["out"] is None


def test_agent_brief_is_short_and_complete():
    a, b = dict(song("a"), bpm=120), dict(song("b"), bpm=118)
    found = engine.spots(a, 10, b)
    text = agent.brief(a, 25.0, b, found, [b], {"a": "First", "b": "Second"}, "softer")
    assert "First, 120 BPM, C major" in text and "The user says: softer" in text and len(text) < 6000
    assert all(f"\n{x['i']}: " in text for x in found["exits"])
