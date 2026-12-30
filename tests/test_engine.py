import os
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import agent  # noqa: E402
import app  # noqa: E402
import engine  # noqa: E402


def song(name, bar=2.0, key=(0, 0), choruses=((10, 25), (40, 55)), clean=1.0, count=80):
    bars = [dict(t=i * bar, in_at=i * bar, in_clean=clean, out_at=i * bar, out_clean=clean, power=0.8, db_before=-14, db_after=-14) for i in range(count)]
    point = lambda i, n, where: dict(i=i, label="chorus", n=n, turn=1, turns=1, where=where, main=True, score=0.8, in_part=True)
    return dict(name=name, length=count * bar, bar=bar, bpm=120, key=list(key), bars=bars, segments=[],
                entries=[point(a, n, "start") for n, (a, _) in enumerate(choruses, 1)], exits=[point(b, n, "end") for n, (_, b) in enumerate(choruses, 1)])


def tones(s):
    """Chords for a pretend song: its key note, all the time."""
    c = np.zeros((len(s["bars"]) * 4, 12), np.float32)
    c[:, s["key"][0]] = 1
    c -= c.mean(1, keepdims=True)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    return dict(chords=c, tune=c)


@pytest.fixture(autouse=True)
def sung_everywhere(monkeypatch):
    """The songs of these tests have no audio files: everything is sung and has a beat."""
    monkeypatch.setattr(engine, "ALL_WAYS", True)
    monkeypatch.setattr(engine, "_harmony", {})
    even = lambda s: dict(voice=np.ones(int(s["length"] * engine.FPS)), sung=np.ones(len(s["bars"])), drums=np.full(len(s["bars"]), -20.0), loud=np.full(len(s["bars"]), -14.0), music=np.full(len(s["bars"]), -16.0), bass=np.full(len(s["bars"]), -22.0), melody=np.full(len(s["bars"]), -22.0), **tones(s))
    monkeypatch.setattr(engine, "activity", even)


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
    assert engine.rank(a, 10, [far, same]) == (["same", "far"], {"far": "tempo"})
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
    for bar, style in ((2.0, "blend"), (2.2, "blend"), (2.7, "blend"), (2.2, "cut"), (2.2, "vocals"), (2.0, "beat"), (1.05, "vocals"), (2.05, "vocals"), (2.2, "echo")):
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


def loop_of(monkeypatch, sung=1.0, drums=-20.0, quiet_from=None):
    """Pretend how much is sung in every bar and how loud the drums are."""
    def activity(s):
        level = np.full(len(s["bars"]), drums)
        if quiet_from and s["name"] == "a":
            level[quiet_from:] = -60
        return dict(voice=np.full(int(s["length"] * engine.FPS), sung), sung=np.full(len(s["bars"]), sung), drums=level, loud=np.full(len(s["bars"]), -14.0), music=np.full(len(s["bars"]), -16.0), bass=np.full(len(s["bars"]), -22.0), melody=np.full(len(s["bars"]), -22.0), **tones(s))
    monkeypatch.setattr(engine, "activity", activity)


def styles(a, b, out=40, into=40):
    point = lambda i: dict(i=i, score=0.5)
    return [s["style"] for s in engine.score_pair(a, 10, point(out), b, point(into), True)["styles"]]


def test_singing_over_the_other_beat_is_offered_when_it_fits(monkeypatch):
    assert styles(song("a"), song("b")) == ["vocals", "beat", "blend", "echo", "cut"]
    assert "vocals" not in styles(song("a"), song("b", bar=2.2))  # too far apart in tempo
    loop_of(monkeypatch, sung=0.1)
    assert styles(song("a"), song("b")) == ["blend", "echo", "cut"]


def test_one_way_is_offered_unless_the_user_wants_all(monkeypatch):
    monkeypatch.setattr(engine, "ALL_WAYS", False)
    assert styles(song("a"), song("b")) == ["vocals"]
    loop_of(monkeypatch, sung=0.1)
    found = engine.spots(song("a"), 10, song("b"))
    assert all(not pair["styles"] and pair["score"] < 0 for row in found["pairs"] for pair in row)


def test_old_music_moves_until_its_chords_fit_the_new_voice():
    plan = lambda key: engine._harmony.clear() or engine.plan_vocals(song("a"), 10, 40, song("b", key=(key, 0)), 40)
    assert (plan(0)["shift"], plan(2)["shift"], plan(10)["shift"]) == (0, 2, -2)
    assert plan(2)["fit"] > 0.95 and plan(2)["after"] == 12.0  # four bars and two to change over
    assert plan(6)["fit"] < engine.FITS  # would have to move too far


def test_the_bars_with_the_right_chords_are_chosen(monkeypatch):
    a, b = song("a"), song("b", key=(6, 0))
    real = engine.activity
    right = dict(real(a), chords=real(a)["chords"].copy())
    right["chords"][28 * 4 : 32 * 4] = real(b)["chords"][:16]
    monkeypatch.setattr(engine, "activity", lambda s: right if s["name"] == "a" else real(s))
    plan = engine.plan_vocals(a, 10, 40, b, 40)
    assert (plan["source"], plan["shift"]) == (28, 0) and plan["fit"] > 0.95


def test_songs_that_do_not_fit_are_not_offered(monkeypatch):
    monkeypatch.setattr(engine, "ALL_WAYS", False)
    others = [song("near", bar=2.06), song("fast", bar=1.7), song("same"), song("half", bar=4.0)]
    order, why = engine.rank(song("a"), 10, others)
    assert order[-1] == "near" and set(order) == {"same", "near", "half"} and why == {"fast": "tempo"}
    assert engine.rank(song("a"), 10, [song("b", key=(6, 0))]) == ([], {"b": "key"})


def test_old_beat_repeats_if_the_song_goes_quiet(monkeypatch):
    assert engine.plan_vocals(song("a"), 10, 40, song("b"), 40)["source"] == 40
    loop_of(monkeypatch, quiet_from=40)
    plan = engine.plan_vocals(song("a"), 10, 40, song("b"), 40)
    assert plan["source"] + plan["size"] == 40


def test_only_one_singer_at_a_time():
    a, b = song("a"), song("b")
    line_a, line_b = engine.timeline(a, 0.0, 0, 40), engine.timeline(b, 80.0, 40, 60)
    assert engine._change_singer(a, b, 79.8, 80.1, 0.0, line_a, line_b, 80.0) == (79.8, 80.1)  # they do not meet
    leave, arrive = engine._change_singer(a, b, 80.5, 79.4, 0.0, line_a, line_b, 80.0)
    assert abs(leave - arrive) < 1e-6 and 79.4 <= leave <= 80.5


def test_voice_sits_on_the_beat():
    t = np.arange(engine.SR * 4) / engine.SR
    beat, voice = (np.stack([g * np.sin(2 * np.pi * f * t)] * 2, 1).astype(np.float32) for g, f in ((0.3, 90), (0.05, 400)))
    down, up = engine._balance(beat, voice, -13.0)
    assert down <= 1.3 and 1 < up <= 10 ** (7 / 20) + 1e-6
    assert engine._voice_db(voice * up) - engine.level_db(beat * down) > engine._voice_db(voice) - engine.level_db(beat) + 6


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


def test_the_chosen_way_reaches_the_renderer(monkeypatch):
    asked = []
    monkeypatch.setattr(engine, "render_switch", lambda a, first, out, b, into, style, sheet: asked.append(style) or (np.zeros((10, 2), np.float32), {}))
    monkeypatch.setattr(app, "songs", {"a": song("a"), "b": song("b")})
    body = {"from": "a", "to": "b", "first": 0, "after": 0, "out": 40, "in": 40}
    for style in ("vocals", "beat", "blend", "echo", "cut"):
        app.api_switch(dict(body, style=style))
    assert asked == ["vocals", "beat", "blend", "echo", "cut"]
    with pytest.raises(engine.SongError):
        app.api_switch(dict(body, style="rm"))
    monkeypatch.setattr(engine, "render_switch", lambda *_: (np.zeros((10, 2), np.float32), dict(style="blend")))
    with pytest.raises(engine.SongError):  # never another way than the chosen one
        app.api_switch(dict(body, style="vocals"))


def test_songs_in_the_folder_are_added_once(monkeypatch, tmp_path):
    for name in ("SONGS", "REMOVED", "STEMS", "INBOX"):
        monkeypatch.setattr(app, name, tmp_path / name)
        (tmp_path / name).mkdir()
    monkeypatch.setattr(app, "TITLES", tmp_path / "titles.json")
    monkeypatch.setattr(app, "states", {})
    monkeypatch.setattr(app, "jobs", app.queue.Queue())
    for name, data in (("Yanılmışım.mp3", b"one"), ("copy.mp3", b"one"), ("removed.mp3", b"gone"), ("loading.mp3", b"part"), ("cover.jpg", b"x")):
        (tmp_path / "INBOX" / name).write_bytes(data)
        if name != "loading.mp3":
            os.utime(tmp_path / "INBOX" / name, (1, 1))
    (tmp_path / "REMOVED" / "old.mp3").write_bytes(b"gone")
    checked = set()
    app.look_in_folder(checked)
    app.look_in_folder(checked)
    app.look_in_folder(set())  # after a restart
    assert [s["title"] for s in app.states.values()] == ["Yanılmışım"] and app.titles() == {"yanilmisim": "Yanılmışım"}


def test_a_written_mix_is_read_and_finished():
    sheet = engine.read_sheet(dict(bars=8, moves=[dict(bar=6, song="old", part="drums", level=0), dict(bar=6, song="new", part="drums", level=1, over=1)]))
    assert sheet["alone"] == 6
    level = lambda song, part, bar: engine._level(sheet["levels"][song, part], bar)
    assert (level("old", "drums", 5.9), level("old", "drums", 6.1)) == (1, 0)
    assert level("new", "drums", 6.5) == 0.5
    for part in engine.PARTS:  # nothing of the old song is left and all of the new one is there
        assert (level("old", part, 8), level("new", part, 8)) == (0, 1)
    end = engine.read_sheet(dict(bars=8, moves=[dict(bar=8, song=s, part=p, level=int(s == "new")) for s in ("old", "new") for p in engine.PARTS]))
    assert engine._level(end["levels"]["old", "bass"], 7.9) == 1  # a move on the last bar happens at once


@pytest.mark.parametrize("sheet", [
    {}, dict(bars=8, moves=[]), dict(bars=99, moves=[dict(bar=1, do="echo")]), dict(bars=8, moves=[dict(bar=4, do="rm")]), dict(bars="x", moves=[1]),
    dict(bars=8, moves=[dict(bar=4, song="old", part="voice", level=0)]), dict(bars=8, moves=[dict(bar=4, song="old", part="drums")]),
    dict(bars=12, moves=[dict(bar=2, song="old", part=p, level=0) for p in engine.PARTS]),  # silence
])
def test_a_wrong_mix_is_refused(sheet):
    with pytest.raises(ValueError):
        engine.read_sheet(sheet)


def test_a_written_mix_plays_what_it_says():
    n, when = 8 * engine.SR, np.arange(9.0)
    tone = lambda hz: np.stack([np.sin(2 * np.pi * hz * np.arange(n) / engine.SR)] * 2, 1).astype(np.float32) * 0.2
    old, new = ({part: tone(hz + shift) for part, hz in (("drums", 300), ("bass", 60), ("melody", 900))} for shift in (0, 7))
    sheet = engine.read_sheet(dict(bars=8, moves=[dict(bar=4, do="break", beats=2)] + [dict(bar=4, song=s, part=p, level=int(s == "new")) for s in ("old", "new") for p in engine.PARTS]))
    music, fresh = engine._follow(sheet, when, n, old, new)
    second = lambda y, t: float(np.abs(y[int((t + 0.1) * engine.SR) : int((t + 0.4) * engine.SR)]).max())
    assert second(music, 2) > 0.3 and second(fresh, 2) == 0
    assert second(music, 3.5) == second(fresh, 3.5) == 0
    assert second(fresh, 5) > 0.3 and second(music, 5) == 0


def test_the_agent_corrects_a_mix_that_does_not_work(monkeypatch):
    a, b = song("a"), song("b")
    good = dict(switch=1, bars=6, moves=[dict(bar=5, song=s, part=p, level=int(s == "new")) for s in ("old", "new") for p in engine.PARTS], why="ok")
    answers, seen = [dict(switch=1, bars=6, moves=[]), good], []
    monkeypatch.setattr(app, "songs", {"a": a, "b": b})
    monkeypatch.setattr(app, "states", {n: dict(name=n, title=n, artist="", state="ready") for n in "ab"})
    monkeypatch.setattr(app.agent, "find", lambda: ("Agent", "/x"))
    monkeypatch.setattr(app.agent, "ask", lambda helper, text, language, rules: seen.append(text) or answers.pop(0))
    monkeypatch.setattr(engine, "render_switch", lambda *_: (np.ones((60 * engine.SR, 2), np.float32) * 0.1, dict(at=8.0, gone=20.0)))
    mix = app.api_mix({"from": "a", "to": "b", "start": 10, "clean": 10, "position": 20.0})
    assert "there are no moves" in seen[1] and mix["agent"] == "Agent" and mix["sheet"]["bars"] == 6
    assert engine.read_sheet(mix["sheet"])


def test_songs_are_found_however_they_are_written(monkeypatch):
    d = app.discover
    assert d.plain("Şımarık (Remix)") == d.plain("SIMARIK") == "simarik"
    assert d.gap(70, 140) == 0 and round(d.gap(100, 110), 2) == 0.1
    monkeypatch.setattr(app, "states", {"x": dict(name="x", title="Toz Pembe", artist="")})
    assert app.owned(dict(title="TOZ PEMBE", artist="Anyone")) == "x" and app.owned(dict(title="Pembe Dizi", artist="Toz")) is None


def test_the_agent_is_asked_with_and_without_a_next_song(monkeypatch):
    monkeypatch.setattr(app, "songs", {"a": song("a"), "b": song("b"), "c": song("c")})
    monkeypatch.setattr(app, "states", {n: dict(name=n, title=n, artist="", state="ready") for n in "abc"})
    monkeypatch.setattr(app.agent, "find", lambda: ("Agent", "/x"))
    monkeypatch.setattr(app.agent, "ask", lambda *_: dict(song="b", mix=True, why="ok"))
    ask = lambda to: app.api_ask({"from": "a", "to": to, "start": 0, "clean": 0, "position": 0})
    assert ask(None)["song"] == "b" and not ask(None)["mix"]  # no mix to write yet
    assert ask("b")["mix"] and not ask("c")["mix"]


def test_playing_on_its_own_avoids_a_dead_end(monkeypatch):
    songs = {n: song(n) for n in ("a", "b", "c", "d")}
    ways = {"a": ["b", "c"], "b": [], "c": ["d"], "d": []}
    monkeypatch.setattr(app, "songs", songs)
    monkeypatch.setattr(app.agent, "find", lambda: None)
    monkeypatch.setattr(engine, "partners", lambda a, start, others, *_: [dict(name=n, score=1, fit=0.3, reasons=[], out=25, into=10) for n in ways[a["name"]] if any(o["name"] == n for o in others)])
    body = {"from": "a", "start": 0, "position": 0}
    assert app.api_next(body) == {"song": "c", "out": 25, "in": 10, "why": "", "agent": None}  # nothing could follow b
    assert app.api_next(dict(body, played=["c"]))["song"] == "b"
    assert app.api_next({"from": "d", "start": 0})["song"] is None


def test_silent_holes_in_a_mix_are_heard():
    y = np.full((20 * engine.SR, 2), 0.2, np.float32)
    info = dict(at=5.0, gone=15.0)
    assert engine.listen(y, info, 2.0)["hole"] is None
    y[9 * engine.SR : int(9.2 * engine.SR)] = 0  # a short break is fine
    assert engine.listen(y, info, 2.0)["hole"] is None
    y[9 * engine.SR : int(9.7 * engine.SR)] = 0
    assert abs(engine.listen(y, info, 2.0)["hole"] - 2) < 0.2
