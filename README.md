# AI DJ Automatic

Play a live set without knowing how to DJ. Drop in your songs and start one. While it plays, pick the next song, and the app suggests where to leave this one, where to enter the next one, and how to switch. You choose, press **Confirm**, and the switch happens live, on the beat, without the music stopping.

Everything runs on your Mac. No account, no API key, and your songs never leave the computer. If you like, your own AI agent can help you choose.

![The app playing a song, with the next one lined up below it and suggestions for the switch](docs/screenshot.png)

## Install

You need a Mac with an Apple M chip and macOS 14 or newer.

**With an AI agent** (Claude Code, Codex, Cursor and similar), paste this:

> Install https://github.com/CaganIslam/ai-dj-automatic on this Mac by following its AGENTS.md, then start it.

**By hand**, open Terminal and paste this line:

```bash
curl -fsSL https://raw.githubusercontent.com/CaganIslam/ai-dj-automatic/main/install.sh | bash
```

Then double-click **AI DJ Automatic** on your Desktop. The app opens in your browser. Keep the Terminal window open while you use it.

Run the same line again to update. Your songs are kept.

### What gets downloaded

You do not need to install any of this yourself. The installer does it.

| What | Why | Where it goes |
|---|---|---|
| This app | | `~/AI-DJ-Automatic` |
| [uv](https://github.com/astral-sh/uv) and Python 3.12 | Runs the app | `~/AI-DJ-Automatic/.tools` |
| Python libraries, about 1.2 GB on disk | Audio analysis and mixing | `~/AI-DJ-Automatic/.venv` |
| [All-In-One](https://github.com/ssmall256/all-in-one-mlx) weights, about 10 MB | Finds beats, verses and choruses | `~/.cache/all-in-one-mlx` |
| [Demucs](https://github.com/ssmall256/demucs-mlx) weights, about 250 MB | Separates vocals, drums, bass and the rest | `~/.cache/demucs-mlx`, `~/.cache/torch` |

Each song you add uses about 160 MB more, because its separated tracks are kept.

To uninstall, delete `~/AI-DJ-Automatic`, the Desktop shortcut and those cache folders.

## Use

1. Drop at least two songs on the page (mp3, m4a, wav, flac, ogg, aiff). Each takes about 15 seconds to analyze.
2. Press a song. It starts right away and shows on the upper strip.
3. Press the song you want next. It shows on the lower strip.
4. Choose where the playing song ends, where the next one starts, and how to switch. The best choice is marked **suggested**. You can also drag either strip, it snaps to the beat.
5. Press **Confirm**. A countdown shows when the switch comes. Until then you can still press **Change**.
6. After the switch, the next song moves up and you pick a new one.

If you do not confirm in time, the song keeps playing and the app suggests the next good place. Confirm at least a few seconds before the switch. Keep the browser tab open while you play.

**Best parts only** suggests 20 to 50 seconds of each song. **Play longer** starts songs from the top and suggests later switches.

The page is in English or Turkish, following your browser. You can switch at the top.

### Ask your own AI agent (optional)

If Claude Code or Codex is installed and signed in on your Mac, a box appears under the strips. Write what you want, for example "make it softer" or "what should come next?". The agent fills in the choices and says why, and you still press **Confirm**. No API key is needed. It uses your own account, about 1,000 to 4,000 tokens per question, and answers in a few seconds.

## How it works

1. Demucs splits the song into vocals, drums, bass and the rest.
2. All-In-One finds beats, bars and sections.
3. Possible exits (chorus ends) and entries (chorus starts) move to a nearby bar where the singer pauses, so lines are not cut in half.
4. Pairs of exit and entry are scored on tempo, key, energy, vocals, and how strong that part of the song is.
5. For each pair, the app offers the ways to switch that fit, best first:
   - **New vocals over this beat**: the playing song's beat goes on, the next song's vocals start over it, and 4 to 8 bars later the next song's own beat drops.
   - **New beat under these vocals**: the other way round.
   - **Blend**, **Echo out** and **Switch directly**.
6. In a blend, the new one fades in under the last 4 to 8 bars of the old one, without its vocals. Halfway, it takes over the drums, and the bass too if the keys match. Its chorus lands exactly when the old song ends, and the old song fades out over the next bars.
7. The two songs rarely have the same tempo, so they meet in the middle: over about 8 bars the old song slowly moves to a shared tempo, both play together there, and the new song slowly returns to its own. The pitch does not change. Outside a transition, songs always play at their own speed.
8. If the tempos are more than 25% apart, the drums of the old song stop at its exit. Its last melody and words are held as a long echo, and the beat of the new song starts under it.

No language model is needed. If you ask your own agent, it gets song titles, times and numbers, never audio.

## Limits

- Works best with songs that have a clear beat and a clear chorus. Quiet acoustic songs often give weak results.
- "Best part" is a guess based on the chorus, energy and repetition. Trust your ears.
- If the app says a switch may cut a line, choose another place.
- Use songs you have the right to use. Streaming downloads from Spotify or Apple Music are locked and cannot be opened.

## Development

```bash
uv sync --group dev
uv run python app.py --setup   # downloads the models once
uv run python app.py
uv run python -m pytest
```

`engine.py` does the analysis, suggestions and audio. `app.py` is the local server. The page is in `web/`.

## License

The code is under [GPL-3.0](LICENSE), because it builds on [Pedalboard](https://github.com/spotify/pedalboard).

The model weights are not part of this repository and have their own terms. The author of Demucs says its weights are [for scientific purposes only](https://github.com/facebookresearch/demucs/issues/327), so check that before any commercial use.
