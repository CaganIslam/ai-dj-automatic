# AI DJ Automatic

Play a live set without knowing how to DJ. Drop in your songs and start one. While it plays, pick the next song, and the app suggests where to leave this one, where to enter the next one, and how to switch. You choose, press **Confirm**, and the switch happens live, on the beat, without the music stopping. Or press **Let the agent DJ** and do nothing at all.

Everything runs on your Mac. No account, no API key, and your songs never leave the computer. If you like, your own AI agent can choose the songs and write the mixes.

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

1. Drop your songs on the page (mp3, m4a, wav, flac, ogg, aiff), or put them in the folder `Music/AI DJ`, where the app picks them up on its own. Each takes about 15 seconds to analyze.
2. Press a song. It starts right away and shows on the upper strip.
3. Press the song you want next. Under the strips you see which of your songs go well with this one, and why. It shows on the lower strip.
4. Choose where the playing song ends, where the next one starts, and how to switch. The best choice is marked **suggested**. You can also drag either strip, it snaps to the beat.
5. Press **Confirm**. A countdown shows when the switch comes. Until then you can still press **Change**.
6. After the switch, the next song moves up and you pick a new one.

If you do not confirm in time, the song keeps playing and the app suggests the next good place. Confirm at least a few seconds before the switch. Keep the browser tab open while you play.

**Best parts only** suggests 20 to 50 seconds of each song. **Play longer** starts songs from the top and suggests later switches.

The page is in English or Turkish, following your browser. You can switch at the top.

### Find songs

The field at the top searches your own songs while you type. Press **Search** to look on the internet as well. You can listen to a preview, see the speed of the song and whether it fits the one that is playing, and open it in iTunes. The app does not download music. Put the file of a song you own into `Music/AI DJ` and it is added on its own.

### Your own AI agent (optional)

If Claude Code or Codex is installed and signed in on your Mac, you get more buttons. No API key is needed, they use your own account.

- **Let the agent DJ**: the agent chooses the next song, writes the mix and confirms it, again and again. You can change every choice, or take over at any time. Without an agent the button is called **Play on its own** and the app chooses by its numbers.
- **Let the agent mix it**: the agent writes a mix just for these two songs, for example "the new drums on bar 6, the bass two bars later, the old melody fades". The app checks it, plays it to itself, and sends it back if there is a hole in the music. This takes about 10 seconds.
- **Suggest songs I do not have**: the agent has ideas, and only songs that really exist and have the right speed are shown.
- **Ask**: write what you want, for example "make it softer" or "what should come next?".

Each of these uses about 1,000 to 5,000 tokens.

## How it works

1. Demucs splits the song into vocals, drums, bass and the rest.
2. All-In-One finds beats, bars and sections.
3. Possible exits (chorus ends) and entries (chorus starts) move to a nearby bar where the singer pauses, so lines are not cut in half.
4. Pairs of exit and entry are scored on tempo, key, energy, vocals, and how strong that part of the song is.
5. Only songs that fit can follow each other: at most 6% apart in tempo (half and double time count as the same), with a place where the new voice fits the chords of the old music, and a steady beat there. To find it, the app compares the notes of both songs quarter by quarter, and may move the old music by up to 3 half steps. The other songs are greyed out with the reason. If nothing fits, the page tells you which BPM to add.
6. The playing song finishes its line and stops singing, but its music goes on as loud as before. If other bars nearby fit the new voice better, or the music gets quieter there, 4 or 8 of those bars are repeated.
7. The next song sings over that music for about 10 seconds, as if both were one song. Then its own beat takes over at the start of a phrase, and the old melody fades out under it. An agent can write another way to change over. It is a short list of moves that the app reads and checks, never code.
8. Over about 8 bars before the switch the playing song moves to a tempo halfway between the two, and the next one slowly returns to its own.

The code also has older ways to switch (blend, echo, direct, new beat under the old vocals). To get them on the page as well, create an empty file named `data/all-ways` and restart the app.

No language model is needed. If you use your own agent, it gets song titles, times and numbers, never audio. A search on the internet sends only the words you typed, or the titles your agent suggested, to iTunes and [ReccoBeats](https://reccobeats.com). Previews are played from iTunes and never saved.

## Limits

- You need songs that are alike. Out of 8 random songs, often only a few pairs fit. Add 20 to 30 songs of one style with a similar tempo.
- Matching tempo and chords do not always sound good, and an agent cannot hear the songs either. Trust your ears.
- The speed of songs on the internet is not known for all of them.
- Works best with songs that have a clear beat and a clear chorus. Quiet acoustic songs often give weak results.
- "Best part" is a guess based on the chorus, energy and repetition.
- If the app says a switch may cut a line, choose another place.
- Use songs you have the right to use. Streaming downloads from Spotify or Apple Music are locked and cannot be opened.

## Development

```bash
uv sync --group dev
uv run python app.py --setup   # downloads the models once
uv run python app.py
uv run python -m pytest
```

`engine.py` does the analysis, suggestions and audio. `app.py` is the local server, `agent.py` talks to your AI agent and `discover.py` searches the internet. The page is in `web/`.

## License

The code is under [GPL-3.0](LICENSE), because it builds on [Pedalboard](https://github.com/spotify/pedalboard).

The model weights are not part of this repository and have their own terms. The author of Demucs says its weights are [for scientific purposes only](https://github.com/facebookresearch/demucs/issues/327), so check that before any commercial use.
