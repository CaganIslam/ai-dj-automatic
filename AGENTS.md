# Instructions for AI agents

## Installing for a user

1. Check the machine: `uname -s` must be `Darwin`, `sysctl -n hw.optional.arm64` must be `1`, and `sw_vers -productVersion` must be 14 or newer. If not, stop and tell the user. Intel Macs, Windows and Linux are not supported.
2. Check for about 3 GB of free disk space.
3. Read `install.sh`, then run it:

   ```bash
   curl -fsSL https://raw.githubusercontent.com/CaganIslam/ai-dj-automatic/main/install.sh | bash
   ```

   It installs into `~/AI-DJ-Automatic` and needs no sudo, Homebrew, git or ffmpeg. It downloads more than 1 GB, so allow several minutes and run it in the background if your shell has a time limit. It is safe to run again if it stops halfway.
4. Start it: `open ~/AI-DJ-Automatic/start.command`. The app opens at http://127.0.0.1:8799.
5. Confirm that `curl -s http://127.0.0.1:8799/api/songs` returns a JSON list. An empty list `[]` is correct before any songs are added.
6. Tell the user to drop at least two songs on the page.

## If something fails

- `Could not prepare the models`: usually a network problem. Run the installer again.
- The page does not open: check whether another program uses port 8799 with `lsof -iTCP:8799`.
- A song shows an error: the reason is printed in the Terminal window that runs the app.

## Working on the code

- `engine.py`: analysis, suggestions, rendering. Raise `VERSION` when the analysis output changes.
- `agent.py`: what the user's own AI agent is asked. Its answers are data: check them, never run them.
- `discover.py`: song search on the internet. It must not download or save music.
- `app.py`: local server. It must only listen on 127.0.0.1 and keep the host and origin checks.
- `web/`: plain HTML, CSS and JavaScript, no build step. All page texts are in `web/i18n.js`, in every language.
- Run `uv run python -m pytest` before you commit. Never commit anything from `data/`, which holds the user's songs.
