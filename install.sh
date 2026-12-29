#!/bin/bash
# Installs or updates AI DJ Automatic in ~/AI-DJ-Automatic. Apple silicon Macs only.
# Your songs (the data folder) are kept when you run it again.
set -euo pipefail

main() {
  local dir="${AIDJ_DIR:-$HOME/AI-DJ-Automatic}"
  local source="${AIDJ_SOURCE:-https://github.com/CaganIslam/ai-dj-automatic/archive/refs/heads/main.tar.gz}"

  if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" != 1 ]; then
    echo "This app needs a Mac with an Apple M chip."; exit 1
  fi
  if [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 14 ]; then
    echo "This app needs macOS 14 or newer."; exit 1
  fi

  echo "1/4 Downloading the app into $dir"
  mkdir -p "$dir/.tools"
  curl -fsSL "$source" | tar -xz --strip-components 1 -C "$dir"
  cd "$dir"

  echo "2/4 Downloading Python and the audio libraries (about 1 GB on disk)"
  if [ ! -x .tools/uv ]; then
    curl -fsSL https://astral.sh/uv/0.10.7/install.sh | UV_UNMANAGED_INSTALL="$dir/.tools" sh >/dev/null 2>&1
  fi
  export UV_PYTHON_INSTALL_DIR="$dir/.tools/python" UV_CACHE_DIR="$dir/.tools/cache"
  .tools/uv sync --frozen --managed-python --quiet
  rm -rf "$dir/.tools/cache"

  echo "3/4 Downloading the music models (about 200 MB)"
  .venv/bin/python app.py --setup

  echo "4/4 Adding a shortcut to the Desktop"
  chmod +x start.command
  if [ -d "$HOME/Desktop" ]; then ln -sf "$dir/start.command" "$HOME/Desktop/AI DJ Automatic.command"; fi

  echo
  echo "Done. Double-click \"AI DJ Automatic\" on your Desktop to start."
}

main "$@"
