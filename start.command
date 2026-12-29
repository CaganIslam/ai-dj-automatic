#!/bin/bash
# Double-click to start AI DJ Automatic.
cd "$(dirname "$(readlink "$0" || echo "$0")")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "Not installed yet. Run this first:"
  echo "curl -fsSL https://raw.githubusercontent.com/CaganIslam/ai-dj-automatic/main/install.sh | bash"
  exit 1
fi
exec .venv/bin/python app.py "$@"
