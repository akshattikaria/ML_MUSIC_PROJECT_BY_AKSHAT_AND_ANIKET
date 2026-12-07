#!/usr/bin/env bash
# MusicMap setup for macOS / Linux. Needs Python 3.12 or 3.13.
set -euo pipefail
cd "$(dirname "$0")"
PY=""
for candidate in python3.12 python3.13; do
  if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3.12 or 3.13 not found. Install Python 3.12 and run this script again." >&2
  exit 1
fi
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/musicmap predict --track-id 704
echo "Setup complete. Start the app with:  .venv/bin/musicmap app"
