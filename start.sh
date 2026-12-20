#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
if [ ! -f .venv/.studio-ready ]; then
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/.studio-ready
fi
exec .venv/bin/python app.py
