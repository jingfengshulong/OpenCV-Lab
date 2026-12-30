#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
if [ ! -f .venv/lab-ready-v1 ]; then
    .venv/bin/python -m pip install -r requirements.txt
    touch .venv/lab-ready-v1
fi
echo 'OpenCV Lab  http://127.0.0.1:8765/  (Ctrl+C to stop)'
exec .venv/bin/python app.py
