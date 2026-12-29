#!/usr/bin/env bash
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
PY="/home/antigravity/sports_lab/.venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="python3"
fi
echo "🚀 Lancement de SportsPredictor Pro..."
"$PY" "$DIR/predictor_cli.py" "$@"
"$PY" "$DIR/app.py"
