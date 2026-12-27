#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# The first python3 on PATH may lack PyYAML (Homebrew's does), so take one that has it.
PYTHON_BIN=""
for candidate in "${ROOT_DIR}/venv/bin/python" "$(command -v python3 || true)" /usr/bin/python3; do
  if [[ -x "$candidate" ]] && "$candidate" -c "import yaml" 2>/dev/null; then
    PYTHON_BIN="$candidate"
    break
  fi
done
if [[ -z "$PYTHON_BIN" ]]; then
  echo "quota-sync: no python3 with PyYAML found" >&2
  exit 1
fi

cd "$ROOT_DIR"
exec "$PYTHON_BIN" -m src.cli quota-sync "$@"
