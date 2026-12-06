#!/bin/sh
# Start ThemDau at http://localhost:8001 (macOS, Linux). Needs uv: https://docs.astral.sh/uv/
set -eu
cd "$(dirname "$0")"
exec uv run uvicorn --factory themdau.api:create_app --host 127.0.0.1 --port 8001
