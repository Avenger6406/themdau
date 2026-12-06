# Start ThemDau at http://localhost:8001 (Windows PowerShell). Needs uv: https://docs.astral.sh/uv/
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
uv run uvicorn --factory themdau.api:create_app --host 127.0.0.1 --port 8001
