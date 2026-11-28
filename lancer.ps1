# Lance l'application Kongo MT puis ouvre le navigateur (http://localhost:8000)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Installation (une seule fois)..."
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -q -r requirements.txt
}
if (-not (Test-Path "model\tts\mms-tts-tap\config.json")) { .\.venv\Scripts\python.exe telecharger_voix.py }
Start-Job -ScriptBlock { Start-Sleep -Seconds 6; Start-Process "http://localhost:8000" } | Out-Null
.\.venv\Scripts\python.exe server.py
