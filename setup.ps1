# One-time setup on Windows 10/11:  powershell -ExecutionPolicy Bypass -File setup.ps1 [-Tenant school] [-Prepared]
# Installs the Python env, Ollama and the models, downloads the books and builds the index.
# Re-running is safe; finished steps are skipped. Needs Python 3.10+ (python.org) and winget.
param([string]$Tenant = "school", [switch]$Prepared)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Model = if ($env:MODEL) { $env:MODEL } else { "gemma4:12b" }
$py = ".venv\Scripts\python.exe"

Write-Host "== Python env"
if (-not (Test-Path $py)) {
    py -3 -m venv .venv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $py -m pip install -q -r requirements.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== Ollama"
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [Environment]::GetEnvironmentVariable("Path", "User")
}
try { Invoke-RestMethod -TimeoutSec 2 http://localhost:11434/api/version | Out-Null }
catch { Start-Process ollama -ArgumentList serve -WindowStyle Hidden; Start-Sleep 3 }
ollama pull $Model
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== Embedding model"
& $py -c "import os; os.environ['DISABLE_SAFETENSORS_CONVERSION'] = '1'; from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', model_kwargs={'use_safetensors': False})"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($Prepared) {
    Write-Host "== Prepared textbooks and index"
    .\rag.ps1 setup-ready --tenant $Tenant
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    Write-Host "== Books"
    .\rag.ps1 setup-books --tenant $Tenant
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "== Index (slow on CPU: allow an hour or more)"
    .\rag.ps1 check --tenant $Tenant
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    .\rag.ps1 ingest --tenant $Tenant
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Done. Start the teacher page: .\rag.ps1 serve --tenant $Tenant"
