# One-time setup on Windows 10/11:  powershell -ExecutionPolicy Bypass -File setup.ps1 [-Tenant school]
# Installs the Python env, Ollama and the models, downloads the books and builds the index.
# Re-running is safe; finished steps are skipped. Needs Python 3.10+ (python.org) and winget.
param([string]$Tenant = "school")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$DatasetRepo = if ($env:DATASET_REPO) { $env:DATASET_REPO } else { "IWontHug/ncert-textbooks" }
$Model = if ($env:MODEL) { $env:MODEL } else { "gemma4:12b" }
$py = ".venv\Scripts\python.exe"

Write-Host "== Python env"
if (-not (Test-Path $py)) { py -3 -m venv .venv }
& $py -m pip install -q -r requirements.txt

Write-Host "== Ollama"
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [Environment]::GetEnvironmentVariable("Path", "User")
}
try { Invoke-RestMethod -TimeoutSec 2 http://localhost:11434/api/version | Out-Null }
catch { Start-Process ollama -ArgumentList serve -WindowStyle Hidden; Start-Sleep 3 }
ollama pull $Model

Write-Host "== Embedding model"
& $py -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', model_kwargs={'use_safetensors': False})"

Write-Host "== Books"
if (-not (Get-ChildItem Dataset -Recurse -Filter *.pdf -ErrorAction SilentlyContinue | Select-Object -First 1)) {
    & .venv\Scripts\hf.exe download $DatasetRepo --repo-type dataset --local-dir Dataset
    if ($LASTEXITCODE) {
        Write-Host "HF download failed (private repo? run: .venv\Scripts\hf.exe auth login). Using ncert.nic.in"
    }
}
# fills in every book the HF copy lacks; skips books already present
& $py scripts\fetch_ncert.py Dataset
if ($LASTEXITCODE) { Write-Host "Some books failed to download; re-run setup later" }

Write-Host "== Index (slow on CPU: allow an hour or more)"
.\rag.ps1 init --tenant $Tenant
.\rag.ps1 import-ncert --tenant $Tenant Dataset --copy   # symlinks need admin on Windows
.\rag.ps1 ingest --tenant $Tenant
Write-Host "Done. Try: .\rag.ps1 ask --tenant $Tenant --class 10 --subject science `"What is the function of the stomata?`""
