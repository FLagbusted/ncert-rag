# .\rag.ps1 <command> ...  — Windows launcher, same as ./rag on Linux/macOS.
#   .\rag.ps1 ask --tenant school --class 11 --subject physics "What is Young's modulus?"
$env:PYTHONPATH = "$PSScriptRoot\src"
$env:TRANSFORMERS_VERBOSITY = "error"
if ($args[0] -notin @("setup-books", "setup-ready")) {
    try { Invoke-RestMethod -TimeoutSec 2 http://localhost:11434/api/version | Out-Null }
    catch { Start-Process ollama -ArgumentList serve -WindowStyle Hidden; Start-Sleep 3 }
    $env:HF_HUB_OFFLINE = "1"
}
& "$PSScriptRoot\.venv\Scripts\python.exe" -W ignore -m ncert_rag.cli @args
exit $LASTEXITCODE
