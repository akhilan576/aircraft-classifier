$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$training = Get-Process -Id 24088 -ErrorAction SilentlyContinue
if ($training) { $training.WaitForExit() }
$modelDir = Join-Path $PSScriptRoot 'residual-models'
if (!(Test-Path (Join-Path $modelDir 'training.json'))) { throw 'Training did not finish exporting the residual candidate.' }
$env:AIRCRAFT_MODEL_DIR = $modelDir
$python = (Get-Command python).Source
$port = 5003
if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) { throw "Evaluation port $port is already in use." }
$server = Start-Process $python -ArgumentList "-m flask --app app run --host 127.0.0.1 --port $port" -WindowStyle Hidden -PassThru
try {
    $url = "http://127.0.0.1:$port/"
    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        if ($server.HasExited) { throw 'Candidate site exited before diagnostics.' }
        try { $ready = (Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 1).StatusCode -eq 200 } catch {}
        if ($ready) { break }
        Start-Sleep -Seconds 1
    }
    if (!$ready) { throw 'Candidate site did not respond.' }
    & $python -u evaluate_candidate.py $url --split validation
    if ($LASTEXITCODE -ne 0) { Write-Output "Validation gate did not pass. Held-out test reserved."; exit 1 }
    & $python -u evaluate_candidate.py $url --split test
    exit $LASTEXITCODE
} finally {
    if (!$server.HasExited) { Stop-Process -Id $server.Id }
}

