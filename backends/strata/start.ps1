#!/usr/bin/env pwsh
$ErrorActionPreference = "Stop"

# Launcher isolato Windows per Strata (https://github.com/Niko1221/Strata)
$HostAddr = if ($env:BACKEND_HOST) { $env:BACKEND_HOST } else { "127.0.0.1" }
$Port = if ($env:BACKEND_PORT) { $env:BACKEND_PORT } else { "8081" }

if ($env:STRATA_SERVER_PY) {
    $PyBin = if ($env:STRATA_PYTHON) { $env:STRATA_PYTHON } else { "python" }
    if (-not (Test-Path $env:STRATA_SERVER_PY)) {
        Write-Error "ERRORE [strata]: STRATA_SERVER_PY non trovato: $($env:STRATA_SERVER_PY)"
        exit 1
    }
    if (-not $env:STRATA_CONFIG -or -not (Test-Path $env:STRATA_CONFIG)) {
        Write-Error "ERRORE [strata]: in modalita sorgente imposta STRATA_CONFIG=C:\percorso\strata-model.json"
        exit 1
    }
    $ArgsList = @($env:STRATA_SERVER_PY, "--engine", "strata", "--config", $env:STRATA_CONFIG, "--host", $HostAddr, "--port", $Port)
    if ($env:LLAMA_API_KEY) {
        $env:STRATA_API_KEY = $env:LLAMA_API_KEY
    } else {
        $ArgsList += "--no-api-key"
    }
    & $PyBin @ArgsList
    exit $LASTEXITCODE
}

$Bin = if ($env:STRATA_BIN) { $env:STRATA_BIN } else { "strata" }
if (-not (Test-Path $Bin) -and -not (Get-Command $Bin -ErrorAction SilentlyContinue)) {
    Write-Error "ERRORE [strata]: binario non trovato ('$Bin'). Installa Strata CLI oppure imposta STRATA_BIN / STRATA_SERVER_PY."
    exit 1
}

$ArgsList = @("launch", "--access", "local", "--port", $Port, "--no-tui", "--yes")
if ($env:STRATA_PRESET) {
    $ArgsList += @("--preset", $env:STRATA_PRESET)
} elseif ($env:STRATA_MODEL) {
    if (-not (Test-Path $env:STRATA_MODEL)) {
        Write-Error "ERRORE [strata]: STRATA_MODEL non trovato: $($env:STRATA_MODEL)"
        exit 1
    }
    $Ctx = if ($env:STRATA_CONTEXT) { $env:STRATA_CONTEXT } else { "32k" }
    $Kv = if ($env:STRATA_KV) { $env:STRATA_KV } else { "int8" }
    $Vis = if ($env:STRATA_VISION) { $env:STRATA_VISION } else { "off" }
    $Par = if ($env:STRATA_PARALLEL) { $env:STRATA_PARALLEL } else { "1" }
    $ArgsList += @("--model-path", $env:STRATA_MODEL, "--context", $Ctx, "--kv", $Kv, "--vision", $Vis, "--parallel", $Par)
} else {
    Write-Error "ERRORE [strata]: imposta STRATA_MODEL, STRATA_PRESET oppure STRATA_SERVER_PY+STRATA_CONFIG."
    exit 1
}

if ($env:LLAMA_API_KEY) {
    $env:STRATA_API_KEY = $env:LLAMA_API_KEY
    $ArgsList += @("--api-key-env", "STRATA_API_KEY")
} else {
    $ArgsList += "--no-api-key"
}

if ($env:STRATA_EXTRA_ARGS) {
    $ParseErrors = $null
    $Tokens = [System.Management.Automation.PSParser]::Tokenize($env:STRATA_EXTRA_ARGS, [ref]$ParseErrors)
    if ($ParseErrors.Count -eq 0) {
        $ArgsList += ($Tokens | ForEach-Object { $_.Content })
    } else {
        $ArgsList += ($env:STRATA_EXTRA_ARGS -split "\s+" | Where-Object { $_ })
    }
}

& $Bin @ArgsList
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$HealthUrl = "http://$($HostAddr):$($Port)/health"
try {
    while ($true) {
        Start-Sleep -Seconds 2
        try {
            $resp = Invoke-WebRequest -Uri $HealthUrl -TimeoutSec 2 -UseBasicParsing
            if ($resp.StatusCode -ne 200) {
                exit 1
            }
        } catch {
            exit 1
        }
    }
} finally {
    try { & $Bin launch --stop | Out-Null } catch { }
}
