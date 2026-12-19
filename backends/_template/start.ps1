#!/usr/bin/env pwsh
$ErrorActionPreference = "Stop"

# Launcher isolato Windows per __DISPLAY_NAME__ (__ENGINE_NAME__)
$Bin = if ($env:__ENV_PREFIX___BIN) { $env:__ENV_PREFIX___BIN } else { "__BINARY_NAME__" }
$HostAddr = if ($env:BACKEND_HOST) { $env:BACKEND_HOST } else { "127.0.0.1" }
$Port = if ($env:BACKEND_PORT) { $env:BACKEND_PORT } else { "8081" }
$ModelPath = $env:__ENV_PREFIX___MODEL

if (-not (Test-Path $Bin) -and -not (Get-Command $Bin -ErrorAction SilentlyContinue)) {
    Write-Error "ERRORE [__ENGINE_NAME__]: binario non trovato ('$Bin'). Imposta __ENV_PREFIX___BIN o aggiungilo al PATH."
    exit 1
}

if (-not $ModelPath) {
    Write-Error "ERRORE [__ENGINE_NAME__]: imposta __ENV_PREFIX___MODEL prima di avviare il backend."
    exit 1
}

$ArgsList = @("--host", $HostAddr, "--port", $Port, "--model", $ModelPath)
if ($env:__ENV_PREFIX___EXTRA_ARGS) {
    $ParseErrors = $null
    $Tokens = [System.Management.Automation.PSParser]::Tokenize($env:__ENV_PREFIX___EXTRA_ARGS, [ref]$ParseErrors)
    if ($ParseErrors.Count -eq 0) {
        $ArgsList += ($Tokens | ForEach-Object { $_.Content })
    } else {
        $ArgsList += ($env:__ENV_PREFIX___EXTRA_ARGS -split "\s+" | Where-Object { $_ })
    }
}

& $Bin @ArgsList
exit $LASTEXITCODE
