#!/usr/bin/env pwsh
$ErrorActionPreference = "Stop"

# Launcher isolato Windows per Basalt (https://github.com/jesdga95/basalt)
# Per 32K su 12 GB VRAM e possibile impostare $env:BASALT_KV = "nvfp4" (default: "int8")
$Bin = if ($env:BASALT_BIN) { $env:BASALT_BIN } else { "basalt" }
$HostAddr = if ($env:BACKEND_HOST) { $env:BACKEND_HOST } else { "127.0.0.1" }
$Port = if ($env:BACKEND_PORT) { $env:BACKEND_PORT } else { "8081" }
$KvFmt = if ($env:BASALT_KV) { $env:BASALT_KV } else { "int8" }
$PleIo = if ($env:BASALT_PLE_IO) { $env:BASALT_PLE_IO } else { "direct" }
$MaxCtx = if ($env:BASALT_MAX_CONTEXT) { $env:BASALT_MAX_CONTEXT } else { "32768" }
$VisionMode = if ($env:BASALT_VISION) { $env:BASALT_VISION } else { "off" }
$AliasName = if ($env:BASALT_ALIAS) { $env:BASALT_ALIAS } else { "qwen4-35b-a3b" }

if (-not (Test-Path $Bin) -and -not (Get-Command $Bin -ErrorAction SilentlyContinue)) {
    Write-Error "ERRORE [basalt]: binario non trovato ('$Bin'). Imposta BASALT_BIN o aggiungi basalt al PATH."
    exit 1
}

$ArgsList = @("serve", "--host", $HostAddr, "--port", $Port)

if ($env:BASALT_CONFIG) {
    if (-not (Test-Path $env:BASALT_CONFIG)) {
        Write-Error "ERRORE [basalt]: file BASALT_CONFIG non trovato: $($env:BASALT_CONFIG)"
        exit 1
    }
    $ArgsList += @("--config", $env:BASALT_CONFIG)
} else {
    if (-not $env:BASALT_MODEL) {
        Write-Error "ERRORE [basalt]: imposta BASALT_MODEL=C:\percorso\modello.basalt oppure BASALT_CONFIG=..."
        exit 1
    }
    if (-not (Test-Path $env:BASALT_MODEL)) {
        Write-Error "ERRORE [basalt]: file modello non trovato: $($env:BASALT_MODEL)"
        exit 1
    }
    $ArgsList += @(
        $env:BASALT_MODEL,
        "--alias", $AliasName,
        "--kv", $KvFmt,
        "--max-context", $MaxCtx,
        "--ple-io", $PleIo,
        "--vision", $VisionMode
    )
}

if ($env:BACKEND_API_KEY_FILE -and (Test-Path $env:BACKEND_API_KEY_FILE)) {
    $ArgsList += @("--api-key-file", $env:BACKEND_API_KEY_FILE)
}

if ($env:BASALT_EXTRA_ARGS) {
    $ParseErrors = $null
    $Tokens = [System.Management.Automation.PSParser]::Tokenize($env:BASALT_EXTRA_ARGS, [ref]$ParseErrors)
    if ($ParseErrors.Count -eq 0) {
        $ArgsList += ($Tokens | ForEach-Object { $_.Content })
    } else {
        $ArgsList += ($env:BASALT_EXTRA_ARGS -split "\s+" | Where-Object { $_ })
    }
}

& $Bin @ArgsList
exit $LASTEXITCODE
