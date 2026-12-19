#!/usr/bin/env pwsh
$ErrorActionPreference = "Stop"

# Launcher isolato Windows per llama.cpp (llama-server)
$Bin = if ($env:LLAMA_SERVER_BIN) { $env:LLAMA_SERVER_BIN } else { "llama-server" }
$HostAddr = if ($env:BACKEND_HOST) { $env:BACKEND_HOST } else { "127.0.0.1" }
$Port = if ($env:BACKEND_PORT) { $env:BACKEND_PORT } else { "8081" }
$Ctx = if ($env:LLAMA_CTX_SIZE) { $env:LLAMA_CTX_SIZE } else { "32768" }
$ModelPath = $env:LLAMA_MODEL_PATH

if (-not (Test-Path $Bin) -and -not (Get-Command $Bin -ErrorAction SilentlyContinue)) {
    Write-Error "ERRORE [llamacpp]: binario non trovato ('$Bin'). Imposta LLAMA_SERVER_BIN o aggiungi llama-server al PATH."
    exit 1
}

if (-not $ModelPath -and (Test-Path "models\gguf")) {
    $Found = Get-ChildItem -Path "models\gguf" -Filter "*.gguf" -File -Recurse -ErrorAction SilentlyContinue | Sort-Object FullName | Select-Object -First 1
    if ($Found) {
        $ModelPath = $Found.FullName
    }
}

if (-not $ModelPath -or -not (Test-Path $ModelPath)) {
    Write-Error "ERRORE [llamacpp]: file GGUF non trovato. Imposta LLAMA_MODEL_PATH o esegui: python scripts\setup_model.py"
    exit 1
}

$ArgsList = @(
    "-m", $ModelPath,
    "--host", $HostAddr,
    "--port", $Port,
    "-c", $Ctx,
    "-np", "1",
    "-fa", "on",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "--no-mmproj",
    "--load-mode", "mmap",
    "--lazy-mode", "on",
    "-ot", "per_layer_token_embd=CPU",
    "--fit", "on",
    "--fit-target", "1536",
    "--fit-ctx", $Ctx,
    "--spec-type", "none",
    "--jinja",
    "--reasoning-budget-message", "OK, I have enough to answer now."
)

if ($env:BACKEND_API_KEY_FILE -and (Test-Path $env:BACKEND_API_KEY_FILE)) {
    $ArgsList += @("--api-key-file", $env:BACKEND_API_KEY_FILE)
}

if ($env:LLAMA_EXTRA_ARGS) {
    $ParseErrors = $null
    $Tokens = [System.Management.Automation.PSParser]::Tokenize($env:LLAMA_EXTRA_ARGS, [ref]$ParseErrors)
    if ($ParseErrors.Count -eq 0) {
        $ArgsList += ($Tokens | ForEach-Object { $_.Content })
    } else {
        $ArgsList += ($env:LLAMA_EXTRA_ARGS -split "\s+" | Where-Object { $_ })
    }
}

& $Bin @ArgsList
exit $LASTEXITCODE
