#!/usr/bin/env pwsh
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (Test-Path $VenvPy) {
    $PyCmd = @($VenvPy)
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PyCmd = @("python")
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $PyCmd = @("py", "-3")
} else {
    Write-Error "Python non trovato (.venv o PATH)."
    exit 1
}

$Sub = if ($args.Length -gt 0) { $args[0] } else { "" }
$Rest = if ($args.Length -gt 1) { $args[1..($args.Length - 1)] } else { @() }

switch ($Sub) {
    ""      { $Script = Join-Path $RepoRoot "scripts\control.py";     $PassArgs = @() }
    "menu"  { $Script = Join-Path $RepoRoot "scripts\control.py";     $PassArgs = $Rest }
    "ui"    { $Script = Join-Path $RepoRoot "scripts\control.py";     $PassArgs = @("--mode", "web") + $Rest }
    "web"   { $Script = Join-Path $RepoRoot "scripts\control.py";     $PassArgs = @("--mode", "web") + $Rest }
    "setup" { $Script = Join-Path $RepoRoot "scripts\setup_model.py"; $PassArgs = $Rest }
    "focus" { $Script = Join-Path $RepoRoot "scripts\ai_focus.py";   $PassArgs = $Rest }
    default { $Script = Join-Path $RepoRoot "scripts\engine.py";      $PassArgs = $args }
}

if ($PyCmd.Length -gt 1) {
    & $PyCmd[0] $PyCmd[1..($PyCmd.Length - 1)] $Script @PassArgs
} else {
    & $PyCmd[0] $Script @PassArgs
}
exit $LASTEXITCODE
