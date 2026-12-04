#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Create the Python virtual environment for the structured-mel prototype.

.DESCRIPTION
    DiffSinger requires Python >= 3.10 and PyTorch >= 2.4. This machine has a
    CPU-only PyTorch build, so the script reuses the already installed torch /
    numpy / librosa from a base Python installation (``--BasePython``) and creates
    a venv with ``--system-site-packages`` that only adds the missing packages.

    Note: DiffSinger's DSUtilities patch Lightning internals, so Lightning must be
    pinned to 2.3.x (2.4+ removed the patched private API).

.PARAMETER BasePython
    Path to a Python 3.10+ executable that already has torch installed.

.PARAMETER VenvPath
    Target venv directory (default: <repo>/.venv).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/setup_env.ps1 `
        -BasePython "D:\ec\AAAAAutau\diff\anaconda\python.exe"
#>
param(
    [string]$BasePython = '',
    [string]$VenvPath = ''
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $VenvPath) { $VenvPath = Join-Path $root '.venv' }

if (-not $BasePython) {
    $candidates = @(
        'D:\ec\AAAAAutau\diff\anaconda\python.exe',
        'D:\ec\python\python.exe'
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { $BasePython = $c; break }
    }
}
if (-not $BasePython -or -not (Test-Path $BasePython)) {
    throw 'No base Python with torch found. Pass -BasePython explicitly.'
}

Write-Host "| base python: $BasePython"
if (-not (Test-Path $VenvPath)) {
    & $BasePython -m venv --system-site-packages $VenvPath
}
$vpy = Join-Path $VenvPath 'Scripts\python.exe'
Write-Host "| venv python: $vpy"

& $vpy -m pip install --disable-pip-version-check -q --upgrade pip
& $vpy -m pip install --disable-pip-version-check -q -r (Join-Path $root 'requirements.txt')

# torchaudio is needed by the RMVPE pitch extractor import chain
& $vpy -m pip install --disable-pip-version-check -q torchaudio
# Lightning must be 2.3.x for DiffSinger's DSUtilities patch
& $vpy -m pip install --disable-pip-version-check -q "lightning==2.3.3" "torchmetrics<1.5"
# test tooling
& $vpy -m pip install --disable-pip-version-check -q pytest

Write-Host '| done. verify with:'
Write-Host "|   $vpy -m pytest tests -q"
