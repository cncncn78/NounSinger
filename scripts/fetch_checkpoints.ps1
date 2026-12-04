#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Download the pretrained checkpoints required by the structured-mel prototype.

.DESCRIPTION
    Downloads
      * the NSF-HiFiGAN vocoder (``pc_nsf_hifigan_44.1k_hop512_128bin_2025.02``, the
        default vocoder of DiffSinger v2.5.x), and
      * the RMVPE pitch extractor (only needed for the optional non-parselmouth
        pitch extraction; parselmouth needs no checkpoint),
    into ``checkpoints/``.

    GitHub release assets are sometimes blocked; pass ``-Mirror`` with a working
    proxy prefix when the direct download fails, e.g.
    ``-Mirror https://ghfast.top/``.

.PARAMETER Mirror
    Optional proxy prefix prepended to the GitHub URLs (default: empty = direct).

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/fetch_checkpoints.ps1 -Mirror https://ghfast.top/
#>
param(
    [string]$Mirror = '',
    [switch]$SkipRmvpe
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$ckptDir = Join-Path $root 'checkpoints'
$tmpDir = Join-Path $root '_downloads'
New-Item -ItemType Directory -Force -Path $ckptDir, $tmpDir | Out-Null

$items = @(
    @{
        name = 'vocoder'
        url  = 'https://github.com/openvpi/vocoders/releases/download/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.zip'
        file = 'pc_nsf_hifigan.zip'
    },
    @{
        name = 'rmvpe'
        url  = 'https://github.com/openvpi/DiffSinger/releases/download/v2.1.0/rmvpe.zip'
        file = 'rmvpe.zip'
    }
)

foreach ($item in $items) {
    if ($item.name -eq 'rmvpe' -and $SkipRmvpe) { continue }
    $zip = Join-Path $tmpDir $item.file
    if (-not (Test-Path $zip) -or (Get-Item $zip).Length -lt 1000000) {
        $url = if ($Mirror) { $Mirror.TrimEnd('/') + '/' + $item.url } else { $item.url }
        Write-Host "| downloading $($item.name): $url"
        & curl.exe -L --retry 3 --retry-delay 2 --connect-timeout 30 --max-time 3600 -sS -o $zip $url
    }
    Write-Host "| extracting $($item.name)"
    & (Join-Path $root '.venv\Scripts\python.exe') -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $zip $ckptDir
}

Write-Host '| checkpoints:'
Get-ChildItem $ckptDir | Select-Object Name | Format-Table -AutoSize
Write-Host '| Note: the vocoder checkpoint is licensed under the terms in its NOTICE.txt.'
