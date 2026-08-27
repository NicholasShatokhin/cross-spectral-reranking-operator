param([ValidateSet("smoke","pilot","paper")][string]$Preset="smoke")
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
& (Join-Path $Root "scripts\run_final_anechoic_snr_sweep.ps1") -Preset $Preset
if ($LASTEXITCODE -ne 0) { throw "Anechoic SNR sweep failed" }
& (Join-Path $Root "scripts\run_final_rt60_boundary_sweep.ps1") -Preset $Preset
if ($LASTEXITCODE -ne 0) { throw "T30 boundary sweep failed" }
Write-Host "Both final operator experiments completed."
