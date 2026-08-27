param([ValidateSet("smoke","pilot","paper")][string]$Preset="smoke")
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Exe = Join-Path $Root "doa_estimator.exe"
$Src = Join-Path $Root "src\doa_estimator.cpp"
$Results = Join-Path $Root "results\final_anechoic_snr_sweep"

switch ($Preset) {
  "smoke" { $Train=24; $Val=16; $Test=24; $Epochs=1; $Repeats=1; $Channels=4; $Snrs=@(-5,10) }
  "pilot" { $Train=600; $Val=400; $Test=800; $Epochs=10; $Repeats=3; $Channels=16; $Snrs=@(-10,-5,0,5,10,20) }
  "paper" { $Train=3000; $Val=2000; $Test=4000; $Epochs=15; $Repeats=10; $Channels=16; $Snrs=@(-10,-5,0,5,10,20,30) }
}

if ((-not (Test-Path $Exe)) -or ((Get-Item $Src).LastWriteTime -gt (Get-Item $Exe).LastWriteTime)) {
  & g++ -O2 -std=c++17 -o $Exe $Src
  if ($LASTEXITCODE -ne 0) { throw "Compilation failed" }
}
if (Test-Path $Results) { Remove-Item -Recurse -Force $Results }
New-Item -ItemType Directory -Force $Results | Out-Null

$Thresholds = "0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70"
$Manifest = Join-Path $Results "protocol_manifest.csv"
"preset,train,val,test,epochs,repeats,cnn_grid,cnn_channels,signal_mode,nsrc_exact,snr_values" | Set-Content -Encoding UTF8 $Manifest
('"{0}",{1},{2},{3},{4},{5},180,{6},harmonic,3,"{7}"' -f $Preset,$Train,$Val,$Test,$Epochs,$Repeats,$Channels,($Snrs -join " ")) | Add-Content -Encoding UTF8 $Manifest

foreach ($Snr in $Snrs) {
  $Out = Join-Path $Results ("snr_{0}\direct" -f $Snr)
  New-Item -ItemType Directory -Force $Out | Out-Null
  Write-Host "=== Final anechoic SNR=$Snr dB ==="
  Push-Location $Out
  try {
    & $Exe --article_cnn_fair `
      --train $Train --val $Val --test $Test `
      --epochs $Epochs --repeats $Repeats `
      --nsrc_exact 3 --snr $Snr --seed 12345 `
      --cnn_grid 180 --cnn_channels $Channels --cnn_sigma 3 `
      --min_sep_deg 10 --threshold_list $Thresholds `
      --signal_mode harmonic `
      --cs_rerank --cs_bins 24 --cs_candidates 8 --cs_ridge 1e-5 `
      --fair_prefix result 1>run_stdout.txt 2>run_stderr.txt
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed for SNR=$Snr" }
  }
  finally { Pop-Location }
}

& python (Join-Path $Root "scripts\summarize_final_operator_sweep.py") $Results --kind snr --expected-repeats $Repeats
if ($LASTEXITCODE -ne 0) { throw "Final SNR summary failed" }
Write-Host "Final anechoic SNR sweep complete: $Results"
