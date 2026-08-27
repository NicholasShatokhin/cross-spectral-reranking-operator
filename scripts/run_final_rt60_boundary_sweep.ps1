param([ValidateSet("smoke","pilot","paper")][string]$Preset="smoke")
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Exe = Join-Path $Root "doa_estimator.exe"
$Src = Join-Path $Root "src\doa_estimator.cpp"
$Results = Join-Path $Root "results\final_t30_boundary_sweep"

switch ($Preset) {
  "smoke" { $Train=24; $Val=16; $Test=24; $Epochs=1; $Repeats=1; $Channels=4; $Grid=90 }
  "pilot" { $Train=600; $Val=400; $Test=800; $Epochs=10; $Repeats=3; $Channels=16; $Grid=360 }
  "paper" { $Train=3000; $Val=2000; $Test=4000; $Epochs=15; $Repeats=10; $Channels=16; $Grid=360 }
}

if ((-not (Test-Path $Exe)) -or ((Get-Item $Src).LastWriteTime -gt (Get-Item $Exe).LastWriteTime)) {
  & g++ -O2 -std=c++17 -o $Exe $Src
  if ($LASTEXITCODE -ne 0) { throw "Compilation failed" }
}
if (Test-Path $Results) { Remove-Item -Recurse -Force $Results }
New-Item -ItemType Directory -Force (Join-Path $Results "diagnostics") | Out-Null
$Manifest = Join-Path $Results "boundary_manifest.csv"
$Thresholds = "0.30,0.40,0.50,0.60"

$Specs = @(
  [pscustomobject]@{ Tag="t30_0.000"; Target=0.000; Nominal=0.000; Order=0 },
  [pscustomobject]@{ Tag="t30_0.100"; Target=0.100; Nominal=0.150; Order=3 },
  [pscustomobject]@{ Tag="t30_0.150"; Target=0.150; Nominal=0.180; Order=5 },
  [pscustomobject]@{ Tag="t30_0.175"; Target=0.175; Nominal=0.200; Order=4 },
  [pscustomobject]@{ Tag="t30_0.200"; Target=0.200; Nominal=0.220; Order=4 },
  [pscustomobject]@{ Tag="t30_0.225"; Target=0.225; Nominal=0.240; Order=4 },
  [pscustomobject]@{ Tag="t30_0.300"; Target=0.300; Nominal=0.300; Order=5 }
)

foreach ($Spec in $Specs) {
  $Rir = @()
  if ($Spec.Target -eq 0.0) {
    & python (Join-Path $Root "scripts\check_t30_gate.py") `
      --manifest $Manifest --tag $Spec.Tag --target 0 --nominal 0 --order 0 --anechoic
    if ($LASTEXITCODE -ne 0) { throw "Anechoic manifest entry failed" }
  }
  else {
    $Diag = Join-Path $Results ("diagnostics\{0}.csv" -f $Spec.Tag)
    & $Exe --rir_diagnostic_csv $Diag `
      --use_rir --rir_rt60 $Spec.Nominal --rir_order $Spec.Order `
      --src_dist 1.2 --room_lx 6 --room_ly 5 --room_lz 3
    if ($LASTEXITCODE -ne 0) { throw "RIR diagnostic failed for $($Spec.Tag)" }
    & python (Join-Path $Root "scripts\check_t30_gate.py") `
      --manifest $Manifest --tag $Spec.Tag --target $Spec.Target `
      --nominal $Spec.Nominal --order $Spec.Order --diag $Diag --tolerance 0.08
    if ($LASTEXITCODE -ne 0) { throw "T30 gate failed for $($Spec.Tag)" }
    $Rir = @("--use_rir","--rir_rt60",[string]$Spec.Nominal,"--rir_order",[string]$Spec.Order)
  }

  $Out = Join-Path $Results ("{0}\direct" -f $Spec.Tag)
  New-Item -ItemType Directory -Force $Out | Out-Null
  Write-Host "=== Final calibrated boundary: $($Spec.Tag), nominal RT60=$($Spec.Nominal), order=$($Spec.Order) ==="
  $Common = @(
    "--article_cnn_fair",
    "--src_dist","1.2","--room_lx","6","--room_ly","5","--room_lz","3",
    "--signal_mode","harmonic",
    "--train",[string]$Train,"--val",[string]$Val,"--test",[string]$Test,
    "--epochs",[string]$Epochs,"--repeats",[string]$Repeats,
    "--nsrc_exact","3","--snr","10","--seed","12345",
    "--cnn_grid",[string]$Grid,"--cnn_channels",[string]$Channels,"--cnn_sigma","3",
    "--min_sep_deg","10","--threshold_list",$Thresholds,
    "--cs_rerank","--cs_bins","24","--cs_candidates","8","--cs_ridge","1e-5",
    "--fair_prefix","result"
  )
  Push-Location $Out
  try {
    & $Exe @Rir @Common 1>run_stdout.txt 2>run_stderr.txt
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed for $($Spec.Tag)" }
  }
  finally { Pop-Location }
}

& python (Join-Path $Root "scripts\summarize_final_operator_sweep.py") $Results --kind t30 --expected-repeats $Repeats
if ($LASTEXITCODE -ne 0) { throw "Final T30 summary failed" }
Write-Host "Final calibrated T30 boundary sweep complete: $Results"
