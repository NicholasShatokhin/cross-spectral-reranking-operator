param([ValidateSet('smoke','paper')][string]$Preset='smoke')
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Exe = Join-Path $Root 'doa_estimator.exe'
$Src = Join-Path $Root 'src\doa_estimator.cpp'
$Results = Join-Path $Root 'results\cnn_reverberation_companion\reproduced'
if ($Preset -eq 'paper') { $Train=3000; $Val=2000; $Test=4000; $Epochs=15; $Repeats=10; $Channels=16 }
else { $Train=24; $Val=16; $Test=24; $Epochs=1; $Repeats=1; $Channels=4 }
if (!(Test-Path $Exe) -or ((Get-Item $Src).LastWriteTime -gt (Get-Item $Exe -ErrorAction SilentlyContinue).LastWriteTime)) {
    & g++ -O2 -std=c++17 -o $Exe $Src
    if ($LASTEXITCODE -ne 0) { throw 'C++ build failed' }
}
if (Test-Path $Results) { Remove-Item -Recurse -Force $Results }
New-Item -ItemType Directory -Force (Join-Path $Results 'diagnostics') | Out-Null
$Thresholds='0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70'
$Specs=@(
    @{Tag='anechoic'; Rt=0.0; Order=0},
    @{Tag='rt60_0.30'; Rt=0.30; Order=5},
    @{Tag='rt60_0.45'; Rt=0.45; Order=7},
    @{Tag='rt60_0.60'; Rt=0.60; Order=10}
)
foreach ($Spec in $Specs) {
    $Rir=@()
    if ($Spec.Rt -gt 0) {
        $Diag=Join-Path $Results ("diagnostics\{0}.csv" -f $Spec.Tag)
        & $Exe --rir_diagnostic_csv $Diag --use_rir --rir_rt60 $Spec.Rt --rir_order $Spec.Order --rir_az_bins 720 --src_dist 2.0 --room_lx 6 --room_ly 5 --room_lz 3 | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "RIR diagnostic failed for $($Spec.Tag)" }
        $Rir=@('--use_rir','--rir_rt60',"$($Spec.Rt)",'--rir_order',"$($Spec.Order)",'--rir_az_bins','720')
    }
    foreach ($Variant in @('plain','geometry')) {
        $Out=Join-Path $Results ("{0}\{1}" -f $Spec.Tag,$Variant)
        New-Item -ItemType Directory -Force $Out | Out-Null
        $Extra=@(); if ($Variant -eq 'geometry') { $Extra=@('--cnn_phys','--w_phys','0.15') }
        Push-Location $Out
        try {
            $Args=@('--article_cnn_fair') + $Rir + $Extra + @(
                '--src_dist','2.0','--room_lx','6','--room_ly','5','--room_lz','3',
                '--signal_mode','tonal','--train',"$Train",'--val',"$Val",'--test',"$Test",
                '--epochs',"$Epochs",'--repeats',"$Repeats",'--nsrc_exact','3','--snr','10','--seed','12345',
                '--cnn_grid','180','--cnn_channels',"$Channels",'--cnn_sigma','3','--min_sep_deg','10',
                '--threshold_list',$Thresholds,'--fair_prefix','result')
            & $Exe @Args 1>run_stdout.txt 2>run_stderr.txt
            if ($LASTEXITCODE -ne 0) { throw "Experiment failed: $($Spec.Tag)/$Variant" }
        } finally { Pop-Location }
    }
}
python (Join-Path $Root 'scripts\summarize_cnn_reverberation_sweep.py') $Results --expected-repeats $Repeats
if ($LASTEXITCODE -ne 0) { throw 'CNN reverberation summarization failed' }
Write-Host "CNN reverberation companion sweep complete: $Results"
