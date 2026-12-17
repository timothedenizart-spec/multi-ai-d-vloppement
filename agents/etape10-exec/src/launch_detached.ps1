param(
  [string]$ArgLine = "src/run_palier101.py --phases socle --seeds 0,1,2 --max-procs 3",
  [string]$OutLog = "work/logs/runner.out.log",
  [string]$ErrLog = "work/logs/runner.err.log"
)
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$py = (Get-Command python).Source
$out = Join-Path $Root $OutLog
$err = Join-Path $Root $ErrLog
$argsList = @("-u") + ($ArgLine -split " ")
$p = Start-Process -FilePath $py -ArgumentList $argsList -WorkingDirectory $Root `
  -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden -PassThru
$p.Id | Out-File -FilePath (Join-Path $Root "work/logs/runner.pid") -Encoding ascii
Write-Output "started pid=$($p.Id) out=$out"
