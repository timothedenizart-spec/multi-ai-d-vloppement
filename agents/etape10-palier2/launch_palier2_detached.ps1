param()
$Root = $PSScriptRoot
$Work = Join-Path $Root "work"
$Logs = Join-Path $Work "logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$PidFile = Join-Path $Logs "supervisor.pid"
if (Test-Path $PidFile) {
  $oldPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
  if ($oldPid -match '^\d+$' -and (Get-Process -Id ([int]$oldPid) -ErrorAction SilentlyContinue)) {
    Write-Output "superviseur deja en cours pid=$oldPid"
    exit 0
  }
}
$py = (Get-Command python).Source
$out = Join-Path $Logs "supervisor.out.log"
$err = Join-Path $Logs "supervisor.err.log"
$argsList = @("-u", (Join-Path $Root "supervise_palier2.py"))
$p = Start-Process -FilePath $py -ArgumentList $argsList -WorkingDirectory $Root `
  -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden -PassThru
$p.Id | Out-File -FilePath $PidFile -Encoding ascii
Write-Output "superviseur lance pid=$($p.Id) out=$out err=$err"
