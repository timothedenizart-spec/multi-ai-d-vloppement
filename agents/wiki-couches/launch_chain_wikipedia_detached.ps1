param()
$Root = $PSScriptRoot
$Workspace = Split-Path (Split-Path (Split-Path $Root -Parent) -Parent) -Parent
$Logs = Join-Path $Workspace "pulse-essaim-axone-couche\work\logs\chain_wikipedia"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$PidFile = Join-Path $Logs "chain.pid"
if (Test-Path $PidFile) {
  $oldPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
  if ($oldPid -match '^\d+$' -and (Get-Process -Id ([int]$oldPid) -ErrorAction SilentlyContinue)) {
    Write-Output "chaine Wikipedia deja en attente pid=$oldPid"
    exit 0
  }
}
$py = (Get-Command python).Source
$out = Join-Path $Logs "chain.out.log"
$err = Join-Path $Logs "chain.err.log"
$argsList = @("-u", (Join-Path $Root "chain_wikipedia.py"))
$p = Start-Process -FilePath $py -ArgumentList $argsList -WorkingDirectory $Root `
  -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden -PassThru
$p.Id | Out-File -FilePath $PidFile -Encoding ascii
Write-Output "chaine Wikipedia lancee pid=$($p.Id) out=$out err=$err"
