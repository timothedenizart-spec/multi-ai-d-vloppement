$procs = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -or $_.Name -eq 'python3.exe' }
if ($null -eq $procs) {
  Write-Output 'NO_PYTHON'
} else {
  foreach ($p in $procs) {
    Write-Output ("PID={0} CMD={1}" -f $p.ProcessId, $p.CommandLine)
  }
}
