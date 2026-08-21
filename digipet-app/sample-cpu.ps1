# CPU/RAM sample of the digipet process.
#
# Deliberately measures ONLY digipet-app.exe. An earlier version of this script
# also swept msedgewebview2.exe and attributed any whose parent pid matched, a
# leftover from when the app was 7 processes. There is no webview any more, and
# Windows recycles pids -- so that sweep could silently fold an unrelated
# browser process's CPU into the result. It produced a 3.5%-6.9% spread for the
# same binary, and once reported idle as costing more than walking.

param([int]$Seconds = 60, [string]$Label = "")

$cores = (Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors
$procs = @(Get-Process digipet-app -ErrorAction SilentlyContinue)

if ($procs.Count -eq 0) { Write-Error "digipet-app is not running"; exit 1 }
if ($procs.Count -gt 1) {
    Write-Error "$($procs.Count) digipet-app instances running - kill them and retry"
    exit 1
}

$p = $procs[0]
$t0 = $p.TotalProcessorTime
$w0 = Get-Date
Start-Sleep -Seconds $Seconds
$p.Refresh()
$t1 = $p.TotalProcessorTime
$wall = ((Get-Date) - $w0).TotalSeconds

$ofOne = 100 * ($t1 - $t0).TotalSeconds / $wall
"{0,-24} {1,6:N2}% of 1 core  {2,5:N2}% of {3}  WS {4,6:N1} MB  pid {5}" -f `
    $Label, $ofOne, ($ofOne / $cores), $cores, ($p.WorkingSet64 / 1MB), $p.Id
