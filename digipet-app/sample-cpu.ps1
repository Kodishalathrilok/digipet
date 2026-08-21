# Short CPU sample of the whole digipet process tree, for A/B comparisons.
param([int]$Seconds = 60, [string]$Label = "")
$cores = (Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors
$app = Get-Process digipet-app -ErrorAction SilentlyContinue
if (-not $app) { Write-Error "not running"; exit 1 }
$all = Get-CimInstance Win32_Process -Filter "Name='msedgewebview2.exe'"
$ids = @($app.Id)
for ($i=0; $i -lt 3; $i++) {
  $ids = (($ids + ($all | Where-Object { $ids -contains $_.ParentProcessId } | ForEach-Object { $_.ProcessId })) | Select-Object -Unique)
}
function T { $s=0.0; foreach ($i in $ids) { $p=Get-Process -Id $i -ErrorAction SilentlyContinue; if ($p) { $s += $p.TotalProcessorTime.TotalSeconds } }; $s }
function M { $s=0.0; foreach ($i in $ids) { $p=Get-Process -Id $i -ErrorAction SilentlyContinue; if ($p) { $s += $p.WorkingSet64 } }; $s/1MB }
$t0=T; $w0=Get-Date
Start-Sleep -Seconds $Seconds
$t1=T; $w1=Get-Date
$cpu = 100*($t1-$t0)/(($w1-$w0).TotalSeconds)
"{0,-34} {1,7:N2}% of 1 core  {2,6:N2}% of $cores  WS {3,6:N1} MB  procs {4}" -f $Label, $cpu, ($cpu/$cores), (M), $ids.Count
