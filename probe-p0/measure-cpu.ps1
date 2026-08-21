param([string]$Args_ = "a --still", [int]$Seconds = 60, [string]$Label = "")
$cores = (Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors
Get-Process probe-p0 -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Milliseconds 500
$p = Start-Process -FilePath ".\target\debug\probe-p0.exe" -ArgumentList $Args_ -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 4   # let startup settle out of the sample
$p.Refresh(); $t0 = $p.TotalProcessorTime; $w0 = Get-Date
Start-Sleep -Seconds $Seconds
$p.Refresh(); $t1 = $p.TotalProcessorTime; $w1 = Get-Date
$cpuSec = ($t1 - $t0).TotalSeconds
$wall  = ($w1 - $w0).TotalSeconds
$ofOne = 100 * $cpuSec / $wall
$ofAll = $ofOne / $cores
$ws    = [math]::Round($p.WorkingSet64 / 1MB, 1)
$priv  = [math]::Round($p.PrivateMemorySize64 / 1MB, 1)
"{0,-28} cpu={1,6:N3}% of 1 core  {2,6:N3}% of {3} cores   WS={4}MB Private={5}MB" -f $Label, $ofOne, $ofAll, $cores, $ws, $priv
Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
