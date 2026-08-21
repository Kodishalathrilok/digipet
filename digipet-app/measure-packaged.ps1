# Item 5 measurement harness for the PACKAGED build.
#
# Reports idle CPU and RAM over a sampling window, counting every process in
# the app's tree -- a Tauri app is not one process. WebView2 spawns a browser
# process plus renderer/GPU/utility children, and reporting only the main
# process would understate real memory by a large factor.
#
#   .\measure-packaged.ps1 -Minutes 10

param(
    [int]$Minutes = 10,
    [int]$SampleSeconds = 30,
    [string]$Exe = ".\src-tauri\target\release\digipet-app.exe"
)

$cores = (Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors

function Get-Tree {
    # The main process plus the WebView2 host processes it owns. WebView2
    # children are parented to the app, so walk by parent id.
    $main = Get-Process -Name "digipet-app" -ErrorAction SilentlyContinue
    if (-not $main) { return @() }
    $ids = @($main.Id)
    $all = Get-CimInstance Win32_Process | Where-Object {
        $_.Name -like "msedgewebview2*" -or $_.Name -eq "digipet-app.exe"
    }
    # Include any webview process whose ancestry reaches one of our pids.
    $tree = @()
    foreach ($p in $all) {
        $cur = $p; $depth = 0
        while ($cur -and $depth -lt 6) {
            if ($ids -contains [int]$cur.ProcessId) { $tree += $p; break }
            $parent = $all | Where-Object { $_.ProcessId -eq $cur.ParentProcessId }
            if (-not $parent) {
                $pp = Get-CimInstance Win32_Process -Filter "ProcessId=$($cur.ParentProcessId)" -ErrorAction SilentlyContinue
                if ($pp -and $ids -contains [int]$pp.ProcessId) { $tree += $p }
                break
            }
            $cur = $parent; $depth++
        }
    }
    $tree | Sort-Object ProcessId -Unique
}

Write-Host "waiting for $Exe ..."
$started = $false
if (-not (Get-Process -Name "digipet-app" -ErrorAction SilentlyContinue)) {
    Start-Process -FilePath $Exe -WindowStyle Hidden | Out-Null
    $started = $true
    Start-Sleep -Seconds 12   # let WebView2 spin up and settle
}

$tree = Get-Tree
if (-not $tree) { Write-Error "no digipet processes found"; exit 1 }
Write-Host ("tracking {0} processes: {1}" -f $tree.Count, (($tree | ForEach-Object { "$($_.Name)#$($_.ProcessId)" }) -join ", "))

function Snap {
    $procs = Get-Tree
    $cpu = 0.0; $ws = 0.0; $priv = 0.0
    foreach ($p in $procs) {
        $o = Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue
        if ($o) {
            $cpu  += $o.TotalProcessorTime.TotalSeconds
            $ws   += $o.WorkingSet64
            $priv += $o.PrivateMemorySize64
        }
    }
    [pscustomobject]@{ Cpu = $cpu; Ws = $ws / 1MB; Priv = $priv / 1MB; N = $procs.Count }
}

$t0 = Snap; $w0 = Get-Date
$deadline = $w0.AddMinutes($Minutes)
Write-Host ("start: {0} procs, WS={1:N1}MB" -f $t0.N, $t0.Ws)
Write-Host ""
Write-Host ("{0,-9} {1,>8} {2,>10} {3,>10} {4,>6}" -f "elapsed", "cpu%1c", "cpu%total", "WS(MB)", "procs")

$prev = $t0; $prevW = $w0
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds $SampleSeconds
    $s = Snap; $now = Get-Date
    $wall = ($now - $prevW).TotalSeconds
    $ofOne = 100 * ($s.Cpu - $prev.Cpu) / $wall
    Write-Host ("{0,-9} {1,8:N3} {2,10:N3} {3,10:N1} {4,6}" -f `
        ("{0:mm\:ss}" -f ($now - $w0)), $ofOne, ($ofOne / $cores), $s.Ws, $s.N)
    $prev = $s; $prevW = $now
}

$end = Snap; $wEnd = Get-Date
$totalWall = ($wEnd - $w0).TotalSeconds
$avgOne = 100 * ($end.Cpu - $t0.Cpu) / $totalWall
Write-Host ""
Write-Host "--- summary over $([math]::Round($totalWall/60,1)) min ---"
Write-Host ("avg CPU      : {0:N3}% of 1 core   {1:N3}% of $cores cores" -f $avgOne, ($avgOne / $cores))
Write-Host ("working set  : {0:N1} MB -> {1:N1} MB  (delta {2:N1} MB)" -f $t0.Ws, $end.Ws, ($end.Ws - $t0.Ws))
Write-Host ("private      : {0:N1} MB -> {1:N1} MB  (delta {2:N1} MB)" -f $t0.Priv, $end.Priv, ($end.Priv - $t0.Priv))
Write-Host ("processes    : {0}" -f $end.N)
if ($started) { Write-Host "(this script started the app; stop it with: taskkill /F /IM digipet-app.exe)" }
