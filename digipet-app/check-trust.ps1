# Item 5: does Windows object to the unsigned build?
#
# Two separate mechanisms get conflated, so this checks them separately:
#
#   Defender    scans on-disk content. Applies to any file regardless of
#               where it came from.
#   SmartScreen App Reputation only engages for files carrying a Mark of the
#               Web (an alternate data stream named Zone.Identifier written by
#               browsers and mail clients). A locally compiled binary has NO
#               MOTW, so testing the freshly built exe would give a falsely
#               clean result -- it must be tagged first to simulate a download.

param([string]$Root = ".\src-tauri\target\release")

$targets = @()
$targets += Get-ChildItem -Path $Root -Filter "digipet-app.exe" -ErrorAction SilentlyContinue
$targets += Get-ChildItem -Path "$Root\bundle" -Recurse -Include *.msi, *.exe -ErrorAction SilentlyContinue

if (-not $targets) { Write-Error "no build output under $Root"; exit 1 }

foreach ($f in $targets) {
    Write-Host "`n=== $($f.FullName)"
    Write-Host ("size        : {0:N2} MB" -f ($f.Length / 1MB))

    $sig = Get-AuthenticodeSignature $f.FullName
    Write-Host ("signature   : {0}" -f $sig.Status)
    if ($sig.SignerCertificate) {
        Write-Host ("signer      : {0}" -f $sig.SignerCertificate.Subject)
    }

    $zone = Get-Content -Path $f.FullName -Stream Zone.Identifier -ErrorAction SilentlyContinue
    Write-Host ("mark of web : {0}" -f $(if ($zone) { ($zone -join '; ') } else { "none (locally built)" }))
}

Write-Host "`n=== Defender ==="
try {
    $mp = Get-MpComputerStatus -ErrorAction Stop
    Write-Host ("realtime protection : {0}" -f $mp.RealTimeProtectionEnabled)
    Write-Host ("engine              : {0}" -f $mp.AMEngineVersion)
} catch {
    Write-Host "Get-MpComputerStatus unavailable: $_"
}

$before = (Get-MpThreatDetection -ErrorAction SilentlyContinue | Measure-Object).Count
foreach ($f in $targets) {
    try {
        Start-MpScan -ScanPath $f.FullName -ScanType CustomScan -ErrorAction Stop
        Write-Host ("scanned OK  : {0}" -f $f.Name)
    } catch {
        Write-Host ("scan failed : {0} -- {1}" -f $f.Name, $_)
    }
}
$after = (Get-MpThreatDetection -ErrorAction SilentlyContinue | Measure-Object).Count
Write-Host ("threat detections before/after : {0}/{1}" -f $before, $after)
if ($after -gt $before) {
    Get-MpThreatDetection | Sort-Object InitialDetectionTime -Descending |
        Select-Object -First 5 ThreatID, Resources, InitialDetectionTime | Format-List
}

Write-Host "`n=== still present after scan? ==="
foreach ($f in $targets) {
    Write-Host ("{0} : {1}" -f $f.Name, $(if (Test-Path $f.FullName) { "yes (not quarantined)" } else { "REMOVED BY DEFENDER" }))
}
