$root = Split-Path -Parent $PSScriptRoot
$rel  = Join-Path $root "build\Release"
$exe  = Join-Path $rel "webrtc_streaming_cpp.exe"
$ff   = Join-Path $root "third_party\ffmpeg-extract\ffmpeg-8.1.1-essentials_build\bin\ffmpeg.exe"
$srt  = "srt://127.0.0.1:9000?mode=caller"

if (-not (Test-Path $exe)) { Write-Host "exe not built"; exit 3 }
Get-Process webrtc_streaming_cpp,ffmpeg -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Milliseconds 700

function Pull-Frames {
    $out = cmd /c "`"$ff`" -hide_banner -i `"$srt`" -frames:v 20 -f null - 2>&1"
    $txt = ($out | Out-String)
    $h264 = $txt -match "Video: h264"
    $frames = 0
    $m = [regex]::Matches($txt, "frame=\s*(\d+)")
    if ($m.Count -gt 0) { $frames = [int]$m[$m.Count-1].Groups[1].Value }
    return @{ h264 = [bool]$h264; frames = $frames }
}

$proc = Start-Process $exe -ArgumentList "stereo" -WorkingDirectory $rel -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 7
$rc = 0
try {
    Write-Host "=== TEST stereo (SRT pull) ==="
    $r = Pull-Frames
    Write-Host ("  h264={0} frames={1}" -f $r.h264, $r.frames)
    if (-not ($r.h264 -and $r.frames -ge 10)) { $rc = 1 }

    Write-Host "=== TEST /illumination ==="
    $i = Invoke-RestMethod -Uri "http://localhost:8080/illumination" -Method Post -Body '{"laser":0.5}' -ContentType "application/json"
    Write-Host ("  ok={0}" -f $i.ok)
    if (-not $i.ok) { $rc = 1 }

    Write-Host "=== TEST /backend sgbm + SRT pull ==="
    $b = Invoke-RestMethod -Uri "http://localhost:8080/backend" -Method Post -Body '{"mode":"sgbm"}' -ContentType "application/json"
    Start-Sleep -Seconds 3
    $r2 = Pull-Frames
    Write-Host ("  switch_ok={0} h264={1} frames={2}" -f $b.ok, $r2.h264, $r2.frames)
    if (-not ($b.ok -and $r2.h264 -and $r2.frames -ge 10)) { $rc = 1 }
} catch {
    Write-Host "EXCEPTION: $_"; $rc = 1
} finally {
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    Get-Process ffmpeg -ErrorAction SilentlyContinue | Stop-Process -Force
}
if ($rc -eq 0) { Write-Host "`nALL TESTS PASS" } else { Write-Host "`nTESTS FAILED" }
exit $rc
