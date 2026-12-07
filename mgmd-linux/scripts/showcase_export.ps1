#requires -Version 5.1
[CmdletBinding()]
param(
    [string] $Video = '/data/videos/phantom30.mp4',
    [ValidateRange(1,60)][double] $Rate = (30000 / 1001),
    [ValidateRange(0,2147483647)][int] $Limit = 0,
    [ValidateRange(1024,65535)][int] $MasterPort = 11530,
    [string] $OutputDirectory = '.\mgmd-exports'
)

$ErrorActionPreference = 'Stop'
$null = Get-Command ffmpeg.exe, ffprobe.exe
$null = New-Item -ItemType Directory -Force -Path $OutputDirectory
$name = [IO.Path]::GetFileNameWithoutExtension($Video)
$runName = '{0}-{1}-{2}' -f $name, (Get-Date -Format 'yyyyMMdd-HHmmss'), ([guid]::NewGuid().ToString('N').Substring(0, 6))
$run = New-Item -ItemType Directory -Path (Join-Path (Resolve-Path $OutputDirectory) $runName)
$utf8 = [Text.UTF8Encoding]::new($false)
$records = [IO.StreamWriter]::new((Join-Path $run.FullName 'detections.jsonl'), $false, $utf8)
$summary = $null
try {
    & "$PSScriptRoot/showcase_terminal.ps1" -Video $Video -Rate $Rate -Limit $Limit -MasterPort $MasterPort -Unlimited |
        ForEach-Object {
            $line = [string]$_
            if ($line.StartsWith('DETECTIONS ')) {
                $records.WriteLine($line.Substring('DETECTIONS '.Length))
            } else {
                Write-Host $line
                if ($line -match 'GPU summary: read=(\d+) processed=(\d+) skipped=(\d+)') {
                    $summary = @{read=[int]$Matches[1]; processed=[int]$Matches[2]; skipped=[int]$Matches[3]}
                }
            }
        }
} finally {
    $records.Dispose()
}
if (!$summary -or $summary.read -lt 3 -or $summary.skipped -ne 0 -or $summary.processed -ne ($summary.read - 2)) {
    throw "Detection did not finish all complete windows. Partial positions: $($run.FullName)"
}

$metadata = [ordered]@{
    video = $Video
    rate = $Rate
    decoder_leading_frames = if ($Video -ceq '/data/videos/phantom30.mp4') { 25 } else { 0 }
    frames = $summary.read
}
[IO.File]::WriteAllText((Join-Path $run.FullName 'metadata.json'), ($metadata | ConvertTo-Json), $utf8)

$source = Join-Path $run.FullName 'source.mp4'
docker cp "mgmd-ros:${Video}" $source
if ($LASTEXITCODE -ne 0) { throw "Docker video copy failed. Recorded positions: $($run.FullName)" }
& "$PSScriptRoot/render_detection_video.ps1" -RunDirectory $run.FullName
