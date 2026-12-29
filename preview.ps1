param(
    [ValidateSet('1080p', '4K')]
    [string]$Resolution = '1080p',
    [string]$Video = 'phantom70',
    [switch]$List,
    [ValidatePattern('^/')]
    [string]$Stage = '/home/valuelesser/mgmd-demo-fp16'
)

$ErrorActionPreference = 'Stop'
$experiments = "$Stage/project/scripts/experiments"
if ($Resolution -eq '4K') {
    $clips = @('phantom08', 'phantom30', 'phantom58', 'phantom63', 'phantom70', 'cam3')
    $entry = "$experiments/mfe_4k/run_4k.sh"
} else {
    $manifest = Join-Path $PSScriptRoot 'mgmd-linux/scripts/experiments/hd_native/manifest.tsv'
    $clips = Get-Content -LiteralPath $manifest | ForEach-Object { ($_ -split "\t")[0] }
    $entry = "$experiments/hd_native/run.sh"
}

if ($List) {
    $clips
    return
}

$Video = $Video.ToLowerInvariant()
if ($Video -notin $clips) {
    throw "Unknown $Resolution video '$Video'. Select: $($clips -join ', ')"
}
if ($Resolution -eq '4K') {
    $Video = $Video -replace '^phantom', ''
}

foreach ($container in 'mgmd-ros', 'mgmd-ros-display') {
    docker start $container
    if ($LASTEXITCODE) { throw "Cannot start $container. Check Docker Desktop." }
}
docker exec -u valuelesser -e HOME=/home/valuelesser mgmd-ros bash $entry $Stage $Video
if ($LASTEXITCODE) { throw "Replay failed. Check the video and deployment directory (-Stage $Stage)." }
