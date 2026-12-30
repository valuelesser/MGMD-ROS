param(
    [ValidateSet('1080p', '4K')]
    [string]$Resolution = '1080p',
    [string]$Video = 'phantom70',
    [switch]$List,
    [ValidatePattern('^/')]
    [string]$Stage = '/home/valuelesser/mgmd-demo-options',
    [ValidateSet('On', 'Off')]
    [string]$LAC = 'On',
    [ValidateSet('On', 'Off')]
    [string]$LAD = 'On',
    [ValidateSet('On', 'Off')]
    [string]$Preview = 'On',
    [switch]$Choose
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

function Read-MgmdToggle([string]$Name, [string]$Default) {
    while ($true) {
        $answer = (Read-Host "$Name (On/Off, Enter = $Default)").Trim()
        switch ($answer) {
            ''    { return $Default }
            'On'  { return 'On' }
            'Off' { return 'Off' }
            default { Write-Host 'Enter On or Off.' }
        }
    }
}

if ($Choose) {
    $LAC = Read-MgmdToggle 'LAC classification' $LAC
    $LAD = Read-MgmdToggle 'LAD detection' $LAD
    $Preview = Read-MgmdToggle 'Video preview' $Preview
}
$options = @()
if ($LAC -eq 'Off') { $options += '--no-lac' }
if ($LAD -eq 'Off') { $options += '--no-lad' }
if ($Preview -eq 'Off') { $options += '--no-preview' }
$containers = @('mgmd-ros')
if ($Preview -eq 'On') { $containers += 'mgmd-ros-display' }
foreach ($container in $containers) {
    docker start $container
    if ($LASTEXITCODE) { throw "Cannot start $container. Check Docker Desktop." }
}
docker exec -u valuelesser -e HOME=/home/valuelesser mgmd-ros bash $entry $Stage $Video @options
if ($LASTEXITCODE) { throw "Replay failed. Check the video and deployment directory (-Stage $Stage)." }
