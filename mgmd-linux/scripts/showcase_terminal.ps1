#requires -Version 5.1
[CmdletBinding()]
param(
    [string] $Video = '/data/videos/phantom30.mp4',
    [ValidateRange(0.001,1000)][double] $Rate = (30000 / 1001),
    [ValidateRange(0,2147483647)][int] $Limit = 0,
    [ValidateRange(1024,65535)][int] $MasterPort = 11530,
    [switch] $Unlimited
)

$ErrorActionPreference = 'Stop'
$rateText = $Rate.ToString('G17', [Globalization.CultureInfo]::InvariantCulture)
$realtime = if ($Unlimited) { 'false' } else { 'true' }
$launcher = @'
set -e
source "$HOME/mgmd-showcase/mgmd-linux/scripts/showcase_env.sh"
if python3 -c 'import rosgraph,sys; sys.exit(0 if rosgraph.is_master_online() else 1)'; then
    echo "ROS master already in use: $ROS_MASTER_URI" >&2
    exit 1
fi
exec roslaunch -p "$1" mav_tracker_nodes showcase.launch "video:=$2" "rate:=$3" "limit:=$4" "realtime:=$5" preview:=false rqt:=false terminal_detections:=true
'@
($launcher.Replace("`r", '') + "`n") | docker exec -i -u valuelesser -e "ROS_MASTER_URI=http://127.0.0.1:$MasterPort" `
    -e ROS_IP=127.0.0.1 mgmd-ros bash -s -- $MasterPort $Video $rateText $Limit $realtime
if ($LASTEXITCODE -ne 0) { throw "Docker ROS launch exited with code $LASTEXITCODE" }
