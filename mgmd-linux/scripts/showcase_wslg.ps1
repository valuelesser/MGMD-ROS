#requires -Version 5.1
[CmdletBinding()]
param(
    [string] $Video = '/data/videos/phantom30.mp4',
    [ValidateRange(0.001,1000)][double] $Rate = (30000 / 1001),
    [ValidateRange(0,2147483647)][int] $Limit = 0,
    [ValidateRange(1024,65535)][int] $MasterPort = 11530,
    [ValidateSet('qt','rqt')][string] $Viewer = 'qt'
)

$ErrorActionPreference = 'Stop'
foreach ($container in 'mgmd-ros','mgmd-ros-display') {
    $running = docker inspect --format '{{.State.Running}}' $container
    if ($LASTEXITCODE -ne 0) { throw "Docker container unavailable: $container" }
    if ($running -ne 'true') {
        docker start $container
        if ($LASTEXITCODE -ne 0) { throw "Could not start container: $container" }
    }
}
$rateText = $Rate.ToString('G17', [Globalization.CultureInfo]::InvariantCulture)
$launcher = @'
set -e
source "$HOME/mgmd-showcase/mgmd-linux/scripts/showcase_env.sh"
if python3 -c 'import rosgraph,sys; sys.exit(0 if rosgraph.is_master_online() else 1)'; then
    echo "ROS master already in use: $ROS_MASTER_URI" >&2
    exit 1
fi
xdpyinfo >/dev/null
exec roslaunch -p "$1" mav_tracker_nodes showcase.launch "video:=$2" "rate:=$3" "limit:=$4" "viewer:=$5"
'@
($launcher.Replace("`r", '') + "`n") | docker exec -i -u valuelesser -e DISPLAY=127.0.0.1:47 -e QT_X11_NO_MITSHM=1 `
    -e "ROS_MASTER_URI=http://127.0.0.1:$MasterPort" -e ROS_IP=127.0.0.1 mgmd-ros bash -s -- $MasterPort $Video $rateText $Limit $Viewer
if ($LASTEXITCODE -ne 0) { throw "WSLg ROS launch exited with code $LASTEXITCODE" }
