#requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string] $RunDirectory
)

$ErrorActionPreference = 'Stop'
$run = (Resolve-Path -LiteralPath $RunDirectory).Path
$source = Join-Path $run 'source.mp4'
$output = Join-Path $run 'annotated.mp4'
if (Test-Path -LiteralPath $output) { throw "Output already exists: $output" }
$metadata = Get-Content -LiteralPath (Join-Path $run 'metadata.json') -Raw | ConvertFrom-Json
$videoInfo = ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of json $source | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or !$videoInfo.streams) { throw "Unable to read video dimensions: $source" }
$width = [int]$videoInfo.streams[0].width
$height = [int]$videoInfo.streams[0].height
$rate = [double]$metadata.rate
$frames = [int]$metadata.frames
$leading = [int]$metadata.decoder_leading_frames
if ($rate -lt 1 -or $rate -gt 60 -or $frames -lt 3 -or $leading -lt 0) { throw 'Invalid playback metadata' }
$culture = [Globalization.CultureInfo]::InvariantCulture
$rateText = $rate.ToString('G17', $culture)

function Format-AssTime([int] $Frame) {
    # ASS uses centiseconds. Flooring each boundary keeps it after the preceding frame.
    $ticks = [long][math]::Floor(100 * $Frame / $rate)
    $hours = [math]::Floor($ticks / 360000)
    $minutes = [math]::Floor(($ticks % 360000) / 6000)
    $seconds = [math]::Floor(($ticks % 6000) / 100)
    '{0}:{1:00}:{2:00}.{3:00}' -f $hours, $minutes, $seconds, ($ticks % 100)
}

$tag = [guid]::NewGuid().ToString('N')
$overlayName = "boxes-$tag.ass"
$overlayFile = Join-Path $run $overlayName
$partialName = "annotated-$tag.partial.mp4"
$partialFile = Join-Path $run $partialName
$writer = [IO.StreamWriter]::new($overlayFile, $false, [Text.UTF8Encoding]::new($false))
Push-Location -LiteralPath $run
try {
    try {
        $writer.WriteLine(@"
[Script Info]
ScriptType: v4.00+
PlayResX: $width
PlayResY: $height

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Box,Arial,20,&H0000FF00,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
Style: Label,Arial,20,&H00FFFFFF,&H00000000,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"@)
        $lastFrame = -1
        foreach ($line in [IO.File]::ReadLines((Join-Path $run 'detections.jsonl'))) {
            $record = $line | ConvertFrom-Json
            $frame = [int]$record.frame
            if ($frame -le $lastFrame -or $frame -lt 1 -or $frame -ge ($frames - 1)) {
                throw "Invalid detection frame number: $frame"
            }
            $lastFrame = $frame
            $start = Format-AssTime $frame
            $end = Format-AssTime ($frame + 1)
            foreach ($detection in $record.detections) {
                $x1, $y1, $x2, $y2 = $detection.bbox_xyxy | ForEach-Object { [int][math]::Round($_) }
                if ($x2 -le $x1 -or $y2 -le $y1) { continue }
                $left = $x1 + 2
                $right = $x2 - 2
                $top = $y1 + 2
                $bottom = $y2 - 2
                $path = "m $x1 $y1 l $x2 $y1 $x2 $top $x1 $top m $x1 $bottom l $x2 $bottom $x2 $y2 $x1 $y2 " +
                        "m $x1 $top l $left $top $left $bottom $x1 $bottom m $right $top l $x2 $top $x2 $bottom $right $bottom"
                $writer.WriteLine("Dialogue: 0,$start,$end,Box,,0,0,0,,{\an7\pos(0,0)\p1}$path")
                $labelY = [math]::Max(0, $y1 - 22)
                $score = ([double]$detection.score).ToString('0.00', $culture)
                $writer.WriteLine("Dialogue: 1,$start,$end,Label,,0,0,0,,{\an7\pos($x1,$labelY)}#$([int]$detection.id) $score")
            }
        }
    } finally {
        $writer.Dispose()
    }

    # NVDEC reads the raw track and the launch applies its explicit leading-frame offset.
    $filter = "trim=start_frame=$leading,settb=1/1000000,setpts=N/($rateText*TB),ass=$overlayName"
    ffmpeg -nostdin -hide_banner -loglevel error -ignore_editlist 1 -i $source -vf $filter -r $rateText `
        -frames:v $frames -an -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p $partialName
    if ($LASTEXITCODE -ne 0) { throw 'FFmpeg could not render the detection video' }
    $count = ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 $partialName
    if ($LASTEXITCODE -ne 0 -or "$count" -ne "$frames") { throw "Output frame count $count does not match $frames" }
    Move-Item -LiteralPath $partialFile -Destination $output
} finally {
    Pop-Location
    foreach ($temporary in $overlayFile, $partialFile) {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
    }
}
Write-Host "Annotated video: $output"
