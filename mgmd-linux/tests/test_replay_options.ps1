# Check command construction without starting Docker. Run with powershell or pwsh.
$ErrorActionPreference = 'Stop'
$entry = Join-Path $PSScriptRoot '../../preview.ps1'
$script:commands = [System.Collections.Generic.List[string]]::new()
function docker {
    $commands.Add(($args -join ' '))
    $global:LASTEXITCODE = 0
}
function Read-Host {
    return $answers.Dequeue()
}
foreach ($resolution in '1080p', '4K') {
    foreach ($lac in 'On', 'Off') {
        foreach ($lad in 'On', 'Off') {
            foreach ($preview in 'On', 'Off') {
                $script:commands.Clear()
                & $entry $resolution phantom70 -LAC $lac -LAD $lad -Preview $preview
                $call = $script:commands[-1]
                if (($call.Contains('--no-lac') -ne ($lac -eq 'Off')) -or
                    ($call.Contains('--no-lad') -ne ($lad -eq 'Off')) -or
                    ($call.Contains('--no-preview') -ne ($preview -eq 'Off')) -or
                    ($script:commands.Contains('start mgmd-ros-display') -ne ($preview -eq 'On'))) {
                    throw "Unexpected Docker commands $script:commands"
                }
            }
        }
    }
}
$script:commands.Clear()
& $entry
if ($script:commands.Count -ne 3 -or $script:commands[-1].Contains('--no-')) {
    throw 'The default must enable both models and preview'
}
$script:answers = [System.Collections.Queue]::new()
foreach ($answer in 'Off', '', 'Off') { $script:answers.Enqueue($answer) }
& $entry 4K phantom08 -Choose
if (!$script:commands[-1].EndsWith(' 08 --no-lac --no-preview')) {
    throw 'Interactive selection failed'
}
Write-Output 'Passed 16 combinations, defaults and interactive selection.'
