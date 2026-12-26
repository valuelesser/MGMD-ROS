function Set-MgmdProcessArguments {
    param(
        [Diagnostics.ProcessStartInfo] $StartInfo,
        [string[]] $Arguments
    )

    # Windows PowerShell 5.1 exposes only the Windows command-line string.
    # Duplicate backslashes before quotes and before the closing delimiter.
    $quoted = foreach ($argument in $Arguments) {
        $escaped = $argument -replace '([\\]*)"', '$1$1\"'
        $escaped = $escaped -replace '(\\+)$', '$1$1'
        '"' + $escaped + '"'
    }
    $StartInfo.Arguments = $quoted -join ' '
}
