# lowprio.ps1 - run cargo at BelowNormal CPU priority with limited parallelism,
# so builds don't make a foreground game stutter. Child processes (rustc, link.exe,
# build scripts) inherit the BelowNormal priority class on Windows.
#
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File scripts/lowprio.ps1 <cargo args...>
#   e.g. ... -File scripts/lowprio.ps1 check --workspace
#        ... -File scripts/lowprio.ps1 test --workspace
#
# Adds `-j 6` for compiling subcommands (build/check/test/clippy/doc/...) unless
# -j/--jobs is already given. It is inserted before any `--` so it is never passed
# to test binaries. Non-compiling subcommands (tree, search, info, ...) are passed
# through untouched because they reject -j. Exits with cargo's exit code.

$ErrorActionPreference = 'Stop'

(Get-Process -Id $PID).PriorityClass = [System.Diagnostics.ProcessPriorityClass]::BelowNormal

$cargoArgs = @($args | ForEach-Object { [string]$_ })

$jobSubcommands = @('build', 'b', 'check', 'c', 'test', 't', 'bench', 'clippy', 'doc', 'd',
    'rustc', 'rustdoc', 'fix', 'install', 'run', 'r')

# First argument that isn't an option or a +toolchain selector is the subcommand.
$sub = $cargoArgs | Where-Object { -not $_.StartsWith('-') -and -not $_.StartsWith('+') } | Select-Object -First 1

$sepIndex = [Array]::IndexOf($cargoArgs, '--')
$beforeSep = if ($sepIndex -ge 0) { $cargoArgs[0..($sepIndex - 1)] } else { $cargoArgs }
$hasJobs = @($beforeSep | Where-Object { $_ -match '^(-j|--jobs)' }).Count -gt 0

if ($sub -and ($jobSubcommands -contains $sub) -and -not $hasJobs) {
    if ($sepIndex -ge 0) {
        $head = if ($sepIndex -gt 0) { $cargoArgs[0..($sepIndex - 1)] } else { @() }
        $cargoArgs = @($head) + @('-j', '6') + @($cargoArgs[$sepIndex..($cargoArgs.Count - 1)])
    } else {
        $cargoArgs = @($cargoArgs) + @('-j', '6')
    }
}

& cargo @cargoArgs
exit $LASTEXITCODE
