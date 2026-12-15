Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

foreach ($Path in @("build", "dist", "release")) {
    if (Test-Path -LiteralPath $Path) {
        Remove-Item -LiteralPath $Path -Recurse -Force
        Write-Host "Removed $Path"
    }
}

Get-ChildItem -Path . -Recurse -File -Include *.mps,*.mst,*.sol | Remove-Item -Force
Write-Host "Build directories and CBC temporary artefacts removed."
