Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if ([System.Environment]::OSVersion.Platform -ne [System.PlatformID]::Win32NT) {
    throw "This build script must be run on Windows."
}

$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) {
    throw "Python was not found on PATH."
}

python -c "import sys; print('Python', sys.version)"
python -c "import PyInstaller; print('PyInstaller', PyInstaller.__version__)" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller is not installed. Run: python -m pip install -r requirements-build.txt"
}

python -c "import pulp, pathlib; p=pathlib.Path(pulp.PULP_CBC_CMD().path); print('CBC source', p); raise SystemExit(0 if p.exists() else 1)"
if ($LASTEXITCODE -ne 0) {
    throw "PuLP CBC binary was not found in the build environment."
}

$Commit = "UNKNOWN"
try {
    $Commit = (& git rev-parse --short HEAD 2>$null).Trim()
    if (-not $Commit) {
        $Commit = "UNKNOWN"
    }
} catch {
    $Commit = "UNKNOWN"
}

foreach ($Path in @("build", "dist")) {
    if (Test-Path -LiteralPath $Path) {
        Remove-Item -LiteralPath $Path -Recurse -Force
    }
}

python -m pytest -q validation/test_phase2f_packaging.py
if ($LASTEXITCODE -ne 0) {
    throw "Packaging validation tests failed."
}

$Started = Get-Date
python -m PyInstaller --clean --noconfirm VVTS_MILP_DES.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed."
}

$Exe = Join-Path $Root "dist\VVTS_MILP_DES\VVTS_MILP_DES.exe"
if (-not (Test-Path -LiteralPath $Exe)) {
    throw "Expected executable was not created: $Exe"
}

$Cbc = Join-Path $Root "dist\VVTS_MILP_DES\_internal\pulp\solverdir\cbc\win\i64\cbc.exe"
if (-not (Test-Path -LiteralPath $Cbc)) {
    $Cbc = Join-Path $Root "dist\VVTS_MILP_DES\pulp\solverdir\cbc\win\i64\cbc.exe"
}
if (-not (Test-Path -LiteralPath $Cbc)) {
    throw "Bundled CBC binary was not found in dist."
}

$BuildInfo = @"
commit=$Commit
built_at_utc=$((Get-Date).ToUniversalTime().ToString("o"))
python=$((python -c "import sys; print(sys.version.split()[0])"))
pyinstaller=$((python -c "import PyInstaller; print(PyInstaller.__version__)"))
"@
$BuildInfo | Set-Content -Path (Join-Path (Split-Path -Parent $Exe) "BUILD_INFO.txt") -Encoding UTF8

$ReleaseRoot = Join-Path $Root "release"
$ReleaseApp = Join-Path $ReleaseRoot "VVTS_MILP_DES"
if (Test-Path -LiteralPath $ReleaseRoot) {
    Remove-Item -LiteralPath $ReleaseRoot -Recurse -Force
}
New-Item -ItemType Directory -Path $ReleaseRoot | Out-Null
Copy-Item -LiteralPath (Join-Path $Root "dist\VVTS_MILP_DES") -Destination $ReleaseRoot -Recurse

$Readme = @"
VVTS MILP-DES
=============

Cach mo ung dung:
1. Mo thu muc nay.
2. Bam dup VVTS_MILP_DES.exe.

Yeu cau: Windows 10/11 64-bit. Khong can cai Python, PuLP hay CBC rieng.

Quy trinh co ban:
1. Bam Sinh du lieu de tao mau 20 hoac 100 chuyen, hoac Chon file de nap CSV hop le.
2. Chon mode single_experiment hoac monte_carlo.
3. Chon policy, noise profile, seed va rolling config.
4. Bam Chay.
5. Bam Dung neu can huy tai checkpoint an toan.
6. Bam Xuat ket qua de tao CSV, Excel, PNG va JSON trong thu muc tu chon.

Log chan doan khi loi khoi dong:
%LOCALAPPDATA%\VVTS_MILP_DES\logs\startup.log

Luu y: truong hop 100 chuyen va Monte Carlo co the can them thoi gian vi solver CBC dang giai MILP.
"@
$Readme | Set-Content -Path (Join-Path $ReleaseApp "README.txt") -Encoding UTF8

$SizeBytes = (Get-ChildItem -Path $ReleaseApp -Recurse -File | Measure-Object -Property Length -Sum).Sum
$Elapsed = (Get-Date) - $Started
Write-Host "Build completed."
Write-Host "EXE: $Exe"
Write-Host "CBC: $Cbc"
Write-Host "Commit: $Commit"
Write-Host ("Release size: {0:N1} MB" -f ($SizeBytes / 1MB))
Write-Host ("Build time: {0}" -f $Elapsed)
