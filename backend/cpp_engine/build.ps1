$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$gpp = "C:\msys64\mingw64\bin\g++.exe"
if (-not (Test-Path $gpp)) {
    $cmd = Get-Command g++ -ErrorAction SilentlyContinue
    if ($cmd) { $gpp = $cmd.Source } else { throw "g++ not found. Install MSYS2 MinGW64 g++." }
}

$src = Join-Path $scriptDir "poker_cpp.cpp"
$outDll = Join-Path $scriptDir "poker_cpp.dll"

Write-Host "[C++20] Compiling poker_cpp.dll with OpenMP (-O3 -march=native)..." -ForegroundColor Cyan
& $gpp -O3 -march=native -std=c++20 -fopenmp -shared $src -o $outDll -static-libgcc -static-libstdc++
if ($LASTEXITCODE -ne 0) {
    throw "C++ compilation failed with exit code $LASTEXITCODE"
}

# Copy MinGW OpenMP / pthread runtime DLLs next to poker_cpp.dll so Python loads cleanly without PATH tweaks
$mingwBin = Split-Path -Parent $gpp
foreach ($dep in @("libgomp-1.dll", "libwinpthread-1.dll", "libgcc_s_seh-1.dll")) {
    $depPath = Join-Path $mingwBin $dep
    $dstPath = Join-Path $scriptDir $dep
    if ((Test-Path $depPath) -and (-not (Test-Path $dstPath))) {
        Copy-Item $depPath $dstPath -Force
    }
}

Write-Host "[C++20] Built successfully: $outDll" -ForegroundColor Green
