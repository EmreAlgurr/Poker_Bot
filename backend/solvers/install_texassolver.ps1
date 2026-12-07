$ErrorActionPreference = "Stop"

$destDir = Join-Path $PSScriptRoot "texassolver"
New-Item -ItemType Directory -Force -Path $destDir | Out-Null

Write-Host "[TexasSolver] Checking Windows releases from github.com/bupticybee/TexasSolver..." -ForegroundColor Cyan
$releases = Invoke-RestMethod -Uri "https://api.github.com/repos/bupticybee/TexasSolver/releases" -Headers @{ "User-Agent" = "HoldemGTO" }
$asset = $null
foreach ($rel in $releases) {
    $candidate = $rel.assets | Where-Object { $_.name -match "Windows|win" -and $_.name -match "\.zip$" } | Select-Object -First 1
    if ($candidate) {
        $asset = $candidate
        Write-Host "[TexasSolver] Found release $($rel.tag_name): $($asset.name)" -ForegroundColor Cyan
        break
    }
}

if (-not $asset) {
    throw "No Windows ZIP release asset found in bupticybee/TexasSolver."
}

$zipPath = Join-Path $env:TEMP $asset.name
Write-Host "[TexasSolver] Downloading $($asset.name)..." -ForegroundColor Cyan
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath

Write-Host "[TexasSolver] Extracting to $destDir..." -ForegroundColor Cyan
Expand-Archive -Path $zipPath -DestinationPath $destDir -Force
Remove-Item $zipPath -Force -ErrorAction SilentlyContinue

# Flatten if extracted inside a nested subfolder
$exe = Get-ChildItem -Path $destDir -Recurse -Filter "console_solver.exe" | Select-Object -First 1
if ($exe -and $exe.DirectoryName -ne $destDir) {
    Copy-Item (Join-Path $exe.DirectoryName "*") $destDir -Recurse -Force
}

if (Test-Path (Join-Path $destDir "console_solver.exe")) {
    Write-Host "[TexasSolver] Installed successfully! console_solver.exe is ready." -ForegroundColor Green
} else {
    Write-Warning "Extracted archive, but console_solver.exe was not found automatically. Please check $destDir."
}
