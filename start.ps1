# NeonHoldem AI — Tek komutla Backend + Frontend başlatıcı
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path $Root "backend\.venv\Scripts\python.exe"

if (-not (Test-Path $Py)) {
    Write-Host "Hata: backend\.venv bulunamadi." -ForegroundColor Red
    exit 1
}

# Port 8000 veya 5173 uzerinde kalmis eski surecleri temizle
foreach ($port in @(8000, 5173)) {
    Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | ForEach-Object {
        Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "Backend (FastAPI :8000 --reload) ve Frontend (Vite :5173) baslatiliyor..." -ForegroundColor Green

$BackendProc = Start-Process -FilePath $Py `
    -ArgumentList "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000", "--reload" `
    -WorkingDirectory (Join-Path $Root "backend") `
    -PassThru

$FrontendProc = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev", "--", "--port", "5173" `
    -WorkingDirectory (Join-Path $Root "frontend") `
    -PassThru

Write-Host ""
Write-Host "Tarayicinizda acin: http://localhost:5173" -ForegroundColor Cyan
Write-Host "Kapatmak icin Ctrl+C veya bu pencereyi kapatin." -ForegroundColor Yellow

try {
    Wait-Process -Id $BackendProc.Id, $FrontendProc.Id
} finally {
    if ($BackendProc -and -not $BackendProc.HasExited) { Stop-Process -Id $BackendProc.Id -Force -ErrorAction SilentlyContinue }
    if ($FrontendProc -and -not $FrontendProc.HasExited) { Stop-Process -Id $FrontendProc.Id -Force -ErrorAction SilentlyContinue }
}
