param(
    [int]$Port = 5000,
    [switch]$Reinstall
)

$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot

try {
    $venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    $python = Get-Command python -ErrorAction SilentlyContinue

    if ($Reinstall -or -not (Test-Path $venvPython)) {
        Write-Host "Menyiapkan environment Python (.venv)..."
        if ($uv) {
            if (-not (Test-Path $venvPython)) {
                & uv venv .venv
                if ($LASTEXITCODE -ne 0) { throw "Gagal membuat .venv dengan uv." }
            }
            & uv pip install --python $venvPython -r requirements.txt
            if ($LASTEXITCODE -ne 0) { throw "Gagal memasang dependensi dengan uv." }
        }
        elseif ($python) {
            if (-not (Test-Path $venvPython)) {
                & python -m venv .venv
                if ($LASTEXITCODE -ne 0) { throw "Gagal membuat .venv dengan python." }
            }
            & $venvPython -m pip install --upgrade pip
            & $venvPython -m pip install -r requirements.txt
            if ($LASTEXITCODE -ne 0) { throw "Gagal memasang dependensi dengan pip." }
        }
        else {
            throw "Python atau uv tidak ditemukan. Pasang Python 3.11+ dari https://www.python.org/downloads/ lalu jalankan ulang."
        }
    }

    $inUse = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($inUse) {
        throw "Port $Port sedang dipakai aplikasi lain. Jalankan dengan port lain, misalnya: .\run.ps1 -Port 5001"
    }

    Write-Host ""
    Write-Host "ADRO Risk Forecast aktif di: http://127.0.0.1:$Port"
    Write-Host "Buka alamat di atas pada browser. Tekan Ctrl+C untuk menghentikan server."
    Write-Host ""

    & $venvPython -B -m flask --app app run --host 127.0.0.1 --port $Port
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
