Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  SDXL img2img — Environment Setup" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Create virtual environment
Write-Host "[1/4] Creating Python virtual environment..." -ForegroundColor Yellow
python -m venv venv
if (-not $?) { Write-Host "ERROR: python not found. Install Python 3.10+ first." -ForegroundColor Red; exit 1 }

# 2. Activate venv
Write-Host "[2/4] Activating virtual environment..." -ForegroundColor Yellow
.\venv\Scripts\Activate.ps1

# 3. Install PyTorch with CUDA 12.1 (matches your RTX 3050 Ti driver)
Write-Host "[3/4] Installing PyTorch with CUDA 12.1 support..." -ForegroundColor Yellow
Write-Host "      (This is ~2.5 GB download — please wait)" -ForegroundColor Gray
pip install --upgrade pip --quiet
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
if (-not $?) { Write-Host "ERROR: PyTorch install failed." -ForegroundColor Red; exit 1 }

# 4. Install remaining dependencies
Write-Host "[4/4] Installing diffusers and dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt
if (-not $?) { Write-Host "ERROR: requirements install failed." -ForegroundColor Red; exit 1 }

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  Setup complete!" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor White
Write-Host "  1. Place your input image at:  input/sample.jpg" -ForegroundColor White
Write-Host "  2. Activate the venv:          .\venv\Scripts\Activate.ps1" -ForegroundColor White
Write-Host "  3. Run the app:                python sdxl_img2img.py" -ForegroundColor White
Write-Host ""
Write-Host "Note: First run will download the SDXL model (~6.5 GB)." -ForegroundColor Gray
Write-Host ""
