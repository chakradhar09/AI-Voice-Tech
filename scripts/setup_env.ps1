# setup_env.ps1 - Windows environment setup for Voice AI Pipeline
# Run from the Project-v2 root directory: .\scripts\setup_env.ps1

$ErrorActionPreference = "Stop"

Write-Host "=== Voice AI Pipeline - Environment Setup ===" -ForegroundColor Cyan

# Check Python version
$pythonVersion = python --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Python not found. Install Python 3.11+ first." -ForegroundColor Red
    exit 1
}
Write-Host "Found: $pythonVersion" -ForegroundColor Green

# Create virtual environment
if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv .venv
} else {
    Write-Host "Virtual environment already exists." -ForegroundColor Green
}

# Activate venv
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& .\.venv\Scripts\Activate.ps1

# Install dependencies
Write-Host "Installing dependencies..." -ForegroundColor Yellow
pip install -r requirements-dev.txt  # the app plus pytest

# Check for .env
if (-not (Test-Path ".env")) {
    if (Test-Path ".env.example") {
        Copy-Item ".env.example" ".env"
        Write-Host "Created .env from .env.example - fill in your API keys!" -ForegroundColor Yellow
    } else {
        Write-Host "WARNING: No .env file found. Create one with SARVAM_API_KEY." -ForegroundColor Red
    }
} else {
    Write-Host ".env file exists." -ForegroundColor Green
}

Write-Host ""
Write-Host "=== Setup Complete ===" -ForegroundColor Cyan
Write-Host "Next steps:" -ForegroundColor White
Write-Host "  1. Edit .env with your API keys" -ForegroundColor White
Write-Host "  2. Run: python main.py          (CLI mode)" -ForegroundColor White
Write-Host "  3. Run: python main.py server    (Web UI mode)" -ForegroundColor White
Write-Host "  4. Run: python -m pytest tests/ -v  (Test suite)" -ForegroundColor White
