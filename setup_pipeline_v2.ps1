# install_ai_env.ps1
# Erstellt Python-Umgebung, installiert PyTorch mit CUDA, weitere Python-Pakete
# und installiert optional Ollama inkl. Modell-Download.

$ErrorActionPreference = "Stop"

Write-Host "========================================="
Write-Host "GPU / Python / Ollama Installer gestartet"
Write-Host "========================================="

#########################################
# 0) GPU-Unterstuetzung pruefen
#########################################
Write-Host "`n[1/6] Pruefe NVIDIA / CUDA-Verfuegbarkeit..." -ForegroundColor Cyan

try {
    nvidia-smi
}
catch {
    Write-Warning "nvidia-smi wurde nicht gefunden oder NVIDIA-Treiber sind nicht verfuegbar."
    Write-Warning "CUDA-gestuetzte PyTorch-Installation könnte später trotzdem installiert werden, aber GPU-Nutzung evtl. nicht möglich."
}

#########################################
# 1) Python 3.12 pruefen
#########################################
Write-Host "`n[2/6] Pruefe Python 3.12..." -ForegroundColor Cyan

try {
    py -3.12 --version
}
catch {
    Write-Error "Python 3.12 ist nicht installiert oder nicht ueber 'py' erreichbar. Bitte zuerst Python 3.12 installieren."
	pause 10
    exit 1
}

#########################################
# 2) Virtuelle Umgebung erstellen
#########################################
Write-Host "`n[3/6] Erstelle virtuelle Umgebung..." -ForegroundColor Cyan

if (-Not (Test-Path ".venv")) {
    py -3.12 -m venv .venv
    Write-Host "Virtuelle Umgebung '.venv' wurde erstellt."
}
else {
    Write-Host "Virtuelle Umgebung '.venv' existiert bereits."
}

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
& ".\.venv\Scripts\Activate.ps1"

Write-Host "Virtuelle Umgebung aktiviert."

#########################################
# 3) pip aktualisieren
#########################################
Write-Host "`n[4/6] Aktualisiere pip..." -ForegroundColor Cyan
python -m pip install --upgrade pip

#########################################
# 4) PyTorch mit CUDA installieren
#########################################
Write-Host "`n[5/6] Installiere PyTorch mit CUDA 12.6..." -ForegroundColor Cyan
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

Write-Host "Pruefe PyTorch / CUDA..."
python -c "import torch; print('torch:', torch.__version__); print('cuda verfuegbar:', torch.cuda.is_available())"

#########################################
# 5) Weitere Python-Bibliotheken installieren
#########################################
Write-Host "`n[6/6] Installiere weitere Python-Pakete..." -ForegroundColor Cyan
pip install pandas streamlit openai-whisper

Write-Host "Pruefe installierte Versionen..."
python -c "import torch, whisper, sys; print('Python:', sys.version); print('Torch:', torch.__version__); print('CUDA-Version:', torch.version.cuda); print('Whisper:', getattr(whisper, '__version__', 'n/a'))"

#########################################
# 6) Ollama installieren
#########################################
Write-Host "`n[Optional] Installiere Ollama..." -ForegroundColor Cyan

try {
    winget install -e --id Ollama.Ollama --accept-source-agreements --accept-package-agreements
}
catch {
    Write-Warning "Ollama konnte per winget nicht installiert werden."
}

$ollamaPath = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"

if (Test-Path $ollamaPath) {
    Write-Host "Ollama gefunden unter: $ollamaPath"

    try {
        & $ollamaPath --version
    }
    catch {
        Write-Warning "Ollama ist installiert, aber --version konnte nicht ausgefuehrt werden."
    }

    if ($env:PATH -notlike "*$env:LOCALAPPDATA\Programs\Ollama*") {
        $env:PATH += ";$env:LOCALAPPDATA\Programs\Ollama"
    }

    try {
        ollama --version
    }
    catch {
        Write-Warning "Ollama liegt nicht im aktuellen PATH. Direkter Pfad funktioniert aber."
    }

    Write-Host "`nLade Modell llama3.1:8b..."
    try {
        ollama pull llama3.1:8b
    }
    catch {
        Write-Warning "Modell konnte nicht automatisch geladen werden. Manuell ausfuehren: ollama pull llama3.1:8b"
    }
}
else {
    Write-Warning "Ollama wurde nicht gefunden unter: $ollamaPath"
}

Write-Host "`n=========================================" -ForegroundColor Green
Write-Host "Installation abgeschlossen." -ForegroundColor Green
Write-Host "Zum Starten der Umgebung später:" -ForegroundColor Green
Write-Host "  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "Ollama-Modell starten mit:" -ForegroundColor Green
Write-Host "  ollama run llama3.1:8b"
Write-Host "=========================================" -ForegroundColor Green