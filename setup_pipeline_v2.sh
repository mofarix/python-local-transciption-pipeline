#!/usr/bin/env bash
# setup_pipeline_v2.sh
# Erstellt Python-Umgebung, installiert PyTorch mit CUDA, weitere Python-Pakete
# und installiert optional Ollama inkl. Modell-Download.

set -e

echo "========================================="
echo "GPU / Python / Ollama Installer gestartet"
echo "========================================="

#########################################
# 0) GPU-Unterstuetzung pruefen
#########################################
echo ""
echo "[1/6] Pruefe NVIDIA / CUDA-Verfuegbarkeit..."

if command -v nvidia-smi &>/dev/null; then
    nvidia-smi
else
    echo "WARNUNG: nvidia-smi wurde nicht gefunden oder NVIDIA-Treiber sind nicht verfuegbar."
    echo "WARNUNG: CUDA-gestuetzte PyTorch-Installation könnte später trotzdem installiert werden, aber GPU-Nutzung evtl. nicht möglich."
fi

#########################################
# 1) Python pruefen
#########################################
echo ""
echo "[2/6] Pruefe Python 3..."

if command -v python3 &>/dev/null; then
    PYTHON_BIN=python3
    python3 --version
else
    echo "FEHLER: Python 3 ist nicht installiert. Bitte zuerst installieren:"
    echo "  sudo apt install python3 python3-venv"
    exit 1
fi

#########################################
# 2) Virtuelle Umgebung erstellen
#########################################
echo ""
echo "[3/6] Erstelle virtuelle Umgebung..."

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -d "$SCRIPT_DIR/.venv" ]; then
    "$PYTHON_BIN" -m venv "$SCRIPT_DIR/.venv"
    echo "Virtuelle Umgebung '.venv' wurde erstellt."
else
    echo "Virtuelle Umgebung '.venv' existiert bereits."
fi

# shellcheck source=/dev/null
source "$SCRIPT_DIR/.venv/bin/activate"
echo "Virtuelle Umgebung aktiviert."

#########################################
# 3) pip aktualisieren
#########################################
echo ""
echo "[4/6] Aktualisiere pip..."
python -m pip install --upgrade pip

#########################################
# 4) PyTorch mit CUDA installieren
#########################################
echo ""
echo "[5/6] Installiere PyTorch mit CUDA 12.6..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

echo "Pruefe PyTorch / CUDA..."
python -c "import torch; print('torch:', torch.__version__); print('cuda verfuegbar:', torch.cuda.is_available())"

#########################################
# 5) Weitere Python-Bibliotheken installieren
#########################################
echo ""
echo "[6/6] Installiere weitere Python-Pakete..."
pip install pandas streamlit openai-whisper

echo "Pruefe installierte Versionen..."
python -c "import torch, whisper, sys; print('Python:', sys.version); print('Torch:', torch.__version__); print('CUDA-Version:', torch.version.cuda); print('Whisper:', getattr(whisper, '__version__', 'n/a'))"

#########################################
# 6) Ollama installieren
#########################################
echo ""
echo "[Optional] Installiere Ollama..."

if command -v ollama &>/dev/null; then
    echo "Ollama ist bereits installiert."
else
    echo "Installiere Ollama via offizielles Installationsscript..."
    curl -fsSL https://ollama.com/install.sh | sh
fi

if command -v ollama &>/dev/null; then
    ollama --version

    echo ""
    echo "Lade Modell llama3.1:8b..."
    if ollama pull llama3.1:8b; then
        echo "Modell erfolgreich geladen."
    else
        echo "WARNUNG: Modell konnte nicht automatisch geladen werden. Manuell ausfuehren: ollama pull llama3.1:8b"
    fi
else
    echo "WARNUNG: Ollama konnte nicht installiert werden."
fi

echo ""
echo "========================================="
echo "Installation abgeschlossen."
echo "Zum Starten der Umgebung später:"
echo "  source .venv/bin/activate"
echo "Ollama-Modell starten mit:"
echo "  ollama run llama3.1:8b"
echo "========================================="
