#########################################
# GPU-Unterstützung
#########################################
prüfe die CUDA Fähigkeit der Grafikkarte
terminal -> nvidia-smi 


#########################################
#1 Installation von python & Umgebung ###
#########################################
installiere python 3.12 für Kompatibilität
https://www.python.org/downloads/release/python-3120/

in VScode oder pycharm: 
py -3.12 -m venv .venv
.venv\Scripts\activate

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass # falls die venv nicht schon automatisch aktiviert ist
.venv\Scripts\Activate.ps1


# installiere die notwendigen Libaries mit CUDA Unterstüzung
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

#check, python!
print(torch.__version__)  # Versionsanzeige
print(torch.cuda.is_available())  # Überprüfung der GPU-Unterstützung
# oder in PowerShell 
python -c "import torch; print(torch.__version__)"


# installiere die notwendigen python libs 
pip install pandas, streamlit, openai-whisper

#versionen (PS)
python -c "import torch, whisper, sys; print(sys.version); print(torch.__version__); print(torch.version.cuda); print(getattr(whisper, '__version__', 'n/a'))"

#########################################
# Olama
#########################################
winget install Ollama.Ollama
Test-Path "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
ollama --version

# temporär
& "C:\Users\marc.arndt\AppData\Local\Programs\Ollama\ollama.exe" --version
$env:PATH += ";C:\Users\marc.arndt\AppData\Local\Programs\Ollama"
ollama --version


ollama pull llama3.1:8b
ollama pull qwen2.5:7b


ollama run [modell]










alterlaptop, CPU, HyLeak: small 4 | 810.59 s || llama3.1:8b 