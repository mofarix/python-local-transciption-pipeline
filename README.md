# Python Local Transcription Pipeline

Lokale Audio-Transkription mit GPU-Unterstützung (Whisper), Web-Interface (Streamlit) und optionaler LLM-Integration (Ollama).

## 🎯 Features

- 🎙️ Audio-Transkription mit OpenAI Whisper
- ⚡ GPU-Beschleunigung (CUDA/PyTorch)
- 🌐 Streamlit Web-Interface
- 📦 Batch-Verarbeitung
- 🤖 Ollama LLM-Integration (optional)

## 🚀 Quick Start

**Anforderungen:** Windows 10/11, Python 3.12, NVIDIA GPU (optional)

### Automatische Installation

```powershell
.\setup_pipeline_v2.ps1
```

Dies installiert alle Abhängigkeiten automatisch. Siehe [setup_pipeline_v2.ps1](setup_pipeline_v2.ps1) für detaillierte Schritte.

### Anwendung

- **Web-Interface:** `.\main_app_v3.3.bat`
- **Batch-Verarbeitung:** `.\main_batch_v3.3.bat`
- **Manuell:** `streamlit run app_v3.3.py`

## 📁 Struktur

```
├── setup_pipeline_v2.ps1    # ⬅️ Schritt-für-Schritt Installation
├── app_v3.3.py              # Streamlit Web-Interface
├── batch_v3.3.py            # Batch-Verarbeitung
├── requirements.txt         # Python-Abhängigkeiten
└── ffmpeg/                  # FFmpeg-Binärdatei
```

## ⚙️ Konfiguration

Siehe [setup_pipeline_v2.ps1](setup_pipeline_v2.ps1) für:
- Python 3.12 Installation
- Virtuelle Umgebung
- PyTorch mit CUDA
- Ollama Setup
- Troubleshooting

## 📊 Abhängigkeiten

- PyTorch (CUDA 12.6)
- OpenAI Whisper
- Streamlit
- Pandas
- Ollama (optional)





alterlaptop, CPU, HyLeak: small 4 | 810.59 s || llama3.1:8b 