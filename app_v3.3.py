import gc
import os
import subprocess
import tempfile
import time

import requests
import pandas as pd
import streamlit as st
import torch
import whisper

# Log
# v3.1 läuft stabil auf alle GPUs
# v3.3 hat eine weiche, um transripts verarbeiten zu können

try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False

# ------------------ CONFIG ------------------
st.set_page_config(
    page_title="Whisper Transkription",
    page_icon="🎙️",
    layout="wide"
)

st.title("🎙️ Transkription und Zusammenfassung mit Whisper & Ollama")
st.write(
    "Lade eine Audio-/Video-Datei hoch oder verwende ein vorhandenes Transkript. "
    "Anschließend kannst du optional eine Zusammenfassung mit Ollama erzeugen."
)

# ------------------ FFMPEG SETUP ------------------
ffmpeg_path = os.path.join(os.getcwd(), "ffmpeg", "bin")
if os.path.isdir(ffmpeg_path) and ffmpeg_path not in os.environ.get("PATH", ""):
    os.environ["PATH"] += os.pathsep + ffmpeg_path


# ------------------ HELPERS ------------------
def format_seconds(seconds: float) -> str:
    return f"{seconds:.2f} s"


def determine_device(option: str) -> str:
    if option == "CPU erzwingen":
        return "cpu"
    elif option == "CUDA erzwingen":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def check_ollama_status(base_url: str):
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        response.raise_for_status()
        data = response.json()

        models = []
        for m in data.get("models", []):
            name = m.get("name")
            if name:
                models.append(name)

        return True, models, None

    except requests.RequestException as e:
        return False, [], str(e)


def build_summary_prompt(transcript: str, style: str) -> str:
    style_map = {
        "Sachlich": "sachlich, klar, präzise",
        "Management": "managementtauglich, entscheidungsorientiert, knapp",
        "Besprechung": "wie eine saubere Besprechungsnotiz mit Fokus auf Ergebnisse",
        "Technisch": "technisch präzise und strukturiert"
    }
    style_text = style_map.get(style, "sachlich, klar, präzise")

    return f"""
WICHTIG: Antworte ausschließlich auf Deutsch.
Verwende KEIN Englisch.

Erstelle eine Zusammenfassung des folgenden Transkripts.

Vorgaben:
- Sprache: Deutsch (verpflichtend)
- Länge: ca. 450-600 Wörter (DIN A4)
- Stil: {style_text}
- Keine Wiederholungen
- Klar und strukturiert

Struktur:
1. Kurzüberblick
2. Zentrale Inhalte
3. Entscheidungen / Erkenntnisse
4. Offene Punkte / nächste Schritte

Transkript:
{transcript}
""".strip()


def summarize_with_ollama(
    transcript: str,
    model_name: str,
    style: str,
    base_url: str = "http://localhost:11434"
):
    prompt = build_summary_prompt(transcript, style)

    payload = {
        "model": model_name,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": "Du erstellst hochwertige deutsche Zusammenfassungen aus Transkripten."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "options": {
            "temperature": 0.2
        }
    }

    response = requests.post(
        f"{base_url}/api/chat",
        json=payload,
        timeout=1800
    )
    response.raise_for_status()
    data = response.json()

    summary_text = data["message"]["content"].strip()

    metrics = {
        "total_duration_ns": data.get("total_duration"),
        "load_duration_ns": data.get("load_duration"),
        "prompt_eval_count": data.get("prompt_eval_count"),
        "eval_count": data.get("eval_count"),
        "eval_duration_ns": data.get("eval_duration"),
    }

    return summary_text, metrics


def clear_gpu_memory():
    gc.collect()

    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def get_gpu_stats():
    if not torch.cuda.is_available():
        return None

    if PYNVML_AVAILABLE:
        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)

            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")

            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)

            return {
                "name": name,
                "mem_used_mb": round(mem.used / 1024**2, 1),
                "mem_total_mb": round(mem.total / 1024**2, 1),
                "mem_free_mb": round(mem.free / 1024**2, 1),
            }
        except Exception:
            pass

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,memory.free",
                "--format=csv,noheader,nounits"
            ],
            capture_output=True,
            text=True,
            timeout=3
        )

        if result.returncode == 0 and result.stdout.strip():
            line = result.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]

            return {
                "name": parts[0],
                "mem_used_mb": float(parts[1]),
                "mem_total_mb": float(parts[2]),
                "mem_free_mb": float(parts[3]),
            }
    except Exception:
        pass

    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        used_bytes = total_bytes - free_bytes

        return {
            "name": torch.cuda.get_device_name(0),
            "mem_used_mb": round(used_bytes / 1024**2, 1),
            "mem_total_mb": round(total_bytes / 1024**2, 1),
            "mem_free_mb": round(free_bytes / 1024**2, 1),
        }
    except Exception:
        return {
            "name": torch.cuda.get_device_name(0),
            "mem_used_mb": None,
            "mem_total_mb": None,
            "mem_free_mb": None,
        }


def read_uploaded_text_file(uploaded_file) -> str:
    try:
        raw = uploaded_file.getvalue()
        return raw.decode("utf-8", errors="ignore").strip()
    except Exception:
        return ""


VIDEO_EXTENSIONS = {"mp4", "mkv", "mov", "avi"}


# ------------------ SESSION STATE ------------------
defaults = {
    "full_text": "",
    "df_segments": None,
    "summary_text": "",
    "summary_metrics": None,
    "last_filename": "",
    "last_model": "",
    "last_language": "",
    "last_device": "",
    "timing_model_load": None,
    "timing_transcription": None,
    "timing_total": None,
    "uploaded_file_data": None,
    "uploaded_file_name": "",
    "is_transcribing": False,
    "transcription_error": "",
    "last_input_mode": "",
    "last_transcript_signature": "",
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ------------------ SIDEBAR ------------------
st.sidebar.header("⚙️ Einstellungen")

# ---------- TRANSKRIPTION ----------
st.sidebar.subheader("🎙️ Transkription (Whisper)")

model_size = st.sidebar.selectbox(
    "Whisper-Modell",
    ["base", "small", "medium"],
    index=1
)

st.sidebar.caption(
    "Steuert nur die Transkription.\n\n"
    "• base = schnell\n"
    "• small = guter Standard\n"
    "• medium = höhere Qualität, langsamer"
)

language = st.sidebar.text_input("Sprache (z. B. de, en)", value="de")

device_option = st.sidebar.selectbox(
    "Rechenmodus (nur Whisper)",
    ["Auto", "CPU erzwingen", "CUDA erzwingen"],
    index=0
)

device = determine_device(device_option)

st.sidebar.markdown(f"**Verwendetes Gerät (Whisper):** `{device}`")

if device == "cuda" and torch.cuda.is_available():
    st.sidebar.success("GPU wird für die Transkription genutzt")
else:
    st.sidebar.info("Transkription läuft auf CPU")

st.sidebar.markdown("---")

# ---------- GPU INFO ----------
st.sidebar.subheader("🖥️ GPU (Systemstatus)")

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    st.sidebar.markdown(f"**GPU erkannt:** `{gpu_name}`")

    gpu_stats = get_gpu_stats()
    if gpu_stats:
        used = gpu_stats.get("mem_used_mb")
        total = gpu_stats.get("mem_total_mb")
        free = gpu_stats.get("mem_free_mb")

        if used is not None and total is not None:
            st.sidebar.markdown(f"**VRAM:** {used:.0f} / {total:.0f} MB")

        if free is not None:
            st.sidebar.caption(f"Frei verfügbar: {free:.0f} MB")

            if free < 2000:
                st.sidebar.warning("Wenig freier VRAM – größere LLMs könnten problematisch sein")
            elif free < 4000:
                st.sidebar.info("Mittlerer freier VRAM verfügbar")
            else:
                st.sidebar.success("Genug freier VRAM für größere Modelle")
    else:
        st.sidebar.caption("VRAM-Infos konnten nicht gelesen werden")

    if st.sidebar.button("🧹 CUDA-Cache leeren", disabled=st.session_state.is_transcribing):
        clear_gpu_memory()
        st.sidebar.success("CUDA-Cache wurde geleert.")
        st.rerun()
else:
    st.sidebar.info("Keine CUDA-GPU verfügbar")

st.sidebar.markdown("---")

# ---------- LLM ----------
st.sidebar.subheader("🧠 Zusammenfassung (Ollama)")

ollama_base_url = st.sidebar.text_input(
    "Ollama Base URL",
    value="http://localhost:11434"
)

ollama_ok, ollama_models, ollama_error = check_ollama_status(ollama_base_url)

if ollama_ok:
    st.sidebar.success("Ollama erreichbar")
    st.sidebar.caption(
        "Das LLM läuft über Ollama. Falls eine kompatible GPU vorhanden ist, "
        "wird sie in der Regel automatisch genutzt."
    )

    preferred_order = [
        "gemma3:1b",
        "gemma2:2b",
        "gemma:4b",
        "gemma3:4b",
        "qwen2.5:7b",
        "llama3.1:8b",
        "gemma3:12b"
    ]

    sorted_models = sorted(
        ollama_models,
        key=lambda m: preferred_order.index(m) if m in preferred_order else 999
    )

    available_models = sorted_models if sorted_models else preferred_order

    ollama_model = st.sidebar.selectbox(
        "LLM-Modell",
        available_models,
        index=0
    )

    if "1b" in ollama_model or "2b" in ollama_model:
        st.sidebar.caption("✅ Sehr leichtgewichtig")
    elif "4b" in ollama_model:
        st.sidebar.caption("✅ Gut für 4 GB VRAM")
    elif "7b" in ollama_model or "8b" in ollama_model:
        st.sidebar.caption("⚖️ Gute Balance aus Qualität und Geschwindigkeit")
    elif "12b" in ollama_model:
        st.sidebar.caption("🔥 Hohe Qualität, benötigt deutlich mehr VRAM")

    if ollama_models:
        with st.sidebar.expander("Verfügbare Modelle anzeigen"):
            st.code("\n".join(ollama_models))

else:
    st.sidebar.error("Ollama nicht erreichbar")

    if ollama_error:
        st.sidebar.caption(ollama_error)

    ollama_model = st.sidebar.selectbox(
        "LLM-Modell",
        ["gemma3:1b", "gemma2:2b", "gemma3:4b"],
        index=1
    )

    st.sidebar.warning("Zusammenfassung aktuell deaktiviert")

summary_style = st.sidebar.selectbox(
    "Zusammenfassungsstil",
    ["Sachlich", "Management", "Besprechung", "Technisch"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "💡 Empfehlung:\n"
    "• Medien-Datei = Whisper + optional Ollama\n"
    "• Vorhandenes Transkript = direkt Ollama\n"
    "• GPU lohnt sich meist stärker fürs LLM als für Whisper"
)


# ------------------ MODEL CACHE ------------------
@st.cache_resource
def load_whisper_model(model_name: str, device_name: str):
    return whisper.load_model(model_name, device=device_name)


# ------------------ INPUT MODE ------------------
input_mode = st.radio(
    "Eingabequelle wählen",
    ["Medien-Datei", "Vorhandenes Transkript"],
    horizontal=True
)


# ------------------ MEDIA MODE ------------------
if input_mode == "Medien-Datei":
    uploaded_file_widget = st.file_uploader(
        "Audio- oder Video-Datei hochladen",
        type=["mp3", "wav", "m4a", "mpga", "mpeg", "mp4", "mkv", "mov", "avi"],
        key="media_uploader"
    )

    if uploaded_file_widget is not None:
        st.session_state.uploaded_file_data = uploaded_file_widget.getvalue()
        st.session_state.uploaded_file_name = uploaded_file_widget.name

    uploaded_file = st.session_state.uploaded_file_data
    uploaded_filename = st.session_state.uploaded_file_name

    if uploaded_file is not None and uploaded_filename:
        suffix = os.path.splitext(uploaded_filename)[1].lower().lstrip(".")

        if suffix in VIDEO_EXTENSIONS:
            st.subheader("🎬 Video-Vorschau")
            st.video(uploaded_file)
        else:
            st.subheader("🎧 Audio-Vorschau")
            st.audio(uploaded_file)

        st.success(f"Datei geladen: {uploaded_filename}")

        current_signature = (input_mode, uploaded_filename, model_size, language, device)
        last_signature = (
            st.session_state.last_input_mode,
            st.session_state.last_filename,
            st.session_state.last_model,
            st.session_state.last_language,
            st.session_state.last_device,
        )

        if current_signature != last_signature and st.session_state.last_filename:
            st.session_state.full_text = ""
            st.session_state.df_segments = None
            st.session_state.summary_text = ""
            st.session_state.summary_metrics = None
            st.session_state.timing_model_load = None
            st.session_state.timing_transcription = None
            st.session_state.timing_total = None
            st.session_state.transcription_error = ""

        if st.session_state.is_transcribing:
            st.info("Transkription läuft.")

        if st.session_state.transcription_error:
            st.error(f"Fehler bei der Transkription: {st.session_state.transcription_error}")

        if st.button("▶️ Transkribieren starten", disabled=st.session_state.is_transcribing):
            st.session_state.is_transcribing = True
            st.session_state.transcription_error = ""
            start_total = time.perf_counter()

            with st.spinner("Transkription läuft..."):
                suffix = os.path.splitext(uploaded_filename)[1] or ".mp3"

                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file)
                    temp_path = tmp.name

                try:
                    start_model = time.perf_counter()
                    model = load_whisper_model(model_size, device)
                    end_model = time.perf_counter()

                    use_fp16 = device == "cuda"

                    start_transcription = time.perf_counter()
                    result = model.transcribe(
                        temp_path,
                        language=language.strip() or None,
                        fp16=use_fp16
                    )
                    end_transcription = time.perf_counter()
                    end_total = time.perf_counter()

                    st.session_state.full_text = result["text"].strip()
                    st.session_state.df_segments = pd.DataFrame([
                        {
                            "start": round(seg["start"], 2),
                            "end": round(seg["end"], 2),
                            "text": seg["text"].strip(),
                        }
                        for seg in result["segments"]
                    ])

                    st.session_state.last_input_mode = input_mode
                    st.session_state.last_filename = uploaded_filename
                    st.session_state.last_model = model_size
                    st.session_state.last_language = language
                    st.session_state.last_device = device

                    st.session_state.timing_model_load = end_model - start_model
                    st.session_state.timing_transcription = end_transcription - start_transcription
                    st.session_state.timing_total = end_total - start_total
                    st.session_state.summary_text = ""
                    st.session_state.summary_metrics = None

                    st.success("Transkription abgeschlossen.")

                except Exception as e:
                    st.session_state.transcription_error = str(e)
                    st.error(f"Fehler bei der Transkription: {e}")

                finally:
                    st.session_state.is_transcribing = False
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

    else:
        st.info("Bitte lade eine Audio- oder Video-Datei hoch.")


# ------------------ TRANSCRIPT MODE ------------------
else:
    st.subheader("📄 Vorhandenes Transkript verwenden")

    transcript_file = st.file_uploader(
        "Transkriptdatei hochladen",
        type=["txt", "md"],
        key="transcript_uploader"
    )

    manual_transcript = st.text_area(
        "Oder Transkript direkt einfügen",
        height=300,
        key="manual_transcript_area"
    )

    transcript_text = ""
    transcript_signature = ""

    if transcript_file is not None:
        transcript_text = read_uploaded_text_file(transcript_file)
        transcript_signature = f"file::{transcript_file.name}::{len(transcript_text)}"
    elif manual_transcript.strip():
        transcript_text = manual_transcript.strip()
        transcript_signature = f"text::{len(transcript_text)}::{hash(transcript_text)}"

    if transcript_text:
        if (
            st.session_state.last_input_mode != input_mode
            or st.session_state.last_transcript_signature != transcript_signature
        ):
            st.session_state.full_text = transcript_text
            st.session_state.df_segments = None
            st.session_state.summary_text = ""
            st.session_state.summary_metrics = None
            st.session_state.timing_model_load = None
            st.session_state.timing_transcription = None
            st.session_state.timing_total = None
            st.session_state.transcription_error = ""
            st.session_state.last_input_mode = input_mode
            st.session_state.last_transcript_signature = transcript_signature
            st.session_state.last_filename = ""
            st.session_state.last_model = ""
            st.session_state.last_language = ""
            st.session_state.last_device = ""

        st.success("Transkript bereit. Du kannst direkt die Zusammenfassung erzeugen.")
    else:
        st.info("Bitte ein Transkript hochladen oder direkt Text einfügen.")


# ------------------ OUTPUT ------------------
if st.session_state.full_text:
    full_text = st.session_state.full_text
    df_segments = st.session_state.df_segments

    if st.session_state.timing_total is not None:
        st.subheader("📊 Rechenzeit")
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Modell laden",
            format_seconds(st.session_state.timing_model_load)
            if st.session_state.timing_model_load is not None else "-"
        )
        c2.metric(
            "Transkription",
            format_seconds(st.session_state.timing_transcription)
            if st.session_state.timing_transcription is not None else "-"
        )
        c3.metric(
            "Gesamtzeit",
            format_seconds(st.session_state.timing_total)
            if st.session_state.timing_total is not None else "-"
        )

    st.subheader("📄 Vollständiges Transkript")
    st.text_area("Text", full_text, height=250)

    if st.button("📝 Zusammenfassung mit Ollama erzeugen"):
        if not ollama_ok:
            st.error("Ollama ist aktuell nicht erreichbar.")
        else:
            with st.spinner("Zusammenfassung wird erstellt..."):
                try:
                    summary_text, summary_metrics = summarize_with_ollama(
                        transcript=full_text,
                        model_name=ollama_model,
                        style=summary_style,
                        base_url=ollama_base_url
                    )
                    st.session_state.summary_text = summary_text
                    st.session_state.summary_metrics = summary_metrics
                    st.success("Zusammenfassung erstellt.")
                except requests.RequestException as e:
                    st.error(f"Ollama ist nicht erreichbar oder antwortet nicht korrekt: {e}")

    if st.session_state.summary_text:
        st.subheader("📝 Zusammenfassung")
        st.text_area("Zusammenfassung", st.session_state.summary_text, height=400)

        metrics = st.session_state.summary_metrics or {}
        total_ns = metrics.get("total_duration_ns")
        eval_count = metrics.get("eval_count")
        prompt_eval_count = metrics.get("prompt_eval_count")

        c4, c5, c6 = st.columns(3)
        c4.metric(
            "LLM Gesamtzeit",
            format_seconds(total_ns / 1_000_000_000) if total_ns else "-"
        )
        c5.metric(
            "Prompt-Tokens",
            str(prompt_eval_count) if prompt_eval_count is not None else "-"
        )
        c6.metric(
            "Output-Tokens",
            str(eval_count) if eval_count is not None else "-"
        )

        st.download_button(
            "⬇️ Zusammenfassung als TXT",
            data=st.session_state.summary_text,
            file_name="summary_din_a4.txt",
            mime="text/plain"
        )

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "⬇️ Download als TXT",
            data=full_text,
            file_name="transcript.txt",
            mime="text/plain"
        )

    with col2:
        csv_full = pd.DataFrame([{"text": full_text}]).to_csv(index=False)
        st.download_button(
            "⬇️ Download CSV (gesamt)",
            data=csv_full,
            file_name="transcript.csv",
            mime="text/csv"
        )

    if df_segments is not None and not df_segments.empty:
        st.subheader("⏱️ Segmente")
        st.dataframe(df_segments, use_container_width=True)

        csv_segments = df_segments.to_csv(index=False)
        st.download_button(
            "⬇️ Download CSV (Segmente)",
            data=csv_segments,
            file_name="transcript_segments.csv",
            mime="text/csv"
        )

st.markdown("---")
st.caption("Lokale Whisper-Transkription + lokale Ollama-Zusammenfassung")