import csv
import gc
import os
import shutil
import tempfile
import time
from pathlib import Path

import requests
import torch
import whisper

# v3.3 mit alternativen Zusammenfassungsanweisungen

# =========================================================
# KONFIGURATION
# =========================================================
BASE_DIR = Path(".").resolve()

INPUT_DIR = BASE_DIR / "10_inputs"
TRANSCRIPT_DIR = BASE_DIR / "20_transcripts"
SUMMARY_DIR = BASE_DIR / "30_summary"

whisper_mdl = "medium"        # "small", "medium", "large"
sprache = "de"
rechenmodus = "auto"          # "auto", "cpu", "cuda"

LLM_mdl = "phi4-mini:latest"
OLLAMA_BASE_URL = "http://localhost:11434"

# Optional: eigene Anweisungen fuer die LLM-Zusammenfassung.
# Erlaubt sind None, ein Textblock, eine Liste von Vorgaben oder ein Dict.
# SUMMARY_INSTRUCTIONS: str | list[str] | tuple[str, ...] | dict[str, str] | None = None

# Beispiel:
SUMMARY_INSTRUCTIONS = {
     "Ziel": "ca. 250 Woerter",
     "Stil": "knapp, sachlich, mit Fokus auf Entscheidungen",
     "Struktur": "fasse die Schwerpunkte und THemen der verschiedenen Teilnehmer zusammen",
}

'''SUMMARY_INSTRUCTIONS = {
"fass die Konversation zusammen, Fokussiere dich dabei auf die Schritte, die zur Installation der Software notwendig sind, und notiere sie chronologisch"
}'''


AUDIO_VIDEO_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".mpga", ".mpeg",
    ".mp4", ".mkv", ".mov", ".avi", ".flac", ".ogg", ".webm"
}


# =========================================================
# HILFSFUNKTIONEN
# =========================================================
def format_seconds(seconds: float) -> str:
    return f"{seconds:.2f} s"


def determine_device(mode: str) -> str:
    mode = (mode or "auto").strip().lower()

    if mode == "cpu":
        return "cpu"
    if mode == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"

    return "cuda" if torch.cuda.is_available() else "cpu"


def clear_vram() -> None:
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    print("✓ VRAM / CUDA-Cache geleert")


def check_ollama_status(base_url: str) -> tuple[bool, list[str], str | None]:
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=10)
        response.raise_for_status()
        data = response.json()

        models = [
            model.get("name")
            for model in data.get("models", [])
            if model.get("name")
        ]

        return True, models, None

    except requests.RequestException as exc:
        return False, [], str(exc)


def setup_ffmpeg() -> str | None:
    # 1. System-PATH prüfen
    ffmpeg_binary = shutil.which("ffmpeg")
    if ffmpeg_binary:
        return ffmpeg_binary

    # 2. Lokaler Windows-Pfad
    local_ffmpeg = Path("./ffmpeg/bin/ffmpeg.exe").resolve()

    if local_ffmpeg.exists():
        ffmpeg_dir = str(local_ffmpeg.parent)

        # PATH erweitern
        os.environ["PATH"] += os.pathsep + ffmpeg_dir

        return str(local_ffmpeg)

    return None


def build_summary_prompt(
    transcript: str,
    instructions: str | list[str] | tuple[str, ...] | dict[str, str] | None = None
) -> str:

    default_instructions = """
- Ziel: ca. 450 bis 600 Wörter
- Stil: sachlich, klar, präzise
- Keine unnötigen Wiederholungen
- Wichtige Inhalte priorisieren
- Falls vorhanden: Entscheidungen, offene Punkte und nächste Schritte separat benennen
- Schreibe gut lesbar mit Zwischenüberschriften

Struktur:
1. Kurzüberblick
2. Zentrale Inhalte
3. Entscheidungen / Erkenntnisse
4. Offene Punkte / nächste Schritte
""".strip()

    if instructions is None:
        instruction_block = default_instructions
    elif isinstance(instructions, str):
        instruction_block = instructions.strip()
    elif isinstance(instructions, dict):
        instruction_lines = []

        for key, value in instructions.items():
            key_text = str(key).strip()
            value_text = str(value).strip()

            if not value_text:
                continue

            if key_text:
                instruction_lines.append(f"- {key_text}: {value_text}")
            else:
                instruction_lines.append(f"- {value_text}")

        instruction_block = "\n".join(instruction_lines)
    else:
        instruction_block = "\n".join(
            f"- {str(item).strip()}"
            for item in instructions
            if str(item).strip()
        )

    if not instruction_block:
        instruction_block = default_instructions

    return f"""
Erstelle aus dem folgenden Transkript eine gut lesbare Zusammenfassung in deutscher Sprache.

Vorgaben:
{instruction_block}

Transkript:
{transcript}
""".strip()

def summarize_with_ollama(
    transcript: str,
    model_name: str,
    base_url: str,
    instructions: str | list[str] | tuple[str, ...] | dict[str, str] | None = None
) -> tuple[str, dict]:
    payload = {
        "model": model_name,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Du antwortest ausschließlich auf Deutsch. "
                    "Jede Ausgabe muss vollständig auf Deutsch sein. "
                    "Verwende kein Englisch."
                ),
            },
            {
                "role": "user",
                "content": build_summary_prompt(
                    transcript,
                    instructions=instructions
                ),
            },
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

    summary_text = data.get("message", {}).get("content", "").strip()

    metrics = {
        "total_duration_ns": data.get("total_duration"),
        "load_duration_ns": data.get("load_duration"),
        "prompt_eval_count": data.get("prompt_eval_count"),
        "eval_count": data.get("eval_count"),
        "eval_duration_ns": data.get("eval_duration"),
    }

    return summary_text, metrics


def safe_extract_text(result: dict) -> str:
    return (result.get("text") or "").strip()


def safe_extract_segments(result: dict) -> list[dict]:
    return result.get("segments") or []


def write_text_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def write_segments_csv(path: Path, segments: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["start", "end", "text"])

        for seg in segments:
            writer.writerow([
                round(seg.get("start", 0.0), 2),
                round(seg.get("end", 0.0), 2),
                (seg.get("text") or "").strip()
            ])


def load_whisper_model(model_name: str, device_name: str):
    return whisper.load_model(model_name, device=device_name)


# =========================================================
# HAUPTPROGRAMM
# =========================================================
def main() -> None:
    ffmpeg_binary = setup_ffmpeg()
    if not ffmpeg_binary:
        raise FileNotFoundError(
            "ffmpeg wurde nicht gefunden. Erwartet unter ./ffmpeg/bin "
            "oder im System-PATH."
        )

    if not INPUT_DIR.exists() or not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Quellordner nicht gefunden: {INPUT_DIR}")

    TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    device = determine_device(rechenmodus)
    use_fp16 = device == "cuda"

    print("=========================================================")
    print("Pipeline gestartet")
    print(f"Input-Ordner      : {INPUT_DIR}")
    print(f"Transcripts-Ordner: {TRANSCRIPT_DIR}")
    print(f"Summary-Ordner    : {SUMMARY_DIR}")
    print(f"Whisper-Modell    : {whisper_mdl}")
    print(f"Sprache           : {sprache}")
    print(f"Rechenmodus       : {rechenmodus} -> {device}")

    if device == "cuda":
        print(f"GPU               : {torch.cuda.get_device_name(0)}")

    print(f"LLM-Modell        : {LLM_mdl}")
    print("=========================================================")

    ollama_ok, ollama_models, ollama_error = check_ollama_status(OLLAMA_BASE_URL)

    if not ollama_ok:
        print(f"[WARNUNG] Ollama nicht erreichbar: {ollama_error}")
        print("[WARNUNG] Es werden nur Transkripte erzeugt.")
    elif LLM_mdl not in ollama_models:
        print(f"[WARNUNG] Ollama-Modell '{LLM_mdl}' nicht gefunden.")
        print("[WARNUNG] Es werden nur Transkripte erzeugt.")
        ollama_ok = False

    files = sorted(
        path for path in INPUT_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_VIDEO_EXTENSIONS
    )

    if not files:
        print("Keine verarbeitbaren Audio-/Video-Dateien gefunden.")
        return

    print("Lade Whisper-Modell ...")
    t0_model = time.perf_counter()
    model = load_whisper_model(whisper_mdl, device)
    t1_model = time.perf_counter()
    print(f"Whisper-Modell geladen in {format_seconds(t1_model - t0_model)}")
    print()

    success_count = 0
    error_count = 0

    # =====================================================
    # SCHRITT 1: ALLE MEDIA-DATEIEN TRANSKRIBIEREN
    # =====================================================
    for index, input_file in enumerate(files, start=1):
        print("---------------------------------------------------------")
        print(f"[{index}/{len(files)}] Transkribiere: {input_file.name}")

        file_start = time.perf_counter()

        transcript_txt = TRANSCRIPT_DIR / f"{input_file.stem}_transcript.txt"
        segments_csv = TRANSCRIPT_DIR / f"{input_file.stem}_segments.csv"

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=input_file.suffix) as tmp:
                temp_path = tmp.name
                with input_file.open("rb") as src:
                    shutil.copyfileobj(src, tmp)

            transcribe_start = time.perf_counter()

            try:
                result = model.transcribe(
                    temp_path,
                    language=sprache.strip() or None,
                    fp16=use_fp16,
                    task="transcribe",
                    verbose=False
                )

            except RuntimeError as exc:
                error_msg = str(exc)

                if "cannot reshape tensor of 0 elements" in error_msg:
                    print("[WARNUNG] CUDA/Audio-Problem erkannt. Fallback auf CPU ...")

                    fallback_model = load_whisper_model(whisper_mdl, "cpu")

                    result = fallback_model.transcribe(
                        temp_path,
                        language=None,
                        fp16=False,
                        task="transcribe",
                        verbose=False
                    )

                    del fallback_model
                    clear_vram()
                else:
                    raise

            transcribe_end = time.perf_counter()

            transcript_text = safe_extract_text(result)
            transcript_segments = safe_extract_segments(result)

            if not transcript_text and not transcript_segments:
                raise RuntimeError("Kein verwertbarer Audioinhalt gefunden.")

            write_text_file(transcript_txt, transcript_text)
            write_segments_csv(segments_csv, transcript_segments)

            print(f"✓ Transkript gespeichert : {transcript_txt}")
            print(f"✓ Segmente gespeichert   : {segments_csv}")
            print(f"  Transkriptionszeit     : {format_seconds(transcribe_end - transcribe_start)}")
            print(f"✓ Gesamtzeit Datei       : {format_seconds(time.perf_counter() - file_start)}")

            success_count += 1

        except Exception as exc:
            error_count += 1
            print(f"[FEHLER] {input_file.name}: {exc}")

        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    # =====================================================
    # SCHRITT 2: WHISPER ENTLADEN UND VRAM FREIGEBEN
    # =====================================================
    print()
    print("=========================================================")
    print("Transkription abgeschlossen. Entlade Whisper-Modell ...")

    del model
    clear_vram()

    # =====================================================
    # SCHRITT 3: TXT-TRANSKRIPTE MIT OLLAMA ZUSAMMENFASSEN
    # =====================================================
    if ollama_ok:
        transcript_files = sorted(TRANSCRIPT_DIR.glob("*_transcript.txt"))

        print("=========================================================")
        print("Starte Zusammenfassungen mit Ollama")
        print(f"Gefundene Transkripte: {len(transcript_files)}")
        print("=========================================================")

        for index, transcript_file in enumerate(transcript_files, start=1):
            print("---------------------------------------------------------")
            print(f"[{index}/{len(transcript_files)}] Zusammenfassung: {transcript_file.name}")

            summary_txt = SUMMARY_DIR / transcript_file.name.replace(
                "_transcript.txt",
                "_summary.txt"
            )

            try:
                transcript_text = transcript_file.read_text(encoding="utf-8").strip()

                if not transcript_text:
                    print("[WARNUNG] Leeres Transkript übersprungen.")
                    continue

                summary_start = time.perf_counter()

                summary_text, summary_metrics = summarize_with_ollama(
                    transcript=transcript_text,
                    model_name=LLM_mdl,
                    base_url=OLLAMA_BASE_URL,
                    instructions=SUMMARY_INSTRUCTIONS
                )

                summary_end = time.perf_counter()

                if summary_text:
                    write_text_file(summary_txt, summary_text)
                    print(f"✓ Zusammenfassung gespeichert: {summary_txt}")
                    print(f"  LLM-Zeit                   : {format_seconds(summary_end - summary_start)}")

                    total_ns = summary_metrics.get("total_duration_ns")
                    if total_ns:
                        print(f"  Ollama intern              : {format_seconds(total_ns / 1_000_000_000)}")
                else:
                    print("[WARNUNG] Ollama hat keine Zusammenfassung zurückgegeben.")

            except Exception as exc:
                print(f"[FEHLER] Zusammenfassung fehlgeschlagen für {transcript_file.name}: {exc}")

    print()
    print("=========================================================")
    print("Pipeline abgeschlossen")
    print(f"Transkription erfolgreich : {success_count}")
    print(f"Transkriptionsfehler      : {error_count}")
    print(f"Transkripte               : {TRANSCRIPT_DIR}")
    print(f"Zusammenfassungen         : {SUMMARY_DIR}")
    print("=========================================================")


if __name__ == "__main__":
    main()
