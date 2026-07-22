# Arabic Real-Time Speech-to-Text (STT) System 🎙️✨

A modular, real-time Arabic Speech-to-Text system featuring both web-based streaming (via SSE) and terminal-based interactive transcription. It leverages state-of-the-art models such as `CohereLabs/cohere-transcribe-arabic-07-2026` via Hugging Face pipelines and CTranslate2-optimized `faster-whisper`.

---

## 🚀 Key Features

*   **Arabic Web Interface (Flask)**: Modern Web UI with real-time text streaming from microphone using Server-Sent Events (SSE).
*   **Console Real-time STT**: CLI tool that transcribes microphone inputs on-the-fly.
*   **Audio File Transcribing**: Command-line utility to transcribe pre-recorded audio files (e.g., MP3/WAV) to text.
*   **Plug-and-Play Backends**: Modular architecture supporting both native Hugging Face pipelines and optimized CTranslate2 `faster-whisper` engines.
*   **Dynamic Thresholding**: Automatic adjustment for ambient noise in microphone inputs.

---

## 📁 Project Structure

```text
test_TTS/
├── app.py                   # Flask Web Application entry point (uses HF Cohere Arabic model)
├── realtime.py              # CLI utility for real-time console transcription (uses faster-whisper)
├── transcribe.py            # CLI utility for transcribing audio files
├── recara.mp3               # Sample Arabic audio file
├── requirements.txt         # Project dependencies
├── .env.example             # Template for Hugging Face configuration
├── .env                     # Local environment variables containing your HF token (git-ignored)
├── templates/
│   └── index.html           # RTL Arabic Web UI styled using Google Tajawal font
└── models/                  # Core model wrappers and abstractions
    ├── __init__.py          # Model package index
    ├── base.py              # Base abstract class for STT models (BaseSTTModel)
    ├── hf_pipeline_model.py # Hugging Face Pipeline STT implementation (HFPipelineSTT)
    └── faster_whisper_model.py # faster-whisper (CTranslate2) implementation (FasterWhisperSTT)
```

---

## 🛠️ Installation & Setup

### 1. Prerequisites (Microphone Support)
Since the system records audio from your microphone, ensure `pyaudio` dependencies are installed:

#### Linux (WSL/Ubuntu):
```bash
sudo apt-get update
sudo apt-get install portaudio19-dev python3-pyaudio ffmpeg
```

#### Windows:
Pyaudio should install directly via pip, or you can download the appropriate pre-compiled wheel.

---

### 2. Install Python Dependencies
Install the required packages using pip:
```bash
pip install -r requirements.txt
```

---

### 3. Environment Variables (`.env`)
The system requires a Hugging Face token to load the private/restricted `CohereLabs/cohere-transcribe-arabic-07-2026` model.

A `.env` file has been created for you with your active Hugging Face token:
```env
HF_TOKEN=hf_your_huggingface_token_here
```

---

## 🎮 How to Run

### Option A: Real-Time Web Application (Flask)
Runs the web interface on `http://localhost:5000` using the Cohere Arabic ASR model.
```bash
python app.py
```
Open your browser and navigate to `http://localhost:5000`. Click allow on the microphone prompt and speak Arabic.

### Option B: Real-Time CLI Transcription
Starts a session directly inside your terminal using `faster-whisper`.
```bash
python realtime.py --model-size large-v3 --device cpu
```
*Options:*
*   `--model-size`: Whisper model size (e.g. `tiny`, `base`, `small`, `medium`, `large-v3`).
*   `--device`: Device to run on (`cpu` or `cuda`).
*   `--compute`: Compute type (`int8` or `float16`).

### Option C: Transcribe an Audio File
Transcribes a local file (defaults to `recara.mp3`):
```bash
python transcribe.py --audio recara.mp3 --model faster-whisper
```
The transcription text will be output to `<model_name>_transcript.txt` in the root folder.
