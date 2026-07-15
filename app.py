import os
import sys
import tempfile
import threading
import speech_recognition as sr
from flask import Flask, render_template, Response, jsonify
from models import FasterWhisperSTT, HFPipelineSTT

sys.stdout.reconfigure(encoding='utf-8')

# Set Hugging Face token from environment variable
os.environ.setdefault("HF_TOKEN", os.getenv("HF_TOKEN", ""))

app = Flask(__name__)

# Initialize model once
HF_TOKEN = os.environ["HF_TOKEN"]
print("Initializing Cohere Transcribe Arabic model...")
model = HFPipelineSTT(
    model_id="CohereLabs/cohere-transcribe-arabic-07-2026",
    device="cpu",
    token=HF_TOKEN,
)

# Global flags and objects
is_listening = False
r = sr.Recognizer()
r.dynamic_energy_threshold = True

def get_transcriptions():
    global is_listening
    is_listening = True
    temp_dir = tempfile.gettempdir()
    temp_audio_file = os.path.join(temp_dir, "webapp_stt_temp_chunk.wav")
    
    with sr.Microphone() as source:
        print("Adjusting for ambient noise...")
        r.adjust_for_ambient_noise(source, duration=1)
        
        while is_listening:
            try:
                # print("Listening (Web)...")
                audio_data = r.listen(source, timeout=5, phrase_time_limit=10)
                
                # Save chunk
                with open(temp_audio_file, "wb") as f:
                    f.write(audio_data.get_wav_data())
                
                # Transcribe
                transcript = model.transcribe(temp_audio_file)
                if transcript.strip():
                    # SSE format requires "data: <content>\n\n"
                    # We escape newlines to keep it one data block or just send plain text
                    safe_text = transcript.replace("\n", " ")
                    yield f"data: {safe_text}\n\n"
                    
            except sr.WaitTimeoutError:
                continue
            except Exception as e:
                print(f"Error in transcription loop: {e}")
                continue

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/stream')
def stream():
    return Response(get_transcriptions(), mimetype='text/event-stream')

if __name__ == '__main__':
    # Threaded=True is important for handling SSE properly while keeping UI responsive
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=True, use_reloader=False)
