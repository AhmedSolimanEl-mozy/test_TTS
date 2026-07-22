import os
import sys
import tempfile
import threading
from dotenv import load_dotenv
import speech_recognition as sr
from flask import Flask, render_template, Response, jsonify, request
from transcribe import get_model

sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables from .env file if present
load_dotenv()

# Set Hugging Face token from environment variable
os.environ.setdefault("HF_TOKEN", os.getenv("HF_TOKEN", ""))

app = Flask(__name__)

# Initialize model once
print("Initializing default model (QwenCleo-ASR)...")
global_model = get_model("qwencleo")



@app.route('/')
def index():
    return render_template('index.html')

@app.route('/set_model', methods=['POST'])
def set_model():
    global global_model
    data = request.json
    model_name = data.get('model', 'qwencleo')
    model_size = data.get('model_size', 'large-v3')
    
    try:
        print(f"Switching model to {model_name} (size: {model_size})...")
        new_model = get_model(model_name, model_size)
        global_model = new_model
        return jsonify({"status": "success", "message": f"Switched to {model_name}"})
    except Exception as e:
        print(f"Error switching model: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/transcribe_chunk', methods=['POST'])
def transcribe_chunk():
    if 'audio' not in request.files:
        return jsonify({"error": "No audio file provided"}), 400
    
    audio_file = request.files['audio']
    if audio_file.filename == '':
        return jsonify({"error": "Empty file"}), 400

    temp_dir = tempfile.gettempdir()
    # MediaRecorder typically sends webm or ogg
    temp_audio_path = os.path.join(temp_dir, "webapp_client_chunk.webm")
    temp_wav_path = os.path.join(temp_dir, "webapp_client_chunk.wav")
    
    try:
        audio_file.save(temp_audio_path)
        
        import subprocess
        subprocess.run(
            ["ffmpeg", "-y", "-i", temp_audio_path, "-ar", "16000", "-ac", "1", temp_wav_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        
        transcript = global_model.transcribe(temp_wav_path)
        return jsonify({"transcript": transcript})
    except Exception as e:
        print(f"Error transcribing chunk: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Threaded=True is important for handling SSE properly while keeping UI responsive
    app.run(host='0.0.0.0', port=5000, threaded=True, debug=True, use_reloader=False)
