import os
import sys
import tempfile
import argparse
import speech_recognition as sr
from models import FasterWhisperSTT

sys.stdout.reconfigure(encoding='utf-8')

# Set Hugging Face token from environment variable
os.environ.setdefault("HF_TOKEN", os.getenv("HF_TOKEN", ""))

def main():
    parser = argparse.ArgumentParser(description="Real-time STT using faster-whisper.")
    parser.add_argument("--model-size", type=str, default="large-v3", help="Size of the whisper model")
    parser.add_argument("--device", type=str, default="cpu", help="Device to run on (cpu, cuda)")
    parser.add_argument("--compute", type=str, default="int8", help="Compute type (int8, float16)")
    parser.add_argument("--energy-threshold", type=int, default=1000, help="Energy level for mic to detect")
    parser.add_argument("--dynamic-energy", action="store_true", default=True, help="Enable dynamic energy threshold (default: True)")
    
    args = parser.parse_args()

    print("Initializing model...")
    try:
        model = FasterWhisperSTT(
            model_size=args.model_size, 
            device=args.device, 
            compute_type=args.compute
        )
    except Exception as e:
        print(f"Error initializing model: {e}")
        sys.exit(1)

    r = sr.Recognizer()
    r.energy_threshold = args.energy_threshold
    r.dynamic_energy_threshold = args.dynamic_energy


    # Use a temporary file to save each audio chunk before transcription
    temp_dir = tempfile.gettempdir()
    temp_audio_file = os.path.join(temp_dir, "stt_temp_chunk.wav")

    print("\n" + "="*50)
    print("Ready to transcribe! Speak into your microphone.")
    print("Press Ctrl+C to stop.")
    print("="*50 + "\n")

    with sr.Microphone() as source:
        # Adjust for ambient noise briefly before starting
        if args.dynamic_energy:
            print("Adjusting for ambient noise...")
            r.adjust_for_ambient_noise(source, duration=1)
            print(f"Set minimum energy threshold to {r.energy_threshold}")

        try:
            while True:
                print("Listening...")
                try:
                    # timeout limits how long we wait for speech to start
                    # phrase_time_limit limits the max duration of speech
                    audio_data = r.listen(source, timeout=5, phrase_time_limit=10)
                except sr.WaitTimeoutError:
                    # Ignore timeout, just loop back
                    continue
                
                print("Processing speech chunk...")
                # Save the audio data to a temporary wav file
                with open(temp_audio_file, "wb") as f:
                    f.write(audio_data.get_wav_data())
                
                # Transcribe the audio chunk
                transcript = model.transcribe(temp_audio_file)
                if transcript.strip():
                    print(f"\n[You]: {transcript}\n")
                
        except KeyboardInterrupt:
            print("\nStopping real-time transcription.")
        except Exception as e:
            print(f"\nAn error occurred: {e}")
        finally:
            if os.path.exists(temp_audio_file):
                os.remove(temp_audio_file)

if __name__ == "__main__":
    main()
