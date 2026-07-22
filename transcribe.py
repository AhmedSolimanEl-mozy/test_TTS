import os
import sys
import argparse
from dotenv import load_dotenv
from models import FasterWhisperSTT, HFPipelineSTT, QwenCleoSTT

sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables from .env file if present
load_dotenv()

# Set Hugging Face token from environment variable
os.environ.setdefault("HF_TOKEN", os.getenv("HF_TOKEN", ""))

def get_model(model_name: str, model_size: str = "large-v3"):
    """Factory function to get the requested STT model."""
    if model_name == "faster-whisper":
        return FasterWhisperSTT(model_size=model_size, device="cpu", compute_type="int8")
    elif model_name == "cohere":
        token = os.environ.get("HF_TOKEN", "")
        return HFPipelineSTT(model_id="CohereLabs/cohere-transcribe-arabic-07-2026", device="cpu", token=token)
    elif model_name == "qwencleo":
        return QwenCleoSTT()
    else:
        raise ValueError(f"Unknown model: {model_name}")

def main():
    parser = argparse.ArgumentParser(description="Transcribe audio using different STT models.")
    parser.add_argument("--audio", type=str, default="recara.mp3", help="Path to the audio file.")
    parser.add_argument("--model", type=str, default="faster-whisper", choices=["faster-whisper", "cohere", "qwencleo"], help="STT model to use.")
    parser.add_argument("--model-size", type=str, default="large-v3", help="Size of the whisper model (e.g. large-v3, large-v3-turbo)")
    parser.add_argument("--output", type=str, default=None, help="Path to save the transcription. Defaults to <model_name>_transcript.txt")
    
    args = parser.parse_args()

    audio_file = args.audio
    if not os.path.exists(audio_file):
        print(f"Error: The file {audio_file} was not found.")
        sys.exit(1)

    output_file = args.output if args.output else f"{args.model}_transcript.txt"

    try:
        # Initialize the selected model
        model = get_model(args.model, args.model_size)
    except ValueError as e:
        print(e)
        sys.exit(1)
        
    # Run transcription
    transcript = model.transcribe(audio_file)
    
    # Save output
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(transcript)

    print(f"Transcript saved to {output_file}")

if __name__ == "__main__":
    main()
