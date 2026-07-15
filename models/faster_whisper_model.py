import time
from faster_whisper import WhisperModel
from .base import BaseSTTModel

class FasterWhisperSTT(BaseSTTModel):
    def __init__(self, model_size="large-v3", device="cpu", compute_type="int8"):
        print(f"Loading {model_size} model...")
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, audio_path: str) -> str:
        print(f"Starting transcription of {audio_path}...")
        start_time = time.time()
        
        segments, info = self.model.transcribe(
            audio_path, 
            beam_size=10, 
            condition_on_previous_text=False
        )

        print(f"Detected primary language '{info.language}' with probability {info.language_probability:.2f}")
        print("-" * 50)

        full_transcript = []
        for segment in segments:
            line = f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text.strip()}"
            print(line)
            full_transcript.append(segment.text.strip())

        print("-" * 50)
        print(f"Transcription completed in {time.time() - start_time:.2f} seconds.")
        
        return "\n".join(full_transcript)
