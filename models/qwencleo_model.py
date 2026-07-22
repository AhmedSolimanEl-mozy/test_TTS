import time
from .base import BaseSTTModel

class QwenCleoSTT(BaseSTTModel):
    """
    STT model backend that uses the QwenCleo-ASR package.
    """

    def __init__(self):
        try:
            from qwencleo_asr import QwenCleoASR
        except ImportError:
            raise ImportError("Please install qwencleo-asr: pip install qwencleo-asr")

        print("Loading QwenCleo-ASR model...")
        self.asr = QwenCleoASR()

    def transcribe(self, audio_path: str) -> str:
        print(f"Starting transcription of {audio_path} with QwenCleo-ASR...")
        start_time = time.time()

        result = self.asr.transcribe(audio_path)
        
        # Result has a `.text` attribute according to docs
        text = result.text.strip() if hasattr(result, 'text') else str(result)
        print(f"Transcription completed in {time.time() - start_time:.2f} seconds.")
        return text
