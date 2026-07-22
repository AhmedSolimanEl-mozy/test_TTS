import time
from .base import BaseSTTModel


class HFPipelineSTT(BaseSTTModel):
    """
    STT model backend that uses HuggingFace transformers pipeline directly.
    Supports any model on HuggingFace Hub regardless of architecture,
    as long as it's compatible with the 'automatic-speech-recognition' task.
    """

    def __init__(self, model_id: str, device: str = "cpu", token: str = None):
        try:
            from transformers import pipeline
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")

        print(f"Loading {model_id} via HuggingFace pipeline...")
        self.model_id = model_id
        self.pipe = pipeline(
            task="automatic-speech-recognition",
            model=model_id,
            device=device,
            token=token,
            chunk_length_s=30,
            trust_remote_code=True,
        )

    def transcribe(self, audio_path: str) -> str:
        print(f"Starting transcription of {audio_path}...")
        start_time = time.time()

        result = self.pipe(audio_path)

        text = result.get("text", "").strip() if isinstance(result, dict) else ""
        print(f"Transcription completed in {time.time() - start_time:.2f} seconds.")
        return text
