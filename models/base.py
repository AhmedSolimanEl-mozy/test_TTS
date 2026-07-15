from abc import ABC, abstractmethod

class BaseSTTModel(ABC):
    @abstractmethod
    def transcribe(self, audio_path: str) -> str:
        """
        Transcribe an audio file to text.
        
        Args:
            audio_path (str): The path to the audio file.
            
        Returns:
            str: The transcribed text.
        """
        pass
