"""English speech synthesis (MMS-TTS, VITS) for the tutor's "listen" button. Runs offline."""

import threading

import numpy as np

from .config import DEVICE, ENGLISH_TTS_MODEL


class Synthesizer:
    def __init__(self, model_name: str = ENGLISH_TTS_MODEL, device: str = None):
        self.model_name = model_name
        self.device = device or DEVICE
        self._loaded = None
        self._lock = threading.Lock()

    def speak(self, text: str):
        """Returns (float32 wave, sample rate); an empty wave if nothing can be pronounced."""
        import torch
        from transformers import AutoTokenizer, VitsModel

        with self._lock:
            if self._loaded is None:
                device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
                self._loaded = (AutoTokenizer.from_pretrained(self.model_name),
                                VitsModel.from_pretrained(self.model_name).to(device).eval(), device)
            tok, model, device = self._loaded
            inputs = tok(text, return_tensors="pt")
            rate = model.config.sampling_rate
            if inputs["input_ids"].shape[-1] < 2:
                return np.zeros(0, dtype=np.float32), rate
            torch.manual_seed(0)  # the same text always sounds the same
            with torch.no_grad():
                wave = model(**inputs.to(device)).waveform[0].float().cpu().numpy()
        return wave.astype(np.float32), rate
