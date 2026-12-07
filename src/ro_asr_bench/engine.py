"""Transcription through faster-whisper, with identical decoding settings for every model."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

DECODING = {
    "language": "ro",
    "beam_size": 5,
    "temperature": 0.0,  # no sampling fallback: runs are repeatable
    "condition_on_previous_text": False,
    "without_timestamps": True,  # fine-tuned checkpoints are often trained without timestamps
}


def _add_cuda_dlls() -> None:
    """Windows does not search the pip-installed NVIDIA libraries by itself."""
    if sys.platform != "win32":
        return
    for folder in (Path(sys.prefix) / "Lib/site-packages/nvidia").glob("*/bin"):
        os.add_dll_directory(str(folder))
        os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"


class Transcriber:
    def __init__(self, model: str, device: str = "cuda") -> None:
        _add_cuda_dlls()
        from faster_whisper import WhisperModel

        self._model = WhisperModel(model, device=device, compute_type="float16" if device == "cuda" else "int8")

    def __call__(self, audio: np.ndarray) -> tuple[str, float]:
        """Text and its mean token log-probability (the model's own confidence)."""
        segments = list(self._model.transcribe(audio, **DECODING)[0])
        if not segments:
            return "", -10.0
        weights = [max(len(s.tokens), 1) for s in segments]
        confidence = float(np.average([s.avg_logprob for s in segments], weights=weights))
        return " ".join(s.text.strip() for s in segments), confidence
