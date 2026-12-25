"""The Khmer ASR engine: everything between raw audio and text, in this package.

    audio -> resample to 16 kHz (resample.py) -> 80-dim log-mel features (features.py)
          -> streaming encoder / decoder / joiner ONNX models (engine.py) -> tokens -> text

Only numpy and onnxruntime are needed. There is no other speech library underneath.
"""
from .engine import Recognizer

__all__ = ["Recognizer"]
