"""khmer-asr: កម្មវិធីស្គាល់សំឡេងភាសាខ្មែរដោយស្វ័យប្រវត្តិ (Real-time Khmer ASR)."""
from .khmer_words import split_words
from .recognizer import (DEFAULT_REPO, KhmerASR, ModelFiles, Result, Segment, Stream,
                         default_repo, download_model, find_model_files)
from .text import cer, normalize_text
from .words import Word

__version__ = "0.1.2"
__all__ = [
    "KhmerASR",
    "Stream",
    "Result",
    "Segment",
    "Word",
    "split_words",
    "ModelFiles",
    "find_model_files",
    "download_model",
    "default_repo",
    "DEFAULT_REPO",
    "normalize_text",
    "cer",
    "__version__",
]
