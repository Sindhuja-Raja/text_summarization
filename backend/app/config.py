import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    max_input_tokens: int


MODELS = {
    "distilbart": ModelConfig("sshleifer/distilbart-cnn-12-6", 900),
    "t5": ModelConfig("t5-small", 480),
    "pegasus": ModelConfig("google/pegasus-xsum", 900),
}

MAX_FILE_BYTES = int(os.getenv("MAX_FILE_BYTES", 20 * 1024 * 1024))
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", 200_000))
MAX_FILES = int(os.getenv("MAX_FILES", 10))
CHUNK_OVERLAP_TOKENS = 80
SUMMARY_LENGTHS = {"short": 100, "medium": 200, "long": 350}
