from functools import lru_cache

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.config import CHUNK_OVERLAP_TOKENS, MODELS


@lru_cache(maxsize=3)
def _load_model(model_key: str):
    config = MODELS[model_key]
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(config.model_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device, config.max_input_tokens


def _split_into_token_chunks(text: str, tokenizer, max_tokens: int) -> list[str]:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if not token_ids:
        return []
    stride = max(1, max_tokens - CHUNK_OVERLAP_TOKENS)
    chunks = []
    for start in range(0, len(token_ids), stride):
        chunk_ids = token_ids[start : start + max_tokens]
        if not chunk_ids:
            break
        chunks.append(tokenizer.decode(chunk_ids, skip_special_tokens=True))
        if start + max_tokens >= len(token_ids):
            break
    return chunks


def _generate(text: str, model_key: str, target_words: int) -> str:
    tokenizer, model, device, max_input_tokens = _load_model(model_key)
    prompt = f"summarize: {text}" if model_key == "t5" else text
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    max_new_tokens = max(32, min(180, int(target_words * 1.8)))
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=4,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()


def summarize_abstractive(text: str, model_key: str, target_words: int) -> str:
    if model_key not in MODELS:
        raise ValueError(f"Unknown transformer model '{model_key}'.")
    tokenizer, _, _, max_input_tokens = _load_model(model_key)
    chunks = _split_into_token_chunks(text, tokenizer, max_input_tokens)
    if not chunks:
        return ""

    summaries = [
        _generate(chunk, model_key, max(40, target_words // max(1, len(chunks))))
        for chunk in chunks
    ]
    combined = " ".join(summary for summary in summaries if summary)
    if len(summaries) == 1:
        return combined

    for _ in range(4):
        reduction_chunks = _split_into_token_chunks(combined, tokenizer, max_input_tokens)
        if not reduction_chunks:
            return ""
        if len(reduction_chunks) == 1:
            return _generate(reduction_chunks[0], model_key, target_words)
        reduced = [
            _generate(chunk, model_key, max(40, target_words // len(reduction_chunks)))
            for chunk in reduction_chunks
        ]
        combined = " ".join(summary for summary in reduced if summary)
    return combined
