"""CLIP retrieval and optional Ollama-backed answers about processed footage."""

from typing import Any

import numpy as np
import torch

from storage import search_detections
from video_processor import _load_clip


def embed_text(query: str) -> np.ndarray:
    query = query.strip()
    if not query:
        raise ValueError("Enter a description to search for.")
    model, processor, device = _load_clip()
    inputs = processor(text=[query], return_tensors="pt", padding=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        features = model.get_text_features(**inputs)
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        features = torch.nn.functional.normalize(features, dim=-1)
    return features[0].cpu().numpy().astype(np.float32)


def search_footage(
    query: str, *, video_id: str | None = None, limit: int = 10
) -> list[dict[str, Any]]:
    """Retrieve person crops that best match a natural-language description."""
    return search_detections(embed_text(query), video_id=video_id, limit=limit)


def answer_with_ollama(
    question: str, matches: list[dict[str, Any]], model_name: str = "qwen2.5:3b"
) -> str:
    """Answer only from the retrieved footage evidence using a local Ollama model."""
    from langchain_ollama import ChatOllama

    if not matches:
        context = "No matching person crops were retrieved."
    else:
        context = "\n".join(
            f"- {item['timestamp']:.1f}s, track {item['track_id']}: "
            f"similarity {item['score']:.3f}"
            for item in matches
        )
    prompt = (
        "Answer the question using only the retrieval results below. "
        "Do not infer identity or events that are not shown. "
        "If the results do not support an answer, say so.\n\n"
        f"Retrieval results:\n{context}\n\nQuestion: {question}"
    )
    response = ChatOllama(model=model_name, temperature=0).invoke(prompt)
    return str(response.content)
