"""Local BGE checkpoint and shared input and pooling conventions."""

import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from .data import ROOT


def load_bge(
    settings: dict, device: torch.device, root: Path = ROOT,
) -> tuple[PreTrainedTokenizerBase, nn.Module]:
    """Verify local model and tokenizer files before loading the FP32 encoder."""
    directory = root / settings["local_directory"]
    for name, expected in settings["sha256"].items():
        with (directory / name).open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"BGE SHA-256 mismatch for {name}: expected {expected}, got {actual}")
    model = AutoModel.from_pretrained(
        directory, local_files_only=True, use_safetensors=True, add_pooling_layer=False,
        dtype=torch.float32,
    )
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    if not 1 <= settings["max_length"] <= model.config.max_position_embeddings:
        raise ValueError("BGE max_length exceeds its context or is nonpositive")
    return tokenizer, model.to(device)


def tokenize_bge(
    tokenizer: PreTrainedTokenizerBase, texts: Sequence[str], settings: dict, *, queries: bool,
) -> dict[str, torch.Tensor]:
    """Use the retrieval instruction on questions and identical truncation on both sides."""
    prefix = settings["query_prefix"] if queries else ""
    return tokenizer(
        [prefix + text for text in texts],
        padding=True, truncation=True, max_length=settings["max_length"], return_tensors="pt",
    )


def normalized_cls(last_hidden_state: torch.Tensor) -> torch.Tensor:
    """Pool the first token and normalize in float32 for cosine similarity."""
    return normalize(last_hidden_state[:, 0].float(), dim=-1)


@torch.inference_mode()
def frozen_embeddings(
    model: nn.Module, tokenizer: PreTrainedTokenizerBase, texts: Sequence[str],
    settings: dict, device: torch.device, *, queries: bool,
) -> np.ndarray:
    """Encode the texts in order with dropout disabled."""
    model.eval()
    batches = []
    size = settings["batch_size"]
    for start in range(0, len(texts), size):
        inputs = tokenize_bge(tokenizer, texts[start:start + size], settings, queries=queries)
        outputs = model(**{name: tensor.to(device) for name, tensor in inputs.items()})
        batches.append(normalized_cls(outputs.last_hidden_state).cpu().numpy())
    return np.concatenate(batches, axis=0)
