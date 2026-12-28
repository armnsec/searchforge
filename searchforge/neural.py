"""The two neural models, plus LoRA fine-tuning written from scratch. Network code and tokenizers come from Hugging Face transformers."""
import hashlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .data import data_dir

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"


class LoRA(nn.Module):
    """output = W x + (alpha / rank) * B A x

    The big matrix W stays frozen. Only the thin matrices A and B are trained, about 3% of the parameters.
    B starts at zero, so the model behaves exactly like the original one before the first training step.
    """

    def __init__(self, base, rank=16, alpha=32):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=5 ** 0.5)

    def forward(self, x):
        return self.base(x) + (x @ self.a.T) @ self.b.T * self.scale


def add_lora(model, rank=16, alpha=32):
    """Freeze the model and wrap the linear layers of every transformer block. Returns the trainable parameters."""
    for p in model.parameters():
        p.requires_grad = False
    targets = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear) and ".layer." in n]
    for name, module in targets:
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, LoRA(module, rank, alpha))
    return [p for p in model.parameters() if p.requires_grad]


def save_lora(model, path, **out):
    for name, m in model.named_modules():
        if isinstance(m, LoRA):
            out[f"{name}.a"] = m.a.detach().cpu().numpy().astype(np.float16)
            out[f"{name}.b"] = (m.b.detach().cpu().numpy() * m.scale).astype(np.float16)
    np.savez_compressed(path, **out)


def merge_lora(model, path):
    """Add the trained change B A straight into W, so inference costs nothing extra."""
    with np.load(path) as data, torch.no_grad():
        for name in {k[:-2] for k in data if k.endswith(".a")}:
            a, b = (torch.from_numpy(data[f"{name}.{x}"].astype(np.float32)) for x in "ab")
            model.get_submodule(name).weight += b @ a


class Encoder:
    def __init__(self, adapter=None, max_length=256):
        self.tok, self.max_length = AutoTokenizer.from_pretrained(ENCODER), max_length
        self.model = AutoModel.from_pretrained(ENCODER).eval()
        self.key = ENCODER
        if adapter:
            merge_lora(self.model, adapter)
            with open(adapter, "rb") as f:
                self.key += hashlib.sha256(f.read()).hexdigest()

    def forward(self, texts):
        """Mean of the token vectors, scaled to length 1."""
        batch = self.tok(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
        hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        return F.normalize((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9), dim=1)

    @torch.inference_mode()
    def encode(self, texts, batch_size=32):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together = less padding
        out = np.zeros((len(texts), self.model.config.hidden_size), np.float32)
        for i in range(0, len(order), batch_size):
            part = order[i:i + batch_size]
            out[part] = self.forward([texts[j] for j in part]).numpy()
        return out

    def encode_cached(self, texts):
        """The cache name covers model, adapter and text, so a stale file can never be used by mistake."""
        digest = hashlib.sha256("\0".join([self.key, str(self.max_length), *texts]).encode()).hexdigest()[:20]
        file = data_dir() / f"emb_{digest}.npy"
        if not file.exists():
            np.save(file, self.encode(texts))
        return np.load(file)


class Reranker:
    """Cross-encoder: reads query and document together. Slower than comparing vectors, but more exact."""

    def __init__(self, max_length=256):
        self.tok, self.max_length = AutoTokenizer.from_pretrained(RERANKER), max_length
        self.model = AutoModelForSequenceClassification.from_pretrained(RERANKER).eval()

    @torch.inference_mode()
    def scores(self, query, texts, batch_size=32):
        out = []
        for i in range(0, len(texts), batch_size):
            part = texts[i:i + batch_size]
            batch = self.tok([query] * len(part), part, padding=True, truncation="longest_first",
                             max_length=self.max_length, return_tensors="pt")
            out.append(self.model(**batch).logits[:, 0].numpy())
        return np.concatenate(out) if out else np.zeros(0)
