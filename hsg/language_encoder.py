"""Frozen sentence encoder for language-conditioned HSG (v3).

The policy receives the language command as a plain string (``batch["task"]``) and turns it
into one Task Encoder token:

    task (str) ─► LanguageEncoder (frozen, pretrained) ─► CLS embedding (unit norm)
               ─► lang_proj (LayerNorm + Linear, trained) ─► 1 token at dit_dim

The encoder is ALWAYS frozen: its output for a given string never changes, so embeddings
are computed once per unique string and cached (a training run sees only the dataset's task
strings plus their paraphrases; a deployed robot sees one command per episode). This keeps
the per-step cost of language at ~0 while inference stays a single text+image+state → action
call.

Pooling follows the encoder's sentence-transformers recipe: CLS token of the last layer,
L2-normalised (``ibm-granite/granite-embedding-30m-english``: Transformer → CLS pooling →
Normalize). Encoders with a different pooling recipe are not supported yet.

Word tokens (``encode_tokens``): the per-token hidden states of an intermediate layer
(``hidden_states[layer]``, 0 = embedding layer), every non-padding token of the command
including the special tokens. Mid-depth tokens kept the word-role binding best in the
pre-experiments.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn


class LanguageEncoder(nn.Module):
    """Frozen HF text encoder: ``list[str]`` → ``(B, feature_dim)`` unit-norm CLS embeddings.

    Embeddings are cached per (stripped) string on the CPU and moved to the requested device
    on return, so the cache survives ``.to(device)`` calls.
    """

    #: Upper bound on cached strings; the cache is cleared when it grows past this (a
    #: guard against an unbounded stream of distinct commands, not a normal-run event).
    MAX_CACHE = 100_000

    def __init__(self, model_id: str, max_length: int = 64):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.model_id = str(model_id)
        self.max_length = int(max_length)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        # fp32 explicitly: newer transformers load in the checkpoint's dtype (bf16 for
        # granite) by default, which would change the cached embeddings across versions.
        self.model = AutoModel.from_pretrained(model_id).float()
        self.feature_dim = int(self.model.config.hidden_size)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self._cache: dict[str, Tensor] = {}
        self._tok_cache: dict[tuple[int, str], Tensor] = {}
        self.num_layers = int(getattr(self.model.config, "num_hidden_layers", 0) or 0)

    def train(self, mode: bool = True):
        # Frozen: stay in eval mode (no dropout) regardless of outer .train() calls.
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def _encode(self, texts: list[str]) -> Tensor:
        """Uncached encode of unique strings → (N, feature_dim) float32 on CPU."""
        device = next(self.model.parameters()).device
        out = []
        for i in range(0, len(texts), 256):
            tok = self.tokenizer(
                texts[i : i + 256],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(device)
            # Full precision regardless of an outer bf16 autocast: the cached embedding is
            # the model's language input for the whole run.
            with torch.autocast(device_type=device.type, enabled=False):
                cls = self.model(**tok).last_hidden_state[:, 0].float()
            out.append(F.normalize(cls, dim=-1).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def forward(self, texts: list[str], device: torch.device | str | None = None) -> Tensor:
        texts = [str(t).strip() for t in texts]
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            if len(self._cache) + len(missing) > self.MAX_CACHE:
                self._cache.clear()
            for t, e in zip(missing, self._encode(missing), strict=True):
                self._cache[t] = e
        emb = torch.stack([self._cache[t] for t in texts])
        return emb if device is None else emb.to(device)

    @torch.no_grad()
    def _encode_tokens(self, texts: list[str], layer: int) -> list[Tensor]:
        """Uncached: layer-``layer`` hidden states of each string's real (non-pad) tokens,
        a list of (T_i, feature_dim) float32 CPU tensors."""
        device = next(self.model.parameters()).device
        out: list[Tensor] = []
        for i in range(0, len(texts), 256):
            tok = self.tokenizer(
                texts[i : i + 256],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(device)
            with torch.autocast(device_type=device.type, enabled=False):
                hs = self.model(**tok, output_hidden_states=True).hidden_states[layer].float()
            keep = tok["attention_mask"].bool()
            out.extend(hs[b][keep[b]].cpu() for b in range(hs.shape[0]))
        return out

    @torch.no_grad()
    def encode_tokens(
        self, texts: list[str], layer: int, device: torch.device | str | None = None
    ) -> tuple[Tensor, Tensor]:
        """``list[str]`` → ``(tokens (B, T_max, feature_dim), pad (B, T_max) bool, True = pad)``.

        Raw (un-normalised) layer-``layer`` hidden states, right-padded with zeros to the
        longest command in the batch. Cached per (layer, string) like ``forward``.
        """
        if not 0 <= int(layer) <= self.num_layers:
            raise ValueError(f"token layer must be in [0, {self.num_layers}], got {layer}")
        texts = [str(t).strip() for t in texts]
        missing = [t for t in dict.fromkeys(texts) if (layer, t) not in self._tok_cache]
        if missing:
            if len(self._tok_cache) + len(missing) > self.MAX_CACHE:
                self._tok_cache.clear()
            for t, e in zip(missing, self._encode_tokens(missing, int(layer)), strict=True):
                self._tok_cache[(layer, t)] = e
        seqs = [self._tok_cache[(layer, t)] for t in texts]
        t_max = max(int(x.shape[0]) for x in seqs)
        tokens = torch.zeros(len(seqs), t_max, self.feature_dim)
        pad = torch.ones(len(seqs), t_max, dtype=torch.bool)
        for b, x in enumerate(seqs):
            tokens[b, : x.shape[0]] = x
            pad[b, : x.shape[0]] = False
        if device is not None:
            tokens, pad = tokens.to(device), pad.to(device)
        return tokens, pad

    def cache_size(self) -> int:
        return len(self._cache)
