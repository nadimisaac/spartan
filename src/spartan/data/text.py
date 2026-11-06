"""Text data for the pruning study and the timing loop: WikiText-2 (default) or a
FineWeb-Edu sample, tokenized into fixed-length windows, plus perplexity.

Perplexity protocol (the one pruning papers use): join the test split with
"\\n\\n", tokenize once, cut into non-overlapping windows of seq_len, average the
per-token NLL over all windows, exponentiate. Windows are full, so the token
count is identical across every condition being compared.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch


def load_text(source: str = "wikitext2", split: str = "test", n_docs: int | None = None) -> str:
    """Return one big string. source: 'wikitext2' or 'fineweb-edu' (streaming sample)."""
    from datasets import load_dataset  # lazy: research extra

    if source == "wikitext2":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
        return "\n\n".join(ds["text"])
    if source == "fineweb-edu":
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train",
                          streaming=True)
        docs = []
        for i, row in enumerate(ds):
            if n_docs is not None and i >= n_docs:
                break
            docs.append(row["text"])
        return "\n\n".join(docs)
    raise ValueError(f"unknown source {source!r}")


def tokenize_to_chunks(text: str, tokenizer, seq_len: int) -> torch.Tensor:
    """Tokenize and cut into (n, seq_len) full windows; the ragged tail is dropped."""
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n = ids.numel() // seq_len
    return ids[: n * seq_len].view(n, seq_len)


def stream_token_windows(tokenizer, seq_len: int, n_tokens: int, cache_dir: str | None = None,
                         docs_per_batch: int = 512) -> torch.Tensor:
    """About `n_tokens` tokens of the FineWeb-Edu sample as (n, seq_len) windows.

    Documents are read in stream order, tokenized a batch at a time and joined with
    the tokens of "\n\n", the separator the WikiText-2 path uses. The stream order is
    fixed, so the same `n_tokens` always gives the same windows; with `cache_dir` the
    token ids are kept on disk, keyed by vocabulary size and `n_tokens`, so every run
    on a machine (and every model that shares the tokenizer) trains on identical text
    without tokenizing it again.
    """
    cache = None
    if cache_dir:
        cache = Path(cache_dir) / f"fineweb_edu_vocab{len(tokenizer)}_{n_tokens}.pt"
        if cache.exists():
            ids = torch.load(cache)
            return ids[: ids.numel() // seq_len * seq_len].view(-1, seq_len).long()
    from datasets import load_dataset  # lazy: research extra

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    sep = tokenizer("\n\n", add_special_tokens=False)["input_ids"]
    pieces: list[torch.Tensor] = []
    total = 0

    def add(docs: list[str]) -> None:
        nonlocal total
        for doc_ids in tokenizer(docs, add_special_tokens=False)["input_ids"]:
            pieces.append(torch.tensor(list(doc_ids) + list(sep), dtype=torch.int32))
            total += pieces[-1].numel()

    docs: list[str] = []
    for row in ds:
        docs.append(row["text"])
        if len(docs) == docs_per_batch:
            add(docs)
            docs = []
            if total >= n_tokens:
                break
    if docs and total < n_tokens:
        add(docs)
    ids = torch.cat(pieces)[:n_tokens]
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(ids, cache)
    return ids[: ids.numel() // seq_len * seq_len].view(-1, seq_len).long()


def calibration_batches(chunks: torch.Tensor, nsamples: int, batch_size: int, seed: int):
    """Yield (batch_size, seq_len) batches of `nsamples` windows drawn without replacement."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(chunks.shape[0], generator=g)[:nsamples]
    for i in range(0, idx.numel(), batch_size):
        yield chunks[idx[i:i + batch_size]]


@torch.no_grad()
def perplexity(model, chunks: torch.Tensor, batch_size: int = 8, max_windows: int | None = None) -> float:
    """Token-level perplexity of `model` over `chunks` (n, seq_len)."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    if max_windows is not None:
        chunks = chunks[:max_windows]
    nll_sum, n_tok = 0.0, 0
    for i in range(0, chunks.shape[0], batch_size):
        batch = chunks[i:i + batch_size].to(device)
        out = model(input_ids=batch, labels=batch)
        # HF returns the mean NLL over the batch's (seq_len - 1) * B predicted tokens.
        tokens = batch.shape[0] * (batch.shape[1] - 1)
        nll_sum += out.loss.float().item() * tokens
        n_tok += tokens
    if was_training:
        model.train()
    return math.exp(nll_sum / n_tok)
