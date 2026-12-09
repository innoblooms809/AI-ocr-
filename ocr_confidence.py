"""ocr_confidence.py — which words the OCR model guessed.

Chandra is a generative model: where handwriting is unclear it writes the likeliest text, and the
output looked equally sure everywhere (Physics Final, Dec 2026: "21/3 − 3 = 4 Ω" came out as
"2/0.5 − 3 = 4 Ω", numbers copied from two lines above, and a correct answer lost its mark). Decoding
is greedy, so the probability of each chosen token is the model's own confidence in it.

TopTokenRecorder is a logits processor: at every generation step it notes the top token and its
probability (one number per page per step, the scores untouched). low_confidence_spans turns a page's
tokens and probabilities into character spans of its raw output; ocr_layout maps those to blocks and
words. Nothing here may break an OCR run: callers drop the confidence data on any error.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import torch

try:
    from transformers import LogitsProcessor as _Processor
except ImportError:          # tests without transformers
    _Processor = object

MAX_SPANS_PER_PAGE = 300


class TopTokenRecorder(_Processor):
    """Logits processor that records, per step, each row's top token id and its probability."""

    def __init__(self) -> None:
        self.top_ids: List[torch.Tensor] = []
        self.top_probs: List[torch.Tensor] = []
        self.failed = False

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        try:
            with torch.no_grad():
                s = scores.float()
                best, ids = s.max(dim=-1)
                # p(top) = exp(max − logsumexp): no full softmax kept.
                self.top_probs.append(torch.exp(best - torch.logsumexp(s, dim=-1)))
                self.top_ids.append(ids)
        except Exception:
            self.top_ids.clear()          # a gap would misalign every later step: record nothing
            self.top_probs.clear()
            self.failed = True
        return scores

    def rows(self, sequences: torch.Tensor, input_length: int, stop_ids: Sequence[int]) -> Optional[List[Tuple[List[int], List[float]]]]:
        """Per row of the batch: (generated token ids, probability of each), up to and including
        its first stop token. None when the record does not line up with the output."""
        if self.failed or not self.top_probs:
            return None
        probs = torch.stack(self.top_probs, dim=1).cpu()          # rows × steps
        tops = torch.stack(self.top_ids, dim=1).cpu()
        generated = sequences[:, input_length:].cpu()
        steps = min(generated.shape[1], probs.shape[1])
        if probs.shape[0] != generated.shape[0] or steps == 0:
            return None
        stops = set(int(t) for t in stop_ids if t is not None)
        out: List[Tuple[List[int], List[float]]] = []
        for r in range(generated.shape[0]):
            ids, ps = [], []
            for t in range(steps):
                tok = int(generated[r, t])
                # Greedy decoding picks the top token; if not (sampling), its probability is unknown: 0.
                ps.append(float(probs[r, t]) if int(tops[r, t]) == tok else 0.0)
                ids.append(tok)
                if tok in stops:
                    break
            out.append((ids, ps))
        return out


def _token_texts(tokenizer: Any, ids: Sequence[int]) -> List[str]:
    """Each token decoded alone (part of a character split between two tokens comes out as U+FFFD)."""
    batch = getattr(tokenizer, "batch_decode", None)
    if callable(batch):
        return list(batch([[t] for t in ids], skip_special_tokens=True, clean_up_tokenization_spaces=False))
    return [tokenizer.decode([t], skip_special_tokens=True, clean_up_tokenization_spaces=False) for t in ids]


def _writing_tokens(pieces: Sequence[str]) -> Tuple[List[bool], List[bool]]:
    """Per token: is it writing (its first letter or digit outside a tag), and does it touch markup
    (inside a tag, or a < or > in it)? The model is rarely sure of a bounding-box coordinate: those
    digits are markup, and must not use up a page's spans."""
    writing: List[bool] = []
    markup: List[bool] = []
    inside = False
    for piece in pieces:
        touches = inside or "<" in piece or ">" in piece
        first: Optional[bool] = None
        for ch in piece:
            if ch == "<":
                inside = True
            elif ch == ">":
                inside = False
            elif first is None and (ch.isalnum() or ch == "�"):
                first = not inside
        writing.append(bool(first))
        markup.append(touches)
    return writing, markup


def low_confidence_spans(tokenizer: Any, ids: Sequence[int], probs: Sequence[float], below: float,
                         raw: str) -> List[Tuple[int, int, float]]:
    """Character spans (start, end, lowest p) of `raw`, the decoded output of `ids`, made by writing
    tokens with probability under `below`. A run of such tokens merges, and a tag ends it. Empty when
    the decoding does not give back `raw` exactly (offsets would be wrong)."""
    def decode(part: Sequence[int]) -> str:
        return tokenizer.decode(list(part), skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def start_of(k: int) -> int:
        """Where token k starts in `raw`. A character split between tokens k−1 and k (the prefix then
        ends in U+FFFD) counts as token k's."""
        text = decode(ids[:k])
        n = len(text)
        while n > 0 and text[n - 1] == "�" and not raw.startswith(text[:n]):
            n -= 1
        return n

    if not ids or len(ids) != len(probs) or decode(ids) != raw:
        return []
    writing, markup = _writing_tokens(_token_texts(tokenizer, ids))
    runs: List[Tuple[int, int, float]] = []          # token index ranges [i, j) and their lowest p
    i = 0
    while i < len(ids) and len(runs) < MAX_SPANS_PER_PAGE:
        if probs[i] >= below or not writing[i]:
            i += 1
            continue
        j, low = i + 1, probs[i]
        while j < len(ids) and probs[j] < below and not markup[j]:
            low = min(low, probs[j])
            j += 1
        runs.append((i, j, low))
        i = j
    spans: List[Tuple[int, int, float]] = []
    for i, j, low in runs:
        start, end = start_of(i), len(decode(ids[:j]))
        if end > start:
            spans.append((start, end, low))
    return spans
