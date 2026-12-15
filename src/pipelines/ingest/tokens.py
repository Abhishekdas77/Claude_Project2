"""tiktoken (cl100k_base) helpers and a simple token-budget tracker."""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, Iterable, TypeVar

import tiktoken

ENCODING_NAME = "cl100k_base"
T = TypeVar("T")


@lru_cache(maxsize=1)
def get_encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str) -> int:
    return len(get_encoder().encode(text))


def encode(text: str) -> list[int]:
    return get_encoder().encode(text)


def decode(tokens: list[int]) -> str:
    return get_encoder().decode(tokens)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    toks = encode(text)
    return text if len(toks) <= max_tokens else decode(toks[:max_tokens])


def tail_tokens(text: str, n: int) -> str:
    """Last <= n tokens of text, snapped forward to a word boundary so no
    partial word/char is emitted. Result never exceeds n tokens."""
    if n <= 0:
        return ""
    toks = encode(text)
    if len(toks) <= n:
        return text
    piece = decode(toks[-n:])
    if "�" in piece:
        piece = piece.split("�")[-1]
    # drop a possibly-partial leading word unless the cut fell on whitespace
    prev_tail = decode(toks[:-n])
    if prev_tail and not prev_tail[-1].isspace() and not piece[:1].isspace():
        idx = piece.find(" ")
        piece = piece[idx + 1:] if idx != -1 else ""
    return piece.strip()


def reduction_pct(before: int, after: int) -> float:
    """Percent token reduction, rounded to 2 dp (0.0 when before == 0)."""
    if before <= 0:
        return 0.0
    return round((before - after) / before * 100.0, 2)


class TokenBudget:
    """Tracks a token allowance; used for context-window packing."""

    def __init__(self, total: int) -> None:
        if total < 0:
            raise ValueError("budget must be >= 0")
        self.total = total
        self.used = 0

    @property
    def remaining(self) -> int:
        return self.total - self.used

    def fits(self, text: str) -> bool:
        return count_tokens(text) <= self.remaining

    def consume(self, text: str) -> int:
        n = count_tokens(text)
        if n > self.remaining:
            raise ValueError(f"over budget: need {n}, have {self.remaining}")
        self.used += n
        return n

    def pack(self, items: Iterable[T], render: Callable[[T], str] = str) -> list[T]:
        """Greedy-pack items (assumed ranked best-first) until budget is full."""
        kept: list[T] = []
        for it in items:
            if self.fits(render(it)):
                self.consume(render(it))
                kept.append(it)
        return kept
