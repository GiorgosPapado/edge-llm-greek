"""Backend protocol: the only surface the harness depends on. No vendor SDK is hard-coded."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


class BackendError(RuntimeError):
    """A backend failed (bad config, timeout, unparsable output)."""


@dataclass(frozen=True)
class PrefillResult:
    """Prompt processing of `n_tokens` tokens that took `seconds`."""

    n_tokens: int
    seconds: float


@dataclass(frozen=True)
class DecodeResult:
    """Generation of `n_tokens` tokens that took `seconds`."""

    n_tokens: int
    seconds: float


@runtime_checkable
class Backend(Protocol):
    """A runtime under test. Timings come from the backend (its own clock or a simulated one)."""

    name: str
    version: str

    def load(self) -> float:
        """Load the model; return load time in seconds."""
        ...

    def prefill(self, n_prompt_tokens: int) -> PrefillResult:
        """Process a prompt of `n_prompt_tokens` tokens."""
        ...

    def decode(self, n_tokens: int) -> DecodeResult:
        """Generate `n_tokens` tokens."""
        ...

    def rss_bytes(self) -> int:
        """Peak resident memory seen so far, in bytes (0 if unknown)."""
        ...

    def close(self) -> None:
        """Release resources."""
        ...
