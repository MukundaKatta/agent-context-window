"""Track context window usage and remaining capacity for LLM agents.

Model context windows have hard token limits. This module tracks how
many tokens you have used and warns you (or raises) before you hit
the ceiling.

Example::

    from agent_context_window import AgentContextWindow

    window = AgentContextWindow(max_tokens=200_000)  # Claude 3.7 limit

    window.consume(1024, label="system")
    window.consume(4096, label="history")
    window.consume(512,  label="user_turn")

    print(window.used())       # 5632
    print(window.remaining())  # 194368
    print(window.fraction())   # 0.0282...
    print(window.is_near_full(threshold=0.9))  # False

    # Reserve output space before calling the model
    window.reserve(4096, label="output")
    print(window.available())  # remaining minus reserved
"""

from __future__ import annotations

from typing import Any


class WindowFullError(Exception):
    """Raised when consuming tokens would exceed the context window."""


class AgentContextWindow:
    """Track token consumption against a model context window.

    Args:
        max_tokens: The context-window size in tokens.

    The window tracks:
    - **consumed** tokens: everything already in the prompt/history.
    - **reserved** tokens: space set aside for the model's output.
    - **available** = remaining - reserved (tokens free for new content).
    """

    def __init__(self, max_tokens: int) -> None:
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        self._max = max_tokens
        self._consumed: int = 0
        self._reserved: int = 0
        self._log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Consume
    # ------------------------------------------------------------------

    def consume(
        self,
        tokens: int,
        *,
        label: str | None = None,
        strict: bool = False,
    ) -> AgentContextWindow:
        """Record *tokens* as consumed.

        Args:
            tokens: Number of tokens to add.
            label:  Optional tag describing what consumed these tokens.
            strict: When ``True``, raise :class:`WindowFullError` if this
                    push would exceed the window.

        Returns:
            ``self`` for chaining.
        """
        if tokens < 0:
            raise ValueError(f"tokens must be >= 0, got {tokens}")
        if strict and self._consumed + tokens > self._max:
            raise WindowFullError(
                f"Consuming {tokens} tokens would exceed the window "
                f"({self._consumed + tokens} > {self._max})"
            )
        self._consumed += tokens
        self._log.append({"tokens": tokens, "label": label, "type": "consume"})
        return self

    def reserve(
        self,
        tokens: int,
        *,
        label: str | None = None,
    ) -> AgentContextWindow:
        """Set aside *tokens* for model output (reduces :meth:`available`).

        Calling this multiple times replaces the previous reservation.

        Returns:
            ``self`` for chaining.
        """
        if tokens < 0:
            raise ValueError(f"tokens must be >= 0, got {tokens}")
        self._reserved = tokens
        self._log.append({"tokens": tokens, "label": label, "type": "reserve"})
        return self

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    @property
    def max_tokens(self) -> int:
        """The total context window size."""
        return self._max

    def used(self) -> int:
        """Total consumed tokens so far."""
        return self._consumed

    def remaining(self) -> int:
        """Tokens not yet consumed (may go negative if over-consumed)."""
        return self._max - self._consumed

    def reserved(self) -> int:
        """Current output reservation in tokens."""
        return self._reserved

    def available(self) -> int:
        """Remaining tokens minus reserved output space."""
        return max(0, self.remaining() - self._reserved)

    def fraction(self) -> float:
        """Fraction of window consumed: ``used / max_tokens``."""
        return self._consumed / self._max

    def fraction_available(self) -> float:
        """Fraction of window still available: ``available / max_tokens``."""
        return self.available() / self._max

    def is_full(self) -> bool:
        """``True`` if consumed >= max_tokens."""
        return self._consumed >= self._max

    def is_over(self) -> bool:
        """``True`` if consumed > max_tokens (exceeded the limit)."""
        return self._consumed > self._max

    def is_near_full(self, threshold: float = 0.9) -> bool:
        """``True`` if fraction consumed >= *threshold*.

        Args:
            threshold: Fraction at which to consider the window "near full"
                       (default 0.9 = 90%).
        """
        return self.fraction() >= threshold

    def fits(self, tokens: int) -> bool:
        """Return ``True`` if *tokens* more would fit in the available space."""
        return tokens <= self.available()

    # ------------------------------------------------------------------
    # Log / summary
    # ------------------------------------------------------------------

    def log(self) -> list[dict[str, Any]]:
        """Return a copy of the consumption log."""
        return list(self._log)

    def used_by_label(self, label: str) -> int:
        """Sum of tokens consumed under *label*."""
        return sum(
            e["tokens"]
            for e in self._log
            if e["type"] == "consume" and e["label"] == label
        )

    def labels(self) -> list[str]:
        """Sorted list of distinct labels used in :meth:`consume` calls."""
        return sorted(
            {
                e["label"]
                for e in self._log
                if e["type"] == "consume" and e["label"] is not None
            }
        )

    def summary(self) -> dict[str, Any]:
        """Return a dict of key window statistics."""
        return {
            "max_tokens": self._max,
            "used": self.used(),
            "remaining": self.remaining(),
            "reserved": self.reserved(),
            "available": self.available(),
            "fraction": round(self.fraction(), 4),
            "is_full": self.is_full(),
        }

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> AgentContextWindow:
        """Reset consumed tokens and log to zero.

        The reservation is also cleared.

        Returns:
            ``self`` for chaining.
        """
        self._consumed = 0
        self._reserved = 0
        self._log.clear()
        return self

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"AgentContextWindow(used={self.used()}, "
            f"max={self._max}, "
            f"remaining={self.remaining()})"
        )
