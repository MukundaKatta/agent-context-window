"""Tests for agent_context_window."""

from __future__ import annotations

import pytest

from agent_context_window import AgentContextWindow, WindowFullError

# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------


def test_max_tokens_stored():
    w = AgentContextWindow(max_tokens=1000)
    assert w.max_tokens == 1000


def test_invalid_max_tokens():
    with pytest.raises(ValueError):
        AgentContextWindow(max_tokens=0)


def test_initial_used_zero():
    assert AgentContextWindow(max_tokens=100).used() == 0


def test_initial_remaining():
    assert AgentContextWindow(max_tokens=100).remaining() == 100


def test_initial_reserved_zero():
    assert AgentContextWindow(max_tokens=100).reserved() == 0


def test_initial_available():
    assert AgentContextWindow(max_tokens=100).available() == 100


# ---------------------------------------------------------------------------
# consume
# ---------------------------------------------------------------------------


def test_consume_returns_self():
    w = AgentContextWindow(max_tokens=100)
    assert w.consume(10) is w


def test_consume_updates_used():
    w = AgentContextWindow(max_tokens=100)
    w.consume(30)
    assert w.used() == 30


def test_consume_multiple():
    w = AgentContextWindow(max_tokens=100)
    w.consume(20)
    w.consume(30)
    assert w.used() == 50


def test_consume_updates_remaining():
    w = AgentContextWindow(max_tokens=100)
    w.consume(40)
    assert w.remaining() == 60


def test_consume_negative_raises():
    with pytest.raises(ValueError):
        AgentContextWindow(max_tokens=100).consume(-1)


def test_consume_strict_ok():
    w = AgentContextWindow(max_tokens=100)
    w.consume(50, strict=True)  # no raise


def test_consume_strict_raises():
    w = AgentContextWindow(max_tokens=10)
    with pytest.raises(WindowFullError):
        w.consume(11, strict=True)


def test_consume_zero_ok():
    w = AgentContextWindow(max_tokens=100)
    w.consume(0)
    assert w.used() == 0


# ---------------------------------------------------------------------------
# reserve
# ---------------------------------------------------------------------------


def test_reserve_returns_self():
    w = AgentContextWindow(max_tokens=100)
    assert w.reserve(20) is w


def test_reserve_updates_reserved():
    w = AgentContextWindow(max_tokens=100)
    w.reserve(20)
    assert w.reserved() == 20


def test_reserve_replaces_previous():
    w = AgentContextWindow(max_tokens=100)
    w.reserve(20)
    w.reserve(50)
    assert w.reserved() == 50


def test_reserve_reduces_available():
    w = AgentContextWindow(max_tokens=100)
    w.consume(30)
    w.reserve(20)
    assert w.available() == 50  # 100-30-20


def test_reserve_negative_raises():
    with pytest.raises(ValueError):
        AgentContextWindow(max_tokens=100).reserve(-1)


def test_available_never_negative():
    w = AgentContextWindow(max_tokens=10)
    w.consume(9)
    w.reserve(5)
    assert w.available() == 0  # clamped to 0


# ---------------------------------------------------------------------------
# fraction / fraction_available
# ---------------------------------------------------------------------------


def test_fraction_zero():
    w = AgentContextWindow(max_tokens=100)
    assert w.fraction() == pytest.approx(0.0)


def test_fraction_half():
    w = AgentContextWindow(max_tokens=100)
    w.consume(50)
    assert w.fraction() == pytest.approx(0.5)


def test_fraction_full():
    w = AgentContextWindow(max_tokens=100)
    w.consume(100)
    assert w.fraction() == pytest.approx(1.0)


def test_fraction_available():
    w = AgentContextWindow(max_tokens=100)
    w.consume(40)
    w.reserve(10)
    assert w.fraction_available() == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# is_full / is_over / is_near_full / fits
# ---------------------------------------------------------------------------


def test_is_full_false():
    w = AgentContextWindow(max_tokens=100)
    w.consume(99)
    assert w.is_full() is False


def test_is_full_true():
    w = AgentContextWindow(max_tokens=100)
    w.consume(100)
    assert w.is_full() is True


def test_is_over_false():
    w = AgentContextWindow(max_tokens=100)
    w.consume(100)
    assert w.is_over() is False


def test_is_over_true():
    w = AgentContextWindow(max_tokens=100)
    w.consume(101)  # no strict, just over-counts
    assert w.is_over() is True


def test_is_near_full_false():
    w = AgentContextWindow(max_tokens=100)
    w.consume(80)
    assert w.is_near_full(threshold=0.9) is False


def test_is_near_full_true():
    w = AgentContextWindow(max_tokens=100)
    w.consume(91)
    assert w.is_near_full(threshold=0.9) is True


def test_is_near_full_default_threshold():
    w = AgentContextWindow(max_tokens=100)
    w.consume(89)
    assert w.is_near_full() is False
    w.consume(1)
    assert w.is_near_full() is True


def test_fits_true():
    w = AgentContextWindow(max_tokens=100)
    w.consume(50)
    assert w.fits(40) is True


def test_fits_false():
    w = AgentContextWindow(max_tokens=100)
    w.consume(90)
    assert w.fits(20) is False


# ---------------------------------------------------------------------------
# log / used_by_label / labels
# ---------------------------------------------------------------------------


def test_log_entries():
    w = AgentContextWindow(max_tokens=100)
    w.consume(10, label="system")
    w.consume(20, label="user")
    log = w.log()
    assert len(log) == 2
    assert log[0]["label"] == "system"
    assert log[0]["tokens"] == 10


def test_used_by_label():
    w = AgentContextWindow(max_tokens=1000)
    w.consume(100, label="system")
    w.consume(200, label="system")
    w.consume(50, label="user")
    assert w.used_by_label("system") == 300
    assert w.used_by_label("user") == 50


def test_used_by_label_missing():
    w = AgentContextWindow(max_tokens=100)
    assert w.used_by_label("nope") == 0


def test_labels_sorted():
    w = AgentContextWindow(max_tokens=1000)
    w.consume(10, label="z")
    w.consume(10, label="a")
    w.consume(10, label="m")
    assert w.labels() == ["a", "m", "z"]


def test_labels_deduped():
    w = AgentContextWindow(max_tokens=1000)
    w.consume(10, label="x")
    w.consume(10, label="x")
    assert w.labels() == ["x"]


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


def test_summary_keys():
    s = AgentContextWindow(max_tokens=100).summary()
    for key in ("max_tokens", "used", "remaining", "reserved",
                "available", "fraction", "is_full"):
        assert key in s


def test_summary_values():
    w = AgentContextWindow(max_tokens=200)
    w.consume(50)
    s = w.summary()
    assert s["used"] == 50
    assert s["remaining"] == 150


# ---------------------------------------------------------------------------
# reset
# ---------------------------------------------------------------------------


def test_reset():
    w = AgentContextWindow(max_tokens=100)
    w.consume(50)
    w.reserve(20)
    w.reset()
    assert w.used() == 0
    assert w.reserved() == 0
    assert len(w.log()) == 0


def test_reset_returns_self():
    w = AgentContextWindow(max_tokens=100)
    assert w.reset() is w


# ---------------------------------------------------------------------------
# repr
# ---------------------------------------------------------------------------


def test_repr():
    w = AgentContextWindow(max_tokens=100)
    w.consume(30)
    r = repr(w)
    assert "used=30" in r
    assert "max=100" in r
    assert "remaining=70" in r


# ---------------------------------------------------------------------------
# chaining
# ---------------------------------------------------------------------------


def test_chaining():
    w = (
        AgentContextWindow(max_tokens=10000)
        .consume(1024, label="system")
        .consume(512, label="user")
        .reserve(2048)
    )
    assert w.used() == 1536
    assert w.reserved() == 2048
