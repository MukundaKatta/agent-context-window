"""Standard-library ``unittest`` suite for :mod:`agent_context_window`.

Depends only on the Python standard library (matching the package's own
zero-dependency design), so it runs in any environment with::

    python -m unittest discover -s tests

Coverage includes the public API plus edge cases such as over-consumption,
strict-mode rejection leaving state untouched, and log immutability.
"""

from __future__ import annotations

import unittest

from agent_context_window import AgentContextWindow, WindowFullError


class ConstructorTests(unittest.TestCase):
    def test_max_tokens_stored(self) -> None:
        self.assertEqual(AgentContextWindow(max_tokens=1000).max_tokens, 1000)

    def test_invalid_max_tokens_zero(self) -> None:
        with self.assertRaises(ValueError):
            AgentContextWindow(max_tokens=0)

    def test_invalid_max_tokens_negative(self) -> None:
        with self.assertRaises(ValueError):
            AgentContextWindow(max_tokens=-5)

    def test_initial_state(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        self.assertEqual(w.used(), 0)
        self.assertEqual(w.remaining(), 100)
        self.assertEqual(w.reserved(), 0)
        self.assertEqual(w.available(), 100)
        self.assertEqual(w.log(), [])


class ConsumeTests(unittest.TestCase):
    def test_consume_returns_self(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        self.assertIs(w.consume(10), w)

    def test_consume_updates_used_and_remaining(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(40)
        self.assertEqual(w.used(), 40)
        self.assertEqual(w.remaining(), 60)

    def test_consume_multiple_accumulates(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(20).consume(30)
        self.assertEqual(w.used(), 50)

    def test_consume_zero_ok(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(0)
        self.assertEqual(w.used(), 0)

    def test_consume_negative_raises(self) -> None:
        with self.assertRaises(ValueError):
            AgentContextWindow(max_tokens=100).consume(-1)

    def test_consume_strict_ok(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        # Exactly hitting the limit must not raise.
        w.consume(100, strict=True)
        self.assertEqual(w.used(), 100)

    def test_consume_strict_raises_and_does_not_mutate(self) -> None:
        w = AgentContextWindow(max_tokens=10)
        with self.assertRaises(WindowFullError):
            w.consume(11, strict=True)
        # A rejected strict push must leave the window untouched.
        self.assertEqual(w.used(), 0)
        self.assertEqual(w.log(), [])

    def test_consume_over_without_strict(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(150)
        self.assertEqual(w.used(), 150)
        self.assertEqual(w.remaining(), -50)


class ReserveTests(unittest.TestCase):
    def test_reserve_returns_self(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        self.assertIs(w.reserve(20), w)

    def test_reserve_updates_reserved(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.reserve(20)
        self.assertEqual(w.reserved(), 20)

    def test_reserve_replaces_previous(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.reserve(20).reserve(50)
        self.assertEqual(w.reserved(), 50)

    def test_reserve_reduces_available(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(30).reserve(20)
        self.assertEqual(w.available(), 50)

    def test_reserve_negative_raises(self) -> None:
        with self.assertRaises(ValueError):
            AgentContextWindow(max_tokens=100).reserve(-1)

    def test_available_clamped_to_zero(self) -> None:
        w = AgentContextWindow(max_tokens=10)
        w.consume(9).reserve(5)
        self.assertEqual(w.available(), 0)

    def test_available_zero_when_over_consumed(self) -> None:
        w = AgentContextWindow(max_tokens=10)
        w.consume(20)
        self.assertEqual(w.available(), 0)


class FractionTests(unittest.TestCase):
    def test_fraction_zero(self) -> None:
        self.assertEqual(AgentContextWindow(max_tokens=100).fraction(), 0.0)

    def test_fraction_half(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(50)
        self.assertAlmostEqual(w.fraction(), 0.5)

    def test_fraction_full(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(100)
        self.assertAlmostEqual(w.fraction(), 1.0)

    def test_fraction_over_one(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(150)
        self.assertAlmostEqual(w.fraction(), 1.5)

    def test_fraction_available(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(40).reserve(10)
        self.assertAlmostEqual(w.fraction_available(), 0.5)

    def test_fraction_available_zero_when_over(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(200)
        self.assertEqual(w.fraction_available(), 0.0)


class GuardTests(unittest.TestCase):
    def test_is_full_boundary(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(99)
        self.assertFalse(w.is_full())
        w.consume(1)
        self.assertTrue(w.is_full())

    def test_is_over(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(100)
        self.assertFalse(w.is_over())
        w.consume(1)
        self.assertTrue(w.is_over())

    def test_is_near_full_threshold(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(80)
        self.assertFalse(w.is_near_full(threshold=0.9))
        w.consume(11)
        self.assertTrue(w.is_near_full(threshold=0.9))

    def test_is_near_full_default(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(89)
        self.assertFalse(w.is_near_full())
        w.consume(1)
        self.assertTrue(w.is_near_full())

    def test_fits(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(50)
        self.assertTrue(w.fits(50))
        self.assertFalse(w.fits(51))

    def test_fits_respects_reservation(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(50).reserve(30)
        self.assertTrue(w.fits(20))
        self.assertFalse(w.fits(21))


class LogTests(unittest.TestCase):
    def test_log_records_entries(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(10, label="system").consume(20, label="user")
        log = w.log()
        self.assertEqual(len(log), 2)
        self.assertEqual(log[0], {"tokens": 10, "label": "system", "type": "consume"})

    def test_log_returns_copy(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(10, label="system")
        snapshot = w.log()
        snapshot.append({"bogus": True})
        # Mutating the returned list must not affect internal state.
        self.assertEqual(len(w.log()), 1)

    def test_reserve_logged(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.reserve(20, label="output")
        self.assertEqual(w.log()[0]["type"], "reserve")

    def test_used_by_label(self) -> None:
        w = AgentContextWindow(max_tokens=1000)
        w.consume(100, label="system").consume(200, label="system")
        w.consume(50, label="user")
        self.assertEqual(w.used_by_label("system"), 300)
        self.assertEqual(w.used_by_label("user"), 50)

    def test_used_by_label_missing(self) -> None:
        self.assertEqual(AgentContextWindow(max_tokens=100).used_by_label("nope"), 0)

    def test_used_by_label_ignores_reserves(self) -> None:
        w = AgentContextWindow(max_tokens=1000)
        w.reserve(500, label="output")
        # Reservations share the label namespace but must not count as "used".
        self.assertEqual(w.used_by_label("output"), 0)

    def test_labels_sorted_and_deduped(self) -> None:
        w = AgentContextWindow(max_tokens=1000)
        w.consume(10, label="z").consume(10, label="a").consume(10, label="a")
        self.assertEqual(w.labels(), ["a", "z"])

    def test_labels_excludes_none(self) -> None:
        w = AgentContextWindow(max_tokens=1000)
        w.consume(10).consume(10, label="x")
        self.assertEqual(w.labels(), ["x"])


class SummaryTests(unittest.TestCase):
    def test_summary_keys(self) -> None:
        s = AgentContextWindow(max_tokens=100).summary()
        for key in (
            "max_tokens",
            "used",
            "remaining",
            "reserved",
            "available",
            "fraction",
            "is_full",
        ):
            self.assertIn(key, s)

    def test_summary_values(self) -> None:
        w = AgentContextWindow(max_tokens=200)
        w.consume(50).reserve(20)
        s = w.summary()
        self.assertEqual(s["used"], 50)
        self.assertEqual(s["remaining"], 150)
        self.assertEqual(s["reserved"], 20)
        self.assertEqual(s["available"], 130)

    def test_summary_fraction_rounded(self) -> None:
        w = AgentContextWindow(max_tokens=3)
        w.consume(1)
        # 1/3 = 0.3333... rounded to 4 places.
        self.assertEqual(w.summary()["fraction"], 0.3333)


class ResetTests(unittest.TestCase):
    def test_reset_clears_everything(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(50).reserve(20)
        w.reset()
        self.assertEqual(w.used(), 0)
        self.assertEqual(w.reserved(), 0)
        self.assertEqual(w.log(), [])

    def test_reset_returns_self(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        self.assertIs(w.reset(), w)

    def test_reusable_after_reset(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(80).reset().consume(10)
        self.assertEqual(w.used(), 10)


class DunderTests(unittest.TestCase):
    def test_repr(self) -> None:
        w = AgentContextWindow(max_tokens=100)
        w.consume(30)
        r = repr(w)
        self.assertIn("used=30", r)
        self.assertIn("max=100", r)
        self.assertIn("remaining=70", r)


class ChainingTests(unittest.TestCase):
    def test_chaining(self) -> None:
        w = (
            AgentContextWindow(max_tokens=10000)
            .consume(1024, label="system")
            .consume(512, label="user")
            .reserve(2048)
        )
        self.assertEqual(w.used(), 1536)
        self.assertEqual(w.reserved(), 2048)


if __name__ == "__main__":
    unittest.main()
