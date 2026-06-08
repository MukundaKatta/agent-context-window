# agent-context-window

Track context window usage and remaining capacity for LLM agents.

```python
from agent_context_window import AgentContextWindow

window = AgentContextWindow(max_tokens=200_000)

window.consume(1024, label="system")
window.consume(4096, label="history")
window.consume(512,  label="user_turn")

print(window.used())       # 5632
print(window.remaining())  # 194368
print(window.fraction())   # 0.0282...

# Reserve output space before calling the model
window.reserve(4096, label="output")
print(window.available())  # remaining minus reserved

# Guards
print(window.is_near_full(threshold=0.9))   # False
print(window.fits(1000))                    # True

# Per-label breakdown
print(window.used_by_label("system"))   # 1024
print(window.labels())                  # ["history", "system", "user_turn"]

print(window.summary())
```

## Install

```bash
pip install agent-context-window
```

## Features

- Track consumed tokens with optional per-label attribution
- `reserve(n)` sets aside output space; `available()` = remaining minus reserved
- `is_near_full(threshold=0.9)`, `fits(n)`, `is_full()`, `is_over()`
- `consume(..., strict=True)` raises `WindowFullError` before exceeding limit
- `fraction()` and `fraction_available()` for proportional checks
- `used_by_label(label)` and `labels()` for breakdown queries
- `reset()` to reuse for the next call
- Fully type-hinted and ships a `py.typed` marker (PEP 561)
- Zero runtime dependencies

## API

```python
w = AgentContextWindow(max_tokens=N)

w.consume(tokens, *, label=None, strict=False)  -> self
w.reserve(tokens, *, label=None)                -> self
w.reset()                                       -> self

w.used()               -> int
w.remaining()          -> int
w.reserved()           -> int
w.available()          -> int   # remaining - reserved, min 0
w.fraction()           -> float
w.fraction_available() -> float

w.is_full()            -> bool
w.is_over()            -> bool
w.is_near_full(threshold=0.9) -> bool
w.fits(tokens)         -> bool

w.used_by_label(label) -> int
w.labels()             -> list[str]
w.log()                -> list[dict]
w.summary()            -> dict

w.max_tokens           -> int   (property)
```

## Development

The test suite uses only the standard-library `unittest` module, so it runs
with no third-party packages installed:

```bash
python -m unittest discover -s tests -v
```

Linting (optional) uses [ruff](https://docs.astral.sh/ruff/):

```bash
pip install -e ".[dev]"
ruff check src tests
```

## License

MIT
