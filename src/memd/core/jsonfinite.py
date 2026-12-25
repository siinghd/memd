"""NaN and the infinities: Python floats that JSON cannot hold."""
from __future__ import annotations

import math
from typing import Any


def require_finite(value: Any, field: str) -> None:
    """Raise ValueError when a number in `value` (or in the dicts and lists
    it holds) is NaN or infinite; the message names the field
    ("events[0].meta.score")."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"field {field!r} is {value}, which JSON cannot hold; send a finite number")
    elif isinstance(value, dict):
        for k, v in value.items():
            require_finite(v, f"{field}.{k}" if field else str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            require_finite(v, f"{field}[{i}]")


def finite_or_null(value: Any) -> Any:
    """A copy of `value` with None for each NaN or infinity in it."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite_or_null(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_or_null(v) for v in value]
    return value
