"""Values that Python's JSON parser accepts and JSON or UTF-8 cannot hold:
NaN, the infinities and lone surrogates."""
from __future__ import annotations

import math
from typing import Any

from memd.core import textnorm


def _find_unsafe(value: Any) -> tuple[list, Any] | None:
    """(path, bad value) of the first such value inside a parsed dict or
    list, or None. The path is built only on the way out, innermost step
    first: a path per element made the check of a large list take seconds."""
    if isinstance(value, dict):
        for k in value:
            if not k.isascii() and textnorm.lone_surrogate(k) >= 0:
                return [], {k: None}
        items = value.items()
    else:
        items = enumerate(value)
    for k, v in items:
        if v is None or isinstance(v, int):
            continue
        if isinstance(v, str):
            found = ([], v) if not v.isascii() and textnorm.lone_surrogate(v) >= 0 else None
        elif isinstance(v, float):
            found = None if math.isfinite(v) else ([], v)
        else:
            found = _find_unsafe(v)
        if found is not None:
            found[0].append(k)
            return found
    return None


def require_json_safe(body: Any) -> None:
    """Raise ValueError when `body` (from json.loads) holds NaN, an infinity
    or a string with a lone surrogate; the message names the field
    ("events[0].meta.score")."""
    found = _find_unsafe([body])
    if found is None:
        return
    path, bad = found
    field = ""
    for step in reversed(path[:-1]):      # the last step is the list above
        if isinstance(step, int):
            field += f"[{step}]"
        else:
            field += f".{step}" if field else step
    if isinstance(bad, float):
        raise ValueError(f"field {field!r} is {bad}, which JSON cannot hold; send a finite number")
    textnorm.require_unicode(bad, field)


def finite_or_null(value: Any) -> Any:
    """A copy of `value` with None for each NaN or infinity in it."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite_or_null(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_or_null(v) for v in value]
    return value
