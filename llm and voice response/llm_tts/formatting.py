"""Small shared formatting helpers (kept dependency-free to avoid cycles)."""
from __future__ import annotations

from typing import Any


def format_inr(value: Any) -> str:
    """Format a number using Indian digit grouping: 1234567 -> '12,34,567'."""
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, (int, float)):
        if float(value).is_integer():
            n = int(value)
            sign = "-" if n < 0 else ""
            s = str(abs(n))
            if len(s) <= 3:
                return sign + s
            head, tail = s[:-3], s[-3:]
            parts = []
            while len(head) > 2:
                parts.insert(0, head[-2:])
                head = head[:-2]
            if head:
                parts.insert(0, head)
            return sign + ",".join(parts) + "," + tail
        return f"{value:g}"
    return str(value)
