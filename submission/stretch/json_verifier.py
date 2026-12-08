"""Bonus S3: Strict JSON output verifier for net_quantity."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)


class _DuplicateKeyError(ValueError):
    """Raised when a JSON object contains duplicate keys."""


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKeyError(f"Phát hiện khóa JSON bị trùng: {key!r}")
        obj[key] = value
    return obj


def _reject_non_standard_constants(_constant: str) -> None:
    raise ValueError("Không chấp nhận NaN/Infinity trong JSON.")


def parse_net_quantity_json(text: str) -> int | None:
    """Parse strict JSON object containing integer field `net_quantity`.

    Hợp đồng:
    - Toàn bộ chuỗi (sau khi strip whitespace ở hai đầu) phải là đúng một JSON object hợp lệ.
    - Chặn khóa trùng (duplicate keys) ở mọi mức lồng nhau của JSON.
    - Trường `net_quantity` bắt buộc tồn tại và có kiểu đúng `int` (từ chối `bool`, `float`, `str`, `None`).
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None
    try:
        parsed = json.loads(
            stripped,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_standard_constants,
        )
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return None
    val = parsed["net_quantity"]
    if type(val) is not int:
        return None
    return val


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm đầu ra JSON có trường `net_quantity` khớp đáp án chuẩn C0."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or not _CANONICAL_INT_RE.fullmatch(answer):
        return 0.0
    value = parse_net_quantity_json(text)
    if value is None:
        return 0.0
    try:
        target = int(answer)
    except ValueError:
        return 0.0
    return 1.0 if value == target else 0.0
