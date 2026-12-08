"""Minh họa cách vá verifier cho mục R6.2 (không sửa rlvr/verifiers.py)."""

import re

_STRICT_LINE_RE = re.compile(r"Đáp số: (0|-[1-9][0-9]*|[1-9][0-9]*)", re.ASCII)
_ANY_MINUS_LOOKALIKE_RE = re.compile(r"[\u2212\u2010\u2011\u2012\u2013\u2014\ufe63\uff0d]")


def patched_number_verifier(text: str, answer: str, truncated: bool = False) -> float:
    """Verifier đã vá lỗi tách mất dấu trừ Unicode (U+2212 '−') và neo chặt hợp đồng dòng cuối.

    1. Từ chối ngay nếu truncated=True, sai kiểu dữ liệu hoặc có ký tự dấu trừ Unicode giả dạng.
    2. Chỉ chấp nhận duy nhất một dòng bắt đầu bằng 'Đáp số:' và dòng đó phải là dòng cuối
       khác rỗng với đúng mẫu 'Đáp số: <số nguyên chuẩn C0>'.
    """
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or not re.fullmatch(r"0|-[1-9][0-9]*|[1-9][0-9]*", answer, flags=re.ASCII):
        return 0.0
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return 0.0
    if sum(1 for line in lines if line.lstrip().startswith("Đáp số:")) != 1:
        return 0.0
    last = lines[-1]
    if _ANY_MINUS_LOOKALIKE_RE.search(last):
        return 0.0
    match = _STRICT_LINE_RE.fullmatch(last)
    if match is None:
        return 0.0
    return 1.0 if int(match.group(1)) == int(answer) else 0.0
