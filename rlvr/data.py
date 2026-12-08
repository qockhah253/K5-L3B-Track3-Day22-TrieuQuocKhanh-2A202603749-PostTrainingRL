"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash

_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là kiểu str.")

    length = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < length and expr[pos].isspace():
            pos += 1

    def parse_factor() -> str:
        nonlocal pos
        skip_ws()
        if pos >= length:
            raise ValueError("Biểu thức thiếu toán hạng.")
        ch = expr[pos]
        if ch == "(":
            pos += 1
            node = parse_expr()
            skip_ws()
            if pos >= length or expr[pos] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc ')'.")
            pos += 1
            return node
        start = pos
        if ch == "-":
            pos += 1
            if pos >= length or not ("0" <= expr[pos] <= "9"):
                raise ValueError("Dấu âm một ngôi phải đứng liền trước literal số nguyên ASCII.")
        if pos >= length or not ("0" <= expr[pos] <= "9"):
            raise ValueError(f"Ký tự không hợp lệ tại vị trí {pos}: {expr[pos]!r}")
        while pos < length and ("0" <= expr[pos] <= "9"):
            pos += 1
        return str(int(expr[start:pos]))

    def parse_term() -> str:
        nonlocal pos
        left = parse_factor()
        while True:
            skip_ws()
            if pos < length and expr[pos] == "*":
                pos += 1
                right = parse_factor()
                if right < left:
                    left, right = right, left
                left = f"({left}*{right})"
            else:
                break
        return left

    def parse_expr() -> str:
        nonlocal pos
        left = parse_term()
        while True:
            skip_ws()
            if pos < length and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_term()
                if op == "+" and right < left:
                    left, right = right, left
                left = f"({left}{op}{right})"
            else:
                break
        return left

    result = parse_expr()
    skip_ws()
    if pos != length:
        raise ValueError(f"Cú pháp biểu thức dư ký tự tại vị trí {pos}.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là một list các dict.")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families không hợp lệ.")
    for fam in heldout_families:
        if not isinstance(fam, str) or not fam:
            raise ValueError("Tên họ trong heldout_families phải là str khác rỗng.")
    heldout_set = set(heldout_families)

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        orig_split = row.get("split")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Trường id phải là str khác rỗng.")
        if not isinstance(family, str) or not family:
            raise ValueError("Trường family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("Trường expr phải là str.")
        fp = expr_fingerprint(expr)
        if (
            not isinstance(prompt, list)
            or not prompt
            or not all(
                isinstance(msg, dict)
                and isinstance(msg.get("content"), str)
                and ("role" not in msg or isinstance(msg["role"], str))
                for msg in prompt
            )
        ):
            raise ValueError("Trường prompt phải là danh sách message hợp lệ.")
        if orig_split not in _SPLIT_PRIORITY:
            raise ValueError(f"Trường split không hợp lệ: {orig_split!r}")
        if family in heldout_set:
            target_split = "heldout"
        else:
            if orig_split not in ("train_pool", "dev"):
                raise ValueError("Họ ngoài heldout_families phải có split là train_pool hoặc dev.")
            target_split = orig_split
        try:
            phash = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Không thể chuẩn hóa JSON của dòng dữ liệu.") from exc

        sort_key = (
            task_id,
            _SPLIT_PRIORITY[target_split],
            _SPLIT_PRIORITY[orig_split],
            canonical_json,
        )
        prepared.append((sort_key, target_split, task_id, phash, fp, dict(row)))

    prepared.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for _, target_split, task_id, phash, fp, row_copy in prepared:
        if task_id in seen_ids or phash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(phash)
        seen_fps.add(fp)
        splits[target_split].append(row_copy)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in (int, float) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong đoạn [0, 1].")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    p_val = float(p)
    if G == 1 or p_val == 0.0 or p_val == 1.0:
        return 1.0
    return float((p_val ** G) + ((1.0 - p_val) ** G))


def _validate_passrates(passrates: list[dict]) -> list[dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là một list các dict.")
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong passrates phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str khác rỗng.")
        if task_id in seen_ids:
            raise ValueError(f"Trùng ID trong passrates: {task_id}")
        seen_ids.add(task_id)
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng.")
        if type(c) is not int or not (0 <= c <= 8):
            raise ValueError("c phải là số nguyên từ 0 đến 8.")
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError("Trường n nếu có phải là số nguyên bằng 8.")
    return passrates


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    _validate_passrates(passrates)
    if type(n) is not int or n < 0:
        raise ValueError("n phải là số nguyên không âm.")
    if type(lo) is not int or type(hi) is not int or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải thỏa 0 <= lo <= hi <= 8.")
    if type(per_family) is not bool:
        raise ValueError("per_family phải là kiểu bool.")

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError("Số dòng đủ điều kiện nhỏ hơn n.")
    if n == 0:
        return []

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family: dict[str, list[str]] = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])

    sorted_families = sorted(by_family)
    offsets = {fam: 0 for fam in sorted_families}
    selected: list[str] = []
    while len(selected) < n:
        for fam in sorted_families:
            idx = offsets[fam]
            if idx < len(by_family[fam]):
                selected.append(by_family[fam][idx])
                offsets[fam] = idx + 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    _validate_passrates(passrates)
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    if not isinstance(ids, list):
        raise ValueError("ids phải là một list các str.")

    c_by_id = {row["id"]: row["c"] for row in passrates}
    seen_req: set[str] = set()
    for task_id in ids:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Mỗi ID trong ids phải là str khác rỗng.")
        if task_id in seen_req:
            raise ValueError(f"ID bị lặp trong ids: {task_id}")
        if task_id not in c_by_id:
            raise ValueError(f"ID không tồn tại trong passrates: {task_id}")
        seen_req.add(task_id)

    if not ids:
        return 0.0

    total = sum(zero_std_prob(c_by_id[task_id] / 8.0, G) for task_id in ids)
    return float(total / len(ids))
