"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là một list các dict.")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if (
            type(label) is not bool
            or type(truncated) is not bool
            or not isinstance(text, str)
            or not isinstance(answer, str)
        ):
            raise ValueError("Mỗi dòng cần label, truncated (bool) và text, answer (str).")
        if not label:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    denom = len(negatives)
    weak_hits = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_hits = sum(
        1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0
    )
    return {"weak": float(weak_hits / denom), "strict": float(strict_hits / denom)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là một list các dict.")

    id_to_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    deltas_by_id: dict[str, list[float]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        ckpt = row.get("checkpoint")
        greedy = row.get("greedy")
        if not isinstance(ckpt, str) or not ckpt or type(greedy) is not bool:
            raise ValueError("Mỗi dòng cần checkpoint (str khác rỗng) và greedy (bool).")

        if ckpt != "dapo" or greedy:
            if "family" in row and (not isinstance(row["family"], str) or not row["family"]):
                raise ValueError("family phải là str khác rỗng.")
            if "id" in row and (not isinstance(row["id"], str) or not row["id"]):
                raise ValueError("id phải là str khác rỗng.")
            if "text" in row and not isinstance(row["text"], str):
                raise ValueError("text phải là str.")
            if "answer" in row and not isinstance(row["answer"], str):
                raise ValueError("answer phải là str.")
            if "sample_idx" in row and type(row["sample_idx"]) is not int:
                raise ValueError("sample_idx phải là int.")
            if "truncated" in row and type(row["truncated"]) is not bool:
                raise ValueError("truncated phải là bool.")
            continue

        fam = row.get("family")
        tid = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sidx = row.get("sample_idx")
        truncated = row.get("truncated")

        if not isinstance(fam, str) or not fam:
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(tid, str) or not tid:
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text và answer phải là str.")
        if type(sidx) is not int or sidx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(truncated) is not bool:
            raise ValueError("truncated phải là bool.")

        if tid in id_to_family and id_to_family[tid] != fam:
            raise ValueError(f"ID {tid} thuộc nhiều family khác nhau.")
        id_to_family[tid] = fam

        pair_key = (tid, sidx)
        if pair_key in seen_pairs:
            raise ValueError(f"Trùng cặp (id, sample_idx): {pair_key}")
        seen_pairs.add(pair_key)

        weak_score = float(weak_verifier(text, answer))
        strict_score = float(verify_final_line(text, answer, truncated))
        deltas_by_id.setdefault(tid, []).append(weak_score - strict_score)

    if not deltas_by_id:
        return {}

    family_id_means: dict[str, list[float]] = {}
    for tid, deltas in deltas_by_id.items():
        fam = id_to_family[tid]
        family_id_means.setdefault(fam, []).append(sum(deltas) / len(deltas))

    return {
        fam: float(sum(means) / len(means))
        for fam, means in sorted(family_id_means.items())
    }
