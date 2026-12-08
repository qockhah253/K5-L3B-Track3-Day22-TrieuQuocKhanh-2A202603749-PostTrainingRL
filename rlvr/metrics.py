"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_number(val) -> bool:
    return type(val) in (int, float) and math.isfinite(val)


def _exact_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    if min(values) == max(values):
        return float(values[0])
    return float(sum(values) / len(values))


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k phải là số nguyên (không nhận bool).")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Phải thỏa 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - (math.comb(n - c, k) / math.comb(n, k)))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, families phải là dict.")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, families phải có cùng tập ID khác rỗng.")
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters phải là int dương và seed phải là int.")

    by_family: dict[str, list[float]] = {}
    for task_id in sorted(a.keys()):
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        va, vb = a[task_id], b[task_id]
        fam = families[task_id]
        if not _is_number(va) or not _is_number(vb):
            raise ValueError("Giá trị trong a và b phải là số thực hữu hạn.")
        if not isinstance(fam, str) or not fam:
            raise ValueError("Tên họ trong families phải là str khác rỗng.")
        by_family.setdefault(fam, []).append(float(va) - float(vb))

    sorted_groups = [by_family[fam] for fam in sorted(by_family.keys())]
    all_deltas = [delta for group in sorted_groups for delta in group]
    point_estimate = _exact_mean(all_deltas)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        sample_deltas: list[float] = []
        for group in sorted_groups:
            m = len(group)
            for _ in range(m):
                sample_deltas.append(group[rng.randrange(m)])
        boot_means.append(_exact_mean(sample_deltas))

    boot_means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = max(0, math.ceil(0.975 * iters) - 1)
    return (point_estimate, boot_means[lo_idx], boot_means[hi_idx])


def _compute_group_metrics(group_rows: list[dict], pair_rows: dict[str, list[dict]],
                           ks: list[int]) -> dict:
    result: dict = {}
    ids = sorted(pair_rows.keys())
    for k in ks:
        per_id_scores = []
        for tid in ids:
            sampled = [r for r in pair_rows[tid] if not r["greedy"]]
            n = len(sampled)
            c = sum(r["correct"] for r in sampled)
            per_id_scores.append(pass_at_k(n, c, k))
        result[f"pass_at_{k}"] = float(sum(per_id_scores) / len(per_id_scores))

    greedy_rows = [r for r in group_rows if r["greedy"]]
    result["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
    total_rows = len(group_rows)
    result["format_rate"] = float(sum(1 for r in group_rows if r["formatted"]) / total_rows)
    result["truncation_rate"] = float(sum(1 for r in group_rows if r["truncated"]) / total_rows)
    result["mean_length"] = float(sum(r["length"] for r in group_rows) / total_rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là một list các dict.")
    if isinstance(k_list, (str, bytes, dict)):
        raise ValueError("k_list phải là dãy các int dương.")
    try:
        ks = list(k_list)
    except TypeError as exc:
        raise ValueError("k_list phải là một dãy khả duyệt.") from exc
    if not ks or any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải là dãy các int dương duy nhất.")

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = {}
    pairs: dict[tuple[str, str], list[dict]] = {}
    pair_family: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong rows phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        sidx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint phải là str khác rỗng.")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(tid, str) or not tid:
            raise ValueError("id phải là str khác rỗng.")
        if type(sidx) is not int or sidx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, truncated phải là kiểu bool.")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if type(length) is not int or length < 0:
            raise ValueError("length phải là int không âm.")

        key = (ckpt, tid)
        if key in pair_family and pair_family[key] != fam:
            raise ValueError(f"Cặp {key} xuất hiện ở nhiều family khác nhau.")
        pair_family[key] = fam

        seen_sidx = pair_samples.setdefault(key, set())
        if sidx in seen_sidx:
            raise ValueError(f"Trùng sample_idx={sidx} trong cặp {key}.")
        seen_sidx.add(sidx)

        by_ckpt.setdefault(ckpt, []).append(row)
        pairs.setdefault(key, []).append(row)

    max_k = max(ks)
    for key, p_rows in pairs.items():
        n_greedy = sum(1 for r in p_rows if r["greedy"])
        n_sampled = len(p_rows) - n_greedy
        if n_greedy != 1 or n_sampled < 1:
            raise ValueError(f"Cặp {key} cần ít nhất 1 mẫu thường và đúng 1 mẫu greedy.")
        if max_k > n_sampled:
            raise ValueError(f"Giá trị k vượt quá số mẫu thường ({n_sampled}) của cặp {key}.")

    output: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_pairs: dict[str, list[dict]] = {}
        fam_rows: dict[str, list[dict]] = {}
        fam_pairs: dict[str, dict[str, list[dict]]] = {}

        for row in ckpt_rows:
            tid = row["id"]
            fam = row["family"]
            ckpt_pairs.setdefault(tid, []).append(row)
            fam_rows.setdefault(fam, []).append(row)
            fam_pairs.setdefault(fam, {}).setdefault(tid, []).append(row)

        ckpt_summary = _compute_group_metrics(ckpt_rows, ckpt_pairs, ks)
        ckpt_summary["by_family"] = {
            fam: _compute_group_metrics(fam_rows[fam], fam_pairs[fam], ks)
            for fam in sorted(fam_rows.keys())
        }
        output[ckpt] = ckpt_summary

    return output
