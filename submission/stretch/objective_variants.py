"""Bonus S4: Objective variants (Dr. GRPO & Sequence-level Importance Sampling)."""

import math


def _is_number(val) -> bool:
    return type(val) in (int, float) and math.isfinite(val)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Tính advantage không chia std theo Dr. GRPO (Liu et al., 2025).

    Loại bỏ thiên lệch độ khó câu hỏi (question-level difficulty bias) bằng cách chỉ
    trừ trung bình nhóm: A_i = R_i - mean_group(R), không chia cho std(R).
    """
    if not isinstance(rewards, list) or not all(_is_number(r) for r in rewards):
        raise ValueError("rewards phải là list số hữu hạn.")
    if type(G) is not int or G < 1 or len(rewards) % G != 0:
        raise ValueError("G phải là int dương và chia hết độ dài rewards.")
    if not rewards:
        return []

    out: list[float] = []
    for g in range(len(rewards) // G):
        chunk = [float(r) for r in rewards[g * G : (g + 1) * G]]
        if min(chunk) == max(chunk):
            out.extend([0.0] * G)
        else:
            mean_g = sum(chunk) / G
            out.extend([0.0 if x == mean_g else float(x - mean_g) for x in chunk])
    return out


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_len: int,
) -> float:
    """Gộp loss theo Dr. GRPO: chia cho hằng số cố định (B * max_len) thay vì độ dài từng chuỗi.

    Loại bỏ length bias của GRPO (vốn khuyến khích sinh câu sai càng dài càng ít bị phạt trên mỗi token).
    Công thức: L_DrGRPO = (1 / (B * max_len)) * sum_i sum_t (mask_{i,t} * loss_{i,t}).
    """
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng.")
    for tok_row, mask_row in zip(per_token, mask):
        if not isinstance(tok_row, list) or not isinstance(mask_row, list) or len(tok_row) != len(mask_row):
            raise ValueError("Mỗi hàng của per_token và mask phải cùng độ dài.")
        for tok, m_val in zip(tok_row, mask_row):
            if not _is_number(tok) or type(m_val) is not int or m_val not in (0, 1):
                raise ValueError("Dữ liệu token loss hoặc mask không hợp lệ.")
    if not per_token:
        return 0.0

    total = sum(
        float(tok)
        for tok_row, mask_row in zip(per_token, mask)
        for tok, m_val in zip(tok_row, mask_row)
        if m_val == 1
    )
    denom = len(per_token) * max_len
    val = total / denom
    return 0.0 if val == 0.0 else float(val)


def sequence_is_clipped_loss(
    log_ratios: list[list[float]],
    mask: list[list[int]],
    advantages: list[float],
    eps_low: float = 0.2,
    eps_high: float | None = None,
    geometric: bool = True,
) -> float:
    """Sequence-level Importance Sampling surrogate loss (GSPO / Sequence-IS).

    Với mỗi completion i có T_i token hợp lệ (mask=1):
    - Nếu geometric=True (chuẩn hóa theo độ dài GSPO):
        s_i = exp( (1 / T_i) * sum_{t: mask=1} log(pi_theta / pi_old) )
    - Nếu geometric=False (tích tỷ số xác suất cả chuỗi):
        s_i = exp( sum_{t: mask=1} log(pi_theta / pi_old) )
    Sau đó clip s_i vào [1 - eps_low, 1 + eps_high] và tính trung bình
    -min(s_i * A_i, clip(s_i) * A_i) trên toàn bộ các chuỗi có T_i > 0 (chuỗi T_i = 0 đóng góp 0).
    """
    if not isinstance(log_ratios, list) or not isinstance(mask, list) or not isinstance(advantages, list):
        raise ValueError("Đầu vào phải là list.")
    if not (len(log_ratios) == len(mask) == len(advantages)):
        raise ValueError("log_ratios, mask và advantages phải cùng số phần tử.")
    if not _is_number(eps_low) or eps_low < 0:
        raise ValueError("eps_low không hợp lệ.")
    high = float(eps_low) if eps_high is None else eps_high
    if not _is_number(high) or high < 0:
        raise ValueError("eps_high không hợp lệ.")
    if type(geometric) is not bool:
        raise ValueError("geometric phải là bool.")

    for lr_row, m_row, adv in zip(log_ratios, mask, advantages):
        if not isinstance(lr_row, list) or not isinstance(m_row, list) or len(lr_row) != len(m_row):
            raise ValueError("Mỗi hàng log_ratios và mask phải cùng độ dài.")
        if not _is_number(adv):
            raise ValueError("Advantage phải là số thực hữu hạn.")
        for lr, mv in zip(lr_row, m_row):
            if not _is_number(lr) or type(mv) is not int or mv not in (0, 1):
                raise ValueError("Giá trị log_ratio hoặc mask không hợp lệ.")

    if not log_ratios:
        return 0.0

    seq_losses: list[float] = []
    lo_bound = 1.0 - float(eps_low)
    hi_bound = 1.0 + float(high)
    for lr_row, m_row, adv in zip(log_ratios, mask, advantages):
        kept = [float(lr) for lr, mv in zip(lr_row, m_row) if mv == 1]
        if not kept:
            seq_losses.append(0.0)
            continue
        exponent = (sum(kept) / len(kept)) if geometric else sum(kept)
        s_i = math.exp(exponent)
        clipped = min(max(s_i, lo_bound), hi_bound)
        a_val = float(adv)
        seq_losses.append(-min(s_i * a_val, clipped * a_val))

    val = sum(seq_losses) / len(seq_losses)
    return 0.0 if val == 0.0 else float(val)
