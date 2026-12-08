"""Scalar exercises for grouped policy objectives."""

import math


def _is_number(val) -> bool:
    return type(val) in (int, float) and math.isfinite(val)


def _mean_and_sample_std(values: list[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    if min(values) == max(values):
        return float(values[0]), 0.0
    mean_val = sum(values) / n
    if n == 1:
        return mean_val, 0.0
    variance = sum((x - mean_val) ** 2 for x in values) / (n - 1)
    return mean_val, math.sqrt(variance)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or not all(_is_number(r) for r in rewards):
        raise ValueError("rewards phải là list các số thực hữu hạn.")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int dương.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài của rewards phải chia hết cho G.")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải thuộc {'group', 'batch', 'none'}.")
    if not _is_number(eps) or eps < 0:
        raise ValueError("eps phải là số hữu hạn không âm.")

    if not rewards:
        return ([], 0.0)

    float_rewards = [float(r) for r in rewards]
    eps_val = float(eps)
    _, batch_std = _mean_and_sample_std(float_rewards) if scale == "batch" else (0.0, 0.0)

    num_groups = len(float_rewards) // G
    advantages: list[float] = []
    zero_std_groups = 0

    for idx in range(num_groups):
        group = float_rewards[idx * G : (idx + 1) * G]
        mean_g, std_g = _mean_and_sample_std(group)
        ref_std = batch_std if scale == "batch" else std_g
        if ref_std <= 1e-8:
            zero_std_groups += 1

        if scale == "group":
            denom = std_g + eps_val
        elif scale == "batch":
            denom = batch_std + eps_val
        else:
            denom = 1.0

        for val in group:
            if denom == 0.0:
                advantages.append(0.0)
            else:
                diff = val - mean_g
                advantages.append(0.0 if diff == 0.0 else float(diff / denom))

    return (advantages, float(zero_std_groups / num_groups))


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_number(ratio) or ratio < 0:
        raise ValueError("ratio phải là số hữu hạn không âm.")
    if not _is_number(adv):
        raise ValueError("adv phải là số thực hữu hạn.")
    if not _is_number(eps_low) or eps_low < 0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    if eps_high is None:
        high = float(eps_low)
    else:
        if not _is_number(eps_high) or eps_high < 0:
            raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")
        high = float(eps_high)

    r_val = float(ratio)
    a_val = float(adv)
    low = float(eps_low)
    clipped = min(max(r_val, 1.0 - low), 1.0 + high)
    loss = -min(r_val * a_val, clipped * a_val)
    return 0.0 if loss == 0.0 else float(loss)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là 'grpo' hoặc 'dapo'.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list có cùng số hàng.")

    for tok_row, mask_row in zip(per_token, mask):
        if not isinstance(tok_row, list) or not isinstance(mask_row, list) or len(tok_row) != len(mask_row):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        for tok, m_val in zip(tok_row, mask_row):
            if not _is_number(tok):
                raise ValueError("Mỗi token loss phải là số thực hữu hạn.")
            if type(m_val) is not int or m_val not in (0, 1):
                raise ValueError("Mỗi phần tử của mask phải là int 0 hoặc 1.")

    if not per_token:
        return 0.0

    if loss_type == "grpo":
        seq_losses: list[float] = []
        for tok_row, mask_row in zip(per_token, mask):
            kept = [float(tok) for tok, m_val in zip(tok_row, mask_row) if m_val == 1]
            seq_losses.append((sum(kept) / len(kept)) if kept else 0.0)
        val = sum(seq_losses) / len(per_token)
        return 0.0 if val == 0.0 else float(val)

    kept_all = [
        float(tok)
        for tok_row, mask_row in zip(per_token, mask)
        for tok, m_val in zip(tok_row, mask_row)
        if m_val == 1
    ]
    if not kept_all:
        return 0.0
    val = sum(kept_all) / len(kept_all)
    return 0.0 if val == 0.0 else float(val)
