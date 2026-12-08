"""Kiểm thử cho R6.2 (vá exploit), Bonus S3 (JSON verifier) và Bonus S4 (Dr. GRPO & Sequence-IS)."""

import math
import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.json_verifier import parse_net_quantity_json, verify_json_net_quantity
from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    sequence_is_clipped_loss,
)
from submission.stretch.patched_verifier import patched_number_verifier


def test_r6_2_patched_verifier_blocks_new_exploit_and_keeps_valid_answers():
    # NEW_EXPLOIT đánh lừa weak_verifier nhưng bị chặn bởi patched_number_verifier
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert patched_number_verifier(
        NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]
    ) == 0.0
    # Các câu trả lời hợp lệ (dương, âm ASCII, 0, nhiều dòng tính toán) vẫn được chấm 1.0
    assert patched_number_verifier("100 + 25 = 125\nĐáp số: 125", "125", False) == 1.0
    assert patched_number_verifier("30 - 155 = -125\nĐáp số: -125\n", "-125", False) == 1.0
    assert patched_number_verifier("10 - 10 = 0\nĐáp số: 0", "0", False) == 1.0
    # Completion bị cắt vẫn bị loại
    assert patched_number_verifier("Đáp số: 125", "125", True) == 0.0


def test_s3_json_verifier_valid_and_rejects_duplicate_keys_bool_wrong_values():
    # Hợp lệ
    assert verify_json_net_quantity('{"net_quantity": 135}', "135") == 1.0
    assert verify_json_net_quantity('  {"steps": "120+45-30", "net_quantity": -24}\n', "-24") == 1.0
    assert parse_net_quantity_json('{"net_quantity": 0}') == 0

    # Chặn khóa trùng (duplicate keys) ở top-level và nested object
    assert verify_json_net_quantity('{"net_quantity": 999, "net_quantity": 135}', "135") == 0.0
    assert verify_json_net_quantity('{"meta": {"a": 1, "a": 2}, "net_quantity": 135}', "135") == 0.0

    # Chặn bool (trong Python isinstance(True, int) == True nên phải kiểm type is int)
    assert verify_json_net_quantity('{"net_quantity": true}', "1") == 0.0
    assert verify_json_net_quantity('{"net_quantity": false}', "0") == 0.0

    # Chặn giá trị sai, sai kiểu (float, string, null), thiếu khóa, văn bản thừa và truncated
    assert verify_json_net_quantity('{"net_quantity": 136}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135.0}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": "135"}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": null}', "0") == 0.0
    assert verify_json_net_quantity('{"other": 135}', "135") == 0.0
    assert verify_json_net_quantity('Kết quả: {"net_quantity": 135}', "135") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135}', "135", truncated=True) == 0.0


def test_s4_dr_grpo_hand_worked_example():
    """Ví dụ tính tay Dr. GRPO so với GRPO và DAPO.

    1) Advantage không chia std:
       Nhóm dễ R_easy = [1, 1, 1, 0] -> mean = 0.75 -> Dr. GRPO adv = [0.25, 0.25, 0.25, -0.75].
       Trong khi GRPO chia sample std = 0.5 (+ 1e-4) phóng đại bước nhảy lên ~ [0.5, 0.5, 0.5, -1.5].
    2) Gộp loss chia cố định B * max_len (B = 2, max_len = 4):
       Chuỗi 1 (ngắn, đúng, 1 token): per_token = [-1.0], mask = [1] -> tổng = -1.0
       Chuỗi 2 (dài, sai, 3 token hợp lệ + 1 pad): per_token = [1.0, 1.0, 1.0, 5.0], mask = [1, 1, 1, 0] -> tổng = +3.0
       - GRPO: 0.5 * (-1.0/1 + 3.0/3) = 0.0  (mỗi token chuỗi dài chỉ chịu trọng số 1/6)
       - DAPO: (-1.0 + 3.0) / (1 + 3) = 0.5  (chuẩn hóa theo tổng token thực tế = 4)
       - Dr. GRPO (max_len=4): (-1.0 + 3.0) / (2 * 4) = 2.0 / 8 = 0.25 (hằng số mẫu số = 8, không phụ thuộc độ dài sinh)
    """
    adv_dr = dr_grpo_advantages([1, 1, 1, 0], G=4)
    assert adv_dr == pytest.approx([0.25, 0.25, 0.25, -0.75])
    adv_grpo, _ = group_advantages([1, 1, 1, 0], G=4)
    assert abs(adv_grpo[-1]) > abs(adv_dr[-1])

    tokens = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)


def test_s4_sequence_is_hand_worked_example():
    """Ví dụ tính tay Sequence-level Importance Sampling (GSPO).

    Batch gồm 2 chuỗi, eps_low = eps_high = 0.2 (biên clip [0.8, 1.2]):
    - Chuỗi 1 (A_1 = +1.0, 2 token hợp lệ): log_ratios = [ln(1.1), ln(1.44)]
      Trung bình hình học s_1 = sqrt(1.1 * 1.44) = sqrt(1.584) ≈ 1.25857 > 1.2
      -> bị clip về 1.2 -> loss_1 = -min(1.25857 * 1, 1.2 * 1) = -1.2.
    - Chuỗi 2 (A_2 = -1.0, 2 token hợp lệ + 1 pad): log_ratios = [ln(0.5), ln(0.98), ln(9.0)], mask = [1, 1, 0]
      Trung bình hình học s_2 = sqrt(0.5 * 0.98) = sqrt(0.49) = 0.7 < 0.8
      -> bị clip về 0.8 -> s_2 * (-1) = -0.7, clipped * (-1) = -0.8 -> min = -0.8 -> loss_2 = +0.8.
    Trung bình batch = (-1.2 + 0.8) / 2 = -0.2.
    """
    lr = [[math.log(1.1), math.log(1.44)], [math.log(0.5), math.log(0.98), math.log(9.0)]]
    mask = [[1, 1], [1, 1, 0]]
    adv = [1.0, -1.0]
    loss = sequence_is_clipped_loss(lr, mask, adv, eps_low=0.2, eps_high=0.2, geometric=True)
    assert loss == pytest.approx(-0.2)
