"""Scalar exercises for grouped policy objectives."""

import math


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sample_std(values: list[float]) -> float:
    """Std mẫu với mẫu số N - 1; một phần tử cho 0."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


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
    if not isinstance(rewards, list) or not all(_is_real(r) for r in rewards):
        raise ValueError("rewards phải là list số hữu hạn")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int dương")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G")
    if not _is_real(eps) or eps < 0:
        raise ValueError("eps phải hữu hạn và không âm")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải là group, batch hoặc none")
    if not rewards:
        return [], 0.0

    batch_std = _sample_std(list(rewards))
    advantages, zero_std_groups = [], 0
    groups = [rewards[i:i + G] for i in range(0, len(rewards), G)]
    for group in groups:
        mean = sum(group) / G
        group_std = _sample_std(group)
        std = batch_std if scale == "batch" else group_std
        if std <= 1e-8:
            zero_std_groups += 1
        denom = {"group": group_std + eps, "batch": batch_std + eps, "none": 1.0}[scale]
        advantages.extend(0.0 if denom == 0 else (r - mean) / denom for r in group)
    return advantages, zero_std_groups / len(groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if eps_high is None:
        eps_high = eps_low
    if not (_is_real(ratio) and ratio >= 0 and _is_real(adv)
            and _is_real(eps_low) and eps_low >= 0 and _is_real(eps_high) and eps_high >= 0):
        raise ValueError("Tham số clip sai miền")
    clipped = min(max(ratio, 1 - eps_low), 1 + eps_high)
    return -min(ratio * adv, clipped * adv)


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
        raise ValueError("loss_type phải là grpo hoặc dapo")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng")
    for losses, bits in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(bits, list) or len(losses) != len(bits):
            raise ValueError("Mỗi hàng per_token và mask phải cùng độ dài")
        if not all(_is_real(x) for x in losses):
            raise ValueError("token loss phải là số hữu hạn")
        if not all(type(b) is int and b in (0, 1) for b in bits):
            raise ValueError("mask chỉ được là 0 hoặc 1")
    kept = [[x for x, b in zip(losses, bits) if b == 1] for losses, bits in zip(per_token, mask)]
    if loss_type == "grpo":
        if not kept:
            return 0.0
        return sum((sum(row) / len(row) if row else 0.0) for row in kept) / len(kept)
    total_tokens = sum(len(row) for row in kept)
    if total_tokens == 0:
        return 0.0
    return sum(sum(row) for row in kept) / total_tokens
