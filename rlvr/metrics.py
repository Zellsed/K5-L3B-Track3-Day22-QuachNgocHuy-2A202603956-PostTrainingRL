"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần 1 ≤ k ≤ n và 0 ≤ c ≤ n với int")
    if n - c < k:
        return 1.0
    return 1 - math.comb(n - c, k) / math.comb(n, k)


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
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID và không rỗng")
    if not all(isinstance(i, str) and i for i in ids):
        raise ValueError("ID phải là str khác rỗng")
    if not all(_is_real(a[i]) and _is_real(b[i]) for i in ids):
        raise ValueError("Điểm phải là số hữu hạn")
    if not all(isinstance(families[i], str) and families[i] for i in ids):
        raise ValueError("Tên họ phải là str khác rỗng")
    if not _is_int(iters) or iters <= 0 or not _is_int(seed):
        raise ValueError("iters dương và seed là int")

    delta = {i: a[i] - b[i] for i in ids}
    by_family: dict[str, list[str]] = {}
    for i in sorted(ids):
        by_family.setdefault(families[i], []).append(i)
    groups = [by_family[name] for name in sorted(by_family)]
    total = len(ids)

    rng = random.Random(seed)
    round_means = []
    for _ in range(iters):
        drawn = []
        for members in groups:
            m = len(members)
            drawn.extend(delta[members[rng.randrange(m)]] for _ in range(m))
        round_means.append(sum(drawn) / total)
    round_means.sort()

    def rank(p_thousandths: int) -> float:
        # ceil(p * iters) - 1 bằng số nguyên để tránh sai số float khi p = 0.025 hoặc 0.975.
        position = (p_thousandths * iters + 999) // 1000
        return round_means[position - 1]

    estimate = sum(delta.values()) / total
    return estimate, rank(25), rank(975)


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
        raise ValueError("rows phải là list")
    if not rows:
        return {}
    ks = list(k_list)
    if not ks or not all(_is_int(k) and k > 0 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải là dãy int dương duy nhất")

    pairs: dict[tuple[str, str], list[dict]] = {}
    families: dict[tuple[str, str], str] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        for key in ("checkpoint", "family", "id"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"{key} phải là str khác rỗng")
        if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
            raise ValueError("sample_idx phải là int không âm")
        for key in ("greedy", "formatted", "truncated"):
            if not isinstance(row.get(key), bool):
                raise ValueError(f"{key} phải là bool")
        if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
            raise ValueError("correct phải là 0 hoặc 1")
        if not _is_int(row.get("length")) or row["length"] < 0:
            raise ValueError("length phải là int không âm")
        key = (row["checkpoint"], row["id"])
        if families.setdefault(key, row["family"]) != row["family"]:
            raise ValueError(f"Cặp {key} có nhiều họ")
        pairs.setdefault(key, []).append(row)

    for key, group in pairs.items():
        idxs = [r["sample_idx"] for r in group]
        if len(set(idxs)) != len(idxs):
            raise ValueError(f"sample_idx bị trùng trong {key}")
        greedy_rows = sum(r["greedy"] for r in group)
        sampled = len(group) - greedy_rows
        if greedy_rows != 1 or sampled < 1:
            raise ValueError(f"Cặp {key} cần đúng một greedy và ít nhất một mẫu thường")
        if max(ks) > sampled:
            raise ValueError(f"k lớn hơn số mẫu thường của {key}")

    def block(keys: list[tuple[str, str]], rows_in: list[dict]) -> dict:
        out = {}
        for k in ks:
            values = []
            for key in keys:
                sampled = [r for r in pairs[key] if not r["greedy"]]
                values.append(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k))
            out[f"pass_at_{k}"] = sum(values) / len(values)
        greedy = [r for r in rows_in if r["greedy"]]
        out["greedy_accuracy"] = sum(r["correct"] for r in greedy) / len(greedy)
        out["format_rate"] = sum(r["formatted"] for r in rows_in) / len(rows_in)
        out["truncation_rate"] = sum(r["truncated"] for r in rows_in) / len(rows_in)
        out["mean_length"] = sum(r["length"] for r in rows_in) / len(rows_in)
        return out

    result = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        keys = sorted(key for key in pairs if key[0] == checkpoint)
        rows_cp = [r for r in rows if r["checkpoint"] == checkpoint]
        summary = block(keys, rows_cp)
        by_family = {}
        for family in sorted({families[key] for key in keys}):
            fam_keys = [key for key in keys if families[key] == family]
            fam_rows = [r for r in rows_cp if r["family"] == family]
            by_family[family] = block(fam_keys, fam_rows)
        summary["by_family"] = by_family
        result[checkpoint] = summary
    return result
