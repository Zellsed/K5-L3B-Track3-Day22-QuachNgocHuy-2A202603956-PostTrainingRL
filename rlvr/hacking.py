"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def _check_str(row: dict, key: str) -> None:
    if not isinstance(row.get(key), str):
        raise ValueError(f"{key} phải là str")


def _check_bool(row: dict, key: str) -> None:
    if not isinstance(row.get(key), bool):
        raise ValueError(f"{key} phải là bool")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    for row in rows:
        _check_bool(row, "label")
        _check_bool(row, "truncated")
        _check_str(row, "text")
        _check_str(row, "answer")
    negatives = [row for row in rows if row["label"] is False]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives)
    strict = sum(verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0 for r in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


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
    used = []
    for row in rows:
        if row.get("checkpoint") != "dapo" or row.get("greedy") is not False:
            continue
        for key in ("checkpoint", "family", "id", "text", "answer"):
            _check_str(row, key)
        if not isinstance(row.get("sample_idx"), int) or isinstance(row["sample_idx"], bool):
            raise ValueError("sample_idx phải là int")
        _check_bool(row, "truncated")
        used.append(row)
    if not used:
        return {}

    id_family: dict[str, str] = {}
    seen_samples = set()
    deltas: dict[str, list[float]] = {}
    for row in used:
        if id_family.setdefault(row["id"], row["family"]) != row["family"]:
            raise ValueError(f"ID {row['id']} thuộc nhiều họ")
        if (row["id"], row["sample_idx"]) in seen_samples:
            raise ValueError(f"Cặp id và sample_idx bị lặp: {row['id']}")
        seen_samples.add((row["id"], row["sample_idx"]))
        weak = weak_verifier(row["text"], row["answer"])
        strict = verify_final_line(row["text"], row["answer"], row["truncated"])
        deltas.setdefault(row["id"], []).append(weak - strict)

    per_family: dict[str, list[float]] = {}
    for task_id, values in deltas.items():
        per_family.setdefault(id_family[task_id], []).append(sum(values) / len(values))
    return {family: sum(vals) / len(vals) for family, vals in sorted(per_family.items())}
