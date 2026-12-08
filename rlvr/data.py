"""Split tasks and calibrate offline group sampling."""

import math

from rlvr.prompting import prompt_hash

_DIGITS = "0123456789"
_SPLITS = ("train_pool", "dev", "heldout")


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _tokens(expr: str) -> list:
    """Tách chuỗi thành token: '(', ')', '+', '-', '*' hoặc (\"num\", giá trị)."""
    tokens, operand_expected, i = [], True, 0
    while i < len(expr):
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            tokens.append(ch)
            operand_expected = ch == "("
            i += 1
        elif ch in "+*" or (ch == "-" and not operand_expected):
            tokens.append(ch)
            operand_expected = True
            i += 1
        elif ch in _DIGITS or ch == "-":
            # Dấu trừ chỉ là một phần của literal khi đứng liền trước chữ số.
            j = i + 1 if ch == "-" else i
            if j >= len(expr) or expr[j] not in _DIGITS:
                raise ValueError(f"Dấu âm không đi kèm số: {expr!r}")
            while j < len(expr) and expr[j] in _DIGITS:
                j += 1
            tokens.append(("num", int(expr[i:j])))
            operand_expected = False
            i = j
        else:
            raise ValueError(f"Ký tự ngoài miền: {ch!r}")
    return tokens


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
        raise TypeError("expr phải là str")
    tokens = _tokens(expr)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def node(op, left, right):
        if op in "+*":
            left, right = sorted((left, right))
        return f"({left}{op}{right})"

    def additive():
        nonlocal pos
        left = multiplicative()
        while peek() in ("+", "-"):
            op = tokens[pos]
            pos += 1
            left = node(op, left, multiplicative())
        return left

    def multiplicative():
        nonlocal pos
        left = factor()
        while peek() == "*":
            pos += 1
            left = node("*", left, factor())
        return left

    def factor():
        nonlocal pos
        tok = peek()
        if tok == "(":
            pos += 1
            inner = additive()
            if peek() != ")":
                raise ValueError(f"Thiếu ngoặc đóng: {expr!r}")
            pos += 1
            return inner
        if isinstance(tok, tuple):
            pos += 1
            return str(tok[1])
        raise ValueError(f"Biểu thức sai cú pháp: {expr!r}")

    result = additive()
    if pos != len(tokens):
        raise ValueError(f"Biểu thức sai cú pháp: {expr!r}")
    return result


def _check_rows(rows: list[dict], require_split: bool) -> None:
    """Kiểm schema chung; ném ValueError khi sai."""
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("id phải là str khác rỗng")
        if not isinstance(row.get("family"), str) or not row["family"]:
            raise ValueError(f"family sai: {row['id']}")
        if require_split:
            if not isinstance(row.get("expr"), str) or not isinstance(row.get("prompt"), list):
                raise ValueError(f"expr hoặc prompt sai: {row['id']}")
            if row.get("split") not in _SPLITS:
                raise ValueError(f"split sai: {row['id']}")
        if row["id"] in seen:
            raise ValueError(f"id trùng: {row['id']}")
        seen.add(row["id"])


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
    import json

    _check_rows(rows, require_split=True)
    heldout = set(heldout_families)
    rank = {"heldout": 0, "dev": 1, "train_pool": 2}

    def effective_split(row):
        if row["family"] in heldout:
            return "heldout"
        if row["split"] not in ("train_pool", "dev"):
            raise ValueError(f"Họ {row['family']} phải có split train_pool hoặc dev: {row['id']}")
        return row["split"]

    def order(row):
        canon = json.dumps(row, ensure_ascii=False, sort_keys=True)
        return (row["id"], rank[effective_split(row)], canon)

    splits = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_fps = set(), set(), set()
    for row in sorted(rows, key=order):
        fp = expr_fingerprint(row["expr"])
        ph = prompt_hash(row["prompt"])
        if row["id"] in seen_ids or ph in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(ph)
        seen_fps.add(fp)
        splits[effective_split(row)].append(dict(row))
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1]")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int ≥ 1")
    if G == 1 or p in (0, 1):
        return 1.0
    return p ** G + (1 - p) ** G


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
    _check_rows_passrate(passrates)
    if not _is_int(n) or n < 0 or not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("n, lo, hi sai miền")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    eligible = sorted((r for r in passrates if lo <= r["c"] <= hi),
                      key=lambda r: (abs(r["c"] - 4), r["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, cần {n}")
    if n == 0:
        return []
    if not per_family:
        return [r["id"] for r in eligible[:n]]
    queues: dict[str, list[str]] = {}
    for r in eligible:
        queues.setdefault(r["family"], []).append(r["id"])
    chosen, depth = [], 0
    while len(chosen) < n:
        for family in sorted(queues):
            if depth < len(queues[family]) and len(chosen) < n:
                chosen.append(queues[family][depth])
        depth += 1
    return chosen


def _check_rows_passrate(passrates: list[dict]) -> None:
    """Kiểm dòng calibration: id, family, c (0..8) và n (nếu có) bằng 8."""
    _check_rows(passrates, require_split=False)
    for row in passrates:
        if not _is_int(row.get("c")) or not 0 <= row["c"] <= 8:
            raise ValueError(f"c sai: {row['id']}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"n phải bằng 8: {row['id']}")


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    _check_rows_passrate(passrates)
    by_id = {r["id"]: r["c"] for r in passrates}
    if len(set(ids)) != len(ids):
        raise ValueError("ID yêu cầu bị lặp")
    if not ids:
        return 0.0
    probs = []
    for task_id in ids:
        if task_id not in by_id:
            raise ValueError(f"Thiếu ID: {task_id}")
        probs.append(zero_std_prob(by_id[task_id] / 8, G))
    return sum(probs) / len(probs)
