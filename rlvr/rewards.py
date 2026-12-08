"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import _is_int, parse_final_line, verify_final_line


def _check_completions(completions, *others) -> None:
    """Kiểm cấu trúc hội thoại và độ dài đồng nhất; ném ValueError khi sai."""
    if not all(len(seq) == len(completions) for seq in others):
        raise ValueError("Các list đầu vào phải cùng độ dài")
    for completion in completions:
        if not isinstance(completion, list) or not completion:
            raise ValueError("Mỗi completion phải là list có ít nhất một message")
        message = completion[0]
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("content của message đầu phải là str")


def _eos_set(kwargs) -> set[int]:
    eos = set()
    if kwargs.get("eos_token_id") is not None:
        eos.add(kwargs["eos_token_id"])
    if kwargs.get("eos_token_ids") is not None:
        eos.update(kwargs["eos_token_ids"])
    for token in eos:
        if not _is_int(token) or token < 0:
            raise ValueError("EOS phải là int không âm")
    return eos


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    _check_completions(completions, answer, completion_ids)
    max_len = kwargs.get("max_len", 128)
    eos = _eos_set(kwargs)
    for ids in completion_ids:
        if not isinstance(ids, list) or not all(_is_int(t) and t >= 0 for t in ids):
            raise ValueError("completion_ids phải là list int không âm")
    if not all(isinstance(a, str) for a in answer):
        raise ValueError("answer phải là list str")
    if not _is_int(max_len) or max_len <= 0:
        raise ValueError("max_len phải là int dương")
    scores = []
    for completion, ans, ids in zip(completions, answer, completion_ids):
        truncated = len(ids) >= max_len and not any(t in eos for t in ids)
        scores.append(verify_final_line(completion[0]["content"], ans, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    _check_completions(completions)
    return [0.1 if parse_final_line(c[0]["content"]) is not None else 0.0 for c in completions]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if not _is_int(max_len) or max_len <= 0 or not _is_int(cache) or not 1 <= cache <= max_len:
        raise ValueError("max_len và cache sai miền")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list")
    start = max_len - cache
    scores = []
    for ids in completion_ids:
        if not isinstance(ids, list) or not all(_is_int(t) and t >= 0 for t in ids):
            raise ValueError("completion_ids phải là list int không âm")
        length = len(ids)
        if length <= start:
            scores.append(0.0)
        elif length >= max_len:
            scores.append(-1.0)
        else:
            scores.append(-(length - start) / cache)
    return scores
