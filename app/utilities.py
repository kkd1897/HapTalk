from datetime import datetime
import re
from typing import NoReturn


def strtobool(val: str) -> bool:
    """Convert a string representation of truth to True or False.

    True values are 'y', 'yes', 't', 'true', 'on', and '1'; false values
    are 'n', 'no', 'f', 'false', 'off', and '0'. Raises ValueError otherwise.
    """
    normalized = str(val).strip().lower()
    if normalized in ("y", "yes", "t", "true", "on", "1"):
        return True
    if normalized in ("n", "no", "f", "false", "off", "0"):
        return False
    raise ValueError(f"Invalid truth value: {val!r}")


def get_time() -> str:
    """Return the current local timestamp formatted as YYYY-MM-DD HH:MM:SS."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def assert_exhaustiveness(x: NoReturn) -> NoReturn:
    """Guard for exhaustive union/enum handling."""
    raise AssertionError(f"Invalid value: {x!r}")


def convert_under_10000(num: int) -> str:
    """Convert an integer in [0, 9999] into Sino-Korean numerals for screen readers."""
    digit_map = ["", "일", "이", "삼", "사", "오", "육", "칠", "팔", "구"]
    unit_map = ["", "십", "백", "천"]

    result = ""
    str_num = str(num).zfill(4)
    for i, digit_char in enumerate(str_num):
        digit = int(digit_char)
        if digit == 0:
            continue
        digit_kor = digit_map[digit]
        unit_kor = unit_map[3 - i]

        if digit == 1 and unit_kor != "":
            result += unit_kor
        else:
            result += digit_kor + unit_kor

    return result


def number_to_korean(num: int) -> str:
    """Convert a non-negative integer up to 99,999 into spoken Korean numerals."""
    if num < 0 or num > 99999:
        raise ValueError("Supports integers between 0 and 99999.")
    if num == 0:
        return "영"

    result = ""
    man = num // 10000
    rest = num % 10000

    if man > 0:
        result += ("만" if man == 1 else convert_under_10000(man) + "만")
    if rest > 0:
        result += convert_under_10000(rest)

    return result


def korean_ratio(text: str) -> float:
    """Return the fraction of alphanumeric/Hangul characters in text that are Hangul."""
    if not text:
        return 0.0

    filtered_text = re.sub(r"[^가-힣a-zA-Z0-9]", "", text)
    if not filtered_text:
        return 0.0

    korean_chars = sum(1 for ch in filtered_text if "가" <= ch <= "힣")
    return korean_chars / len(filtered_text)


def is_mostly_korean(text: str, threshold: float = 0.8) -> bool:
    """Return True if the Hangul ratio of text exceeds the given threshold."""
    return korean_ratio(text) > threshold
