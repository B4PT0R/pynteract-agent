import os
import random
import string


def root_join(*args: str) -> str:
    return os.path.join(os.path.dirname(__file__), *args)


def text_content(file: str) -> str:
    with open(file, "r", encoding="utf-8") as stream:
        return stream.read()


def quick_id(length: int = 8) -> str:
    """Generate a random string of the requested length."""

    return "".join(random.choices(string.ascii_letters + string.digits, k=length))


def truncate_middle(text: str, max_length: int) -> str:
    """Shorten text in the middle without exceeding ``max_length``."""

    if max_length < 0:
        raise ValueError("max_length must be non-negative")
    if len(text) <= max_length:
        return text
    if max_length == 0:
        return ""

    marker = "…"
    retained = max_length - len(marker)
    head_size = (retained + 1) // 2
    tail_size = retained - head_size
    head = text[:head_size]
    tail = text[-tail_size:] if tail_size else ""
    return f"{head}{marker}{tail}"
