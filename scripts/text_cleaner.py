import re

VOICES = [
    {"id": "zh-CN-XiaoyiNeural", "label": "晓伊（活泼女声）"},
    {"id": "zh-CN-XiaoxiaoNeural", "label": "晓晓（自然温暖女声）"},
    {"id": "zh-CN-YunxiNeural", "label": "云希（阳光男声）"},
    {"id": "zh-CN-YunjianNeural", "label": "云健（激情解说男声）"},
    {"id": "zh-CN-YunyangNeural", "label": "云扬（新闻播音男声）"},
    {"id": "zh-CN-YunxiaNeural", "label": "云夏（可爱少年音）"},
    {"id": "zh-CN-liaoning-XiaobeiNeural", "label": "晓北（东北话女声）"},
    {"id": "zh-CN-shaanxi-XiaoniNeural", "label": "晓妮（陕西话女声）"},
    {"id": "zh-TW-HsiaoChenNeural", "label": "晓臻（台湾女声）"},
    {"id": "zh-HK-HiuGaaiNeural", "label": "晓佳（粤语女声）"},
]


def looks_like_non_prose(raw: str) -> bool:
    """Filter out URLs, file paths, single tokens, or pure JSON/code when watching clipboard."""
    s = raw.strip()
    if not s:
        return True
    if re.fullmatch(r"(?:https?|file|ftp)://\S+", s, re.IGNORECASE):
        return True
    if re.fullmatch(r"[A-Za-z]:\\[^\r\n]+", s):
        return True
    # Single-line token without spaces or CJK (e.g., API key, hash, password)
    if "\n" not in s and " " not in s and not re.search(r"[\u4e00-\u9fff]", s):
        return True
    # Pure JSON object/array
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        if not re.search(r"[\u4e00-\u9fff]{4,}", s):
            return True
    return False


def clean_text_for_speech(text: str, max_chars: int = 350) -> str:
    # Remove fenced code blocks
    text = re.sub(r"```[\s\S]*?```", "。", text)
    # Remove plugin cards and HTML/XML tags
    text = re.sub(r"<plugin-card[^>]*>.*?</plugin-card>", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)
    # Markdown links [label](url) -> label
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Bare URLs
    text = re.sub(r"(?:https?|file)://\S+", "", text)
    # Inline code backticks
    text = text.replace("`", "")
    # Markdown headings, blockquotes, bullets, table lines
    text = re.sub(r"(?m)^\s*#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*[-*+>]+\s*", "", text)
    text = re.sub(r"(?m)^\s*\|?[-:|\s]+\|?\s*$", "", text)
    text = text.replace("**", "").replace("__", "").replace("*", "").replace("|", "，")
    # Collapse whitespace/newlines into spoken pauses
    text = re.sub(r"\n+", "。", text)
    text = re.sub(r"[ \t\r]+", " ", text)
    text = re.sub(r"[。，]{2,}", "。", text)
    text = text.strip(" 。，\t\r\n")

    if not text:
        return ""

    if max_chars > 0 and len(text) > max_chars:
        cut = text[:max_chars]
        for sep in ("。", "！", "？", "；", ".", "!", "?"):
            idx = cut.rfind(sep)
            if idx >= max_chars // 2:
                cut = cut[: idx + 1]
                break
        text = cut.rstrip("，, ") + "。其余内容请看屏幕。"

    return text
