import os
import tempfile
import threading

_lock = threading.Lock()
_cached_model = None
_cached_model_name = None


def is_whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        return False


def _get_model(model_name: str):
    global _cached_model, _cached_model_name
    from faster_whisper import WhisperModel

    with _lock:
        if _cached_model is not None and _cached_model_name == model_name:
            return _cached_model
        # Use CPU int8 by default for maximum stability without requiring CUDA DLLs
        _cached_model = WhisperModel(model_name, device="cpu", compute_type="int8")
        _cached_model_name = model_name
        return _cached_model


def transcribe_audio_bytes(audio_bytes: bytes, suffix: str = ".webm", model_name: str = "base", language: str = "zh") -> str:
    if not audio_bytes:
        return ""
    if not suffix.startswith("."):
        suffix = "." + suffix

    fd, tmp_path = tempfile.mkstemp(prefix="agy_stt_", suffix=suffix)
    os.close(fd)
    try:
        with open(tmp_path, "wb") as f:
            f.write(audio_bytes)
        model = _get_model(model_name)
        segments, _info = model.transcribe(
            tmp_path,
            language=language if language else None,
            vad_filter=True,
            initial_prompt="以下是普通话简体中文对话内容。",
        )
        parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        return " ".join(parts).strip()
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
