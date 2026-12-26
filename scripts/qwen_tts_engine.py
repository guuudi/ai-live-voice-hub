import gc
import io
import re
import threading

from env_paths import enforce_d_drive_paths

enforce_d_drive_paths()

_lock = threading.Lock()
_model = None
_loaded_model_id = None
_backend_name = ""

QWEN_MODELS = [
    {
        "id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "label": "Qwen3-TTS 1.7B 情感版（支持情绪指令，CUDA Graph 加速，情绪最强）",
    },
    {
        "id": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "label": "Qwen3-TTS 0.6B 极速版（速度翻倍，约 2.5GB 显存，低延迟推荐）",
    },
]

QWEN_SPEAKERS = [
    {"id": "Vivian", "label": "Vivian（清脆明亮中文女声，带点小俏皮）"},
    {"id": "Serena", "label": "Serena（温柔亲切中文女声）"},
    {"id": "Uncle_Fu", "label": "Uncle_Fu（沉稳磁性中文男声）"},
    {"id": "Dylan", "label": "Dylan（北京口音自然男声）"},
    {"id": "Eric", "label": "Eric（四川口音活泼男声）"},
    {"id": "Ono_Anna", "label": "Ono_Anna（俏皮日系女声）"},
    {"id": "Sohee", "label": "Sohee（温暖韩系女声）"},
    {"id": "Ryan", "label": "Ryan（节奏感英文/双语男声）"},
    {"id": "Aiden", "label": "Aiden（阳光英文/双语男声）"},
]

EMOTION_PRESETS = [
    {"label": "开心活泼聊天", "instruct": "用开心活泼、像好朋友面对面聊天一样自然的语气说，语调轻快带点笑意"},
    {"label": "温柔体贴安抚", "instruct": "用温柔体贴、亲切舒缓的语气说，带着鼓励和暖意"},
    {"label": "元气俏皮撒娇", "instruct": "用元气满满、俏皮可爱、带一点小得意的语气说，语速可以稍微快一点"},
    {"label": "惊喜兴奋热情", "instruct": "用特别开心、惊喜兴奋、充满热情的语气说"},
    {"label": "认真清晰讲解", "instruct": "用自然亲和、条理清晰、有抑扬顿挫的讲解语气说"},
    {"label": "轻柔安静低语", "instruct": "用轻柔安静、温柔低声的语气慢慢说"},
    {"label": "自然无指定", "instruct": ""},
]


def split_into_sentences(text: str, turbo: bool = True) -> list:
    """
    Split text into spoken chunks for streaming synthesis.
    In turbo mode, the very first chunk splits at commas/pauses (6-16 chars) so first audio
    starts in ~1s while GPU synthesizes chunk #2 in parallel with zero gap.
    """
    text = (text or "").strip()
    if not text:
        return []

    if turbo:
        # Split on both sentence-ending and clause-ending punctuation
        raw_parts = [p.strip() for p in re.split(r"(?<=[，,、。！？!?；;\n])", text) if p.strip()]
        if not raw_parts:
            return [text]

        chunks = []
        buf = ""
        for part in raw_parts:
            is_first = len(chunks) == 0
            min_len = 6 if is_first else 14
            max_len = 16 if is_first else 38
            if not buf:
                buf = part
            elif len(buf) < min_len and len(buf) + len(part) <= max_len:
                buf += part
            else:
                chunks.append(buf)
                buf = part
        if buf:
            # Avoid tiny 1-3 char tail chunk
            if chunks and len(buf) <= 4:
                chunks[-1] += buf
            else:
                chunks.append(buf)
        return chunks

    parts = [p.strip() for p in re.split(r"(?<=[。！？!?；;\n])", text) if p.strip()]
    if not parts:
        return [text]
    merged = []
    buf = ""
    for p in parts:
        if not buf:
            buf = p
        elif len(buf) < 12 and len(buf) + len(p) <= 45:
            buf += p
        else:
            merged.append(buf)
            buf = p
    if buf:
        merged.append(buf)
    return merged


def is_faster_qwen_available() -> bool:
    try:
        import faster_qwen3_tts  # noqa: F401
        return True
    except Exception:
        return False


def is_qwen_tts_available() -> bool:
    try:
        import qwen_tts  # noqa: F401
        import soundfile  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def get_qwen_status() -> dict:
    available = is_qwen_tts_available()
    cuda = False
    gpu_name = ""
    vram_mb = 0
    if available:
        try:
            import torch
            cuda = torch.cuda.is_available()
            if cuda:
                gpu_name = torch.cuda.get_device_name(0)
                vram_mb = int(torch.cuda.memory_allocated(0) / (1024 * 1024))
        except Exception:
            pass
    return {
        "available": available,
        "cuda": cuda,
        "gpu_name": gpu_name,
        "loaded": _model is not None,
        "loaded_model_id": _loaded_model_id or "",
        "backend": _backend_name or ("CUDA Graph" if (cuda and is_faster_qwen_available()) else "PyTorch SDPA"),
        "vram_allocated_mb": vram_mb,
    }


def load_qwen_model(model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"):
    global _model, _loaded_model_id, _backend_name
    enforce_d_drive_paths()
    import torch

    with _lock:
        if _model is not None and _loaded_model_id == model_id:
            return _model
        if _model is not None:
            _unload_unlocked()

        use_cuda = torch.cuda.is_available()
        dtype = torch.float16 if use_cuda else torch.float32

        if use_cuda and is_faster_qwen_available():
            try:
                try:
                    import inspect
                    from transformers.cache_utils import StaticLayer

                    _orig_lazy_init = StaticLayer.lazy_initialization
                    if len(inspect.signature(_orig_lazy_init).parameters) == 2:
                        def _compat_lazy_init(self, key_states, *args, **kwargs):
                            return _orig_lazy_init(self, key_states)
                        StaticLayer.lazy_initialization = _compat_lazy_init
                except Exception:
                    pass

                from faster_qwen3_tts import FasterQwen3TTS

                _model = FasterQwen3TTS.from_pretrained(
                    model_id,
                    device="cuda",
                    dtype=dtype,
                    attn_implementation="sdpa",
                    max_seq_len=1024,
                )
                _loaded_model_id = model_id
                _backend_name = "CUDA Graph 加速"
                # Warm up CUDA graph capture once on load
                try:
                    with torch.inference_mode():
                        _model.generate_custom_voice(
                            text="你好呀",
                            language="Chinese",
                            speaker="Vivian",
                            instruct="用开心活泼、轻快自然的语气说",
                            max_new_tokens=32,
                        )
                except Exception:
                    pass
                return _model
            except Exception:
                _unload_unlocked()

        from qwen_tts import Qwen3TTSModel

        device_map = "cuda:0" if use_cuda else "cpu"
        _model = Qwen3TTSModel.from_pretrained(
            model_id,
            device_map=device_map,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        _loaded_model_id = model_id
        _backend_name = "PyTorch SDPA"
        return _model


def _unload_unlocked():
    global _model, _loaded_model_id, _backend_name
    _model = None
    _loaded_model_id = None
    _backend_name = ""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def unload_qwen_model():
    with _lock:
        _unload_unlocked()


def synthesize_qwen_wav_bytes(
    text: str,
    model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    speaker: str = "Vivian",
    instruct: str = "",
    language: str = "Chinese",
) -> bytes:
    import soundfile as sf
    import torch

    model = load_qwen_model(model_id)
    # 12Hz audio ~= 3 tokens/Chinese char; tighter cap prevents slow trailing silence
    max_tokens = min(500, max(64, len(text) * 5))
    with _lock:
        kwargs = {
            "text": text,
            "language": language,
            "speaker": speaker,
            "max_new_tokens": max_tokens,
        }
        if instruct and instruct.strip():
            kwargs["instruct"] = instruct.strip()
        with torch.inference_mode():
            wavs, sr = model.generate_custom_voice(**kwargs)

    buf = io.BytesIO()
    # Explicit PCM_16 ensures zero-overhead native Windows winsound SND_MEMORY playback
    sf.write(buf, wavs[0], sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
