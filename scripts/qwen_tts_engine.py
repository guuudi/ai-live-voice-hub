import gc
import io
import os
import threading

from env_paths import enforce_d_drive_paths

enforce_d_drive_paths()

_lock = threading.Lock()
_model = None
_loaded_model_id = None

QWEN_MODELS = [
    {
        "id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "label": "Qwen3-TTS 1.7B 情感版（支持情绪指令，约 5GB 显存，推荐）",
    },
    {
        "id": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        "label": "Qwen3-TTS 0.6B 轻量版（更快，约 3GB 显存）",
    },
]

QWEN_SPEAKERS = [
    {"id": "Vivian", "label": "Vivian（清脆明亮中文女声，带点小俏皮）"},
    {"id": "Serena", "label": "Serena（温柔亲切中文女声）"},
    {"id": "Uncle_Fu", "label": "Uncle_Fu（沉稳磁性中文男声）"},
    {"id": "Dylan", "label": "Dylan（北京口音自然男声）"},
    {"id": "Eric", "label": "Eric（四川口音活泼男声）"},
    {"id": "Ryan", "label": "Ryan（节奏感英文/双语男声）"},
    {"id": "Aiden", "label": "Aiden（阳光英文/双语男声）"},
    {"id": "Ono_Anna", "label": "Ono_Anna（俏皮日系女声）"},
    {"id": "Sohee", "label": "Sohee（温暖韩系女声）"},
]

EMOTION_PRESETS = [
    {"label": "开心活泼聊天", "instruct": "用开心活泼、像好朋友面对面聊天一样自然的语气说，语调轻快带点笑意"},
    {"label": "温柔体贴安抚", "instruct": "用温柔体贴、亲切舒缓的语气说，带着鼓励和暖意"},
    {"label": "元气俏皮撒娇", "instruct": "用元气满满、俏皮可爱、带一点小得意的语气说"},
    {"label": "惊喜兴奋热情", "instruct": "用特别开心、惊喜兴奋、充满热情的语气说"},
    {"label": "认真清晰讲解", "instruct": "用自然亲和、条理清晰、有抑扬顿挫的讲解语气说"},
    {"label": "轻柔安静低语", "instruct": "用轻柔安静、温柔低声的语气慢慢说"},
    {"label": "自然无指定", "instruct": ""},
]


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
        "vram_allocated_mb": vram_mb,
    }


def load_qwen_model(model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"):
    global _model, _loaded_model_id
    enforce_d_drive_paths()
    import torch
    from qwen_tts import Qwen3TTSModel

    with _lock:
        if _model is not None and _loaded_model_id == model_id:
            return _model
        if _model is not None:
            _unload_unlocked()

        use_cuda = torch.cuda.is_available()
        device_map = "cuda:0" if use_cuda else "cpu"
        # RTX 2080 (Turing sm_75) works fastest and cleanest in float16
        dtype = torch.float16 if use_cuda else torch.float32
        _model = Qwen3TTSModel.from_pretrained(
            model_id,
            device_map=device_map,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        _loaded_model_id = model_id
        return _model


def _unload_unlocked():
    global _model, _loaded_model_id
    _model = None
    _loaded_model_id = None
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
    # 12Hz audio ~= 3 tokens/Chinese char; cap max_new_tokens generously to prevent runaway EOS loops
    max_tokens = min(650, max(120, len(text) * 6))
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
    sf.write(buf, wavs[0], sr, format="WAV")
    return buf.getvalue()
