import json
import os
import threading
from typing import Optional

from pydantic import BaseModel, Field

from env_paths import REAL_PLUGIN_DIR

SECRETS_PATH = os.path.join(REAL_PLUGIN_DIR, ".secrets.json")

VISION_MODELS = [
    {"id": "gemini-4-neon", "label": "Gemini 4 Neon（同款旗舰大脑，最有梗最聪明，推荐）"},
    {"id": "gemini-helium", "label": "Gemini Helium（极速轻量，省 Token）"},
    {"id": "gemini-4-carbon", "label": "Gemini 4 Carbon（深度硬核科普/鉴赏）"},
]

_state_lock = threading.Lock()
_last_interaction_id: Optional[str] = None
_turn_count = 0


class LiveNarration(BaseModel):
    speech: str = Field(
        description="自然口语化的直播解说词，2到3句话，约35到80字，禁止使用Markdown、符号或'图片中显示'等机械句式。"
    )
    emotion: str = Field(
        description="给语音合成模型的中文情绪与语气指令，例如'用特别惊喜兴奋、语调上扬的语气说'或'用元气俏皮带点笑意的语气说'。"
    )
    skip: bool = Field(
        default=False,
        description="仅在自动巡检且画面与刚才几乎完全无变化、没有任何新内容可聊时设为 true，否则设为 false。",
    )


def get_api_key() -> tuple[str, str]:
    """Returns (api_key, source). Priority: local .secrets.json -> GEMINI_API_KEY env var."""
    try:
        if os.path.exists(SECRETS_PATH):
            with open(SECRETS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            k = (data.get("gemini_api_key") or "").strip()
            if k:
                return k, "local_secrets"
    except Exception:
        pass
    env_k = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if env_k:
        return env_k, "env"
    return "", ""


def save_api_key(api_key: str):
    api_key = (api_key or "").strip()
    if not api_key:
        if os.path.exists(SECRETS_PATH):
            os.remove(SECRETS_PATH)
        return
    with open(SECRETS_PATH, "w", encoding="utf-8") as f:
        json.dump({"gemini_api_key": api_key}, f, ensure_ascii=False, indent=2)


def get_api_key_status() -> dict:
    key, source = get_api_key()
    masked = ""
    if key:
        masked = f"{key[:4]}...{key[-4:]}" if len(key) > 10 else "****"
    return {
        "configured": bool(key),
        "source": source,
        "masked": masked,
        "memory_turns": _turn_count,
        "has_memory": bool(_last_interaction_id),
    }


def reset_vision_memory():
    global _last_interaction_id, _turn_count
    with _state_lock:
        _last_interaction_id = None
        _turn_count = 0


def is_genai_available() -> bool:
    try:
        from google import genai  # noqa: F401
        return True
    except Exception:
        return False


def analyze_camera_frame(
    image_b64: str,
    mime_type: str = "image/jpeg",
    model: str = "gemini-4-neon",
    thinking_level: str = "low",
    persona: str = "",
    user_note: str = "",
    auto_mode: bool = False,
) -> dict:
    global _last_interaction_id, _turn_count

    key, _src = get_api_key()
    if not key:
        raise ValueError("尚未配置 Gemini API Key，请在页面填写本地 Key 或设置环境变量 GEMINI_API_KEY。")

    from google import genai

    client = genai.Client(api_key=key)

    system_instruction = (persona or "").strip() or (
        "你是一位性格元气、反应机灵、说话像好朋友聊天一样的直播解说搭子。"
        "看到镜头里的物品、动作或细节时，直接用自然口语点评、夸赞、吐槽或科普，控制在2到3句（约40到80字），"
        "绝不要说“图片中显示”“画面里有一个”这种僵硬机械的开场白。"
    )
    system_instruction += (
        "\n输出规则：严格按 JSON 返回 speech（纯中文口语，不要带表情符号或括号动作）、"
        "emotion（给语音模型的情绪指令，10-25字中文）和 skip（布尔值）。"
        "如果刚才已经聊过同一件东西且现在有新视角或新物品，自然承接上下文。"
    )

    if user_note and user_note.strip():
        prompt = f"观众/主播提问或补充提示：{user_note.strip()}。请结合当前镜头画面直接口语回答，skip 设为 false。"
    elif auto_mode:
        prompt = (
            "这是自动巡检传来的最新一帧摄像头画面。如果出现了新物品、新动作、明显变化或有意思的新细节，就自然接着刚才的节奏口语讲解（skip=false）；"
            "如果画面和刚才几乎一模一样没啥新东西可说，请把 skip 设为 true、speech 留空。"
        )
    else:
        prompt = "主播刚刚把镜头对准了想让你讲的内容，请立刻结合画面和上下文，用生动有梗的口语讲出来，skip 设为 false。"

    with _state_lock:
        prev_id = _last_interaction_id

    create_kwargs = {
        "model": model,
        "input": [
            {"type": "image", "mime_type": mime_type, "data": image_b64},
            {"type": "text", "text": prompt},
        ],
        "system_instruction": system_instruction,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": LiveNarration.model_json_schema(),
        },
        "generation_config": {
            "thinking_level": thinking_level or "low",
        },
        "store": True,
    }
    if prev_id:
        create_kwargs["previous_interaction_id"] = prev_id

    try:
        interaction = client.interactions.create(**create_kwargs)
    except Exception:
        # If previous_interaction_id expired or mismatched model, retry fresh once
        if prev_id:
            create_kwargs.pop("previous_interaction_id", None)
            interaction = client.interactions.create(**create_kwargs)
            with _state_lock:
                _turn_count = 0
        else:
            raise

    raw_text = (interaction.output_text or "").strip()
    parsed = LiveNarration.model_validate_json(raw_text)

    with _state_lock:
        _last_interaction_id = interaction.id
        _turn_count += 1
        turns = _turn_count

    return {
        "speech": (parsed.speech or "").strip(),
        "emotion": (parsed.emotion or "").strip(),
        "skip": bool(parsed.skip),
        "model": model,
        "memory_turns": turns,
    }
