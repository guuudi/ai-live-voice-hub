import json
import os
import threading
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from env_paths import REAL_PLUGIN_DIR

SECRETS_PATH = os.path.join(REAL_PLUGIN_DIR, ".secrets.json")

VISION_MODELS = [
    {"id": "gemini-helium", "label": "Gemini Helium（极速低延迟直播推荐，快且聪明）"},
    {"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite（极致秒回，支持 minimal 近零思考）"},
    {"id": "gemini-4-neon", "label": "Gemini 4 Neon（同款旗舰大脑，最有梗最聪明）"},
    {"id": "gemini-4-carbon", "label": "Gemini 4 Carbon（深度硬核科普/鉴赏）"},
]

# Curated fixed-length emotion presets keep FasterQwen3TTS CUDA Graph prefill hot & consistent!
EMOTION_STYLE_MAP = {
    "excited": "用特别惊喜兴奋、语速轻快热情的语气说",
    "playful": "用元气俏皮、带点笑意和活力的语气说",
    "warm": "用温柔亲切、自然暖心聊天的语气说",
    "pro": "用自信清晰、干脆利落讲解的语气说",
    "surprised": "用眼前一亮、超级惊艳感叹的语气说",
}

EmotionKey = Literal["excited", "playful", "warm", "pro", "surprised"]

_state_lock = threading.Lock()
_last_interaction_id: Optional[str] = None
_turn_count = 0
_welcomed_users: List[str] = []
_replied_messages: List[str] = []
_product_notes: List[str] = []
_cached_client = None
_cached_client_key = ""


class LiveNarration(BaseModel):
    speech: str = Field(
        description="自然口语化的直播解说词，纯中文口语，不要带表情符号、括号动作、Markdown或'图片中显示'等机械句式。"
    )
    emotion_key: EmotionKey = Field(
        default="playful",
        description="选择最匹配本句的情绪风格键：excited(兴奋安利)/playful(元气俏皮)/warm(温柔亲切)/pro(专业清晰)/surprised(惊喜惊艳)。",
    )
    skip: bool = Field(
        default=False,
        description="仅在自动巡检且画面与刚才几乎完全无变化时设为 true，否则设为 false。",
    )


class DanmakuNarration(BaseModel):
    has_new_activity: bool = Field(
        description="是否有尚未处理过的新弹幕或新观众进场。"
    )
    new_users: List[str] = Field(
        default_factory=list,
        description="本次新发现并刚刚欢迎过的观众昵称列表。",
    )
    new_messages: List[str] = Field(
        default_factory=list,
        description="本次新发现并刚刚回复过的弹幕摘要列表（每条不超15字）。",
    )
    speech: str = Field(
        default="",
        description="简短自然的中文口语回应（无新动态留空），禁止表情符号、括号动作或Markdown。",
    )
    emotion_key: EmotionKey = Field(
        default="excited",
        description="情绪键：excited/playful/warm/pro/surprised。",
    )


class HostMicReaction(BaseModel):
    extracted_specs: List[str] = Field(
        default_factory=list,
        description="从主播口述中提取的客观产品数据/规格/产地/材质/价格/卖点短句；无则返回空列表。",
    )
    should_reply: bool = Field(
        default=True,
        description="是否需要立刻口语回应（静默记录模式或杂音碎字为 false）。",
    )
    speech: str = Field(
        default="",
        description="直播搭子对主播口述的简短自然口语接话、捧哏或补充（纯中文口语，无符号）。",
    )
    emotion_key: EmotionKey = Field(
        default="excited",
        description="情绪键：excited/playful/warm/pro/surprised。",
    )


def _get_genai_client(api_key: str):
    global _cached_client, _cached_client_key
    with _state_lock:
        if _cached_client is not None and _cached_client_key == api_key:
            return _cached_client
        from google import genai
        _cached_client = genai.Client(api_key=api_key)
        _cached_client_key = api_key
        return _cached_client


def _resolve_thinking_level(model: str, requested: str) -> str:
    """Enforce valid thinking_level per model family (minimal is only supported on flash-lite models)."""
    req = (requested or "low").strip().lower()
    if "flash-lite" in (model or "").lower():
        return req if req in ("minimal", "low", "medium", "high") else "minimal"
    if req == "minimal":
        return "low"
    return req if req in ("low", "medium", "high") else "low"


def get_api_key() -> tuple[str, str]:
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
    with _state_lock:
        turns = _turn_count
        has_mem = bool(_last_interaction_id)
        welcomed_cnt = len(_welcomed_users)
        replied_cnt = len(_replied_messages)
        recent_users = list(_welcomed_users[-10:])
        notes = list(_product_notes)
    return {
        "configured": bool(key),
        "source": source,
        "masked": masked,
        "memory_turns": turns,
        "has_memory": has_mem,
        "welcomed_count": welcomed_cnt,
        "replied_count": replied_cnt,
        "recent_users": recent_users,
        "product_notes": notes,
    }


def reset_vision_memory():
    global _last_interaction_id, _turn_count
    with _state_lock:
        _last_interaction_id = None
        _turn_count = 0


def reset_danmaku_memory():
    with _state_lock:
        _welcomed_users.clear()
        _replied_messages.clear()


def set_product_notes(notes_list: List[str]):
    with _state_lock:
        _product_notes.clear()
        for item in notes_list:
            s = (item or "").strip()
            if s and s not in _product_notes:
                _product_notes.append(s)
        del _product_notes[:-40]


def _format_product_notes(notes: List[str]) -> str:
    if not notes:
        return ""
    return "\n【当前主播已告知的产品数据（务必准确引用）】：\n- " + "\n- ".join(notes)


def is_genai_available() -> bool:
    try:
        from google import genai  # noqa: F401
        return True
    except Exception:
        return False


def analyze_camera_frame(
    image_b64: str,
    mime_type: str = "image/jpeg",
    model: str = "gemini-helium",
    thinking_level: str = "low",
    persona: str = "",
    user_note: str = "",
    auto_mode: bool = False,
    turbo_mode: bool = True,
) -> dict:
    global _last_interaction_id, _turn_count

    key, _src = get_api_key()
    if not key:
        raise ValueError("尚未配置 Gemini API Key，请在页面填写本地 Key 或设置环境变量 GEMINI_API_KEY。")

    client = _get_genai_client(key)
    eff_thinking = _resolve_thinking_level(model, thinking_level)

    with _state_lock:
        prev_id = _last_interaction_id
        notes_snapshot = list(_product_notes)

    length_rule = "极速短句要求：1到2句精炼活泼的口语（20到45字），第一句尽量短（8到14字用逗号或感叹号断句），节奏明快！" if turbo_mode else "控制在2到3句（约40到80字）。"

    system_instruction = (persona or "").strip() or (
        "你是一位性格元气、反应机灵、说话像好朋友聊天一样的直播解说搭子。"
        "绝不要说“图片中显示”“画面里有一个”这种僵硬机械的开场白。"
    )
    system_instruction += _format_product_notes(notes_snapshot)
    system_instruction += f"\n输出规则：{length_rule}严格按 JSON 返回 speech、emotion_key、skip。"

    if user_note and user_note.strip():
        prompt = f"观众/主播提问：{user_note.strip()}。结合画面和产品数据直接口语答复，skip=false。"
    elif auto_mode:
        prompt = "自动巡检画面：有新物体/新动作/新细节就自然接着聊（skip=false）；几乎没变就 skip=true。"
    else:
        prompt = "主播把镜头对准了想让你讲的物品，结合画面与上下文立刻生动口语讲解，skip=false。"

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
            "thinking_level": eff_thinking,
        },
        "store": True,
    }
    if prev_id:
        create_kwargs["previous_interaction_id"] = prev_id

    try:
        interaction = client.interactions.create(**create_kwargs)
    except Exception:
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

    emotion_str = EMOTION_STYLE_MAP.get(parsed.emotion_key, EMOTION_STYLE_MAP["playful"])
    return {
        "speech": (parsed.speech or "").strip(),
        "emotion": emotion_str,
        "emotion_key": parsed.emotion_key,
        "skip": bool(parsed.skip),
        "model": model,
        "thinking_level": eff_thinking,
        "memory_turns": turns,
    }


def analyze_danmaku_window(
    danmaku_b64: str,
    danmaku_mime: str = "image/jpeg",
    camera_b64: str = "",
    camera_mime: str = "image/jpeg",
    model: str = "gemini-helium",
    thinking_level: str = "low",
    persona: str = "",
    welcome_enabled: bool = True,
    reply_enabled: bool = True,
    welcome_style: str = "",
    force_read: bool = False,
    turbo_mode: bool = True,
) -> dict:
    global _last_interaction_id, _turn_count

    key, _src = get_api_key()
    if not key:
        raise ValueError("尚未配置 Gemini API Key，请在页面填写本地 Key 或设置环境变量 GEMINI_API_KEY。")

    if not welcome_enabled and not reply_enabled:
        return {"has_new_activity": False, "speech": "", "emotion": "", "new_users": [], "new_messages": []}

    client = _get_genai_client(key)
    eff_thinking = _resolve_thinking_level(model, thinking_level)

    with _state_lock:
        prev_id = _last_interaction_id
        known_users = list(_welcomed_users[-60:])
        known_msgs = list(_replied_messages[-40:])
        notes_snapshot = list(_product_notes)

    base_persona = (persona or "").strip() or "你是一位性格元气、反应机灵、说话像好朋友聊天一样的直播互动搭子。"
    w_style = (welcome_style or "").strip() or "热情亲切地直接喊出新观众昵称欢迎进直播间"
    len_hint = "1到2句精炼自然口语（18到45字），第一句尽量简短轻快" if turbo_mode else "1到3句自然口语（20到80字）"

    tasks = []
    if reply_enabled:
        tasks.append("1. 查看截图中底部最新出现的观众弹幕/提问，结合实物画面与已知产品数据直接口语答复。")
    else:
        tasks.append("1. 当前关闭了弹幕回复，忽略普通聊天弹幕。")

    if welcome_enabled:
        tasks.append(f"2. 查看截图中最新进入直播间的观众（如“XXX 来了/进入了直播间”），按风格欢迎：{w_style}；多人同进可合并欢迎。")
    else:
        tasks.append("2. 当前关闭了欢迎新人，忽略进场提示。")

    system_instruction = (
        f"{base_persona}\n你正在实时看直播间弹幕/进场窗口做互动。\n"
        + "\n".join(tasks)
        + _format_product_notes(notes_snapshot)
        + f"\n规则：绝不重复欢迎已欢迎用户或已回复弹幕；无新动态设 has_new_activity=false；有新动态用{len_hint}，昵称太长可简称。"
    )

    input_blocks = [{"type": "image", "mime_type": danmaku_mime, "data": danmaku_b64}]
    if camera_b64:
        input_blocks.append({"type": "image", "mime_type": camera_mime, "data": camera_b64})

    user_prompt = (
        "图1是弹幕/进场窗口截图。"
        + ("图2是当前镜头实物。" if camera_b64 else "")
        + f"\n已欢迎名单：{json.dumps(known_users, ensure_ascii=False)}"
        + f"\n已回复弹幕：{json.dumps(known_msgs, ensure_ascii=False)}"
        + ("\n主播手动触发看弹幕，请重点回应底部最新动态。" if force_read else "\n只处理未处理过的新动态，没有则 has_new_activity=false。")
    )
    input_blocks.append({"type": "text", "text": user_prompt})

    create_kwargs = {
        "model": model,
        "input": input_blocks,
        "system_instruction": system_instruction,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": DanmakuNarration.model_json_schema(),
        },
        "generation_config": {"thinking_level": eff_thinking},
        "store": True,
    }
    if prev_id:
        create_kwargs["previous_interaction_id"] = prev_id

    try:
        interaction = client.interactions.create(**create_kwargs)
    except Exception:
        if prev_id:
            create_kwargs.pop("previous_interaction_id", None)
            interaction = client.interactions.create(**create_kwargs)
            with _state_lock:
                _turn_count = 0
        else:
            raise

    raw_text = (interaction.output_text or "").strip()
    parsed = DanmakuNarration.model_validate_json(raw_text)

    with _state_lock:
        _last_interaction_id = interaction.id
        _turn_count += 1
        turns = _turn_count
        if parsed.has_new_activity:
            for u in parsed.new_users:
                u = (u or "").strip()
                if u and u not in _welcomed_users:
                    _welcomed_users.append(u)
            del _welcomed_users[:-100]
            for m in parsed.new_messages:
                m = (m or "").strip()
                if m and m not in _replied_messages:
                    _replied_messages.append(m)
            del _replied_messages[:-60]
        welcomed_cnt = len(_welcomed_users)
        replied_cnt = len(_replied_messages)
        recent_users = list(_welcomed_users[-10:])

    emotion_str = EMOTION_STYLE_MAP.get(parsed.emotion_key, EMOTION_STYLE_MAP["excited"])
    return {
        "has_new_activity": bool(parsed.has_new_activity),
        "new_users": parsed.new_users,
        "new_messages": parsed.new_messages,
        "speech": (parsed.speech or "").strip(),
        "emotion": emotion_str,
        "emotion_key": parsed.emotion_key,
        "model": model,
        "thinking_level": eff_thinking,
        "memory_turns": turns,
        "welcomed_count": welcomed_cnt,
        "replied_count": replied_cnt,
        "recent_users": recent_users,
    }


def react_to_host_mic(
    transcript: str,
    camera_b64: str = "",
    camera_mime: str = "image/jpeg",
    model: str = "gemini-helium",
    thinking_level: str = "low",
    persona: str = "",
    mode: str = "interact",
    turbo_mode: bool = True,
) -> dict:
    global _last_interaction_id, _turn_count

    transcript = (transcript or "").strip()
    if not transcript:
        return {"should_reply": False, "speech": "", "emotion": "", "extracted_specs": [], "product_notes": list(_product_notes)}

    key, _src = get_api_key()
    if not key:
        raise ValueError("尚未配置 Gemini API Key，请在页面填写本地 Key 或设置环境变量 GEMINI_API_KEY。")

    client = _get_genai_client(key)
    eff_thinking = _resolve_thinking_level(model, thinking_level)

    with _state_lock:
        prev_id = _last_interaction_id
        notes_snapshot = list(_product_notes)

    base_persona = (persona or "").strip() or "你是一位性格元气、反应机灵的直播搭子兼副播。"
    len_hint = "1到2句超快接话（20到45字），第一句8到14字用逗号/感叹号断句" if turbo_mode else "1到3句自然口语（25到80字）"
    mode_rule = (
        "静默记产品数据模式：提取主播口述里所有产品规格/产地/材质/价格到 extracted_specs，should_reply=false，speech留空。"
        if mode == "notes_only"
        else f"搭腔互动+记数据模式：1) 提取产品数据到 extracted_specs；2) 用{len_hint}立刻捧哏/放大卖点/回答主播；明显杂音碎字设 should_reply=false。"
    )

    system_instruction = (
        f"{base_persona}\n你正在听主播用麦克风说话并实时配合。\n{mode_rule}"
        + _format_product_notes(notes_snapshot)
        + "\n严格按 JSON 返回 extracted_specs、should_reply、speech（纯中文口语无符号）、emotion_key。"
    )

    input_blocks = []
    if camera_b64:
        input_blocks.append({"type": "image", "mime_type": camera_mime, "data": camera_b64})
    input_blocks.append(
        {
            "type": "text",
            "text": ("上面是镜头实物。\n" if camera_b64 else "") + f"主播刚说：「{transcript}」",
        }
    )

    create_kwargs = {
        "model": model,
        "input": input_blocks,
        "system_instruction": system_instruction,
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": HostMicReaction.model_json_schema(),
        },
        "generation_config": {"thinking_level": eff_thinking},
        "store": True,
    }
    if prev_id:
        create_kwargs["previous_interaction_id"] = prev_id

    try:
        interaction = client.interactions.create(**create_kwargs)
    except Exception:
        if prev_id:
            create_kwargs.pop("previous_interaction_id", None)
            interaction = client.interactions.create(**create_kwargs)
            with _state_lock:
                _turn_count = 0
        else:
            raise

    raw_text = (interaction.output_text or "").strip()
    parsed = HostMicReaction.model_validate_json(raw_text)

    with _state_lock:
        _last_interaction_id = interaction.id
        _turn_count += 1
        turns = _turn_count
        for spec in parsed.extracted_specs:
            s = (spec or "").strip()
            if s and s not in _product_notes:
                _product_notes.append(s)
        del _product_notes[:-40]
        all_notes = list(_product_notes)

    should_reply = bool(parsed.should_reply) and mode != "notes_only" and bool((parsed.speech or "").strip())
    emotion_str = EMOTION_STYLE_MAP.get(parsed.emotion_key, EMOTION_STYLE_MAP["excited"])
    return {
        "transcript": transcript,
        "extracted_specs": parsed.extracted_specs,
        "product_notes": all_notes,
        "should_reply": should_reply,
        "speech": (parsed.speech or "").strip() if should_reply else "",
        "emotion": emotion_str,
        "emotion_key": parsed.emotion_key,
        "model": model,
        "thinking_level": eff_thinking,
        "memory_turns": turns,
    }
