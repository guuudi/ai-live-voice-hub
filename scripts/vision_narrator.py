import json
import os
import threading
from typing import List, Optional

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
_welcomed_users: List[str] = []
_replied_messages: List[str] = []
_product_notes: List[str] = []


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


class DanmakuNarration(BaseModel):
    has_new_activity: bool = Field(
        description="如果截图里出现了尚未处理过的新弹幕/提问或新进入直播间的观众，则为 true；如果都是已经欢迎/回复过的旧消息或没有新动态，则为 false。"
    )
    new_users: List[str] = Field(
        default_factory=list,
        description="本次新发现并刚刚欢迎过的观众昵称列表（仅填本次新欢迎的，不要重复填已欢迎列表里的）。",
    )
    new_messages: List[str] = Field(
        default_factory=list,
        description="本次新发现并刚刚回复过的弹幕内容摘要列表（每条不超过20字）。",
    )
    speech: str = Field(
        default="",
        description="自然口语化的直播回应（如果 has_new_activity 为 false 则留空）。控制在1到3句话（约20到85字），纯中文口语，不要带表情符号、括号动作或Markdown。",
    )
    emotion: str = Field(
        default="",
        description="给语音合成模型的中文情绪语气指令，10到25字。",
    )


class HostMicReaction(BaseModel):
    extracted_specs: List[str] = Field(
        default_factory=list,
        description="从主播口述中提取出的客观产品数据、规格、产地、材质、价格、福利或卖点短句（如'3.2克拉'、'斯里兰卡无烧'、'直播价8800'）；如果没有提到任何产品数据则返回空列表。",
    )
    should_reply: bool = Field(
        default=True,
        description="如果主播说的是有效内容且当前处于互动模式，设为 true；如果只是无意义噪音/杂音/空白或静默记录模式，设为 false。",
    )
    speech: str = Field(
        default="",
        description="直播搭子对主播刚才说话内容的自然口语接话、捧哏、情绪放大或补充介绍（1到3句，约25到85字），纯中文口语，不要复读机式背诵，不要带表情符号或Markdown。",
    )
    emotion: str = Field(
        default="",
        description="给语音合成模型的中文情绪语气指令，10到25字。",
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
    return "\n【当前主播已告知的产品数据/参数记忆（回答和讲解时务必准确引用，不要编造冲突数据）】：\n- " + "\n- ".join(notes)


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

    with _state_lock:
        prev_id = _last_interaction_id
        notes_snapshot = list(_product_notes)

    system_instruction = (persona or "").strip() or (
        "你是一位性格元气、反应机灵、说话像好朋友聊天一样的直播解说搭子。"
        "看到镜头里的物品、动作或细节时，直接用自然口语点评、夸赞、吐槽或科普，控制在2到3句（约40到80字），"
        "绝不要说“图片中显示”“画面里有一个”这种僵硬机械的开场白。"
    )
    system_instruction += _format_product_notes(notes_snapshot)
    system_instruction += (
        "\n输出规则：严格按 JSON 返回 speech（纯中文口语，不要带表情符号或括号动作）、"
        "emotion（给语音模型的情绪指令，10-25字中文）和 skip（布尔值）。"
        "如果刚才已经聊过同一件东西且现在有新视角或新物品，自然承接上下文。"
    )

    if user_note and user_note.strip():
        prompt = f"观众/主播提问或补充提示：{user_note.strip()}。请结合当前镜头画面和已知产品数据直接口语回答，skip 设为 false。"
    elif auto_mode:
        prompt = (
            "这是自动巡检传来的最新一帧摄像头画面。如果出现了新物品、新动作、明显变化或有意思的新细节，就自然接着刚才的节奏口语讲解（skip=false）；"
            "如果画面和刚才几乎一模一样没啥新东西可说，请把 skip 设为 true、speech 留空。"
        )
    else:
        prompt = "主播刚刚把镜头对准了想让你讲的内容，请立刻结合画面、上下文和已知产品数据，用生动有梗的口语讲出来，skip 设为 false。"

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


def analyze_danmaku_window(
    danmaku_b64: str,
    danmaku_mime: str = "image/jpeg",
    camera_b64: str = "",
    camera_mime: str = "image/jpeg",
    model: str = "gemini-4-neon",
    thinking_level: str = "low",
    persona: str = "",
    welcome_enabled: bool = True,
    reply_enabled: bool = True,
    welcome_style: str = "",
    force_read: bool = False,
) -> dict:
    global _last_interaction_id, _turn_count

    key, _src = get_api_key()
    if not key:
        raise ValueError("尚未配置 Gemini API Key，请在页面填写本地 Key 或设置环境变量 GEMINI_API_KEY。")

    if not welcome_enabled and not reply_enabled:
        return {"has_new_activity": False, "speech": "", "emotion": "", "new_users": [], "new_messages": []}

    from google import genai

    client = genai.Client(api_key=key)

    with _state_lock:
        prev_id = _last_interaction_id
        known_users = list(_welcomed_users[-60:])
        known_msgs = list(_replied_messages[-40:])
        notes_snapshot = list(_product_notes)

    base_persona = (persona or "").strip() or "你是一位性格元气、反应机灵、说话像好朋友聊天一样的直播互动搭子。"
    w_style = (welcome_style or "").strip() or "热情亲切地直接喊出新观众昵称欢迎进直播间"

    tasks = []
    if reply_enabled:
        tasks.append("1. 查看弹幕窗口截图中最新出现的观众弹幕/提问（通常是底部最新的几条），用生动自然的口语直接回答互动；如果同时提供了摄像头画面或已知产品数据，请精准结合实物和数据回答。")
    else:
        tasks.append("1. 当前【关闭】了弹幕回复，请忽略普通聊天弹幕。")

    if welcome_enabled:
        tasks.append(f"2. 查看弹幕/提示区域中最新进入直播间的观众（例如“XXX 来了”“欢迎 XXX”“XXX 进入了直播间”等），按以下风格欢迎：{w_style}。如果同时进了多人，合并热情欢迎即可。")
    else:
        tasks.append("2. 当前【关闭】了欢迎新人，请忽略观众进场提示。")

    system_instruction = (
        f"{base_persona}\n"
        "你现在正在实时盯着直播间的弹幕/进场窗口帮主播做语音互动。\n"
        + "\n".join(tasks)
        + _format_product_notes(notes_snapshot)
        + "\n去重硬规则：\n"
        "- 下面会列出最近已经欢迎过的用户和已经回复过的弹幕，绝对不要重复欢迎或重复回答它们！\n"
        "- 忽略系统公告、主播自己说的话、以及没有新意的旧历史消息。\n"
        "- 如果截图里没有任何符合开启条件的新动态，请务必把 has_new_activity 设为 false，speech 留空。\n"
        "- 如果有新动态，把回复和欢迎自然融合成 1 到 3 句顺口的话（约 20 到 85 字），纯中文口语，不要带表情符号、括号动作或“我看到弹幕窗口里”这类机械字眼。\n"
        "- 昵称太长、乱码或带一堆符号时，自然简称一下（比如“这位新朋友”或取好念的前几个字），读起来才像真人。"
    )

    input_blocks = [
        {"type": "image", "mime_type": danmaku_mime, "data": danmaku_b64},
    ]
    if camera_b64:
        input_blocks.append({"type": "image", "mime_type": camera_mime, "data": camera_b64})

    user_prompt = (
        f"图 1 是当前直播间弹幕/进场窗口的实时截图。"
        + ("图 2 是当前 DJI Pocket 4P 摄像头正在展示的实物画面。" if camera_b64 else "")
        + f"\n【已欢迎过的观众名单（不要重复欢迎）】：{json.dumps(known_users, ensure_ascii=False)}"
        + f"\n【已回复过的弹幕摘要（不要重复回复）】：{json.dumps(known_msgs, ensure_ascii=False)}"
        + ("\n主播手动触发了一次立即看弹幕，请重点看最底部最新的消息或进场观众并回应。" if force_read else "\n请检查最底部有没有还没处理的新弹幕或新进场观众；如果没有，设 has_new_activity=false。")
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

    return {
        "has_new_activity": bool(parsed.has_new_activity),
        "new_users": parsed.new_users,
        "new_messages": parsed.new_messages,
        "speech": (parsed.speech or "").strip(),
        "emotion": (parsed.emotion or "").strip(),
        "model": model,
        "memory_turns": turns,
        "welcomed_count": welcomed_cnt,
        "replied_count": replied_cnt,
        "recent_users": recent_users,
    }


def react_to_host_mic(
    transcript: str,
    camera_b64: str = "",
    camera_mime: str = "image/jpeg",
    model: str = "gemini-4-neon",
    thinking_level: str = "low",
    persona: str = "",
    mode: str = "interact",  # "interact" | "notes_only"
) -> dict:
    """Reacts to what the host just spoke into the microphone and extracts product specs into memory."""
    global _last_interaction_id, _turn_count

    transcript = (transcript or "").strip()
    if not transcript:
        return {"should_reply": False, "speech": "", "emotion": "", "extracted_specs": [], "product_notes": list(_product_notes)}

    key, _src = get_api_key()
    if not key:
        raise ValueError("尚未配置 Gemini API Key，请在页面填写本地 Key 或设置环境变量 GEMINI_API_KEY。")

    from google import genai

    client = genai.Client(api_key=key)

    with _state_lock:
        prev_id = _last_interaction_id
        notes_snapshot = list(_product_notes)

    base_persona = (persona or "").strip() or "你是一位性格元气、反应机灵、说话像好朋友聊天一样的直播搭子兼副播。"
    mode_rule = (
        "当前模式为【静默记产品数据模式】：请专注提取主播口述里的所有产品参数、规格、产地、材质、价格、福利放到 extracted_specs 中，并把 should_reply 设为 false、speech 留空，不要插嘴打断主播。"
        if mode == "notes_only"
        else "当前模式为【搭腔互动 + 记产品数据模式】：1）先把主播提到的任何产品数据/规格/产地/价格/卖点准确提取到 extracted_specs；2）立刻像默契的副播/直播搭子一样接住主播的话（例如帮主播放大卖点、感叹性价比、结合镜头实物补夸细节，或者直接回答主播向你抛出的问题），控制在 1 到 3 句自然口语（约 25 到 85 字），不要生硬复读。如果只是明显的杂音/语气词/误识别碎字，把 should_reply 设为 false。"
    )

    system_instruction = (
        f"{base_persona}\n"
        "你正在直播间听主播用麦克风说话，与主播实时配合。\n"
        f"{mode_rule}"
        + _format_product_notes(notes_snapshot)
        + "\n输出规则：严格按 JSON 返回 extracted_specs、should_reply、speech（纯中文口语，不要表情符号或括号动作）、emotion（10-25字情绪指令）。"
    )

    input_blocks = []
    if camera_b64:
        input_blocks.append({"type": "image", "mime_type": camera_mime, "data": camera_b64})
    input_blocks.append(
        {
            "type": "text",
            "text": (
                ("上面是当前 DJI Pocket 4P 摄像头正在展示的实物画面。\n" if camera_b64 else "")
                + f"主播刚刚对着麦克风说：「{transcript}」\n"
                + "请提取其中的产品数据并按当前模式做出回应。"
            ),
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
    return {
        "transcript": transcript,
        "extracted_specs": parsed.extracted_specs,
        "product_notes": all_notes,
        "should_reply": should_reply,
        "speech": (parsed.speech or "").strip() if should_reply else "",
        "emotion": (parsed.emotion or "").strip(),
        "model": model,
        "memory_turns": turns,
    }
