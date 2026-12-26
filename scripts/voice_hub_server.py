import asyncio
import base64
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import winsound
from aiohttp import web

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from env_paths import (
    HF_HOME,
    REAL_PLUGIN_DIR,
    TMP_DIR,
    VENV_PYTHONW,
    enforce_d_drive_paths,
)

enforce_d_drive_paths()

from clipboard_win import get_clipboard_text, get_sequence_number, set_clipboard_text
from qwen_tts_engine import (
    EMOTION_PRESETS,
    QWEN_MODELS,
    QWEN_SPEAKERS,
    get_qwen_status,
    is_qwen_tts_available,
    load_qwen_model,
    split_into_sentences,
    synthesize_qwen_wav_bytes,
    unload_qwen_model,
)
from speak_worker import (
    CONFIG_PATH,
    PID_PATH,
    already_spoken,
    extract_latest_reply,
    load_config,
    log_msg,
    mark_spoken,
    stop_previous_worker,
    synthesize_bytes,
)
from stt_engine import is_whisper_available, transcribe_audio_bytes
from text_cleaner import VOICES, clean_text_for_speech, looks_like_non_prose
from vision_narrator import (
    VISION_MODELS,
    analyze_camera_frame,
    analyze_danmaku_window,
    get_api_key_status,
    is_genai_available,
    react_to_host_mic,
    reset_danmaku_memory,
    reset_vision_memory,
    save_api_key,
    set_product_notes,
)
from window_capture import capture_window_jpeg, list_visible_windows

PLUGIN_DIR = REAL_PLUGIN_DIR
SERVER_PID_PATH = os.path.join(PLUGIN_DIR, "server.pid")
WEB_UI_PATH = os.path.join(SCRIPT_DIR, "web_ui.html")
WORKER_PATH = os.path.join(SCRIPT_DIR, "speak_worker.py")

RECENT_HISTORY = []
LAST_SELF_CLIPBOARD = ""
ACTIVE_SPEAK_TASKS = set()
SPEAK_EPOCH = 0
LAST_WINDOW_DIFF_THUMB = {}
_INPROC_SPEAKING = False
_PLAY_LOCK = threading.Lock()


def save_config(cfg: dict):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def find_pythonw() -> str:
    if os.path.exists(VENV_PYTHONW):
        return VENV_PYTHONW
    exe_dir = os.path.dirname(sys.executable)
    pythonw = os.path.join(exe_dir, "pythonw.exe")
    return pythonw if os.path.exists(pythonw) else sys.executable


def get_lan_ips() -> list:
    ips = []
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and not ip.startswith("169.254.") and not ip.startswith("198.18."):
                if ip not in ips:
                    ips.append(ip)
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127.") and not ip.startswith("198.18.") and ip not in ips:
            ips.insert(0, ip)
    except Exception:
        pass
    return ips


def record_history(source: str, engine: str, text: str):
    RECENT_HISTORY.insert(
        0,
        {
            "time": time.strftime("%H:%M:%S"),
            "source": f"{source} · {engine}",
            "preview": text[:160],
        },
    )
    del RECENT_HISTORY[15:]


def spawn_play_file(audio_path: str, delete_after: bool = True):
    creationflags = (
        getattr(subprocess, "DETACHED_PROCESS", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    )
    args = [find_pythonw(), WORKER_PATH, "--play-file", audio_path]
    if delete_after:
        args.append("--delete")
    return subprocess.Popen(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=creationflags,
    )


async def synthesize_audio_auto(text: str, cfg: dict, overrides: dict = None):
    """Returns (audio_bytes, mime_type, file_ext, engine_used)."""
    overrides = overrides or {}
    engine = overrides.get("tts_engine") or cfg.get("tts_engine", "qwen3")

    if engine == "qwen3" and is_qwen_tts_available():
        model_id = overrides.get("qwen_model") or cfg.get("qwen_model", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
        speaker = overrides.get("qwen_speaker") or cfg.get("qwen_speaker", "Vivian")
        instruct = overrides.get("qwen_instruct")
        if instruct is None:
            instruct = cfg.get("qwen_instruct", "")
        loop = asyncio.get_running_loop()
        try:
            wav_bytes = await loop.run_in_executor(
                None,
                synthesize_qwen_wav_bytes,
                text,
                model_id,
                speaker,
                instruct,
                "Chinese",
            )
            return wav_bytes, "audio/wav", ".wav", f"Qwen3({speaker})"
        except Exception as e:
            log_msg(f"Qwen3-TTS error, falling back to Edge-TTS: {type(e).__name__}: {e}")

    voice = overrides.get("voice") or cfg.get("voice", "zh-CN-XiaoyiNeural")
    rate = overrides.get("rate") or cfg.get("rate", "+5%")
    volume = overrides.get("volume") or cfg.get("volume", "+0%")
    mp3_bytes = await synthesize_bytes(text, voice=voice, rate=rate, volume=volume)
    return mp3_bytes, "audio/mpeg", ".mp3", f"Edge({voice})"


def stop_all_pc_audio():
    """Instantly stops both in-memory WAV playback and any external MP3 worker."""
    global _INPROC_SPEAKING
    try:
        winsound.PlaySound(None, winsound.SND_PURGE)
    except Exception:
        pass
    _INPROC_SPEAKING = False
    stop_previous_worker()


def _play_wav_bytes_blocking(wav_bytes: bytes):
    global _INPROC_SPEAKING
    with _PLAY_LOCK:
        _INPROC_SPEAKING = True
        try:
            winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
        finally:
            _INPROC_SPEAKING = False


async def speak_on_pc_async(text: str, source: str = "manual", overrides: dict = None, my_epoch: int = 0):
    cfg = load_config()
    cleaned = clean_text_for_speech(text, int(cfg.get("max_chars", 140)))
    if not cleaned:
        return ""
    if my_epoch and my_epoch != SPEAK_EPOCH:
        return ""

    overrides = overrides or {}
    engine = overrides.get("tts_engine") or cfg.get("tts_engine", "qwen3")
    turbo = bool(cfg.get("live_turbo_mode", True))

    # Clause-first streaming pipeline for Qwen3-TTS: play short chunk #1 (~1s!) in-memory while synthesizing #2!
    chunks = split_into_sentences(cleaned, turbo=turbo) if (engine == "qwen3" and is_qwen_tts_available()) else [cleaned]
    if not chunks:
        return ""

    try:
        play_queue: asyncio.Queue = asyncio.Queue()
        recorded = False
        loop = asyncio.get_running_loop()

        async def _player_loop():
            while True:
                item = await play_queue.get()
                if item is None:
                    break
                ext, payload = item
                if my_epoch and my_epoch != SPEAK_EPOCH:
                    continue
                if ext == ".wav":
                    # Zero disk I/O, zero subprocess spawn delay, zero gap between clauses!
                    await loop.run_in_executor(None, _play_wav_bytes_blocking, payload)
                else:
                    fd, tmp_audio = tempfile.mkstemp(prefix="agy_play_", suffix=ext, dir=TMP_DIR)
                    os.close(fd)
                    with open(tmp_audio, "wb") as f:
                        f.write(payload)
                    proc = spawn_play_file(tmp_audio, delete_after=True)
                    await loop.run_in_executor(None, proc.wait)

        player_task = asyncio.create_task(_player_loop())
        try:
            for chunk in chunks:
                if my_epoch and my_epoch != SPEAK_EPOCH:
                    break
                audio_bytes, _mime, ext, engine_used = await synthesize_audio_auto(chunk, cfg, overrides)
                if not audio_bytes or (my_epoch and my_epoch != SPEAK_EPOCH):
                    break
                if not recorded:
                    record_history(source, engine_used, cleaned)
                    recorded = True
                await play_queue.put((ext, audio_bytes))
        finally:
            await play_queue.put(None)
            await player_task
        return cleaned
    except Exception as e:
        log_msg(f"speak_on_pc_async error: {type(e).__name__}: {e}")
        return ""


def schedule_pc_speak(text: str, source: str = "manual", overrides: dict = None):
    global SPEAK_EPOCH
    SPEAK_EPOCH += 1
    my_epoch = SPEAK_EPOCH
    stop_all_pc_audio()
    task = asyncio.create_task(speak_on_pc_async(text, source=source, overrides=overrides, my_epoch=my_epoch))
    ACTIVE_SPEAK_TASKS.add(task)
    task.add_done_callback(ACTIVE_SPEAK_TASKS.discard)


@web.middleware
async def cors_middleware(request: web.Request, handler):
    if request.method == "OPTIONS":
        resp = web.Response(status=204)
    else:
        resp = await handler(request)
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


async def handle_index(_request: web.Request):
    if not os.path.exists(WEB_UI_PATH):
        return web.Response(text="web_ui.html not found", status=404)
    with open(WEB_UI_PATH, "r", encoding="utf-8") as f:
        return web.Response(text=f.read(), content_type="text/html", charset="utf-8")


async def handle_status(_request: web.Request):
    cfg = load_config()
    port = int(cfg.get("port", 18765))
    lan_ips = get_lan_ips()
    return web.json_response(
        {
            "ok": True,
            "config": cfg,
            "voices": VOICES,
            "qwen_models": QWEN_MODELS,
            "qwen_speakers": QWEN_SPEAKERS,
            "emotion_presets": EMOTION_PRESETS,
            "qwen_status": get_qwen_status(),
            "vision_models": VISION_MODELS,
            "vision_status": {
                "genai_available": is_genai_available(),
                **get_api_key_status(),
            },
            "models_dir": HF_HOME,
            "whisper_available": is_whisper_available(),
            "speaking": _INPROC_SPEAKING or os.path.exists(PID_PATH),
            "local_url": f"http://127.0.0.1:{port}",
            "lan_urls": [f"http://{ip}:{port}" for ip in lan_ips],
            "history": RECENT_HISTORY,
        }
    )


async def handle_update_config(request: web.Request):
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)

    cfg = load_config()
    allowed_keys = {
        "auto_speak_local",
        "clipboard_speak",
        "web_extension_speak",
        "stt_enabled",
        "stt_backend",
        "whisper_model",
        "lan_access",
        "tts_engine",
        "voice",
        "rate",
        "volume",
        "qwen_model",
        "qwen_speaker",
        "qwen_instruct",
        "max_chars",
        "clipboard_min_chars",
        "clipboard_max_chars",
        "vision_model",
        "vision_thinking_level",
        "vision_dynamic_emotion",
        "vision_persona",
        "live_turbo_mode",
        "danmaku_welcome_enabled",
        "danmaku_reply_enabled",
        "danmaku_with_camera",
        "danmaku_welcome_style",
        "danmaku_crop",
        "mic_live_mode",
        "mic_with_camera",
        "mic_stt_engine",
        "mic_vad_threshold",
        "mic_silence_ms",
        "mic_wake_word",
    }
    for k, v in body.items():
        if k in allowed_keys:
            cfg[k] = v
    save_config(cfg)
    return web.json_response({"ok": True, "config": cfg})


async def handle_qwen_load(request: web.Request):
    cfg = load_config()
    try:
        body = await request.json()
    except Exception:
        body = {}
    model_id = body.get("qwen_model") or cfg.get("qwen_model", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")
    loop = asyncio.get_running_loop()
    try:
        await loop.run_in_executor(None, load_qwen_model, model_id)
        return web.json_response({"ok": True, "qwen_status": get_qwen_status()})
    except Exception as e:
        log_msg(f"/api/qwen/load error: {type(e).__name__}: {e}")
        return web.json_response({"ok": False, "error": str(e)}, status=500)


async def handle_qwen_unload(_request: web.Request):
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, unload_qwen_model)
    return web.json_response({"ok": True, "qwen_status": get_qwen_status()})


async def handle_speak(request: web.Request):
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)

    text = (body.get("text") or "").strip()
    source = (body.get("source") or "manual").strip()
    cfg = load_config()
    if source == "web_extension" and not cfg.get("web_extension_speak", True):
        return web.json_response({"ok": True, "skipped": True})

    schedule_pc_speak(text, source=source, overrides=body)
    return web.json_response({"ok": True, "queued": True})


async def handle_speak_transcript(request: web.Request):
    """Called by stop_hook.py so local Antigravity replies use the warm GPU Qwen3-TTS model."""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False}, status=400)

    cfg = load_config()
    if not cfg.get("auto_speak_local", True):
        return web.json_response({"ok": True, "skipped": True})

    transcript_path = body.get("transcript_path") or ""
    conversation_id = body.get("conversation_id") or ""
    if not transcript_path:
        return web.json_response({"ok": True, "skipped": True})

    async def _process():
        step_index, raw_reply = extract_latest_reply(transcript_path)
        if not raw_reply:
            await asyncio.sleep(0.35)
            step_index, raw_reply = extract_latest_reply(transcript_path)
        if not raw_reply or already_spoken(conversation_id, step_index):
            return
        cleaned = clean_text_for_speech(raw_reply, int(cfg.get("max_chars", 140)))
        if not cleaned:
            return
        mark_spoken(conversation_id, step_index, cleaned)
        schedule_pc_speak(cleaned, source="local")

    task = asyncio.create_task(_process())
    ACTIVE_SPEAK_TASKS.add(task)
    task.add_done_callback(ACTIVE_SPEAK_TASKS.discard)
    return web.json_response({"ok": True, "queued": True})


async def handle_stop(_request: web.Request):
    global SPEAK_EPOCH
    SPEAK_EPOCH += 1
    stop_all_pc_audio()
    return web.json_response({"ok": True})


async def handle_tts_stream(request: web.Request):
    """Synthesizes audio (Qwen3-TTS WAV or Edge-TTS MP3) and streams it directly to Android/browser."""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)

    text = (body.get("text") or "").strip()
    source = (body.get("source") or "mobile").strip()
    cfg = load_config()
    if source == "web_extension" and not cfg.get("web_extension_speak", True):
        return web.Response(status=204)

    cleaned = clean_text_for_speech(text, int(cfg.get("max_chars", 260)))
    if not cleaned:
        return web.json_response({"ok": False, "error": "Empty text after cleaning"}, status=400)

    try:
        audio_bytes, mime_type, _ext, engine_used = await synthesize_audio_auto(cleaned, cfg, body)
        record_history(source, engine_used, cleaned)
        return web.Response(body=audio_bytes, content_type=mime_type)
    except Exception as e:
        log_msg(f"/api/tts error: {type(e).__name__}: {e}")
        return web.json_response({"ok": False, "error": str(e)}, status=500)


async def handle_stt(request: web.Request):
    cfg = load_config()
    if not cfg.get("stt_enabled", True):
        return web.json_response({"ok": False, "error": "语音识别功能已关闭"}, status=403)
    if not is_whisper_available():
        return web.json_response({"ok": False, "error": "本机未安装 faster-whisper"}, status=503)

    reader = await request.multipart()
    audio_bytes = b""
    filename = "recording.webm"
    copy_to_pc = False

    while True:
        part = await reader.next()
        if part is None:
            break
        if part.name == "audio":
            if part.filename:
                filename = part.filename
            audio_bytes = await part.read(decode=False)
        elif part.name == "copy_to_pc":
            val = (await part.text()).strip().lower()
            copy_to_pc = val in ("1", "true", "yes", "on")

    if not audio_bytes:
        return web.json_response({"ok": False, "error": "未收到音频数据"}, status=400)

    ext = os.path.splitext(filename)[1] or ".webm"
    model_name = cfg.get("whisper_model", "base")
    loop = asyncio.get_running_loop()
    try:
        text = await loop.run_in_executor(
            None, transcribe_audio_bytes, audio_bytes, ext, model_name, "zh"
        )
    except Exception as e:
        log_msg(f"/api/stt error: {e}")
        return web.json_response({"ok": False, "error": str(e)}, status=500)

    copied = False
    if copy_to_pc and text:
        global LAST_SELF_CLIPBOARD
        LAST_SELF_CLIPBOARD = text
        copied = set_clipboard_text(text)

    return web.json_response({"ok": True, "text": text, "copied_to_pc": copied})


async def handle_push_clipboard(request: web.Request):
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)
    text = (body.get("text") or "").strip()
    if not text:
        return web.json_response({"ok": False, "error": "Empty text"}, status=400)
    global LAST_SELF_CLIPBOARD
    LAST_SELF_CLIPBOARD = text
    ok = set_clipboard_text(text)
    return web.json_response({"ok": ok})


async def handle_vision_key(request: web.Request):
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)
    save_api_key(body.get("api_key", ""))
    return web.json_response({"ok": True, "vision_status": {"genai_available": is_genai_available(), **get_api_key_status()}})


async def handle_vision_reset(_request: web.Request):
    reset_vision_memory()
    return web.json_response({"ok": True, "vision_status": {"genai_available": is_genai_available(), **get_api_key_status()}})


async def handle_danmaku_reset(_request: web.Request):
    reset_danmaku_memory()
    return web.json_response({"ok": True, "vision_status": {"genai_available": is_genai_available(), **get_api_key_status()}})


async def handle_product_notes(request: web.Request):
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)
    if body.get("clear"):
        set_product_notes([])
    else:
        raw = body.get("notes")
        if isinstance(raw, list):
            set_product_notes([str(x) for x in raw])
        elif isinstance(raw, str):
            lines = [ln.strip(" -•") for ln in raw.splitlines() if ln.strip()]
            set_product_notes(lines)
    return web.json_response({"ok": True, "vision_status": {"genai_available": is_genai_available(), **get_api_key_status()}})


async def handle_vision_mic_react(request: web.Request):
    """Accepts either multipart audio (transcribed locally with offline Whisper) or JSON transcript, extracts product specs, and reacts via Qwen3-TTS."""
    cfg = load_config()
    transcript = ""
    cam_data_url = ""
    mode = cfg.get("mic_live_mode", "interact")
    speak_mode = "pc"
    audio_bytes = b""
    filename = "host_mic.webm"

    ctype = (request.content_type or "").lower()
    if "multipart/" in ctype:
        reader = await request.multipart()
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name == "audio":
                if part.filename:
                    filename = part.filename
                audio_bytes = await part.read(decode=False)
            elif part.name == "camera_image":
                cam_data_url = (await part.text()).strip()
            elif part.name == "mode":
                mode = (await part.text()).strip() or mode
            elif part.name == "speak_mode":
                speak_mode = (await part.text()).strip() or speak_mode
    else:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)
        transcript = (body.get("transcript") or "").strip()
        cam_data_url = (body.get("camera_image") or "").strip()
        mode = (body.get("mode") or mode).strip()
        speak_mode = (body.get("speak_mode") or speak_mode).strip()

    loop = asyncio.get_running_loop()
    t0 = time.perf_counter()
    stt_sec = 0.0

    if audio_bytes and not transcript:
        if not is_whisper_available():
            return web.json_response({"ok": False, "error": "本机未安装 faster-whisper"}, status=503)
        ext = os.path.splitext(filename)[1] or ".webm"
        w_model = cfg.get("whisper_model", "base")
        try:
            transcript = await loop.run_in_executor(
                None, transcribe_audio_bytes, audio_bytes, ext, w_model, "zh"
            )
            stt_sec = round(time.perf_counter() - t0, 2)
        except Exception as e:
            log_msg(f"/api/vision/mic_react whisper error: {e}")
            return web.json_response({"ok": False, "error": f"语音转文字失败：{e}"}, status=500)

    transcript = (transcript or "").strip()
    if len(transcript) < 2:
        return web.json_response({"ok": True, "transcript": transcript, "should_reply": False, "stt_sec": stt_sec, "skipped_reason": "empty_or_noise"})

    wake_word = (cfg.get("mic_wake_word") or "").strip()
    if wake_word and mode != "notes_only" and wake_word not in transcript:
        return web.json_response({
            "ok": True,
            "transcript": transcript,
            "should_reply": False,
            "stt_sec": stt_sec,
            "skipped_reason": f"未包含唤醒词「{wake_word}」",
        })

    cam_b64, cam_mime = _split_data_url(cam_data_url)
    model = cfg.get("vision_model", "gemini-4-neon")
    thinking = cfg.get("vision_thinking_level", "low")
    persona = cfg.get("vision_persona", "")

    turbo = bool(cfg.get("live_turbo_mode", True))
    t1 = time.perf_counter()
    try:
        result = await loop.run_in_executor(
            None,
            react_to_host_mic,
            transcript,
            cam_b64,
            cam_mime,
            model,
            thinking,
            persona,
            mode,
            turbo,
        )
    except Exception as e:
        log_msg(f"/api/vision/mic_react error: {type(e).__name__}: {e}")
        return web.json_response({"ok": False, "error": str(e)}, status=500)

    result["stt_sec"] = stt_sec
    result["vision_sec"] = round(time.perf_counter() - t1, 2)

    speech = result.get("speech") or ""
    emotion = result.get("emotion") or ""
    use_dynamic = bool(cfg.get("vision_dynamic_emotion", True))

    if result.get("should_reply") and speech and speak_mode == "pc":
        overrides = {}
        if use_dynamic and emotion:
            overrides["qwen_instruct"] = emotion
        schedule_pc_speak(speech, source=f"mic({model})", overrides=overrides)

    return web.json_response({"ok": True, **result})


def _split_data_url(raw: str) -> tuple[str, str]:
    raw = (raw or "").strip()
    if not raw:
        return "", "image/jpeg"
    if raw.startswith("data:"):
        header, _, b64_part = raw.partition(",")
        mime = header[5:].split(";")[0] if ";base64" in header else "image/jpeg"
        return b64_part, (mime or "image/jpeg")
    return raw, "image/jpeg"


async def handle_windows_list(_request: web.Request):
    loop = asyncio.get_running_loop()
    wins = await loop.run_in_executor(None, list_visible_windows)
    return web.json_response({"ok": True, "windows": wins})


async def handle_window_capture(request: web.Request):
    try:
        hwnd = int(request.query.get("hwnd", "0"))
    except ValueError:
        return web.json_response({"ok": False, "error": "Invalid hwnd"}, status=400)
    if not hwnd:
        return web.json_response({"ok": False, "error": "Missing hwnd"}, status=400)
    cx = float(request.query.get("x", "0") or 0)
    cy = float(request.query.get("y", "0") or 0)
    cw = float(request.query.get("w", "100") or 100)
    ch = float(request.query.get("h", "100") or 100)
    max_dim = int(request.query.get("max_dim", "960") or 960)
    loop = asyncio.get_running_loop()
    try:
        jpg = await loop.run_in_executor(None, capture_window_jpeg, hwnd, cx, cy, cw, ch, max_dim, 82)
        return web.Response(body=jpg, content_type="image/jpeg", headers={"Cache-Control": "no-store"})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=500)


def _compute_jpeg_diff(key: str, jpg_bytes: bytes) -> float:
    from PIL import Image
    img = Image.open(io.BytesIO(jpg_bytes)).convert("RGB").resize((80, 80))
    pixels = list(img.getdata())
    prev = LAST_WINDOW_DIFF_THUMB.get(key)
    if prev is None:
        LAST_WINDOW_DIFF_THUMB[key] = pixels
        return 100.0
    diff_sum = 0
    for (r1, g1, b1), (r2, g2, b2) in zip(pixels, prev):
        diff_sum += abs(r1 - r2) + abs(g1 - g2) + abs(b1 - b2)
    score = diff_sum / (len(pixels) * 3)
    if score >= 1.6:
        LAST_WINDOW_DIFF_THUMB[key] = pixels
    return score


async def handle_vision_danmaku(request: web.Request):
    """Receives either a native Windows hwnd+crop OR a browser screenshot of a live-chat/danmaku window (+ optional camera frame) and responds via Qwen3-TTS."""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)

    force_read = bool(body.get("force_read", False))
    hwnd = int(body.get("hwnd") or 0)
    loop = asyncio.get_running_loop()

    if hwnd:
        crop = body.get("crop") or {}
        cx = float(crop.get("x", 0))
        cy = float(crop.get("y", 0))
        cw = float(crop.get("w", 100))
        ch = float(crop.get("h", 100))
        try:
            jpg_bytes = await loop.run_in_executor(None, capture_window_jpeg, hwnd, cx, cy, cw, ch, 1080, 88)
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)}, status=500)

        diff_key = f"{hwnd}:{cx}:{cy}:{cw}:{ch}"
        if not force_read:
            score = _compute_jpeg_diff(diff_key, jpg_bytes)
            if score < 1.6:
                return web.json_response({
                    "ok": True,
                    "has_new_activity": False,
                    "unchanged": True,
                    "diff_score": round(score, 2),
                    "speech": "",
                    "vision_sec": 0,
                })
        else:
            _compute_jpeg_diff(diff_key, jpg_bytes)

        danmaku_b64 = base64.b64encode(jpg_bytes).decode("ascii")
        danmaku_mime = "image/jpeg"
    else:
        danmaku_b64, danmaku_mime = _split_data_url(body.get("danmaku_image") or "")
        if not danmaku_b64:
            return web.json_response({"ok": False, "error": "请先在下拉列表选择一个电脑窗口（或开启浏览器共享）"}, status=400)

    cam_b64, cam_mime = _split_data_url(body.get("camera_image") or "")

    cfg = load_config()
    model = body.get("vision_model") or cfg.get("vision_model", "gemini-4-neon")
    thinking = body.get("vision_thinking_level") or cfg.get("vision_thinking_level", "low")
    persona = cfg.get("vision_persona", "")
    welcome_enabled = body.get("welcome_enabled")
    if welcome_enabled is None:
        welcome_enabled = bool(cfg.get("danmaku_welcome_enabled", True))
    reply_enabled = body.get("reply_enabled")
    if reply_enabled is None:
        reply_enabled = bool(cfg.get("danmaku_reply_enabled", True))
    welcome_style = cfg.get("danmaku_welcome_style", "")
    speak_mode = body.get("speak_mode", "pc")

    turbo = bool(cfg.get("live_turbo_mode", True))
    t0 = time.perf_counter()
    try:
        result = await loop.run_in_executor(
            None,
            analyze_danmaku_window,
            danmaku_b64,
            danmaku_mime,
            cam_b64,
            cam_mime,
            model,
            thinking,
            persona,
            bool(welcome_enabled),
            bool(reply_enabled),
            welcome_style,
            force_read,
            turbo,
        )
    except Exception as e:
        log_msg(f"/api/vision/danmaku error: {type(e).__name__}: {e}")
        return web.json_response({"ok": False, "error": str(e)}, status=500)

    result["vision_sec"] = round(time.perf_counter() - t0, 2)
    speech = result.get("speech") or ""
    emotion = result.get("emotion") or ""
    use_dynamic = bool(cfg.get("vision_dynamic_emotion", True))

    if result.get("has_new_activity") and speech and speak_mode == "pc":
        overrides = {}
        if use_dynamic and emotion:
            overrides["qwen_instruct"] = emotion
        schedule_pc_speak(speech, source=f"danmaku({model})", overrides=overrides)

    return web.json_response({"ok": True, **result})


async def handle_vision_narrate(request: web.Request):
    """Receives a base64 JPEG frame from DJI Pocket 4P / webcam, runs Gemini 4 Neon, and speaks via Qwen3-TTS."""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)

    img_data = (body.get("image") or "").strip()
    if not img_data:
        return web.json_response({"ok": False, "error": "未收到摄像头画面"}, status=400)

    mime_type = "image/jpeg"
    if img_data.startswith("data:"):
        header, _, b64_part = img_data.partition(",")
        if ";base64" in header:
            mime_type = header[5:].split(";")[0] or "image/jpeg"
        img_data = b64_part

    cfg = load_config()
    model = body.get("vision_model") or cfg.get("vision_model", "gemini-4-neon")
    thinking = body.get("vision_thinking_level") or cfg.get("vision_thinking_level", "low")
    persona = body.get("vision_persona")
    if persona is None:
        persona = cfg.get("vision_persona", "")
    user_note = (body.get("user_note") or "").strip()
    auto_mode = bool(body.get("auto_mode", False))
    speak_mode = body.get("speak_mode", "pc")  # "pc" | "none"

    turbo = bool(cfg.get("live_turbo_mode", True))
    loop = asyncio.get_running_loop()
    t0 = time.perf_counter()
    try:
        result = await loop.run_in_executor(
            None,
            analyze_camera_frame,
            img_data,
            mime_type,
            model,
            thinking,
            persona,
            user_note,
            auto_mode,
            turbo,
        )
    except Exception as e:
        log_msg(f"/api/vision/narrate error: {type(e).__name__}: {e}")
        return web.json_response({"ok": False, "error": str(e)}, status=500)

    vision_sec = round(time.perf_counter() - t0, 2)
    result["vision_sec"] = vision_sec

    speech = result.get("speech") or ""
    emotion = result.get("emotion") or ""
    use_dynamic = bool(cfg.get("vision_dynamic_emotion", True))

    if not result.get("skip") and speech and speak_mode == "pc":
        overrides = {}
        if use_dynamic and emotion:
            overrides["qwen_instruct"] = emotion
        schedule_pc_speak(speech, source=f"camera({model})", overrides=overrides)

    return web.json_response({"ok": True, **result})


async def clipboard_watcher_task():
    last_seq = get_sequence_number()
    last_text = ""
    while True:
        await asyncio.sleep(0.7)
        try:
            seq = get_sequence_number()
            if seq == last_seq:
                continue
            last_seq = seq
            cfg = load_config()
            if not cfg.get("clipboard_speak", False):
                continue
            txt = get_clipboard_text().strip()
            if not txt or txt == last_text or txt == LAST_SELF_CLIPBOARD:
                continue
            min_len = int(cfg.get("clipboard_min_chars", 8))
            max_len = int(cfg.get("clipboard_max_chars", 3000))
            if len(txt) < min_len or len(txt) > max_len:
                continue
            if looks_like_non_prose(txt):
                continue
            last_text = txt
            schedule_pc_speak(txt, source="clipboard")
        except Exception as e:
            log_msg(f"clipboard_watcher error: {e}")


async def on_startup(app: web.Application):
    app["clipboard_task"] = asyncio.create_task(clipboard_watcher_task())


async def on_cleanup(app: web.Application):
    task = app.get("clipboard_task")
    if task:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    try:
        if os.path.exists(SERVER_PID_PATH):
            with open(SERVER_PID_PATH, "r", encoding="utf-8") as f:
                if f.read().strip() == str(os.getpid()):
                    os.remove(SERVER_PID_PATH)
    except Exception:
        pass


def main():
    enforce_d_drive_paths()
    cfg = load_config()
    host = "0.0.0.0" if cfg.get("lan_access", True) else "127.0.0.1"
    port = int(cfg.get("port", 18765))

    with open(SERVER_PID_PATH, "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))

    app = web.Application(middlewares=[cors_middleware], client_max_size=25 * 1024 * 1024)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/status", handle_status)
    app.router.add_get("/api/windows", handle_windows_list)
    app.router.add_get("/api/windows/capture", handle_window_capture)
    app.router.add_post("/api/config", handle_update_config)
    app.router.add_post("/api/qwen/load", handle_qwen_load)
    app.router.add_post("/api/qwen/unload", handle_qwen_unload)
    app.router.add_post("/api/speak", handle_speak)
    app.router.add_post("/api/speak_transcript", handle_speak_transcript)
    app.router.add_post("/api/stop", handle_stop)
    app.router.add_post("/api/tts", handle_tts_stream)
    app.router.add_post("/api/stt", handle_stt)
    app.router.add_post("/api/clipboard", handle_push_clipboard)
    app.router.add_post("/api/vision/key", handle_vision_key)
    app.router.add_post("/api/vision/reset", handle_vision_reset)
    app.router.add_post("/api/vision/narrate", handle_vision_narrate)
    app.router.add_post("/api/vision/danmaku", handle_vision_danmaku)
    app.router.add_post("/api/vision/danmaku/reset", handle_danmaku_reset)
    app.router.add_post("/api/vision/mic_react", handle_vision_mic_react)
    app.router.add_post("/api/vision/product_notes", handle_product_notes)

    log_msg(f"Voice Hub starting on http://{host}:{port} (models_dir={HF_HOME})")
    web.run_app(app, host=host, port=port, print=None)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log_msg(f"voice_hub_server fatal: {type(exc).__name__}: {exc}")
