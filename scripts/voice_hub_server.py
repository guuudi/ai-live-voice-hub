import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from aiohttp import web

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PLUGIN_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from clipboard_win import get_clipboard_text, get_sequence_number, set_clipboard_text
from speak_worker import (
    CONFIG_PATH,
    LOG_PATH,
    PID_PATH,
    load_config,
    log_msg,
    stop_previous_worker,
    synthesize_bytes,
)
from stt_engine import is_whisper_available, transcribe_audio_bytes
from text_cleaner import VOICES, clean_text_for_speech, looks_like_non_prose

SERVER_PID_PATH = os.path.join(PLUGIN_DIR, "server.pid")
WEB_UI_PATH = os.path.join(SCRIPT_DIR, "web_ui.html")
WORKER_PATH = os.path.join(SCRIPT_DIR, "speak_worker.py")

RECENT_HISTORY = []
LAST_SELF_CLIPBOARD = ""


def save_config(cfg: dict):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def find_pythonw() -> str:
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


def record_history(source: str, text: str):
    RECENT_HISTORY.insert(
        0,
        {
            "time": time.strftime("%H:%M:%S"),
            "source": source,
            "preview": text[:160],
        },
    )
    del RECENT_HISTORY[15:]


def launch_pc_speak(text: str, source: str = "manual"):
    cfg = load_config()
    cleaned = clean_text_for_speech(text, int(cfg.get("max_chars", 350)))
    if not cleaned:
        return ""
    record_history(source, cleaned)
    creationflags = (
        getattr(subprocess, "DETACHED_PROCESS", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    )
    subprocess.Popen(
        [find_pythonw(), WORKER_PATH, "--say", cleaned],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=creationflags,
    )
    return cleaned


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
            "whisper_available": is_whisper_available(),
            "speaking": os.path.exists(PID_PATH),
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
        "voice",
        "rate",
        "volume",
        "max_chars",
        "clipboard_min_chars",
        "clipboard_max_chars",
    }
    for k, v in body.items():
        if k in allowed_keys:
            cfg[k] = v
    save_config(cfg)
    return web.json_response({"ok": True, "config": cfg})


async def handle_speak(request: web.Request):
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)

    text = (body.get("text") or "").strip()
    source = (body.get("source") or "manual").strip()
    cfg = load_config()
    if source == "web_extension" and not cfg.get("web_extension_speak", True):
        return web.json_response({"ok": True, "skipped": True, "reason": "web_extension_speak disabled"})

    cleaned = launch_pc_speak(text, source=source)
    return web.json_response({"ok": True, "spoken": cleaned})


async def handle_stop(_request: web.Request):
    stop_previous_worker()
    return web.json_response({"ok": True})


async def handle_tts_stream(request: web.Request):
    """Synthesizes Edge-TTS MP3 and streams it directly (so Android phone / browser can play locally)."""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "Invalid JSON"}, status=400)

    text = (body.get("text") or "").strip()
    source = (body.get("source") or "mobile").strip()
    cfg = load_config()
    if source == "web_extension" and not cfg.get("web_extension_speak", True):
        return web.Response(status=204)

    cleaned = clean_text_for_speech(text, int(cfg.get("max_chars", 350)))
    if not cleaned:
        return web.json_response({"ok": False, "error": "Empty text after cleaning"}, status=400)

    voice = body.get("voice") or cfg.get("voice", "zh-CN-XiaoyiNeural")
    rate = body.get("rate") or cfg.get("rate", "+5%")
    volume = body.get("volume") or cfg.get("volume", "+0%")
    record_history(source, cleaned)

    try:
        mp3_data = await synthesize_bytes(cleaned, voice=voice, rate=rate, volume=volume)
        return web.Response(body=mp3_data, content_type="audio/mpeg")
    except Exception as e:
        log_msg(f"/api/tts error: {e}")
        return web.json_response({"ok": False, "error": str(e)}, status=500)


async def handle_stt(request: web.Request):
    """Offline local Whisper transcription for PC or Android uploaded audio."""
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
            launch_pc_speak(txt, source="clipboard")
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
    app.router.add_post("/api/config", handle_update_config)
    app.router.add_post("/api/speak", handle_speak)
    app.router.add_post("/api/stop", handle_stop)
    app.router.add_post("/api/tts", handle_tts_stream)
    app.router.add_post("/api/stt", handle_stt)
    app.router.add_post("/api/clipboard", handle_push_clipboard)

    log_msg(f"Voice Hub starting on http://{host}:{port}")
    web.run_app(app, host=host, port=port, print=None)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log_msg(f"voice_hub_server fatal: {type(exc).__name__}: {exc}")
