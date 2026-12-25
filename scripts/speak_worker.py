import asyncio
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from env_paths import REAL_PLUGIN_DIR, TMP_DIR, enforce_d_drive_paths
from text_cleaner import clean_text_for_speech

enforce_d_drive_paths()

PLUGIN_DIR = REAL_PLUGIN_DIR
CONFIG_PATH = os.path.join(PLUGIN_DIR, "config.json")
PID_PATH = os.path.join(PLUGIN_DIR, "worker.pid")
STATE_PATH = os.path.join(PLUGIN_DIR, "last_spoken.json")
LOG_PATH = os.path.join(PLUGIN_DIR, "voice_hub.log")


def log_msg(msg: str):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    except Exception:
        pass


def load_config() -> dict:
    defaults = {
        "auto_speak_local": True,
        "clipboard_speak": False,
        "web_extension_speak": True,
        "stt_enabled": True,
        "stt_backend": "whisper",
        "whisper_model": "base",
        "lan_access": True,
        "port": 18765,
        "tts_engine": "qwen3",
        "voice": "zh-CN-XiaoyiNeural",
        "rate": "+5%",
        "volume": "+0%",
        "qwen_model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "qwen_speaker": "Vivian",
        "qwen_instruct": "用开心活泼、像好朋友面对面聊天一样自然的语气说，语调轻快带点笑意",
        "max_chars": 260,
        "clipboard_min_chars": 8,
        "clipboard_max_chars": 3000,
    }
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            defaults.update(data)
    except Exception:
        pass
    return defaults


def stop_previous_worker():
    if not os.path.exists(PID_PATH):
        return
    try:
        with open(PID_PATH, "r", encoding="utf-8") as f:
            old_pid = int(f.read().strip())
        if old_pid and old_pid != os.getpid():
            for img in ("pythonw.exe", "python.exe"):
                subprocess.run(
                    ["taskkill", "/PID", str(old_pid), "/FI", f"IMAGENAME eq {img}", "/F"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    timeout=3,
                )
    except Exception:
        pass


def save_pid():
    try:
        with open(PID_PATH, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
    except Exception:
        pass


def clear_pid():
    try:
        if os.path.exists(PID_PATH):
            with open(PID_PATH, "r", encoding="utf-8") as f:
                if f.read().strip() == str(os.getpid()):
                    os.remove(PID_PATH)
    except Exception:
        pass


def extract_latest_reply(transcript_path: str):
    candidates = []
    if transcript_path.endswith("transcript.jsonl"):
        full_path = transcript_path[: -len("transcript.jsonl")] + "transcript_full.jsonl"
        if os.path.exists(full_path):
            candidates.append(full_path)
    if os.path.exists(transcript_path):
        candidates.append(transcript_path)

    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
        except Exception:
            continue

        for raw_line in reversed(lines):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                entry = json.loads(raw_line)
            except Exception:
                continue

            entry_type = entry.get("type", "")
            if entry_type == "USER_INPUT":
                break

            if entry.get("source") == "MODEL" and entry_type == "PLANNER_RESPONSE":
                content = (entry.get("content") or "").strip()
                if content:
                    return entry.get("step_index"), content
    return None, ""


def already_spoken(conversation_id: str, step_index) -> bool:
    if step_index is None:
        return False
    try:
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            st = json.load(f)
        return (
            st.get("conversation_id") == conversation_id
            and st.get("step_index") == step_index
        )
    except Exception:
        return False


def mark_spoken(conversation_id: str, step_index, preview: str = ""):
    try:
        with open(STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "conversation_id": conversation_id,
                    "step_index": step_index,
                    "preview": preview[:120],
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
                f,
                ensure_ascii=False,
            )
    except Exception:
        pass


async def synthesize_to_file(text: str, voice: str, rate: str, volume: str, out_path: str):
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, volume=volume)
    await comm.save(out_path)


async def synthesize_bytes(text: str, voice: str, rate: str, volume: str) -> bytes:
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, volume=volume)
    chunks = []
    async for chunk in comm.stream():
        if chunk.get("type") == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


def play_audio_file(audio_path: str):
    ext = os.path.splitext(audio_path)[1].lower()
    if ext == ".wav":
        import winsound
        winsound.PlaySound(audio_path, winsound.SND_FILENAME)
        return

    winmm = ctypes.windll.winmm
    buf = ctypes.create_unicode_buffer(256)
    alias = f"agyvh_{os.getpid()}"

    def mci(cmd: str) -> int:
        return winmm.mciSendStringW(cmd, buf, 255, 0)

    err = mci(f'open "{audio_path}" type mpegvideo alias {alias}')
    if err != 0:
        raise RuntimeError(f"mci open failed with code {err}")
    try:
        err = mci(f"play {alias} wait")
        if err != 0:
            raise RuntimeError(f"mci play failed with code {err}")
    finally:
        mci(f"close {alias}")


def speak_text_edge(text: str, cfg: dict):
    enforce_d_drive_paths()
    fd, mp3_path = tempfile.mkstemp(prefix="agy_vh_", suffix=".mp3", dir=TMP_DIR)
    os.close(fd)
    try:
        asyncio.run(
            synthesize_to_file(
                text=text,
                voice=cfg["voice"],
                rate=cfg["rate"],
                volume=cfg["volume"],
                out_path=mp3_path,
            )
        )
        if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0:
            play_audio_file(mp3_path)
    finally:
        try:
            if os.path.exists(mp3_path):
                os.remove(mp3_path)
        except Exception:
            pass


def main():
    cfg = load_config()
    if len(sys.argv) >= 2 and sys.argv[1] == "--stop":
        stop_previous_worker()
        return

    if len(sys.argv) >= 3 and sys.argv[1] == "--play-file":
        audio_path = sys.argv[2]
        delete_after = len(sys.argv) >= 4 and sys.argv[3] == "--delete"
        stop_previous_worker()
        save_pid()
        try:
            if os.path.exists(audio_path) and os.path.getsize(audio_path) > 0:
                play_audio_file(audio_path)
        finally:
            clear_pid()
            if delete_after:
                try:
                    if os.path.exists(audio_path):
                        os.remove(audio_path)
                except Exception:
                    pass
        return

    if len(sys.argv) >= 3 and sys.argv[1] == "--say":
        text = clean_text_for_speech(sys.argv[2], int(cfg.get("max_chars", 260)))
        if not text:
            return
        stop_previous_worker()
        save_pid()
        try:
            speak_text_edge(text, cfg)
        finally:
            clear_pid()
        return

    if len(sys.argv) >= 3 and sys.argv[1] == "--transcript":
        if not cfg.get("auto_speak_local", True):
            return
        transcript_path = sys.argv[2]
        conversation_id = sys.argv[3] if len(sys.argv) >= 4 else ""
        step_index, raw_reply = extract_latest_reply(transcript_path)
        if not raw_reply:
            time.sleep(0.3)
            step_index, raw_reply = extract_latest_reply(transcript_path)
        if not raw_reply or already_spoken(conversation_id, step_index):
            return
        text = clean_text_for_speech(raw_reply, int(cfg.get("max_chars", 260)))
        if not text:
            return
        mark_spoken(conversation_id, step_index, text)
        stop_previous_worker()
        save_pid()
        try:
            speak_text_edge(text, cfg)
        finally:
            clear_pid()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log_msg(f"speak_worker error: {type(exc).__name__}: {exc}")
