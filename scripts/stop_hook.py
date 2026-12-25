import json
import os
import subprocess
import sys
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from env_paths import REAL_PLUGIN_DIR, VENV_PYTHONW

CONFIG_PATH = os.path.join(REAL_PLUGIN_DIR, "config.json")
WORKER_PATH = os.path.join(SCRIPT_DIR, "speak_worker.py")
LOG_PATH = os.path.join(REAL_PLUGIN_DIR, "voice_hub.log")


def load_config() -> dict:
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"auto_speak_local": True, "port": 18765}


def find_pythonw() -> str:
    if os.path.exists(VENV_PYTHONW):
        return VENV_PYTHONW
    exe_dir = os.path.dirname(sys.executable)
    pythonw = os.path.join(exe_dir, "pythonw.exe")
    return pythonw if os.path.exists(pythonw) else sys.executable


def notify_hub(port: int, transcript_path: str, conversation_id: str) -> bool:
    """Fast non-blocking handoff to the running Voice Hub server (keeps GPU Qwen3-TTS warm)."""
    url = f"http://127.0.0.1:{port}/api/speak_transcript"
    data = json.dumps(
        {"transcript_path": transcript_path, "conversation_id": conversation_id}
    ).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=1.2) as resp:
            return resp.status == 200
    except Exception:
        return False


def main():
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except Exception:
        payload = {}

    cfg = load_config()
    if not cfg.get("auto_speak_local", True):
        print('{"decision": "stop"}')
        return

    reason = payload.get("terminationReason", "")
    if reason and reason not in ("NO_TOOL_CALL", "INJECTED_RESPONSE"):
        print('{"decision": "stop"}')
        return

    transcript_path = payload.get("transcriptPath", "")
    conversation_id = payload.get("conversationId", "")
    port = int(cfg.get("port", 18765))

    if transcript_path:
        handled = notify_hub(port, transcript_path, conversation_id)
        if not handled:
            # Fallback to standalone Edge-TTS worker if Voice Hub server isn't running
            try:
                creationflags = (
                    getattr(subprocess, "DETACHED_PROCESS", 0)
                    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                    | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )
                subprocess.Popen(
                    [find_pythonw(), WORKER_PATH, "--transcript", transcript_path, conversation_id],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                    creationflags=creationflags,
                )
            except Exception as e:
                try:
                    with open(LOG_PATH, "a", encoding="utf-8") as log:
                        log.write(f"stop_hook fallback spawn error: {e}\n")
                except Exception:
                    pass

    print('{"decision": "stop"}')


if __name__ == "__main__":
    main()
