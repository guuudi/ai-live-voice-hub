import json
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PLUGIN_DIR = os.path.dirname(SCRIPT_DIR)
CONFIG_PATH = os.path.join(PLUGIN_DIR, "config.json")
WORKER_PATH = os.path.join(SCRIPT_DIR, "speak_worker.py")
LOG_PATH = os.path.join(PLUGIN_DIR, "voice_hub.log")


def load_config() -> dict:
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"auto_speak_local": True}


def find_pythonw() -> str:
    exe_dir = os.path.dirname(sys.executable)
    pythonw = os.path.join(exe_dir, "pythonw.exe")
    return pythonw if os.path.exists(pythonw) else sys.executable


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

    if transcript_path:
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
                    log.write(f"stop_hook spawn error: {e}\n")
            except Exception:
                pass

    print('{"decision": "stop"}')


if __name__ == "__main__":
    main()
