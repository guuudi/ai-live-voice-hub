---
name: voice-hub
description: Control the Antigravity Voice Hub plugin — manage feature toggles (local auto-speak, clipboard cloud-reply speak, web extension speak, offline Whisper STT, Android LAN access), switch Edge-TTS voices, start/stop the local Voice Hub web control panel, or speak text on demand.
---

# Antigravity Voice Hub Skill

The `voice-hub` plugin repository lives at `D:\Gemini\voice-hub` (linked into Antigravity via Directory Junction at `C:\Users\AA\.gemini\config\plugins\voice-hub`).

## Key Files

- Settings & toggles: `D:\Gemini\voice-hub\config.json`
- Server script: `D:\Gemini\voice-hub\scripts\voice_hub_server.py`
- Direct speaker worker: `D:\Gemini\voice-hub\scripts\speak_worker.py`
- Start / Stop scripts: `scripts\start_hub.bat`, `scripts\stop_hub.bat`
- Optional browser extension for `antigravity.google.com`: `web-extension\`

## Common Operations

1. **Check or change feature toggles / voice settings:**
   Edit `config.json` (or `POST http://127.0.0.1:18765/api/config`):
   - `auto_speak_local`: auto-read local Antigravity replies via `Stop` hook
   - `clipboard_speak`: auto-read copied text in Windows clipboard (useful for reading cloud replies in Antigravity Desktop)
   - `web_extension_speak`: allow the browser extension on `antigravity.google.com` to trigger playback
   - `stt_enabled`: enable local offline `faster-whisper` transcription endpoint (`/api/stt`)
   - `whisper_model`: `"tiny"`, `"base"`, or `"small"`
   - `lan_access`: bind `0.0.0.0` so Android phones on the same Wi-Fi can open `http://<LAN-IP>:18765`
   - `voice`: e.g., `zh-CN-XiaoyiNeural`, `zh-CN-XiaoxiaoNeural`, `zh-CN-YunxiNeural`, `zh-CN-YunjianNeural`, `zh-CN-YunyangNeural`
   - `rate`: e.g., `"+5%"`, `"+15%"`, `"-10%"`
   - `max_chars`: max spoken characters per reply (default `350`)

2. **Start Voice Hub background server (Windows):**
   Run `scripts\start_hub.bat` or spawn `pythonw.exe scripts\voice_hub_server.py` detached, then verify `GET http://127.0.0.1:18765/api/status`.

3. **Speak text immediately / stop speaking:**
   - Speak: `python.exe scripts\speak_worker.py --say "要朗读的内容"` (or `POST http://127.0.0.1:18765/api/speak`)
   - Stop: `python.exe scripts\speak_worker.py --stop` (or `POST http://127.0.0.1:18765/api/stop`)
