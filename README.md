# AI 协同直播 Voice Hub (`ai-live-voice-hub`)

面向 **Antigravity 桌面端**、**OBS / 视频号 / 抖音 / B 站直播间** 与 **安卓手机** 的一站式本地情感语音中心 + AI 协同直播副播插件。

- **纯 D 盘隔离存储**：虚拟环境（`.venv`）、下载缓存（`.cache`）与所有 AI 模型（`models/`）均强制存放在项目目录下，不占用 C 盘空间。
- **零风控原生抓窗**：直接通过 Windows 原生 `PrintWindow` 接口在后台抓取直播伴侣/弹幕窗口并红框裁剪，不碰平台私有接口、无需抓包或登录 Cookie。

---

## 核心功能

### 1. 🎭 双引擎语音播报（RTX 2080 实测首句 ~1.5s）
- **Qwen3-TTS 本地情感引擎（CUDA Graph 加速）**：接入 `faster-qwen3-tts` + 静态 KV Cache + 5 档固定情绪键 + 首句逗号级切分 + `winsound.SND_MEMORY` 纯内存零间隔播放，支持 `Qwen3-TTS 1.7B / 0.6B` 与一键预加载/释放显存。
- **Edge-TTS 免费轻量引擎**：不占显存、极速响应，内置晓伊、晓晓、云希、云健、云扬等 10 种中文音色。
- **Antigravity 插件集成**：内置 `Stop` 生命周期钩子与 `/voice-hub` 技能，本地对话结束后自动后台朗读。

### 2. 📹 摄像头实时直播讲解（支持 DJI Pocket 4P / OBS Virtual Camera）
- 支持 **Gemini 3.5 Flash-Lite (`minimal` 近零思考 ~2.4s)**、**Gemini Helium**、**Gemini 4 Neon** 与 **Gemini 4 Carbon**，端到端延迟约 **3.8 秒**即可开口。
- 支持多轮连续会话记忆、动态情绪联动 Qwen3-TTS、自定义主播搭子人设、手动抓拍（`Alt + S`）与画面变化自动巡检。
- 自动优先记住 `OBS Virtual Camera`，完美配合 OBS 一分二推流与「应用程序音频捕获（`pythonw.exe`）」纯净收声。

### 3. 💬 直播弹幕监控 & 自动欢迎新人（原生后台抓窗）
- 直接下拉选择电脑上的 **视频号直播伴侣 / 抖音直播伴侣 / B 站直播姬 / 弹幕窗口**，放后台也能抓（不最小化即可）。
- 可视化 4 滑块**红框裁剪**：只截取弹幕与进场提示区域，文字更清晰、省 70% Token、保护屏幕其他隐私。
- 内置像素变化过滤（无新弹幕不调用 API）+ **已欢迎观众 / 已回复弹幕双去重**，并可联动摄像头画面直接回答观众关于实物的提问。

### 4. 🎙️ 主播麦克风实时互动 & 商品数据记忆
- 支持 **按键说话（`Alt + M`）** 与 **持续自动监听（VAD 音量检测 + 静音断句）**，内置 AI 播报时自动暂停拾音的**防回声自锁**。
- 支持 **离线 `faster-whisper`** 或 **浏览器实时听写**，自动从主播口述中提取商品参数（规格/材质/产地/价格/福利）存入 **「当前商品数据记忆」**，摄像头讲解与弹幕答复都会自动引用，绝不胡编。

### 5. 📱 安卓手机局域网伴生控制 & 网页扩展
- 同一 Wi-Fi 下手机浏览器打开 `http://<电脑局域网IP>:18765`，可直接切换全部开关、在手机扬声器实时流式收听本地 GPU 合成的情感语音、或用手机录音离线转文字推送到电脑剪贴板。
- 附带 `web-extension/`（Manifest V3）用于在浏览器中自动监测云端对话回复。

---

## 快速安装与使用（Windows）

### 1. 创建独立虚拟环境并安装依赖
```powershell
# 建议将项目放在空间充足的磁盘（例如 D:\Gemini\voice-hub）
python -m venv .venv
.\.venv\Scripts\activate

# 安装 PyTorch CUDA（根据你的显卡驱动选择 cu124 / cu126）
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

# 安装其余依赖
pip install -r requirements.txt
```

### 2. 启动语音中心
- 双击运行 `scripts\start_hub.bat`（或执行 `python scripts\voice_hub_server.py`），浏览器打开 `http://127.0.0.1:18765`。
- 停止服务运行 `scripts\stop_hub.bat`。

### 3. 配置 Gemini API Key（用于摄像头/弹幕/麦克风 AI 互动）
- 在控制面板的密码框中输入你的 Google AI Studio API Key 点击保存（仅保存在本地 `.secrets.json`，已加入 `.gitignore` 绝不上传），或设置系统环境变量 `GEMINI_API_KEY`。

### 4. 作为 Antigravity 插件挂载（可选）
将本目录通过 Windows 目录联接挂入 Antigravity 插件目录即可在客户端插件页直接管理：
```cmd
mklink /J "%USERPROFILE%\.gemini\config\plugins\voice-hub" "D:\Gemini\voice-hub"
```

---

## 隐私与安全说明
- 本仓库 `.gitignore` 已强制排除 `.secrets.json`、`.venv/`、`.cache/`、`models/`、`*.log` 与 `*.pid`。
- 请勿手动将 `.secrets.json` 或任何 API Key 提交到公开仓库。
