(() => {
  const DEFAULT_HUB = "http://127.0.0.1:18765";
  let enabled = false;
  let playLocal = true; // true: play in browser/phone speaker; false: play on PC speaker
  let hubUrl = DEFAULT_HUB;
  let lastText = "";
  let settleTimer = null;
  let currentAudio = null;

  try {
    enabled = localStorage.getItem("agy_vh_enabled") === "1";
    playLocal = localStorage.getItem("agy_vh_play_local") !== "0";
    hubUrl = localStorage.getItem("agy_vh_hub") || DEFAULT_HUB;
  } catch (_) {}

  const bar = document.createElement("div");
  bar.style.cssText =
    "position:fixed;right:14px;bottom:84px;z-index:2147483647;display:flex;gap:6px;align-items:center;" +
    "background:rgba(15,23,42,0.92);color:#f8fafc;border:1px solid #334155;border-radius:999px;" +
    "padding:6px 10px;font:12px/1.2 -apple-system,BlinkMacSystemFont,'Microsoft YaHei',sans-serif;" +
    "box-shadow:0 6px 18px rgba(0,0,0,0.35);backdrop-filter:blur(8px);";

  const btnToggle = document.createElement("button");
  const btnMode = document.createElement("button");
  const btnStop = document.createElement("button");
  const btnCfg = document.createElement("button");

  for (const b of [btnToggle, btnMode, btnStop, btnCfg]) {
    b.style.cssText =
      "border:none;border-radius:999px;padding:4px 8px;cursor:pointer;font-size:12px;color:#fff;background:#334155;";
  }
  btnStop.textContent = "⏹";
  btnStop.title = "停止朗读";
  btnCfg.textContent = "⚙";
  btnCfg.title = "设置 Voice Hub 地址（安卓手机填电脑局域网地址）";

  function renderButtons() {
    btnToggle.textContent = enabled ? "🔊 云端朗读: 开" : "🔇 云端朗读: 关";
    btnToggle.style.background = enabled ? "#2563eb" : "#475569";
    btnMode.textContent = playLocal ? "📱本机出声" : "🖥️电脑出声";
  }

  btnToggle.onclick = () => {
    enabled = !enabled;
    localStorage.setItem("agy_vh_enabled", enabled ? "1" : "0");
    renderButtons();
  };
  btnMode.onclick = () => {
    playLocal = !playLocal;
    localStorage.setItem("agy_vh_play_local", playLocal ? "1" : "0");
    renderButtons();
  };
  btnStop.onclick = () => {
    if (currentAudio) {
      currentAudio.pause();
      currentAudio = null;
    }
    fetch(`${hubUrl}/api/stop`, { method: "POST" }).catch(() => {});
  };
  btnCfg.onclick = () => {
    const val = prompt("请输入电脑 Voice Hub 地址（如 http://192.168.1.7:18765）：", hubUrl);
    if (val && val.trim()) {
      hubUrl = val.trim().replace(/\/+$/, "");
      localStorage.setItem("agy_vh_hub", hubUrl);
    }
  };

  bar.append(btnToggle, btnMode, btnStop, btnCfg);
  document.documentElement.appendChild(bar);
  renderButtons();

  function getLatestAssistantText() {
    const selectors = [
      "[data-message-author-role='assistant']",
      "[data-role='assistant']",
      ".assistant-message",
      ".model-response",
      "article",
      ".markdown-body",
      ".prose",
    ];
    for (const sel of selectors) {
      const nodes = document.querySelectorAll(sel);
      if (nodes.length > 0) {
        const txt = (nodes[nodes.length - 1].innerText || "").trim();
        if (txt.length >= 6) return txt;
      }
    }
    return "";
  }

  async function speakText(text) {
    try {
      if (playLocal) {
        const res = await fetch(`${hubUrl}/api/tts`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, source: "web_extension" }),
        });
        if (!res.ok) return;
        const blob = await res.blob();
        if (currentAudio) currentAudio.pause();
        currentAudio = new Audio(URL.createObjectURL(blob));
        currentAudio.play().catch(() => {});
      } else {
        await fetch(`${hubUrl}/api/speak`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, source: "web_extension" }),
        });
      }
    } catch (_) {}
  }

  const observer = new MutationObserver(() => {
    if (!enabled) return;
    clearTimeout(settleTimer);
    settleTimer = setTimeout(() => {
      const txt = getLatestAssistantText();
      if (!txt || txt === lastText) return;
      lastText = txt;
      speakText(txt);
    }, 1800);
  });

  observer.observe(document.body, { childList: true, subtree: true, characterData: true });
})();
