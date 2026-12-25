import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PLUGIN_DIR = os.path.dirname(SCRIPT_DIR)
# Always resolve real D:\Gemini\voice-hub path (even if invoked via C: junction)
REAL_PLUGIN_DIR = os.path.realpath(PLUGIN_DIR)
CACHE_DIR = os.path.join(REAL_PLUGIN_DIR, ".cache")
TMP_DIR = os.path.join(CACHE_DIR, "tmp")
MODELS_DIR = os.path.join(REAL_PLUGIN_DIR, "models")
HF_HOME = os.path.join(MODELS_DIR, "hf")
HF_HUB_CACHE = os.path.join(HF_HOME, "hub")
TORCH_HOME = os.path.join(MODELS_DIR, "torch")
VENV_DIR = os.path.join(REAL_PLUGIN_DIR, ".venv")
VENV_PYTHON = os.path.join(VENV_DIR, "Scripts", "python.exe")
VENV_PYTHONW = os.path.join(VENV_DIR, "Scripts", "pythonw.exe")


def enforce_d_drive_paths():
    """Force all model caches and temp directories onto D:\\Gemini\\voice-hub so C: is never touched."""
    for d in (CACHE_DIR, TMP_DIR, MODELS_DIR, HF_HOME, HF_HUB_CACHE, TORCH_HOME):
        os.makedirs(d, exist_ok=True)
    os.environ["TMP"] = TMP_DIR
    os.environ["TEMP"] = TMP_DIR
    os.environ["HF_HOME"] = HF_HOME
    os.environ["HUGGINGFACE_HUB_CACHE"] = HF_HUB_CACHE
    os.environ["TORCH_HOME"] = TORCH_HOME
    os.environ["XDG_CACHE_HOME"] = CACHE_DIR
    # Disable HF symlink warnings on Windows
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
