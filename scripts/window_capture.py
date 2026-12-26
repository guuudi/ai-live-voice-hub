import ctypes
from ctypes import wintypes
import io
from PIL import Image, ImageGrab

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
dwmapi = getattr(ctypes.windll, "dwmapi", None)

try:
    user32.SetProcessDPIAware()
except Exception:
    pass

SRCCOPY = 0x00CC0020
DIB_RGB_COLORS = 0
BI_RGB = 0
PW_RENDERFULLCONTENT = 0x00000002
DWMWA_CLOAKED = 14

IGNORED_TITLES = {
    "Program Manager",
    "Windows 输入体验",
    "Windows Input Experience",
    "NVIDIA GeForce Overlay",
    "NVIDIA GeForce Overlay DT",
    "MSCTFIME UI",
    "Default IME",
}


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


def _is_cloaked(hwnd: int) -> bool:
    if not dwmapi:
        return False
    cloaked = wintypes.INT(0)
    try:
        res = dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            wintypes.DWORD(DWMWA_CLOAKED),
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        return res == 0 and cloaked.value != 0
    except Exception:
        return False


def list_visible_windows() -> list:
    results = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        if _is_cloaked(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title or title in IGNORED_TITLES:
            return True
        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True
        w = rect.right - rect.left
        h = rect.bottom - rect.top
        if w < 150 or h < 100:
            return True
        results.append({"hwnd": int(hwnd), "title": title, "width": w, "height": h})
        return True

    user32.EnumWindows(WNDENUMPROC(cb), 0)
    return results


def _capture_hwnd_pil(hwnd: int) -> Image.Image:
    if not user32.IsWindow(hwnd):
        raise ValueError("目标窗口已关闭，请刷新窗口列表重新选择。")
    if user32.IsIconic(hwnd):
        raise ValueError("目标窗口当前处于最小化状态，请先还原显示该窗口（可放在后台不用置顶）。")

    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w <= 0 or h <= 0:
        raise ValueError("无法读取窗口尺寸。")

    hwnd_dc = user32.GetWindowDC(hwnd)
    mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
    bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
    old_bmp = gdi32.SelectObject(mem_dc, bmp)
    try:
        # PW_RENDERFULLCONTENT (2) captures GPU/Chrome/Electron/OBS windows even if occluded!
        ok = user32.PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT)
        if not ok:
            gdi32.BitBlt(mem_dc, 0, 0, w, h, hwnd_dc, 0, 0, SRCCOPY)

        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB

        raw = ctypes.create_string_buffer(w * h * 4)
        gdi32.GetDIBits(mem_dc, bmp, 0, h, raw, ctypes.byref(bmi), DIB_RGB_COLORS)
        img = Image.frombuffer("RGB", (w, h), raw, "raw", "BGRX", 0, 1).copy()
    finally:
        gdi32.SelectObject(mem_dc, old_bmp)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, hwnd_dc)

    # Fallback to desktop rect grab if PrintWindow produced a completely black frame
    extrema = img.getextrema()
    if all(lo == 0 and hi == 0 for lo, hi in extrema):
        try:
            img = ImageGrab.grab(bbox=(rect.left, rect.top, rect.right, rect.bottom), all_screens=True).convert("RGB")
        except Exception:
            pass
    return img


def capture_window_jpeg(
    hwnd: int,
    crop_x: float = 0.0,
    crop_y: float = 0.0,
    crop_w: float = 100.0,
    crop_h: float = 100.0,
    max_dim: int = 1080,
    quality: int = 86,
) -> bytes:
    img = _capture_hwnd_pil(hwnd)
    w, h = img.size

    cx = max(0.0, min(95.0, float(crop_x)))
    cy = max(0.0, min(95.0, float(crop_y)))
    cw = max(5.0, min(100.0 - cx, float(crop_w)))
    ch = max(5.0, min(100.0 - cy, float(crop_h)))

    if cx > 0.0 or cy > 0.0 or cw < 100.0 or ch < 100.0:
        left = int(round(w * (cx / 100.0)))
        top = int(round(h * (cy / 100.0)))
        right = max(left + 16, int(round(w * ((cx + cw) / 100.0))))
        bottom = max(top + 16, int(round(h * ((cy + ch) / 100.0))))
        img = img.crop((left, top, min(w, right), min(h, bottom)))

    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
