"""Bring a window the studio opens to the front (Windows only; a no-op elsewhere).

TL;DR
-----
The studio server is a background process. Windows keeps windows such a process opens (File Explorer,
the folder dialog) behind the browser the person is using, so they appear minimized or hidden.
``reveal_in_front`` opens a folder in File Explorer and raises its window; ``raise_own_dialog`` raises
the folder dialog of the calling process. Standard library only: the folder-dialog script imports this
file without importing the rest of the studio.
"""

import os
import sys
import threading
import time
from pathlib import Path

_WIN = sys.platform.startswith("win")
if _WIN:
    import ctypes
    from ctypes import wintypes

    _u32 = ctypes.WinDLL("user32", use_last_error=True)
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ENUM = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    _u32.EnumWindows.argtypes = [_ENUM, wintypes.LPARAM]
    _u32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _u32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _u32.IsWindowVisible.argtypes = [wintypes.HWND]
    _u32.IsIconic.argtypes = [wintypes.HWND]
    _u32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    _u32.GetWindowThreadProcessId.restype = wintypes.DWORD
    _u32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    _u32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT]
    _u32.BringWindowToTop.argtypes = [wintypes.HWND]
    _u32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _u32.GetForegroundWindow.restype = wintypes.HWND

_SW_RESTORE = 9
_SWP_FLAGS = 0x0001 | 0x0002 | 0x0040          # SWP_NOSIZE | SWP_NOMOVE | SWP_SHOWWINDOW
_TOPMOST, _NOTOPMOST = -1, -2


def _windows(cls):
    """Visible top-level windows of a window class, as (hwnd, title, process id)."""
    found = []

    def visit(hwnd, _):
        if _u32.IsWindowVisible(hwnd):
            name = ctypes.create_unicode_buffer(256)
            _u32.GetClassNameW(hwnd, name, 256)
            if name.value == cls:
                title = ctypes.create_unicode_buffer(1024)
                _u32.GetWindowTextW(hwnd, title, 1024)
                pid = wintypes.DWORD()
                _u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                found.append((hwnd, title.value, pid.value))
        return True

    _u32.EnumWindows(_ENUM(visit), 0)
    return found


def raise_window(hwnd):
    """Restore, raise and focus a window. Attaching to the input of the foreground (browser) thread lets a
    background process hand the focus over; the brief topmost toggle raises the window even where it does not."""
    if not _WIN or not hwnd:
        return
    if _u32.IsIconic(hwnd):
        _u32.ShowWindow(hwnd, _SW_RESTORE)
    fg_tid = _u32.GetWindowThreadProcessId(_u32.GetForegroundWindow(), None)
    me = _k32.GetCurrentThreadId()
    attached = bool(fg_tid) and fg_tid != me and bool(_u32.AttachThreadInput(me, fg_tid, True))
    try:
        _u32.SetWindowPos(hwnd, _TOPMOST, 0, 0, 0, 0, _SWP_FLAGS)
        _u32.SetWindowPos(hwnd, _NOTOPMOST, 0, 0, 0, 0, _SWP_FLAGS)
        _u32.BringWindowToTop(hwnd)
        _u32.SetForegroundWindow(hwnd)
    finally:
        if attached:
            _u32.AttachThreadInput(me, fg_tid, False)


def _raise_explorer(folder, before, timeout):
    """Wait for File Explorer's window on ``folder`` and raise it: a new window if one opens, else the one whose
    title names the folder (Explorer reuses a window already showing it)."""
    name, full = Path(folder).name.lower(), str(folder).lower()
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        wins = _windows("CabinetWClass")
        new = [h for h, _, _ in wins if h not in before]
        named = [h for h, t, _ in wins if t.lower().startswith((full, name))]
        reused = time.monotonic() - start > 1.0    # no new window after a second: Explorer reused one
        hit = new[:1] or (named[:1] if reused else [])
        if hit:
            raise_window(hit[0])
            return
        time.sleep(0.1)


def reveal_in_front(folder, timeout=6.0):
    """Open ``folder`` in File Explorer and bring its window to the front (raised in a background thread, so the
    caller does not wait for Explorer)."""
    folder = str(Path(folder).resolve())
    before = {h for h, _, _ in _windows("CabinetWClass")}
    os.startfile(folder)                         # noqa: S606 - a local folder of this workspace
    threading.Thread(target=_raise_explorer, args=(folder, before, timeout), daemon=True).start()


def raise_own_dialog(timeout=10.0):
    """Raise the first standard dialog (window class #32770) this process shows within ``timeout`` seconds.
    Run it in a thread before opening the dialog: the dialog's own message loop blocks the caller."""
    if not _WIN:
        return

    def wait():
        end, me = time.monotonic() + timeout, os.getpid()
        while time.monotonic() < end:
            mine = [h for h, _, pid in _windows("#32770") if pid == me]
            if mine:
                time.sleep(0.15)                 # let the dialog finish its first layout
                raise_window(mine[0])
                return
            time.sleep(0.05)

    threading.Thread(target=wait, daemon=True).start()
