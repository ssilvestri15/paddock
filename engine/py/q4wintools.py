"""Windows tools for the paddock agent: direct Win32 calls through ctypes (no extra packages).

Each tool is a function returning text; TOOLS holds their schemas, NEEDS_APPROVAL the ones that change
something or read private data (they wait for the user's approval in the GUI).
"""
import ctypes, datetime, os, platform, subprocess, winreg
from ctypes import wintypes as W

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
u32 = ctypes.WinDLL("user32", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)
shell32 = ctypes.WinDLL("shell32", use_last_error=True)

# ---------------------------------------------------------------- structures and prototypes
class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", W.DWORD), ("dwMemoryLoad", W.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte), ("BatteryLifePercent", ctypes.c_ubyte),
                ("SystemStatusFlag", ctypes.c_ubyte), ("BatteryLifeTime", W.DWORD), ("BatteryFullLifeTime", W.DWORD)]


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", W.DWORD), ("cntUsage", W.DWORD), ("th32ProcessID", W.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", W.DWORD), ("cntThreads", W.DWORD),
                ("th32ParentProcessID", W.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", W.DWORD),
                ("szExeFile", ctypes.c_wchar * 260)]


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", W.DWORD), ("PageFaultCount", W.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(MEMORYSTATUSEX)]
k32.GetSystemPowerStatus.argtypes = [ctypes.POINTER(SYSTEM_POWER_STATUS)]
k32.GetTickCount64.restype = ctypes.c_ulonglong
k32.GetDiskFreeSpaceExW.argtypes = [W.LPCWSTR, ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_ulonglong),
                                    ctypes.POINTER(ctypes.c_ulonglong)]
k32.GetLogicalDriveStringsW.argtypes = [W.DWORD, W.LPWSTR]
k32.GetDriveTypeW.argtypes = [W.LPCWSTR]
k32.CreateToolhelp32Snapshot.restype = W.HANDLE
k32.CreateToolhelp32Snapshot.argtypes = [W.DWORD, W.DWORD]
k32.Process32FirstW.argtypes = [W.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
k32.Process32NextW.argtypes = [W.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
k32.OpenProcess.restype = W.HANDLE
k32.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
k32.TerminateProcess.argtypes = [W.HANDLE, W.UINT]
k32.CloseHandle.argtypes = [W.HANDLE]
k32.QueryFullProcessImageNameW.argtypes = [W.HANDLE, W.DWORD, W.LPWSTR, ctypes.POINTER(W.DWORD)]
k32.GlobalAlloc.restype = W.HGLOBAL
k32.GlobalAlloc.argtypes = [W.UINT, ctypes.c_size_t]
k32.GlobalLock.restype = ctypes.c_void_p
k32.GlobalLock.argtypes = [W.HGLOBAL]
k32.GlobalUnlock.argtypes = [W.HGLOBAL]
psapi.GetProcessMemoryInfo.argtypes = [W.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), W.DWORD]
WNDENUMPROC = ctypes.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
u32.EnumWindows.argtypes = [WNDENUMPROC, W.LPARAM]
u32.GetWindowTextLengthW.argtypes = [W.HWND]
u32.GetWindowTextW.argtypes = [W.HWND, W.LPWSTR, ctypes.c_int]
u32.GetClassNameW.argtypes = [W.HWND, W.LPWSTR, ctypes.c_int]
u32.IsWindowVisible.argtypes = [W.HWND]
u32.IsIconic.argtypes = [W.HWND]
u32.IsWindow.argtypes = [W.HWND]
u32.GetWindowThreadProcessId.argtypes = [W.HWND, ctypes.POINTER(W.DWORD)]
u32.GetForegroundWindow.restype = W.HWND
u32.SetForegroundWindow.argtypes = [W.HWND]
u32.ShowWindow.argtypes = [W.HWND, ctypes.c_int]
u32.PostMessageW.argtypes = [W.HWND, W.UINT, W.WPARAM, W.LPARAM]
u32.GetWindowRect.argtypes = [W.HWND, ctypes.POINTER(W.RECT)]
u32.OpenClipboard.argtypes = [W.HWND]
u32.GetClipboardData.restype = W.HANDLE
u32.GetClipboardData.argtypes = [W.UINT]
u32.SetClipboardData.restype = W.HANDLE
u32.SetClipboardData.argtypes = [W.UINT, W.HANDLE]
u32.GetSystemMetrics.argtypes = [ctypes.c_int]
u32.MessageBeep.argtypes = [W.UINT]
shell32.ShellExecuteW.restype = ctypes.c_void_p
shell32.ShellExecuteW.argtypes = [W.HWND, W.LPCWSTR, W.LPCWSTR, W.LPCWSTR, W.LPCWSTR, ctypes.c_int]

PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_TERMINATE, PROCESS_VM_READ = 0x1000, 0x0001, 0x0010
CF_UNICODETEXT, GMEM_MOVEABLE, WM_CLOSE = 13, 0x0002, 0x0010


def _gb(n):
    return "%.1f GB" % (n / 1e9)


def _err(what):
    return "%s failed (Win32 error %d)" % (what, ctypes.get_last_error())


# ---------------------------------------------------------------- system
def system_info():
    m = MEMORYSTATUSEX(); m.dwLength = ctypes.sizeof(m); k32.GlobalMemoryStatusEx(ctypes.byref(m))
    up = k32.GetTickCount64() // 1000
    out = ["computer: %s, user: %s" % (platform.node(), os.environ.get("USERNAME", "?")),
           "windows: %s (%s)" % (platform.version(), platform.release()),
           "cpu: %s, %d logical processors" % (platform.processor(), os.cpu_count() or 0),
           "ram: %s total, %s free (%d%% in use)" % (_gb(m.ullTotalPhys), _gb(m.ullAvailPhys), m.dwMemoryLoad),
           "uptime: %dd %dh %dm" % (up // 86400, up % 86400 // 3600, up % 3600 // 60),
           "screen: %dx%d" % (u32.GetSystemMetrics(0), u32.GetSystemMetrics(1))]
    p = SYSTEM_POWER_STATUS()
    if k32.GetSystemPowerStatus(ctypes.byref(p)):
        ac = {0: "battery", 1: "AC power"}.get(p.ACLineStatus, "unknown")
        bat = "%d%%" % p.BatteryLifePercent if p.BatteryLifePercent != 255 else "no battery"
        out.append("power: %s, battery %s" % (ac, bat))
    buf = ctypes.create_unicode_buffer(512)
    k32.GetLogicalDriveStringsW(511, buf)
    for d in buf[:].split("\0"):
        if not d or k32.GetDriveTypeW(d) not in (2, 3):     # removable, fixed
            continue
        free, tot, tfree = ctypes.c_ulonglong(), ctypes.c_ulonglong(), ctypes.c_ulonglong()
        if k32.GetDiskFreeSpaceExW(d, ctypes.byref(free), ctypes.byref(tot), ctypes.byref(tfree)):
            out.append("disk %s %s free of %s" % (d, _gb(free.value), _gb(tot.value)))
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            for l in r.stdout.strip().splitlines():
                out.append("gpu: " + l.strip())
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "\n".join(out)


def _proc_info(pid):
    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not h:
        h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return None, 0
    try:
        pm = PROCESS_MEMORY_COUNTERS(); pm.cb = ctypes.sizeof(pm)
        mem = pm.WorkingSetSize if psapi.GetProcessMemoryInfo(h, ctypes.byref(pm), pm.cb) else 0
        n = W.DWORD(1024); buf = ctypes.create_unicode_buffer(1024)
        path = buf.value if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)) else None
        return path, mem
    finally:
        k32.CloseHandle(h)


def processes(filter="", sort="memory", limit=40):
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    if snap in (None, ctypes.c_void_p(-1).value):
        return _err("CreateToolhelp32Snapshot")
    rows = []
    try:
        e = PROCESSENTRY32W(); e.dwSize = ctypes.sizeof(e)
        ok = k32.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            name = e.szExeFile
            if not filter or filter.lower() in name.lower():
                path, mem = _proc_info(e.th32ProcessID)
                rows.append((e.th32ProcessID, e.th32ParentProcessID, name, mem, e.cntThreads, path or ""))
            ok = k32.Process32NextW(snap, ctypes.byref(e))
    finally:
        k32.CloseHandle(snap)
    rows.sort(key=(lambda r: -r[3]) if sort == "memory" else (lambda r: r[2].lower()))
    limit = max(1, min(int(limit), 500))
    out = ["%d processes%s; showing %d (pid, parent, name, working set, threads, path)" %
           (len(rows), " matching '%s'" % filter if filter else "", min(limit, len(rows)))]
    for pid, ppid, name, mem, th, path in rows[:limit]:
        out.append("%6d %6d  %-28s %8.1f MB %4d  %s" % (pid, ppid, name, mem / 1e6, th, path))
    return "\n".join(out)


def process_kill(pid):
    pid = int(pid)
    if pid in (0, 4) or pid == os.getpid():
        return "refusing to terminate pid %d" % pid
    h = k32.OpenProcess(PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return _err("OpenProcess(%d)" % pid)
    try:
        path, _ = _proc_info(pid)
        if not k32.TerminateProcess(h, 1):
            return _err("TerminateProcess")
        return "terminated pid %d (%s)" % (pid, path or "?")
    finally:
        k32.CloseHandle(h)


# ---------------------------------------------------------------- windows
def _title(hwnd):
    n = u32.GetWindowTextLengthW(hwnd)
    b = ctypes.create_unicode_buffer(n + 1)
    u32.GetWindowTextW(hwnd, b, n + 1)
    return b.value


def windows_list(filter=""):
    out, fg = [], u32.GetForegroundWindow()

    def cb(hwnd, _):
        if u32.IsWindowVisible(hwnd):
            t = _title(hwnd)
            if t and (not filter or filter.lower() in t.lower()):
                pid = W.DWORD(); u32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                cls = ctypes.create_unicode_buffer(256); u32.GetClassNameW(hwnd, cls, 256)
                r = W.RECT(); u32.GetWindowRect(hwnd, ctypes.byref(r))
                state = "minimized" if u32.IsIconic(hwnd) else ("foreground" if hwnd == fg else "")
                out.append("hwnd=%d pid=%d %s [%s] %dx%d %s" % (hwnd, pid.value, t[:90], cls.value,
                                                                r.right - r.left, r.bottom - r.top, state))
        return True
    u32.EnumWindows(WNDENUMPROC(cb), 0)
    return ("%d visible windows\n" % len(out)) + "\n".join(out)


def window_action(hwnd, action):
    hwnd = int(hwnd)
    if not u32.IsWindow(hwnd):
        return "no window with hwnd=%d" % hwnd
    t = _title(hwnd)
    if action == "focus":
        u32.ShowWindow(hwnd, 9)
        ok = u32.SetForegroundWindow(hwnd)
    elif action in ("minimize", "maximize", "restore"):
        ok = u32.ShowWindow(hwnd, {"minimize": 6, "maximize": 3, "restore": 9}[action]) or True
    elif action == "close":
        ok = u32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
    else:
        return "unknown action %s (use focus, minimize, maximize, restore, close)" % action
    return ("%s: '%s'" % (action, t)) if ok else _err(action)


# ---------------------------------------------------------------- clipboard
def clipboard_read():
    if not u32.OpenClipboard(None):
        return _err("OpenClipboard")
    try:
        h = u32.GetClipboardData(CF_UNICODETEXT)
        if not h:
            return "(the clipboard holds no text)"
        p = k32.GlobalLock(h)
        try:
            return ctypes.wstring_at(p)
        finally:
            k32.GlobalUnlock(h)
    finally:
        u32.CloseClipboard()


def clipboard_write(text):
    data = ctypes.create_unicode_buffer(text)
    size = ctypes.sizeof(data)
    if not u32.OpenClipboard(None):
        return _err("OpenClipboard")
    try:
        u32.EmptyClipboard()
        h = k32.GlobalAlloc(GMEM_MOVEABLE, size)
        p = k32.GlobalLock(h)
        ctypes.memmove(p, data, size)
        k32.GlobalUnlock(h)
        if not u32.SetClipboardData(CF_UNICODETEXT, h):
            return _err("SetClipboardData")
        return "copied %d characters to the clipboard" % len(text)
    finally:
        u32.CloseClipboard()


# ---------------------------------------------------------------- registry, shell, events, notifications
_HIVES = {"HKLM": winreg.HKEY_LOCAL_MACHINE, "HKEY_LOCAL_MACHINE": winreg.HKEY_LOCAL_MACHINE,
          "HKCU": winreg.HKEY_CURRENT_USER, "HKEY_CURRENT_USER": winreg.HKEY_CURRENT_USER,
          "HKCR": winreg.HKEY_CLASSES_ROOT, "HKU": winreg.HKEY_USERS}


def registry_read(key, value=None):
    key = key.replace("/", "\\")
    hive, _, sub = key.partition("\\")
    if hive.upper() not in _HIVES:
        return "key must start with HKLM, HKCU, HKCR or HKU"
    with winreg.OpenKey(_HIVES[hive.upper()], sub, 0, winreg.KEY_READ) as k:
        if value is not None:
            v, t = winreg.QueryValueEx(k, value)
            return "%s\\%s = %r (type %d)" % (key, value, v, t)
        out, i = [], 0
        while i < 200:
            try:
                out.append("[key] " + winreg.EnumKey(k, i)); i += 1
            except OSError:
                break
        j = 0
        while j < 200:
            try:
                n, v, t = winreg.EnumValue(k, j); j += 1
                out.append("%s = %r" % (n or "(default)", v if not isinstance(v, bytes) else v[:32]))
            except OSError:
                break
        return key + "\n" + ("\n".join(out) if out else "(empty)")


def open_item(target, verb="open"):
    if verb not in ("open", "explore", "edit", "print"):
        return "verb must be open, explore, edit or print"
    r = shell32.ShellExecuteW(None, verb, target, None, None, 1)
    return ("%s: %s" % (verb, target)) if (r or 0) > 32 else "ShellExecute failed (code %s)" % r


def event_log(log="System", level="error", hours=24, limit=20):
    lv = {"critical": 1, "error": 2, "warning": 3, "info": 4}.get(level, 2)
    ms = int(max(1, min(int(hours), 24 * 30)) * 3600 * 1000)
    q = "*[System[(Level<=%d) and TimeCreated[timediff(@SystemTime) <= %d]]]" % (lv, ms)
    r = subprocess.run(["wevtutil", "qe", log, "/q:" + q, "/c:%d" % max(1, min(int(limit), 100)), "/rd:true", "/f:text"],
                       capture_output=True, timeout=60)
    out = r.stdout.decode("utf-8", "replace") or r.stderr.decode("utf-8", "replace")
    return out.strip() or "no events of level <= %s in the last %s hours in %s" % (level, hours, log)


def notify(title, message):
    ps = ("Add-Type -AssemblyName System.Windows.Forms; $n = New-Object System.Windows.Forms.NotifyIcon; "
          "$n.Icon = [System.Drawing.SystemIcons]::Information; $n.Visible = $true; "
          "$n.ShowBalloonTip(8000, $env:PADDOCK_T, $env:PADDOCK_M, 'Info'); Start-Sleep 9; $n.Dispose()")
    env = dict(os.environ, PADDOCK_T=str(title)[:60], PADDOCK_M=str(message)[:250])
    subprocess.Popen(["powershell.exe", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps], env=env,
                     creationflags=0x08000000)
    return "notification shown: %s" % title


def now():
    return datetime.datetime.now().astimezone().strftime("%A %d %B %Y, %H:%M:%S %Z")


def _s(props, req=()):
    return {"type": "object", "properties": props, "required": list(req)}


S, I = {"type": "string"}, {"type": "integer"}
TOOLS = [
    {"name": "system_info", "description": "Windows, CPU, RAM, disks, GPU, battery and uptime of this PC.", "parameters": _s({})},
    {"name": "processes", "description": "List running processes with memory use (Toolhelp32).",
     "parameters": _s({"filter": S, "sort": {"type": "string", "enum": ["memory", "name"]}, "limit": I})},
    {"name": "process_kill", "description": "Terminate a process by pid.", "parameters": _s({"pid": I}, ["pid"])},
    {"name": "windows_list", "description": "List visible top-level windows (hwnd, pid, title, class, size).",
     "parameters": _s({"filter": S})},
    {"name": "window_action", "description": "Focus, minimize, maximize, restore or close a window by hwnd.",
     "parameters": _s({"hwnd": I, "action": {"type": "string", "enum": ["focus", "minimize", "maximize", "restore", "close"]}},
                      ["hwnd", "action"])},
    {"name": "clipboard_read", "description": "Read the text in the Windows clipboard.", "parameters": _s({})},
    {"name": "clipboard_write", "description": "Put text in the Windows clipboard.", "parameters": _s({"text": S}, ["text"])},
    {"name": "registry_read", "description": "Read a registry key (subkeys and values) or one value, e.g. key=HKCU\\Software\\Microsoft.",
     "parameters": _s({"key": S, "value": S}, ["key"])},
    {"name": "open_item", "description": "Open a file, folder, URL or program with its default handler (ShellExecute).",
     "parameters": _s({"target": S, "verb": {"type": "string", "enum": ["open", "explore", "edit", "print"]}}, ["target"])},
    {"name": "event_log", "description": "Recent Windows event log entries (System, Application, ...) up to a level.",
     "parameters": _s({"log": S, "level": {"type": "string", "enum": ["critical", "error", "warning", "info"]},
                       "hours": I, "limit": I})},
    {"name": "notify", "description": "Show a Windows notification balloon to the user.", "parameters": _s({"title": S, "message": S}, ["title", "message"])},
    {"name": "now", "description": "Current local date and time.", "parameters": _s({})},
]
FUNCS = {"system_info": system_info, "processes": processes, "process_kill": process_kill, "windows_list": windows_list,
         "window_action": window_action, "clipboard_read": clipboard_read, "clipboard_write": clipboard_write,
         "registry_read": registry_read, "open_item": open_item, "event_log": event_log, "notify": notify, "now": now}
NEEDS_APPROVAL = {"process_kill", "window_action", "clipboard_read", "clipboard_write", "open_item"}
