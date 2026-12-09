/* paddock.exe: starts the inference engine and the GUI server (q4server.py), shows a small loading window
 * while the model loads, then opens the GUI in its own app window (Microsoft Edge in --app mode, no browser
 * bars). Closing that window stops the engine: the server runs in a job object that is killed with this
 * process, together with whatever it started (MCP servers, the agent's commands).
 *
 * Settings live in paddock.ini next to the exe (written on the first run):
 *   [paddock]
 *   model=      first file of the GGUF (asked with a file dialog when missing)
 *   python=     python.exe (default: the first one on PATH)
 *   port=8080
 *   workspace=  default folder of the agent (default: %USERPROFILE%\paddock)
 *   args=       extra server options, e.g. --ctx 16384 --uncensored D:\overlay.gguf
 *   browser=    a Chromium browser to use instead of Edge (empty: Edge, else the default browser)
 */
#define WIN32_LEAN_AND_MEAN
#ifndef UNICODE
#define UNICODE
#endif
#define _UNICODE
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <commdlg.h>
#include <shellapi.h>
#include <stdio.h>
#include <wchar.h>

#pragma comment(lib, "ws2_32.lib")
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "comdlg32.lib")
#pragma comment(lib, "advapi32.lib")

#define APP L"paddock"
#define WM_READY  (WM_APP + 1)
#define WM_FAILED (WM_APP + 2)
#define WM_UIEXIT (WM_APP + 3)
#define S(v) ((int)((v) * g_sc + 0.5))
#define WIN_W S(480)
#define WIN_H S(230)

static double g_sc = 1.0;      /* system DPI / 96 */
static wchar_t g_dir[MAX_PATH], g_ini[MAX_PATH], g_log[MAX_PATH], g_url[64];
static int g_port = 8080;
static HANDLE g_job, g_server, g_ui;
static HWND g_wnd;
static DWORD g_t0;
static int g_phase;            /* 0 loading, 1 waiting for the browser window (fallback: default browser) */
static int g_frame;
static HFONT g_ftitle, g_ftext, g_fsmall;
static HICON g_icon;
static DWORD g_uit;            /* when the app window was launched */

/* ---------- small helpers ---------- */
static int exists(const wchar_t *p) { DWORD a = GetFileAttributesW(p); return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY); }
static int isdir(const wchar_t *p) { DWORD a = GetFileAttributesW(p); return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY); }

static void ini_get(const wchar_t *key, const wchar_t *def, wchar_t *out, DWORD n) {
    wchar_t raw[2048];
    GetPrivateProfileStringW(APP, key, def, raw, 2048, g_ini);
    ExpandEnvironmentStringsW(raw, out, n);
}

static void fail(const wchar_t *msg) {
    MessageBoxW(g_wnd, msg, L"paddock", MB_ICONERROR | MB_OK);
    ExitProcess(1);
}

/* Last bytes of the server log, for an error message. */
static void log_tail(wchar_t *out, int n) {
    out[0] = 0;
    FILE *f = _wfopen(g_log, L"rb");
    if (!f) return;
    char buf[1600];
    fseek(f, 0, SEEK_END);
    long sz = ftell(f), from = sz > (long)sizeof buf - 1 ? sz - (long)sizeof buf + 1 : 0;
    fseek(f, from, SEEK_SET);
    size_t r = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[r] = 0;
    MultiByteToWideChar(CP_UTF8, 0, buf, -1, out, n);
}

/* GET /health on the server's port: 1 when it answers 200. */
static int health(void) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return 0;
    DWORD to = 1500;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&to, sizeof to);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&to, sizeof to);
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET;
    a.sin_port = htons((u_short)g_port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int ok = 0;
    if (connect(s, (struct sockaddr *)&a, sizeof a) == 0) {
        const char *req = "GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n";
        if (send(s, req, (int)strlen(req), 0) > 0) {
            char buf[64] = {0};
            int r = recv(s, buf, sizeof buf - 1, 0);
            ok = r > 12 && strncmp(buf, "HTTP/1.", 7) == 0 && strncmp(buf + 9, "200", 3) == 0;
        }
    }
    closesocket(s);
    return ok;
}

/* ---------- settings ---------- */
static void first_run_ini(void) {
    if (exists(g_ini)) return;
    FILE *f = _wfopen(g_ini, L"w, ccs=UTF-16LE");
    if (!f) return;
    fwprintf(f, L"; paddock.exe settings. Delete this file to start over.\n"
                L"[paddock]\n"
                L"; first file of the model GGUF (asked on the first run)\n"
                L"model=\n"
                L"; python.exe with tokenizers and jinja2 (empty: the first one on PATH)\n"
                L"python=\n"
                L"port=8080\n"
                L"; default folder of the agent's tools\n"
                L"workspace=%%USERPROFILE%%\\paddock\n"
                L"; extra server options, e.g. --ctx 16384 --mtp --uncensored D:\\models\\overlay.gguf\n"
                L"args=\n"
                L"; a Chromium browser for the app window (empty: Microsoft Edge)\n"
                L"browser=\n");
    fclose(f);
}

static void pick_model(wchar_t *model, DWORD n) {
    wchar_t file[MAX_PATH] = L"";
    OPENFILENAMEW o = {sizeof o};
    o.lpstrTitle = L"paddock: scegli il modello (il primo file del GGUF, ...-00001-of-0000N.gguf)";
    o.lpstrFilter = L"Modello GGUF\0*.gguf\0Tutti i file\0*.*\0";
    o.lpstrFile = file;
    o.nMaxFile = MAX_PATH;
    o.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameW(&o)) ExitProcess(0);
    wcsncpy(model, file, n);
    WritePrivateProfileStringW(APP, L"model", model, g_ini);
}

static void find_python(wchar_t *out, DWORD n) {
    ini_get(L"python", L"", out, n);
    if (out[0] && exists(out)) return;
    /* the first python.exe on PATH that is not the Microsoft Store alias */
    wchar_t path[8192];
    if (!GetEnvironmentVariableW(L"PATH", path, 8192)) path[0] = 0;
    for (wchar_t *ctx = NULL, *d = wcstok(path, L";", &ctx); d; d = wcstok(NULL, L";", &ctx)) {
        if (wcsstr(d, L"WindowsApps")) continue;
        size_t dl = wcslen(d);
        _snwprintf(out, n, dl && d[dl - 1] == L'\\' ? L"%spython.exe" : L"%s\\python.exe", d);
        if (exists(out)) return;
    }
    fail(L"Non trovo python.exe. Installa Python 3 (con i pacchetti tokenizers e jinja2) "
         L"o scrivi il suo percorso alla voce python= di paddock.ini.");
}

static int find_server(wchar_t *out, DWORD n) {
    const wchar_t *rel[] = {L"..\\py\\q4server.py", L"engine\\py\\q4server.py", L"py\\q4server.py"};
    for (int i = 0; i < 3; i++) {
        wchar_t p[MAX_PATH];
        _snwprintf(p, MAX_PATH, L"%s\\%s", g_dir, rel[i]);
        if (GetFullPathNameW(p, n, out, NULL) && exists(out)) return 1;
    }
    return 0;
}

/* ---------- processes ---------- */
static void start_server(void) {
    wchar_t py[MAX_PATH], script[MAX_PATH], model[MAX_PATH], ws[MAX_PATH], args[2048], cwd[MAX_PATH];
    find_python(py, MAX_PATH);
    if (!find_server(script, MAX_PATH))
        fail(L"Non trovo engine\\py\\q4server.py: tieni paddock.exe in engine\\bin, nella cartella del repository.");
    ini_get(L"model", L"", model, MAX_PATH);
    if (!model[0] || !exists(model)) pick_model(model, MAX_PATH);
    ini_get(L"workspace", L"%USERPROFILE%\\paddock", ws, MAX_PATH);
    CreateDirectoryW(ws, NULL);
    ini_get(L"args", L"", args, 2048);

    /* the server's folder (engine\py\..) is its working folder: it finds bin\q4e.dll and work\ from there */
    wcsncpy(cwd, script, MAX_PATH);
    for (int k = 0; k < 2; k++) { wchar_t *s = wcsrchr(cwd, L'\\'); if (s) *s = 0; }

    static wchar_t cmd[8192];
    _snwprintf(cmd, 8192, L"\"%s\" -u \"%s\" -m \"%s\" --port %d --workspace \"%s\" %s",
               py, script, model, g_port, ws, args);

    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    HANDLE log = CreateFileW(g_log, GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
    STARTUPINFOW si = {sizeof si};
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul;
    si.hStdOutput = si.hStdError = log;
    PROCESS_INFORMATION pi;
    SetEnvironmentVariableW(L"PYTHONIOENCODING", L"utf-8");
    if (!CreateProcessW(py, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED, NULL, cwd, &si, &pi)) {
        wchar_t m[1024];
        _snwprintf(m, 1024, L"Non riesco ad avviare il server:\n%s\n\nErrore %lu", cmd, GetLastError());
        fail(m);
    }
    /* the job takes the server and everything it starts down with this process */
    g_job = CreateJobObjectW(NULL, NULL);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li = {0};
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(g_job, JobObjectExtendedLimitInformation, &li, sizeof li);
    AssignProcessToJobObject(g_job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    CloseHandle(log);
    CloseHandle(nul);
    g_server = pi.hProcess;
}

static int find_browser(wchar_t *out, DWORD n) {
    ini_get(L"browser", L"", out, n);
    if (out[0] && exists(out)) return 1;
    DWORD sz = n * sizeof(wchar_t);
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\msedge.exe",
                     NULL, RRF_RT_REG_SZ, NULL, out, &sz) == ERROR_SUCCESS && exists(out)) return 1;
    const wchar_t *env[] = {L"ProgramFiles(x86)", L"ProgramFiles", L"LOCALAPPDATA"};
    for (int i = 0; i < 3; i++) {
        wchar_t base[MAX_PATH];
        if (!GetEnvironmentVariableW(env[i], base, MAX_PATH)) continue;
        _snwprintf(out, n, L"%s\\Microsoft\\Edge\\Application\\msedge.exe", base);
        if (exists(out)) return 1;
    }
    return 0;
}

static DWORD WINAPI wait_ui(LPVOID p) {
    WaitForSingleObject((HANDLE)p, INFINITE);
    PostMessageW(g_wnd, WM_UIEXIT, 0, 0);
    return 0;
}

/* Opens the GUI in its own app window. Returns 1 when that window is ours to wait for. */
static int open_ui(void) {
    wchar_t br[MAX_PATH], prof[MAX_PATH], la[MAX_PATH];
    if (find_browser(br, MAX_PATH)) {
        GetEnvironmentVariableW(L"LOCALAPPDATA", la, MAX_PATH);
        _snwprintf(prof, MAX_PATH, L"%s\\paddock\\window", la);
        static wchar_t cmd[2048];
        _snwprintf(cmd, 2048, L"\"%s\" --app=%s --user-data-dir=\"%s\" --no-first-run --no-default-browser-check "
                              L"--window-size=1320,880 --disable-features=msEdgeSidebarV2,EdgeCollections", br, g_url, prof);
        STARTUPINFOW si = {sizeof si};
        PROCESS_INFORMATION pi;
        if (CreateProcessW(br, cmd, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) {
            CloseHandle(pi.hThread);
            g_ui = pi.hProcess;
            g_uit = GetTickCount();
            return 1;
        }
    }
    ShellExecuteW(NULL, L"open", g_url, NULL, NULL, SW_SHOWNORMAL);
    return 0;
}

static DWORD WINAPI watch_server(LPVOID p) {
    (void)p;
    for (;;) {
        if (g_server && WaitForSingleObject(g_server, 0) == WAIT_OBJECT_0) { PostMessageW(g_wnd, WM_FAILED, 0, 0); return 0; }
        if (health()) { PostMessageW(g_wnd, WM_READY, 0, 0); return 0; }
        Sleep(700);
    }
}

/* ---------- the loading window ---------- */
#define C_BG     RGB(14, 14, 16)
#define C_TEXT   RGB(240, 240, 240)
#define C_MUTED  RGB(150, 150, 156)
#define C_LINE   RGB(44, 44, 48)
#define C_ACCENT RGB(225, 6, 0)

static RECT close_rect(void) { RECT r = {WIN_W - S(40), S(10), WIN_W - S(12), S(38)}; return r; }

static void paint(HWND h) {
    PAINTSTRUCT ps;
    HDC wdc = BeginPaint(h, &ps);
    HDC dc = CreateCompatibleDC(wdc);
    HBITMAP bm = CreateCompatibleBitmap(wdc, WIN_W, WIN_H);
    HGDIOBJ obm = SelectObject(dc, bm);
    RECT all = {0, 0, WIN_W, WIN_H};
    HBRUSH bg = CreateSolidBrush(C_BG);
    FillRect(dc, &all, bg);
    DeleteObject(bg);
    SetBkMode(dc, TRANSPARENT);

    if (g_icon) DrawIconEx(dc, S(30), S(31), g_icon, S(48), S(48), 0, NULL, DI_NORMAL);

    SelectObject(dc, g_ftitle);
    SetTextColor(dc, C_TEXT);
    RECT rt = {S(90), S(30), WIN_W - S(50), S(80)};
    DrawTextW(dc, L"paddock", -1, &rt, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    /* close button */
    RECT cr = close_rect();
    SelectObject(dc, g_ftext);
    SetTextColor(dc, C_MUTED);
    DrawTextW(dc, L"\u2715", -1, &cr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

    wchar_t line1[160], line2[200];
    DWORD s = (GetTickCount() - g_t0) / 1000;
    if (g_phase == 0) {
        _snwprintf(line1, 160, L"Avvio del motore di inferenza\u2026   %lu s", s);
        wcscpy(line2, L"Carica gli esperti in RAM e riempie la cache in VRAM: di solito 40-70 secondi.");
    } else {
        wcscpy(line1, L"paddock \u00e8 aperto nel browser.");
        wcscpy(line2, L"Il motore resta acceso finch\u00e9 questa finestra \u00e8 aperta: chiudila per fermarlo.");
    }
    SelectObject(dc, g_ftext);
    SetTextColor(dc, C_TEXT);
    RECT r1 = {S(32), S(100), WIN_W - S(32), S(126)};
    DrawTextW(dc, line1, -1, &r1, DT_LEFT | DT_SINGLELINE | DT_VCENTER);
    SelectObject(dc, g_fsmall);
    SetTextColor(dc, C_MUTED);
    RECT r2 = {S(32), S(128), WIN_W - S(32), S(172)};
    DrawTextW(dc, line2, -1, &r2, DT_LEFT | DT_WORDBREAK);

    if (g_phase == 0) {                                      /* indeterminate progress bar */
        RECT track = {S(32), S(186), WIN_W - S(32), S(190)};
        HBRUSH tb = CreateSolidBrush(C_LINE);
        FillRect(dc, &track, tb); DeleteObject(tb);
        int tw = track.right - track.left, seg = tw / 4;
        int x = track.left + ((g_frame * S(6)) % (tw + seg)) - seg;
        RECT bar = {x < track.left ? track.left : x, track.top, x + seg > track.right ? track.right : x + seg, track.bottom};
        if (bar.right > bar.left) { HBRUSH ab = CreateSolidBrush(C_ACCENT); FillRect(dc, &bar, ab); DeleteObject(ab); }
    }
    BitBlt(wdc, 0, 0, WIN_W, WIN_H, dc, 0, 0, SRCCOPY);
    SelectObject(dc, obm); DeleteObject(bm); DeleteDC(dc);
    EndPaint(h, &ps);
}

static LRESULT CALLBACK wndproc(HWND h, UINT m, WPARAM w, LPARAM l) {
    switch (m) {
    case WM_PAINT: paint(h); return 0;
    case WM_ERASEBKGND: return 1;
    case WM_TIMER: g_frame++; InvalidateRect(h, NULL, FALSE); return 0;
    case WM_NCHITTEST: {
        POINT p = {(short)LOWORD(l), (short)HIWORD(l)};
        ScreenToClient(h, &p);
        RECT cr = close_rect();
        return PtInRect(&cr, p) ? HTCLIENT : HTCAPTION;      /* drag the window anywhere */
    }
    case WM_LBUTTONUP: {
        POINT p = {(short)LOWORD(l), (short)HIWORD(l)};
        RECT cr = close_rect();
        if (PtInRect(&cr, p)) DestroyWindow(h);
        return 0;
    }
    case WM_READY:
        if (open_ui()) {
            ShowWindow(h, SW_HIDE);
            KillTimer(h, 1);
            CloseHandle(CreateThread(NULL, 0, wait_ui, g_ui, 0, NULL));
        } else {
            g_phase = 1;
            KillTimer(h, 1);
            InvalidateRect(h, NULL, FALSE);
        }
        return 0;
    case WM_UIEXIT:
        /* The app window was closed: stop. If the browser quit within seconds, it handed the window over to a
           browser instance that was already open and that we cannot follow: show our window instead, and the
           engine stays on until it is closed. */
        if (GetTickCount() - g_uit < 5000) {
            g_phase = 1;
            ShowWindow(h, SW_SHOW);
            InvalidateRect(h, NULL, FALSE);
        } else {
            DestroyWindow(h);
        }
        return 0;
    case WM_FAILED: {
        static wchar_t tail[1700], msg[2200];
        log_tail(tail, 1700);
        _snwprintf(msg, 2200, L"Il motore si \u00e8 fermato durante l'avvio.\n\nUltime righe di %s:\n\n%s", g_log, tail);
        ShowWindow(h, SW_HIDE);
        MessageBoxW(NULL, msg, L"paddock", MB_ICONERROR | MB_OK);
        DestroyWindow(h);
        return 0;
    }
    case WM_DESTROY: PostQuitMessage(0); return 0;
    }
    return DefWindowProcW(h, m, w, l);
}

static HFONT font(const wchar_t *face, int px, int weight) {
    return CreateFontW(-px, 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                       CLEARTYPE_QUALITY, DEFAULT_PITCH, face);
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE prev, PWSTR cmdline, int show) {
    (void)prev; (void)cmdline; (void)show;
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_SYSTEM_AWARE);
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);

    GetModuleFileNameW(NULL, g_dir, MAX_PATH);
    *wcsrchr(g_dir, L'\\') = 0;
    _snwprintf(g_ini, MAX_PATH, L"%s\\paddock.ini", g_dir);
    first_run_ini();
    wchar_t v[64];
    ini_get(L"port", L"8080", v, 64);
    g_port = _wtoi(v) > 0 ? _wtoi(v) : 8080;
    _snwprintf(g_url, 64, L"http://127.0.0.1:%d/", g_port);
    wchar_t home[MAX_PATH], pd[MAX_PATH];
    GetEnvironmentVariableW(L"USERPROFILE", home, MAX_PATH);
    _snwprintf(pd, MAX_PATH, L"%s\\.paddock", home);
    CreateDirectoryW(pd, NULL);
    _snwprintf(g_log, MAX_PATH, L"%s\\server.log", pd);

    /* a second paddock.exe, or a server started by hand: just open another window on it */
    HANDLE mtx = CreateMutexW(NULL, TRUE, L"Local\\paddock-launcher");
    int first = GetLastError() != ERROR_ALREADY_EXISTS;
    if (health()) { open_ui(); return 0; }
    if (!first) {
        MessageBoxW(NULL, L"paddock si sta gi\u00e0 avviando: la sua finestra si apre appena il motore \u00e8 pronto.",
                    L"paddock", MB_ICONINFORMATION | MB_OK);
        return 0;
    }

    g_t0 = GetTickCount();
    g_sc = GetDpiForSystem() / 96.0;
    g_icon = (HICON)LoadImageW(inst, MAKEINTRESOURCEW(1), IMAGE_ICON, S(48), S(48), 0);
    g_ftitle = font(L"Segoe UI", S(30), FW_BOLD);
    g_ftext = font(L"Segoe UI", S(16), FW_NORMAL);
    g_fsmall = font(L"Segoe UI", S(13), FW_NORMAL);
    WNDCLASSW wc = {0};
    wc.style = CS_DROPSHADOW;
    wc.lpfnWndProc = wndproc;
    wc.hInstance = inst;
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc.lpszClassName = L"paddock-launcher";
    RegisterClassW(&wc);
    RECT wa;
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
    g_wnd = CreateWindowExW(WS_EX_APPWINDOW, wc.lpszClassName, L"paddock", WS_POPUP | WS_SYSMENU | WS_MINIMIZEBOX,
                            wa.left + (wa.right - wa.left - WIN_W) / 2, wa.top + (wa.bottom - wa.top - WIN_H) / 2,
                            WIN_W, WIN_H, NULL, NULL, inst, NULL);
    SendMessageW(g_wnd, WM_SETICON, ICON_BIG, (LPARAM)wc.hIcon);
    SendMessageW(g_wnd, WM_SETICON, ICON_SMALL, (LPARAM)wc.hIcon);
    ShowWindow(g_wnd, SW_SHOW);
    UpdateWindow(g_wnd);

    start_server();
    SetTimer(g_wnd, 1, 33, NULL);
    CloseHandle(CreateThread(NULL, 0, watch_server, NULL, 0, NULL));

    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    /* leaving: closing the job stops the server and its children */
    if (g_job) CloseHandle(g_job);
    if (mtx) CloseHandle(mtx);
    return 0;
}
