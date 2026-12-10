/* appwin.cpp: the app window of paddock.exe. A native window (dark title bar, taskbar icon, its own size and
 * position kept in paddock.ini) that hosts the GUI in WebView2, the Edge engine built into Windows 11, so the
 * window opens at once and shows no browser chrome.
 *
 * The server lets in only this window: paddock.exe gives the server a random key, the window opens the GUI at
 * /?k=KEY once, and the server answers with an HttpOnly cookie that every later request carries. A browser
 * pointed at the same address gets a page that says to open paddock.
 *
 * Links to other sites open in the default browser; the microphone is allowed for the GUI only. With a debug
 * port the window speaks the Chrome DevTools Protocol on 127.0.0.1, which tools/appctl.py uses to take
 * screenshots and drive the GUI. */
#define WIN32_LEAN_AND_MEAN
#ifndef UNICODE
#define UNICODE
#endif
#include <windows.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <wrl.h>
#include <string>
#include <stdio.h>
#include "WebView2.h"
#include "WebView2EnvironmentOptions.h"
#include "appwin.h"

#pragma comment(lib, "dwmapi.lib")
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "oleaut32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "version.lib")

using Microsoft::WRL::Callback;
using Microsoft::WRL::ComPtr;
using Microsoft::WRL::Make;

#define BG RGB(12, 12, 13)          /* --bg of the GUI: no white flash while it loads */

static appwin_opts g_o;
static std::wstring g_url, g_token, g_data, g_ini;
static HWND g_w;
static HBRUSH g_bg;
static ComPtr<ICoreWebView2Controller> g_ctl;
static ComPtr<ICoreWebView2> g_wv;
static int g_want, g_loaded, g_maxed;

static bool ours(LPCWSTR uri) { return uri && wcsncmp(uri, g_url.c_str(), g_url.size()) == 0; }

static void open_outside(LPCWSTR uri) {
    if (uri && (!wcsncmp(uri, L"https://", 8) || !wcsncmp(uri, L"http://", 7) || !wcsncmp(uri, L"mailto:", 7)))
        ShellExecuteW(NULL, L"open", uri, NULL, NULL, SW_SHOWNORMAL);
}

static void fit(void) {
    if (!g_ctl) return;
    RECT r;
    GetClientRect(g_w, &r);
    g_ctl->put_Bounds(r);
}

static void save_place(void) {
    WINDOWPLACEMENT wp = {sizeof wp};
    if (!g_w || !IsWindowVisible(g_w) || !GetWindowPlacement(g_w, &wp)) return;
    RECT r = wp.rcNormalPosition;
    wchar_t v[96];
    swprintf(v, 96, L"%d,%d,%d,%d,%d", r.left, r.top, r.right - r.left, r.bottom - r.top, IsZoomed(g_w) ? 1 : 0);
    WritePrivateProfileStringW(L"paddock", L"window", v, g_ini.c_str());
}

/* The size and position of last time, if they still fall on a screen; otherwise centred on the primary one. */
static RECT initial_place(void) {
    wchar_t v[96] = L"";
    GetPrivateProfileStringW(L"paddock", L"window", L"", v, 96, g_ini.c_str());
    int x, y, w, h, m = 0;
    if (swscanf(v, L"%d,%d,%d,%d,%d", &x, &y, &w, &h, &m) >= 4 && w >= 400 && h >= 300) {
        RECT r = {x, y, x + w, y + h};
        if (MonitorFromRect(&r, MONITOR_DEFAULTTONULL)) { g_maxed = m; return r; }
    }
    RECT wa;
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
    double sc = GetDpiForSystem() / 96.0;
    w = (int)(1320 * sc); h = (int)(880 * sc);
    if (w > wa.right - wa.left - 40) w = wa.right - wa.left - 40;
    if (h > wa.bottom - wa.top - 40) h = wa.bottom - wa.top - 40;
    RECT r = {wa.left + (wa.right - wa.left - w) / 2, wa.top + (wa.bottom - wa.top - h) / 2, 0, 0};
    r.right = r.left + w; r.bottom = r.top + h;
    return r;
}

static void fail(const wchar_t *what, HRESULT hr) {
    wchar_t m[512];
    swprintf(m, 512, L"%s (errore 0x%08lX).", what, (unsigned long)hr);
    if (g_o.on_error) g_o.on_error(m);
}

/* Opens the GUI the first time: with the key, which the server turns into a cookie. */
static void load(void) {
    if (!g_wv || g_loaded) return;
    g_loaded = 1;
    std::wstring u = g_url;
    if (!g_token.empty()) u += L"?k=" + g_token;
    g_wv->Navigate(u.c_str());
}

static void setup(ICoreWebView2Controller *c) {
    g_ctl = c;
    g_ctl->get_CoreWebView2(&g_wv);
    ComPtr<ICoreWebView2Controller2> c2;
    if (SUCCEEDED(g_ctl.As(&c2))) {
        COREWEBVIEW2_COLOR bg = {255, 12, 12, 13};
        c2->put_DefaultBackgroundColor(bg);
    }
    ComPtr<ICoreWebView2Settings> s;
    g_wv->get_Settings(&s);
    s->put_AreDevToolsEnabled(g_o.debug_port > 0);
    s->put_IsStatusBarEnabled(FALSE);
    s->put_IsZoomControlEnabled(TRUE);
    s->put_AreDefaultContextMenusEnabled(TRUE);
    ComPtr<ICoreWebView2Settings3> s3;
    if (SUCCEEDED(s.As(&s3))) s3->put_AreBrowserAcceleratorKeysEnabled(g_o.debug_port > 0);   /* no F5, Ctrl+P... */
    ComPtr<ICoreWebView2Settings4> s4;
    if (SUCCEEDED(s.As(&s4))) { s4->put_IsPasswordAutosaveEnabled(FALSE); s4->put_IsGeneralAutofillEnabled(FALSE); }

    EventRegistrationToken t;
    g_wv->add_NewWindowRequested(Callback<ICoreWebView2NewWindowRequestedEventHandler>(
        [](ICoreWebView2 *, ICoreWebView2NewWindowRequestedEventArgs *a) -> HRESULT {
            LPWSTR u = NULL;
            a->get_Uri(&u);
            a->put_Handled(TRUE);              /* never a second window: other sites go to the browser */
            if (!ours(u)) open_outside(u);
            CoTaskMemFree(u);
            return S_OK;
        }).Get(), &t);
    g_wv->add_NavigationStarting(Callback<ICoreWebView2NavigationStartingEventHandler>(
        [](ICoreWebView2 *, ICoreWebView2NavigationStartingEventArgs *a) -> HRESULT {
            LPWSTR u = NULL;
            a->get_Uri(&u);
            if (u && !ours(u) && wcsncmp(u, L"about:", 6) && wcsncmp(u, L"data:", 5)) {
                a->put_Cancel(TRUE);
                open_outside(u);
            }
            CoTaskMemFree(u);
            return S_OK;
        }).Get(), &t);
    g_wv->add_PermissionRequested(Callback<ICoreWebView2PermissionRequestedEventHandler>(
        [](ICoreWebView2 *, ICoreWebView2PermissionRequestedEventArgs *a) -> HRESULT {
            COREWEBVIEW2_PERMISSION_KIND k;
            LPWSTR u = NULL;
            a->get_PermissionKind(&k);
            a->get_Uri(&u);
            if (ours(u) && (k == COREWEBVIEW2_PERMISSION_KIND_MICROPHONE || k == COREWEBVIEW2_PERMISSION_KIND_CLIPBOARD_READ))
                a->put_State(COREWEBVIEW2_PERMISSION_STATE_ALLOW);       /* dictation and paste, without a prompt */
            CoTaskMemFree(u);
            return S_OK;
        }).Get(), &t);
    g_wv->add_WindowCloseRequested(Callback<ICoreWebView2WindowCloseRequestedEventHandler>(
        [](ICoreWebView2 *, IUnknown *) -> HRESULT { PostMessageW(g_w, WM_CLOSE, 0, 0); return S_OK; }).Get(), &t);
    g_wv->add_ProcessFailed(Callback<ICoreWebView2ProcessFailedEventHandler>(
        [](ICoreWebView2 *w, ICoreWebView2ProcessFailedEventArgs *a) -> HRESULT {
            COREWEBVIEW2_PROCESS_FAILED_KIND k;
            a->get_ProcessFailedKind(&k);
            if (k == COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED ||
                k == COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_UNRESPONSIVE)
                w->Reload();                   /* the page crashed or hung: load it again (the cookie stays) */
            return S_OK;
        }).Get(), &t);
    fit();
    g_ctl->put_IsVisible(IsWindowVisible(g_w) ? TRUE : FALSE);
    if (g_want) load();
}

static LRESULT CALLBACK proc(HWND h, UINT m, WPARAM w, LPARAM l) {
    switch (m) {
    case WM_SIZE:
        fit();
        if (g_ctl) g_ctl->put_IsVisible(w != SIZE_MINIMIZED);
        return 0;
    case WM_MOVE: case WM_MOVING:
        if (g_ctl) g_ctl->NotifyParentWindowPositionChanged();
        break;
    case WM_DPICHANGED: {
        RECT *r = (RECT *)l;
        SetWindowPos(h, NULL, r->left, r->top, r->right - r->left, r->bottom - r->top, SWP_NOZORDER | SWP_NOACTIVATE);
        return 0;
    }
    case WM_GETMINMAXINFO: {
        double sc = GetDpiForWindow(h) / 96.0;
        ((MINMAXINFO *)l)->ptMinTrackSize.x = (LONG)(560 * sc);
        ((MINMAXINFO *)l)->ptMinTrackSize.y = (LONG)(420 * sc);
        return 0;
    }
    case WM_SETFOCUS:
        if (g_ctl) g_ctl->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
        return 0;
    case WM_ERASEBKGND: {
        RECT r;
        GetClientRect(h, &r);
        FillRect((HDC)w, &r, g_bg);
        return 1;
    }
    case WM_CLOSE:                             /* closing only hides: the engine stays on in the tray */
        save_place();
        ShowWindow(h, SW_HIDE);
        if (g_ctl) g_ctl->put_IsVisible(FALSE);
        if (g_o.on_hidden) g_o.on_hidden();
        return 0;
    }
    return DefWindowProcW(h, m, w, l);
}

extern "C" int appwin_create(const appwin_opts *o) {
    g_o = *o;
    g_url = o->url;
    g_token = o->token ? o->token : L"";
    g_data = o->data_dir;
    g_ini = o->ini;
    g_bg = CreateSolidBrush(BG);
    HINSTANCE inst = GetModuleHandleW(NULL);
    WNDCLASSW wc = {0};
    wc.lpfnWndProc = proc;
    wc.hInstance = inst;
    wc.hIcon = o->icon;
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc.hbrBackground = g_bg;
    wc.lpszClassName = L"paddock-app";
    RegisterClassW(&wc);
    RECT r = initial_place();
    g_w = CreateWindowExW(0, wc.lpszClassName, L"paddock", WS_OVERLAPPEDWINDOW, r.left, r.top,
                          r.right - r.left, r.bottom - r.top, NULL, NULL, inst, NULL);
    if (!g_w) return 0;
    SendMessageW(g_w, WM_SETICON, ICON_BIG, (LPARAM)o->icon);
    SendMessageW(g_w, WM_SETICON, ICON_SMALL, (LPARAM)o->icon_small);
    BOOL dark = TRUE;                          /* a dark title bar in the GUI's colour */
    DwmSetWindowAttribute(g_w, 20 /* DWMWA_USE_IMMERSIVE_DARK_MODE */, &dark, sizeof dark);
    COLORREF cap = BG, txt = RGB(236, 236, 238);
    DwmSetWindowAttribute(g_w, 35 /* DWMWA_CAPTION_COLOR */, &cap, sizeof cap);
    DwmSetWindowAttribute(g_w, 36 /* DWMWA_TEXT_COLOR */, &txt, sizeof txt);

    auto opts = Make<CoreWebView2EnvironmentOptions>();
    if (o->debug_port > 0) {
        wchar_t a[96];
        swprintf(a, 96, L"--remote-debugging-port=%d", o->debug_port);
        opts->put_AdditionalBrowserArguments(a);
    }
    HRESULT hr = CreateCoreWebView2EnvironmentWithOptions(NULL, g_data.c_str(), opts.Get(),
        Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler>(
            [](HRESULT r, ICoreWebView2Environment *env) -> HRESULT {
                if (FAILED(r) || !env) { fail(L"WebView2 non parte: serve il runtime WebView2 di Microsoft", r); return S_OK; }
                env->CreateCoreWebView2Controller(g_w, Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler>(
                    [](HRESULT r, ICoreWebView2Controller *c) -> HRESULT {
                        if (FAILED(r) || !c) { fail(L"Non riesco a creare la vista di WebView2", r); return S_OK; }
                        setup(c);
                        return S_OK;
                    }).Get());
                return S_OK;
            }).Get());
    if (FAILED(hr)) { fail(L"WebView2 non parte: serve il runtime WebView2 di Microsoft", hr); return 0; }
    return 1;
}

extern "C" void appwin_show(void) {
    if (!g_w) return;
    g_want = 1;
    if (IsIconic(g_w)) ShowWindow(g_w, SW_RESTORE);
    else if (!IsWindowVisible(g_w)) { ShowWindow(g_w, g_maxed ? SW_SHOWMAXIMIZED : SW_SHOWNORMAL); g_maxed = 0; }
    if (g_ctl) g_ctl->put_IsVisible(TRUE);
    SetForegroundWindow(g_w);
    load();
}

extern "C" int appwin_visible(void) { return g_w && IsWindowVisible(g_w); }

extern "C" void appwin_destroy(void) {
    if (!g_w) return;
    save_place();
    if (g_ctl) { g_ctl->Close(); g_ctl.Reset(); }
    g_wv.Reset();
    DestroyWindow(g_w);
    g_w = NULL;
}
