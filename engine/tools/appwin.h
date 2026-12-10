/* appwin: the app window of paddock.exe, a native Win32 window that shows the GUI with WebView2 (the Edge
 * engine built into Windows 11), without browser bars, tabs or an address bar. */
#pragma once
#include <windows.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const wchar_t *url;          /* the GUI, e.g. http://127.0.0.1:8080/ */
    const wchar_t *token;        /* the server's access key (it lets in only this window); NULL: none */
    const wchar_t *data_dir;     /* WebView2 profile folder */
    const wchar_t *ini;          /* paddock.ini: the window's size and position are kept there */
    int debug_port;              /* >0: Chrome DevTools Protocol on 127.0.0.1:port, and F12 (for tools/appctl.py) */
    HICON icon, icon_small;
    void (*on_hidden)(void);     /* the user closed the window (it only hides: the engine stays in the tray) */
    void (*on_error)(const wchar_t *msg);   /* WebView2 could not start */
} appwin_opts;

int appwin_create(const appwin_opts *o);  /* creates the hidden window and starts WebView2; 0 on failure */
void appwin_show(void);                   /* loads the GUI if needed, shows the window and brings it forward */
int appwin_visible(void);
void appwin_destroy(void);

#ifdef __cplusplus
}
#endif
