/* Lists GGUF tensors grouped by name pattern (layer number replaced by #) and type, with sizes. */
#include "../src/gguf.h"
#include <stdio.h>
#include <string.h>
#include <ctype.h>
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    gg_file f; gg_open(&f, argv[1]);
    char pat[1024][96]; uint32_t ty[1024]; int cnt[1024]; double mb[1024]; int n = 0;
    double tot = 0;
    for (size_t i = 0; i < f.nt; i++) {
        char p[96]; const char *s = f.t[i].name; int k = 0;
        while (*s && k < 90) { if (isdigit((unsigned char)*s) && k > 0 && p[k-1] == '.') { p[k++] = '#'; while (isdigit((unsigned char)*s)) s++; } else p[k++] = *s++; }
        p[k] = 0;
        int j; for (j = 0; j < n; j++) if (!strcmp(pat[j], p) && ty[j] == f.t[i].type) break;
        if (j == n) { strcpy(pat[n], p); ty[n] = f.t[i].type; cnt[n] = 0; mb[n] = 0; n++; }
        cnt[j]++; mb[j] += f.t[i].nbytes / 1e6; tot += f.t[i].nbytes / 1e6;
    }
    for (int j = 0; j < n; j++) printf("%-44s %-7s x%-3d %10.1f MB\n", pat[j], gg_type_name(ty[j]), cnt[j], mb[j]);
    printf("total %.1f MB\n", tot);
    return 0;
}
