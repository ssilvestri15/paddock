#!/bin/bash
# mk.sh CMD...: runs a command in the MSVC x64 environment from the engine folder (no MSYS path mangling)
MK=$(cygpath -w "$(cd "$(dirname "$0")" && pwd)/mk.bat")
MSYS2_ARG_CONV_EXCL='*' cmd /c "$MK" "$@"
