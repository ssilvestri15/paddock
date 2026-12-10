#!/bin/sh
# renders the preview cards to docs/og-*.png with headless Edge
cd "$(dirname "$0")"
EDGE="/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
for p in home tech bench; do
  "$EDGE" --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 --window-size=1200,630 \
    --screenshot="$(cygpath -w "$PWD/../og-$p.png")" "file:///$(cygpath -m "$PWD/$p.html")" 2>/dev/null
done
