#!/usr/bin/env bash
# Installs the BMO launcher into the app menu and onto the desktop (no autostart - HTA step 1).
set -e
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
chmod +x "$DIR/start_bmo.sh"

APPS="$HOME/.local/share/applications"
DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
mkdir -p "$APPS" "$DESK"

sed "s|__BMO_DIR__|$DIR|g" "$DIR/bmo.desktop" > "$APPS/bmo.desktop"
cp "$APPS/bmo.desktop" "$DESK/bmo.desktop"
chmod +x "$APPS/bmo.desktop" "$DESK/bmo.desktop"
# let the file manager run it without the "execute?" prompt (pcmanfm)
gio set "$DESK/bmo.desktop" metadata::trusted true 2>/dev/null || true

echo "BMO installed: $APPS/bmo.desktop and $DESK/bmo.desktop"
