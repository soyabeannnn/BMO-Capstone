#!/usr/bin/env bash
# Launched by the BMO desktop icon. Activates the venv and runs BMO.
set -e
cd "$(dirname "$(readlink -f "$0")")"
if [ -f .venv/bin/activate ]; then
  . .venv/bin/activate
fi
export BMO_HW="${BMO_HW:-pi}"
exec python bmo_main.py "$@"
