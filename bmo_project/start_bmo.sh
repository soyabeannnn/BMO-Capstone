#!/usr/bin/env bash
# Launched by the BMO desktop icon. Activates the venv and runs BMO.
set -e
cd "$(dirname "$(readlink -f "$0")")"
for v in .venv venv; do  # README says .venv; accept venv too
  if [ -f "$v/bin/activate" ]; then
    . "$v/bin/activate"
    break
  fi
done
export BMO_HW="${BMO_HW:-pi}"
exec python bmo_main.py "$@"
