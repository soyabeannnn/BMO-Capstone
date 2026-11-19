"""Optional PiSugar 3 Plus battery reader (hardware is ON HOLD).

Talks to the official ``pisugar-server`` daemon on TCP 8423 rather than raw
I2C, so we don't have to track register maps. Returns None whenever the
board/daemon is absent - BMO must run fine without it.
"""
from __future__ import annotations

import logging
import re
import socket
from typing import Optional

log = logging.getLogger(__name__)

HOST, PORT = "127.0.0.1", 8423


def read_battery_percent(timeout: float = 0.5) -> Optional[float]:
    try:
        with socket.create_connection((HOST, PORT), timeout=timeout) as s:
            s.sendall(b"get battery\n")
            reply = s.recv(128).decode(errors="ignore")
    except OSError:
        return None
    m = re.search(r"battery:\s*([0-9.]+)", reply)
    return float(m.group(1)) if m else None
