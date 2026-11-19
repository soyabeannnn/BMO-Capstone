"""Evaluation metrics for the report (all CSV, timestamped, in logs/).

- logs/voice_latency.csv  : per-turn STT / Claude / TTS / end-to-end seconds
- logs/system_metrics.csv : every 30 s CPU temp, RAM, emotion FPS, display FPS, battery
Targets: e2e < 5 s, STT < 1.5 s, Claude < 2 s, TTS < 0.5 s, >= 5 FPS,
CPU < 80 C, no steady RAM growth.
"""
from __future__ import annotations

import csv
import datetime as dt
import logging
import os
import subprocess
import threading
from pathlib import Path
from typing import Dict, Iterable, Optional

import config
from hw.battery import read_battery_percent

log = logging.getLogger(__name__)


class CsvLogger:
    """Append rows to a CSV, writing the header once. Thread-safe."""

    def __init__(self, path: Path, fields: Iterable[str]):
        self.path = Path(path)
        self.fields = ["timestamp", *fields]
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            with self.path.open("w", newline="") as f:
                csv.writer(f).writerow(self.fields)

    def log(self, **row) -> None:
        row["timestamp"] = dt.datetime.now().isoformat(timespec="milliseconds")
        with self._lock, self.path.open("a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore").writerow(row)


# e2e_s: end of user speech -> first audio sample out (includes the 1.5 s
# end-of-speech silence wait); post_record_s: recording stopped -> first audio.
VOICE_FIELDS = ["trigger", "record_s", "stt_s", "llm_s", "tts_s", "e2e_s", "post_record_s",
                "transcript_chars", "reply_chars", "path"]


def voice_latency_logger() -> CsvLogger:
    return CsvLogger(config.LOG_DIR / "voice_latency.csv", VOICE_FIELDS)


def cpu_temp_c() -> Optional[float]:
    """Pi: /sys thermal zone (same value as `vcgencmd measure_temp`)."""
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        if p.exists():
            return int(p.read_text().strip()) / 1000.0
        out = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True,
                             text=True, timeout=2).stdout
        return float(out.split("=")[1].split("'")[0])
    except Exception:
        return None


def memory_stats() -> Dict[str, Optional[float]]:
    try:
        import psutil
        vm = psutil.virtual_memory()
        rss = psutil.Process(os.getpid()).memory_info().rss
        return {"ram_used_pct": vm.percent, "process_rss_mb": round(rss / 2**20, 1)}
    except Exception:
        return {"ram_used_pct": None, "process_rss_mb": None}


class MetricsThread(threading.Thread):
    def __init__(self, state):
        super().__init__(name="metrics", daemon=True)
        self.state = state
        self.csv = CsvLogger(config.LOG_DIR / "system_metrics.csv",
                             ["cpu_temp_c", "ram_used_pct", "process_rss_mb",
                              "emotion_fps", "display_fps", "battery_pct", "mode"])

    def run(self) -> None:
        stop = self.state.stop_event
        while not stop.wait(config.METRICS_EVERY_S):
            try:
                battery = read_battery_percent()
                self.state.set(battery=battery)
                snap = self.state.snapshot()
                temp = cpu_temp_c()
                self.csv.log(cpu_temp_c=temp, **memory_stats(),
                             emotion_fps=snap.emotion_fps, display_fps=snap.display_fps,
                             battery_pct=battery, mode=snap.mode)
                if temp is not None and temp >= 80:
                    log.warning("CPU temperature high: %.1f C", temp)
            except Exception:
                log.exception("metrics sample failed")
