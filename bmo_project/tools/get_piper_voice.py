"""Download Piper voice(s) into models/piper/ (each is about 63 MB, gitignored).

    python tools/get_piper_voice.py                       # the configured voice
    python tools/get_piper_voice.py en_US-kristin-medium  # another voice

Voices: https://huggingface.co/rhasspy/piper-voices (listen to samples at
https://rhasspy.github.io/piper-samples/). Set BMO_PIPER_VOICE in .env to the
one you want. Run once on the laptop AND once on the Pi.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

if __name__ == "__main__":
    voices = sys.argv[1:] or [config.PIPER_VOICE]
    config.PIPER_DIR.mkdir(parents=True, exist_ok=True)
    sys.exit(subprocess.call([sys.executable, "-m", "piper.download_voices",
                              "--download-dir", str(config.PIPER_DIR), *voices]))
