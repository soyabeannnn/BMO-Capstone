# BMO desk companion — software

BMO runs on a Raspberry Pi 5. It reads your facial expression on the device, shows an animated face on a 4.3" DSI screen and talks with you by voice (Google STT → Claude → gTTS). If you look sad or angry for more than 30 s, it gently checks in and offers a wellness activity. Seven front buttons and a petting sensor give you physical control.

The full spec is in [../CLAUDE.md](../CLAUDE.md).

## Quick start

### Raspberry Pi (Bookworm, Python 3.11)
```bash
sudo apt install python3-picamera2 python3-gpiozero python3-lgpio ffmpeg libportaudio2 sox
cd ~/bmo_project
python3 -m venv --system-site-packages .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add your API keys, keep BMO_HW=pi
python tools/audio_check.py     # verify the mic gain + right-channel speaker fix
python tools/prerender_phrases.py   # cache fixed lines so they also work offline
./install_bmo_app.sh            # adds the BMO icon to the desktop and app menu
```
Start BMO by tapping the desktop icon, or run `./start_bmo.sh`.

### Laptop (Phase 2 testing)
```bash
pip install -r requirements-laptop.txt
BMO_HW=laptop python bmo_main.py
```
| Key | Action | Key | Action |
|---|---|---|---|
| `1` | B1 Talk | `5` | B5 Volume + |
| `2` | B2 Show emotion | `6` | B6 Volume − |
| `3` | B3 Wellness tip | `7` | B7 Mute |
| `4` | B4 Face on/off | `P` | Pet |
| `Esc` | Close | X (top-right) | Tap twice within 3 s to close |

### Tests
```bash
python -m pytest -q
```
The tests cover smoothing, no face → neutral, the 30 s trigger, the 10/15 min cooldowns, the 8 s follow-up, the X double-tap, the int32-left → int16-16k conversion, mono → stereo, endpointing, the self-harm detector and intent parsing.

## Architecture

| Thread | Module | Job |
|---|---|---|
| main | `display.py` | pygame 30 FPS face, touch/keys, routes input events |
| emotion | `emotion_detector.py` | camera → face detect → TFLite FER @ 5 FPS → mode-of-5 smoothing |
| voice | `voice_response.py` | wake word / B1 → record → STT → Claude → TTS; check-ins and activities; sole owner of `AudioIO` |
| gpio | `hw/buttons.py` | gpiozero callbacks that only post events |
| metrics | `metrics.py` | logs CPU temp, RAM, FPS and battery every 30 s |

Threads communicate only through `StateManager` (locked state, an input-event queue, a voice-event queue and `stop_event`). Instant controls (volume, mute, face toggle) are applied on the main thread, so they still work while BMO is talking.

### Audio channel fix
The audio fix is in `hw/audio_io.py` and is done in software:
- **Capture:** 2 ch, 48 kHz, int32 → keep the LEFT channel → gain → 16 kHz int16.
- **Playback:** every sound is mono, duplicated onto both channels.
- **Volume:** software volume.
- **Half-duplex:** capture is closed while BMO speaks.

PortAudio doesn't accept ALSA strings, so the card is picked by name (`sndrpigooglevoi`/`voicehat`). Override it with `BMO_AUDIO_DEVICE` if needed.

### Faces
The original art was copied into `assets/faces/` and renamed as follows:

| File | Original | Used for |
|---|---|---|
| `loading_1..3` | loading face 1–3 | Startup |
| `idle` / `idle_blink` | happy close mouth open eye / happy blinking | Idle, neutral |
| `happy` | happy close eye | User is happy, petting |
| `talk_open` / `talk_open_blink` | open mouth open/close eye | Talking (mouth follows audio level) |
| `listening` | circle mouth close eye | Listening |
| `thinking` | thinking | Waiting for STT/Claude |
| `camera` | camera face | B2 "let me look at you" |
| `error` | x eye | Error |

Faces drawn procedurally in the same style: `sad`, `angry`, `fearful`, `disgusted`, `surprised` (B2 mirrors the user), `concerned` (BMO's reaction to sad/fearful), `calm` (its reaction to angry) and the breathing circle. To use real art instead, drop a PNG with the same name into `assets/faces/`.

## Still to do (needs hardware or data)
1. **Emotion model.** Train it with `training/train_fer.py --data fer2013.csv`, then copy `emotion_model.tflite` and `emotion_model.json` into `models/`. Report accuracy with `training/eval_fer.py` (offline) and `tools/live_eval.py --participant P01` (live). Until the model exists, BMO tracks only whether a face is present.
2. **Wake word.** Train a "Hey B-MO" openWakeWord model and save it as `models/hey_bmo.onnx`. Until then, B1 is the only way to talk.
3. **Hardware checks:**
   - Camera and display are untested; check that fullscreen works on Wayland, or set `BMO_FULLSCREEN=0`.
   - Measure the button active level and set `BMO_BUTTON_ACTIVE_HIGH` to match.
   - Test whether the shared I2S card can do full duplex.
4. **Google STT credentials** go in `.env`. Without them, BMO says it's offline.

## Metrics (`logs/`)
- `voice_latency.csv`: per turn, STT / Claude / TTS / end-to-end seconds. `e2e_s` includes the 1.5 s silence wait; `post_record_s` doesn't.
- `system_metrics.csv`: CPU temperature, RAM, emotion and display FPS, battery.
- `fer_eval.json`, `live_eval.csv`: FER accuracy.
- `bmo.log`: application log.
