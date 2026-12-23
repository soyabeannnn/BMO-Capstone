# CLAUDE.md — BMO companion (software)

> Context for Claude Code. Compiled 2026-11-19 from the BMO project docs (reference doc, HTA, hardware test findings, wiring master sheet, internal-mounting notes). Where sources disagreed, the **newest hardware test result wins**; superseded facts are listed in §12 so you don't follow stale docs.

## 1. What we're building

**BMO** — a Raspberry Pi 5 desktop companion shaped like BMO from *Adventure Time* (capstone project, Lee Jia Yi, 22051650, Sunway University; supervisor Dr Faris Syahmi Samidi).

It watches the user's face, classifies emotion on-device, shows an animated BMO face on a 4.3" screen, and talks with the user by voice (cloud STT → Claude → TTS). When the user looks **sad or angry for >20 s**, BMO gently checks in and offers a wellness activity. Seven front buttons and a petting sensor give physical control.

Target users: university students and desk workers. Tone: kind, playful, short, never clinical.

## 2. Hardware the code talks to (current, verified state)

| Part | Interface | What the code must know |
|---|---|---|
| Raspberry Pi 5, 4 GB | — | Raspberry Pi OS 64-bit **Bookworm**, Python 3.11 |
| Pi Camera Module 3 (imx708) | CSI, port **CAM/DISP 0** | Use **Picamera2**. `cv2.VideoCapture(0)` does NOT work on Pi 5. *Not yet tested on hardware.* |
| Waveshare 4.3" DSI LCD (classic, capacitive, 800×480 IPS) | DSI, port **CAM/DISP 1** | Touch comes over DSI (no USB). Overlay `dtoverlay=vc4-kms-dsi-7inch`. *Not yet tested.* |
| INMP441 I2S mic | I2S: SCK→GPIO18, WS→GPIO19, SD→GPIO20 | **Working.** Records on **LEFT channel only** (L/R tied to GND). Loud — apply gain < 1 in code. |
| DIYMORE I2S amp + 1 speaker | I2S: BCLK→GPIO18, LRCLK→GPIO19 (shared with mic), DIN→GPIO21 | **Working.** Plays **RIGHT channel only**. |
| ALSA card | `dtoverlay=googlevoicehat-soundcard` | Card name `sndrpigooglevoi`. Always address it by name: `plughw:CARD=sndrpigooglevoi,DEV=0` (card number changes). Known-good capture format: **2 ch, 48 kHz, S32_LE**. |
| 7 button modules B1–B7 | GPIO25, 22, 24, 27, 17, 23, 26 (B1→B7) | **3-pin modules (VCC/OUT/GND) on 3.3 V**, not bare switches. `gpiozero.Button(pin, pull_up=None, active_state=True)`. Active level **not yet confirmed with a meter** → make it a config value. |
| TTP223 capacitive "petting" sensor | GPIO4 | Push-pull, HIGH while touched. `Button(4, pull_up=None, active_state=True)`. Mounted behind the case wall. |
| PiSugar 3 Plus + 5000 mAh cell | Pogo pins, I2C (GPIO2/3) | **On HOLD** (not fitted yet). Max output 5 V/3 A. Battery % is optional; code must run fine without it. |

**Do not touch these pins in code:** GPIO16 (reserved by the audio overlay as amp-enable), GPIO12/13 (old PWM audio, removed), GPIO0/1 (HAT ID), GPIO2/3 (PiSugar I2C).

### /boot/firmware/config.txt (current)
```
dtoverlay=googlevoicehat-soundcard   # INMP441 + I2S amp — verified working
dtoverlay=vc4-kms-dsi-7inch          # Waveshare 4.3" DSI on DSI1 — to verify
# camera_auto_detect=1 (default) — Camera Module 3 on CAM/DISP 0
```
Do NOT add `audremap` or `i2s-mmap` (old plan, obsolete).

### Physical button layout → function
Pins below are how the caps are **actually wired** (found by pressing each cap on the Pi, 2026-12-21; `config.BUTTON_PINS`). They differ from the labels in `BMO_Wiring_Simple.xlsx` — the function follows the cap.
| Button | GPIO | Physical cap on BMO | Function |
|---|---|---|---|
| B1 | 25 | Red (big) | Talk (same as wake word) |
| B2 | 22 | D-pad right | Show / say current emotion |
| B3 | 24 | Blue (big) | Wellness tip (jumps to suggestion menu) |
| B4 | 27 | D-pad left | Toggle face animation on/off |
| B5 | 17 | D-pad up | Volume + |
| B6 | 23 | D-pad down | Volume − |
| B7 | 26 | Green (big) | Mute mic + speaker (also stops wake-word listening) |
| Pet | 4 | Touch pad inside case | Petting reaction (not in HTA — keep it light: happy face + giggle/short line, rate-limited) |
| B1 + B7 held 3 s | 25 + 26 | Red + green together | **Close BMO** without the touch screen (on-screen countdown; added 2026-12-23, `config.EXIT_COMBO`) |

Debounce all inputs (~50 ms, gpiozero `bounce_time`). Volume buttons auto-repeat if held is a nice-to-have.

## 3. Audio rules (important — hardware quirk fixed in software)

The project decided to **fix the channel mismatch in software**, not rewiring.

- **Capture:** open `plughw:CARD=sndrpigooglevoi,DEV=0`, 2 ch, 48 kHz, int32. Keep **channel 0 (left)** only. Convert to float, apply a mic gain (start ~0.3–0.5; measured level is high), resample 48 k → 16 k (`scipy.signal.resample_poly(x, 1, 3)`), then int16 mono for STT / wake word.
- **Playback:** every sound BMO makes (TTS, chimes, giggles) must be **mono duplicated onto BOTH channels** (the speaker only hears the right channel). Never output left-only. Shell equivalent: `sox in.wav out.wav remix 1 1`.
- **Volume:** implement in software (scale samples, 0–100 %, persisted). Don't rely on an ALSA mixer control existing for this card.
- **Mic and amp share one I2S card.** Full-duplex on this overlay is unverified. Write one `AudioIO` owner that serialises access: pause/close the capture stream while BMO speaks (this also stops BMO waking itself up). If duplex turns out to work, it can be relaxed later.
- Decode gTTS MP3 → PCM (pydub/ffmpeg or `pygame.mixer.Sound` → array), duplicate to stereo, play via `sounddevice` on the same named device. If using `pygame.mixer` instead, init it stereo and set `SDL_AUDIODRIVER=alsa`, `AUDIODEV=plughw:CARD=sndrpigooglevoi,DEV=0`.

## 4. How the user uses BMO (source of truth: HTA)

**0. Get answers and emotional support from BMO.** Do 1, then 4 runs continuously; 2→3 when the user wants to ask something; 5 when sad/angry (or B3); 6 any time; 7 to finish.

1. **Open BMO** — user taps the BMO desktop icon (no autostart). Loading face → user sits 40–80 cm from camera → greeting + idle face. Only one instance may run; a second launch does nothing.
2. **Wake BMO** — say "Hey B-MO" (on-device wake word) **or** press B1 → chime + listening face. Wake word ignored while muted. No cue within 2 s → user retries/uses B1.
3. **Ask a question** — user speaks; recording stops after **~1.5 s silence**; transcript + current emotion → Claude; thinking face while waiting; talking face while speaking. **8 s follow-up window** after BMO finishes (no wake word needed). "Bye BMO" or silence → idle. If BMO didn't catch it, it says so. If offline, BMO says so and only button functions work.
4. **Emotion reading (continuous)** — face detection + 7-class FER at **5 FPS**, smoothed by **mode of last 5 predictions**. **No face >5 s → neutral.** B2 or "BMO, how do I look?" → BMO shows/says the label. User can correct ("I'm just tired") → **no check-ins for 10 min**.
5. **Support when sad or angry** — trigger: **sad or angry persists >20 s** (changed from the HTA's 30 s on 2026-12-19; `BMO_CHECKIN_AFTER_S`) and no cooldown. BMO asks as a question ("You seem a bit down. Want to talk?"). "Not now" → **back off 15 min**. "Yes" → offer activities:
   - sad → lead with **encouragement/joke** or **talk it through**
   - angry → lead with **guided breathing** (on-screen animation) or **short break** (water/stretch/walk)
   - user may pick any; after the activity BMO asks how they feel; still upset → offer one more option.
   - **Self-harm mention at any point → stop activities and give helplines** (overrides everything): Talian HEAL **15555** (8am–midnight), Befrienders KL **03-7627 2929** (24 h).
6. **Buttons** — B5/B6 volume, B7 mute, B4 face toggle, B3 wellness tip (goes straight to step 5's activity menu).
7. **Close BMO** — hold **red (B1) + green (B7) together for 3 s** (on-screen countdown; letting go cancels). **Esc** also closes. The on-screen X button was **removed on 2026-12-23** at the user's request — don't add it back. On close: set shared `stop_event`, stop/close Picamera2, stop audio, join all threads, `pygame.quit()`.
8. **Play a game** (added 2026-12-01, approved by supervisor; to be added to the HTA/report). **BMO Jump** is an offline endless runner: jump over characters on the ground, duck (D-pad down / tap the grass) under floating ones. All obstacle kinds appear from level 1; each level (up to 10) only adds speed and more obstacles, and the best score is saved. **Rock, paper, scissors** is best of 3, picked with the D-pad, touch or voice. Start one by voice ("let's play a game"), with the on-screen game-pad icon, or from the wellness menu (offered **third, to sad users only**). During a game all buttons are game controls and **green B7 quits**. Code: `games.py` (rules), `display.py` (drawing + runner physics on the main thread), `voice_response.py` (flow, sounds). Each session is logged to `logs/games.csv` with emotion before/after.

## 5. Architecture

Three layers: **Hardware sensing** → **Edge processing on the Pi** (camera, face/emotion, display, GPIO, wake word, audio I/O, state) → **Cloud** (Google STT → Claude API → TTS), over Wi-Fi.

Threads (pygame must own the **main thread**):
- `main` — pygame render loop at 30 FPS, touch/keyboard events, reads state snapshot.
- `emotion` — Picamera2 capture → MediaPipe face detection → TFLite FER at 5 FPS → `state.update_emotion()`.
- `voice` — wake-word listener + conversation pipeline; owns `AudioIO`.
- `gpio` — gpiozero callbacks just post events to a queue (never do slow work in a callback).
- `metrics` — every 30 s logs CPU temp, RAM, FPS (see §9).

All cross-thread communication goes through `StateManager` (lock-protected state + a `queue.Queue` of events) and one shared `threading.Event` `stop_event`. Make time injectable (`clock=time.monotonic`) so cooldown/persistence logic is unit-testable.

### State the StateManager owns
- `emotion` (smoothed label), `last_face_seen`, `negative_since` (sad/angry start time)
- `mode`: `loading | idle | listening | thinking | talking | breathing | checkin | showing_emotion | closing | error`
- `muted`, `volume`, `face_enabled`
- `checkin_blocked_until` (set +10 min on correction, +15 min on "Not now")
- `followup_until` (8 s window), `conversation` history (keep last few turns only), `online`

## 6. Module plan (repo: `~/bmo_project/`)

```
bmo_project/
├── bmo_main.py            # entry: single-instance lock, build modules, start threads, run display loop, clean shutdown
├── config.py              # all constants + env (pins, thresholds, device names, model ids) — one place to tune
├── state_manager.py       # thread-safe state, event queue, cooldowns, check-in trigger logic
├── hw/
│   ├── camera.py          # Picamera2 (pi) / cv2 webcam (laptop) behind one interface
│   ├── audio_io.py        # capture (left ch, gain, resample) + playback (dup to stereo, volume), half-duplex lock
│   ├── buttons.py         # gpiozero B1–B7 + petting sensor (pi) / keyboard 1–7 + P (laptop)
│   └── battery.py         # optional PiSugar reader; returns None if absent
├── emotion_detector.py    # face detect → crop → TFLite FER → smoothing → state
├── wake_word.py           # on-device "Hey B-MO"; no audio leaves the Pi before wake word / B1
├── voice_response.py      # endpointing, STT, Claude prompt, TTS, follow-up window, self-harm check
├── wellness.py            # activity menu per emotion, scripts for breathing/break/encouragement, helpline text
├── display.py             # pygame full-screen face renderer, animations, overlays (no X button: close = red+green 3 s or Esc)
├── metrics.py             # latency/FPS/temp/RAM CSV logging
├── models/emotion_model.tflite
├── models/hey_bmo.(onnx|tflite|ppn)
├── assets/faces/*.png     # 800×480 face frames (see §8)
├── assets/sounds/*.wav    # chime, giggle (mono; playback duplicates)
├── install_bmo_app.sh     # installs bmo.desktop to ~/.local/share/applications + desktop
├── start_bmo.sh           # activates venv, cd repo, exec python bmo_main.py
├── bmo.desktop
├── tests/                 # pytest: state_manager, smoothing, cooldowns, audio conversions, safety check
├── requirements.txt
├── .env.example           # never commit .env
└── README.md
```

## 7. Pipelines in detail

### Emotion (target ≥5 FPS, ≥80 % offline on FER2013 test, ≥70 % live)
1. Picamera2 `create_preview_configuration(main={"size": (640, 480), "format": "RGB888"})`. Note libcamera naming: `RGB888` gives B,G,R order in numpy (what OpenCV expects); `BGR888` gives R,G,B.
2. MediaPipe face detection, min confidence 0.5; use largest face.
3. Crop (+ small margin), grayscale, resize to the **model's input shape read from the interpreter** (FER2013 is 48×48; MobileNet-V2 variants may want 3-channel / larger — don't hard-code), normalise as the model was trained.
4. TFLite classify. FER2013 label order: `angry, disgust, fear, happy, sad, surprise, neutral` — map to app labels `angry, disgusted, fearful, happy, sad, surprised, neutral`. Confirm order against whatever model is used.
5. Rolling mode over last 5 → smoothed label. No face >5 s → `neutral`.
6. The `.tflite` model **does not exist yet**. Provide a separate `training/` script (MobileNet-V2 on FER2013 → TFLite, int8 or float16) and an `eval_fer.py` that reports accuracy on the 3,589-image test split. Runtime: `tflite-runtime` (or `ai-edge-litert`) on the Pi, full TF only on the laptop. DeepFace is an optional fallback, not the main path.

### Voice (target < 5 s from end of user speech to BMO audio start)
1. Trigger: wake word or B1 (or inside 8 s follow-up window). Play chime, face → `listening`.
2. Record 16 kHz int16 mono; stop on ~1.5 s silence (energy/VAD-based), hard cap ~15 s.
3. **Self-harm check on every transcript** (keyword + simple intent list, EN + common Malay/Manglish phrasing) → helpline response, skip the LLM's normal flow. Also ask Claude to flag it in the system prompt as a second net.
4. STT: Google Cloud Speech-to-Text (`google-cloud-speech`, LINEAR16, 16 kHz, `en-US` with `en-MY`/`ms-MY` alternatives worth testing). Target < 1.5 s.
5. Claude: `anthropic` SDK, `max_tokens≈150`, system prompt = BMO persona (cheerful, kind, 2–3 short spoken sentences, no markdown/emoji since it's read aloud, not a therapist, encourages real-world support) + current smoothed emotion + mode (chat / check-in / activity). Model id from env `BMO_CLAUDE_MODEL` (default to a fast model, e.g. `claude-haiku-5-5`). Target < 2 s. Timeout + friendly offline line on failure.
6. TTS: gTTS → MP3 (target < 0.5 s; consider caching fixed phrases like greeting, check-in, helplines as pre-rendered WAVs so they work offline). Google Cloud TTS is an optional upgrade.
7. Play (talking face; mouth flap driven by playback amplitude or a simple timer), then open 8 s follow-up window.
8. Log per-stage timings (`time.perf_counter()`) to CSV.

### Wake word
Custom "Hey B-MO" model via **openWakeWord** (preferred, free, on-device) or Porcupine (needs access key). Until the custom model exists, ship with the wake word disabled cleanly and B1 as the path; detection must never send audio off-device. Disabled while muted (B7) and while BMO is speaking.

## 8. Face assets (from the project, all 800×480 RGB)

Style: flat mint background **RGB (178, 226, 204)** with thick black strokes; mouth interiors dark green / light green with a white tooth band. Any face drawn procedurally must match this style.

| Project file | Suggested asset name | Suggested use |
|---|---|---|
| `loading face 1/2/3.png` | `loading_1..3.png` | Loading animation (cycle ~400 ms) |
| `happy close mouth open eye.png` (dot eyes, smile) | `idle.png` | Idle / neutral base |
| `happy blinking.png` (dash eyes, smile) | `idle_blink.png` | Blink frame (every 3–6 s, ~150 ms) |
| `happy close eye.png` (^ ^ eyes, smile) | `happy.png` | Happy emotion, petting reaction |
| `open mouth open eye.png` | `talk_open.png` | Talking frame A / surprised |
| `open mouth close eye.png` | `talk_open_blink.png` | Talking + blink / laughing |
| `circle mouth close eye.png` ("o" mouth) | `listening.png` | Listening |
| `thinking.png` (wavy mouth) | `thinking.png` | Waiting for STT/Claude |
| `camera face.png` (lens) | `camera.png` | B2 "let me look at you" / camera starting |
| `x eye.png` | `error.png` | Offline / error |

These mappings are suggestions — confirm with Jia Yi. **Missing:** sad, angry, fearful, disgusted, surprised (dedicated), breathing animation. Draw them procedurally in pygame in the same style (or leave clean hooks for new PNGs). Load all images once at start with `.convert()`; never decode per frame.

Display details: full-screen 800×480, 30 FPS, hide cursor, no on-screen X (removed 2026-12-23); touch (mouse *and* `FINGERDOWN` events — touch arrives over DSI) is used for the game icon and game controls. B4 "face off" = static/blank face but keep overlays usable. Bookworm on Pi 5 runs Wayland (labwc); test that `pygame.FULLSCREEN` behaves, fall back to a borderless 800×480 window.

## 9. Evaluation metrics to instrument (the report needs these numbers)

| Metric | Target | How |
|---|---|---|
| End-to-end voice latency | < 5 s | end of speech → first audio sample out |
| STT / Claude / TTS latency | < 1.5 / < 2.0 / < 0.5 s | per-stage timers |
| Emotion FPS | ≥ 5 | frame counter in emotion loop |
| FER accuracy offline / live | ≥ 80 % / ≥ 70 % | `eval_fer.py`; live: 10 people × 7 emotions × 10 s (add a logging mode that records predicted vs. prompted label) |
| CPU temp | < 80 °C | `vcgencmd measure_temp` every 30 s |
| RAM | no steady growth | `psutil` every 30 s |
| Battery runtime | ≥ 60 min | when PiSugar is fitted |
| UAT | ≥ 3.5 / 5 | (survey, outside code) |

Write all metrics to `logs/*.csv` with timestamps.

## 10. Dev environment & conventions

- Two run modes via `BMO_HW=pi|laptop` (Phase 2 is laptop testing): laptop uses OpenCV webcam, default sounddevice devices (no channel tricks), keyboard `1`–`7` for B1–B7 and `P` for petting, windowed 800×480. Hardware imports (`picamera2`, `gpiozero`) must be lazy so the laptop never needs them.
- On the Pi, create the venv with **`python3 -m venv --system-site-packages .venv`** so the apt-installed `python3-picamera2` (and libcamera) are visible. Install the rest with pip inside the venv (no `--break-system-packages` needed then).
- Pi apt deps: `python3-picamera2`, `ffmpeg`, `libportaudio2`, `sox`.
- Python deps (pin versions in `requirements.txt`): `mediapipe`, `opencv-python`, `tflite-runtime` (or `ai-edge-litert`), `numpy`, `scipy`, `sounddevice`, `pygame`, `gpiozero`, `anthropic`, `google-cloud-speech`, `gTTS`, `python-dotenv`, `psutil`, `openwakeword`, `pytest`. Check MediaPipe / tflite wheel availability for aarch64 + Py 3.11 before pinning.
- Use **gpiozero** (not RPi.GPIO — RPi.GPIO doesn't support the Pi 5's RP1 GPIO chip).
- `.env` (gitignored):
  ```
  ANTHROPIC_API_KEY=sk-ant-...        # also accept legacy CLAUDE_API_KEY
  GOOGLE_APPLICATION_CREDENTIALS=/home/<user>/google_credentials.json
  BMO_CLAUDE_MODEL=claude-haiku-5-5
  BMO_HW=pi
  BMO_BUTTON_ACTIVE_HIGH=1
  ```
- Single instance: `fcntl` lock file in `$XDG_RUNTIME_DIR` (HTA says "pgrep check" — a lock is the robust version).
- Logging via `logging` to `logs/bmo.log` + console. Every thread catches exceptions, logs, and degrades (e.g. camera fails → emotion stays neutral + `error` badge; network down → offline line), never crashes the app.
- Write pytest tests for: smoothing, no-face→neutral, 20 s sad/angry trigger, 10/15 min cooldowns, 8 s follow-up, exit-combo hold timing, int32-left→int16-16k conversion, mono→stereo duplication, self-harm detector.
- Keep modules small and readable — this is assessed coursework; docstrings explaining *why* help the report.

## 11. Current status (as of 2026-11-19)

- Hardware: mic + amp + speaker **working**; buttons being rewired as 3-pin modules (active level to confirm); petting sensor wired; **camera and display not yet tested**; PiSugar **on hold**. Case/chassis is in the 3D-print fit-test stage.
- Software: Phase 2 (laptop) / Phase 3 (Pi) — assume no app code exists yet; check `~/bmo_project/` first.
- Suggested build order: `config` + `state_manager` + tests → `display` with assets (laptop) → `buttons` (keyboard sim) → `audio_io` on Pi (validate channel fix) → `voice_response` with B1 only → `emotion_detector` (laptop webcam, then Picamera2) → wellness/check-in flow → wake word → desktop launcher → metrics → battery.

## 12. Superseded information — do NOT follow

| Old (reference doc / proposal) | Now |
|---|---|
| PAM8403 amp on GPIO12/13 PWM, `dtoverlay=audremap`, 2 speakers | DIYMORE **I2S** amp on GPIO18/19/21, 1 speaker, right channel only |
| `dtoverlay=i2s-mmap` | not used |
| USB mic, 16 kHz mono; or "INMP441 at 16 kHz" | INMP441 I2S, capture 48 kHz 2 ch S32_LE, left channel only, resample in code |
| Bare switches, internal pull-up, active LOW, RPi.GPIO | 3-pin modules on 3.3 V, `pull_up=None`, active HIGH (to confirm), gpiozero |
| Proactive check-in for sad/angry/fearful/disgusted | **sad or angry only** (HTA) |
| `arecord -D plughw:0 ...` | `plughw:CARD=sndrpigooglevoi,DEV=0` |
| PiSugar 3 Plus = 5 A | 5 V / 3 A max |
| Display touch via USB-A | classic 4.3" DSI: touch over DSI |
| `.env` key `CLAUDE_API_KEY` | prefer `ANTHROPIC_API_KEY` (SDK default), accept the old name |

## 13. Quick hardware checks
```
arecord -l                                   # expect sndrpigooglevoi
arecord -D plughw:CARD=sndrpigooglevoi,DEV=0 -c 2 -r 48000 -f S32_LE -d 5 t.wav
sox t.wav t_both.wav remix 1 1 && aplay -D plughw:CARD=sndrpigooglevoi,DEV=0 t_both.wav
speaker-test -D plughw:CARD=sndrpigooglevoi,DEV=0 -c 2 -s 2   # right channel = audible
rpicam-hello --list-cameras                  # expect imx708
vcgencmd measure_temp ; free -h
```
