# BMO desk companion — software

BMO runs on a Raspberry Pi 5. It reads your facial expression on the device, shows an animated face on a 4.3" DSI screen and talks with you by voice (Google STT → Claude → offline Piper voice). If you look sad or angry for more than 20 s, it gently checks in and offers a wellness activity. It also has two mini-games (BMO Jump and rock, paper, scissors). Seven front buttons and a petting sensor give you physical control.

The full spec is in [../CLAUDE.md](../CLAUDE.md).

## Quick start

### Raspberry Pi (tested on Raspberry Pi OS / Debian 13 Trixie, Python 3.13)
```bash
sudo apt install python3-picamera2 python3-gpiozero python3-lgpio ffmpeg libportaudio2 sox \
                 python3-opencv opencv-data python3-scipy
cd ~/BMO-Capstone/bmo_project
python3 -m venv --system-site-packages venv && . venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # add your API keys, keep BMO_HW=pi
python tools/audio_check.py     # verify the mic gain + right-channel speaker fix
python tools/get_piper_voice.py     # download BMO's offline voice (~63 MB)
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
| Arrow keys | D-pad (B5 up, B6 down, B4 left, B2 right) | `Space` | Red button (B1) |
| `G` | Open the game picker | `Esc` | Close |

On the Pi, **hold red + green together for 3 s** to close BMO (a countdown shows; letting go cancels). There is no on-screen X button.

**Speech-to-text:** with no Google Cloud key, BMO uses the free Google recognizer from the `SpeechRecognition` package (no account needed; good for testing, but it is unofficial and rate-limited). Put a Google Cloud key in `GOOGLE_APPLICATION_CREDENTIALS` and it switches to Cloud Speech-to-Text automatically, or force one with `BMO_STT_ENGINE=free|cloud`.

**Weather:** BMO answers for its home location (`BMO_WEATHER_PLACE`, `BMO_WEATHER_LAT`, `BMO_WEATHER_LON`; default Bandar Sunway) or any place you name, using Open-Meteo (free, no key). If several places share a name, it prefers Malaysia (`BMO_WEATHER_COUNTRY`).

### Tests
```bash
python -m pytest -q
```
The tests cover smoothing, no face → neutral, the 20 s trigger, the 10/15 min cooldowns, the 8 s follow-up, the red + green exit combo, the sad/angry timer ignoring split-second misreads, the int32-left → int16-16k conversion, mono → stereo, endpointing, the self-harm detector, intent parsing, and the games (runner physics, a bot that proves every generated course is beatable, rock-paper-scissors rules, button routing during a game, best-score saving, and the full game flows with fake audio).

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

### BMO's voice
`tts.py` makes BMO's voice. By default it uses **Piper**, a neural TTS that runs offline on the Pi. A "BMO effect" is added on top:
- **Pitch up** by resampling (default +5 semitones). Resampling also raises the formants, so the voice sounds smaller and more childlike. Piper is asked to speak slower first, so speech still ends up at the chosen speed (default 1.1×).
- **Robot touch**: a light metallic ring-mod plus a small-speaker band-pass (`BMO_VOICE_ROBOT`, 0–1).
- **Pronunciation**: "BMO" (also "B-MO" and "B.M.O.") is spoken as "Beemo" (/ˈbiːmoʊ/). On-screen text keeps the real spelling.

To compare voices and settings, run `python tools/voice_demo.py` (it saves WAVs to `logs/voice_demo/`). Then set `BMO_PIPER_VOICE`, `BMO_VOICE_PITCH`, `BMO_VOICE_SPEED` and `BMO_VOICE_ROBOT` in `.env`, and re-run `tools/prerender_phrases.py`. `BMO_TTS_ENGINE=edge` switches to Microsoft's `en-US-AnaNeural` child voice instead. It needs internet and uses an unofficial API, so BMO falls back to Piper if it fails.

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

<table>
  <tr>
    <td align="center"><img src="assets/faces/loading_1.png" width="120"><br><code>loading_1</code></td>
    <td align="center"><img src="assets/faces/idle.png" width="120"><br><code>idle</code></td>
    <td align="center"><img src="assets/faces/happy.png" width="120"><br><code>happy</code></td>
    <td align="center"><img src="assets/faces/talk_open.png" width="120"><br><code>talk_open</code></td>
    <td align="center"><img src="assets/faces/listening.png" width="120"><br><code>listening</code></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/faces/thinking.png" width="120"><br><code>thinking</code></td>
    <td align="center"><img src="assets/faces/camera.png" width="120"><br><code>camera</code></td>
    <td align="center"><img src="assets/faces/error.png" width="120"><br><code>error</code></td>
    <td align="center"><img src="assets/faces/idle_blink.png" width="120"><br><code>idle_blink</code></td>
    <td align="center"><img src="assets/faces/talk_open_blink.png" width="120"><br><code>talk_open_blink</code></td>
  </tr>
</table>

Faces drawn procedurally in the same style: `sad`, `angry`, `fearful`, `disgusted`, `surprised` (B2 mirrors the user), `concerned` (BMO's reaction to sad/fearful), `calm` (its reaction to angry) and the breathing circle. To use real art instead, drop a PNG with the same name into `assets/faces/`.

## Games
`games.py` holds the rules; `display.py` draws the games; `voice_response.py` runs them.

<table>
  <tr>
    <td align="center"><img src="assets/game/game%20icon.png" width="80"><br>Game icon</td>
    <td align="center"><img src="../docs/images/bmo_run.png" width="110"><br>BMO Jump: running</td>
    <td align="center"><img src="../docs/images/bmo_jump.png" width="110"><br>BMO Jump: jumping</td>
    <td align="center"><img src="assets/game/rock.png" width="70"> <img src="assets/game/paper.png" width="70"> <img src="assets/game/scissor.png" width="70"><br>Rock, paper, scissors</td>
  </tr>
</table>

| | BMO Jump | Rock, paper, scissors |
|---|---|---|
| What | BMO skateboards along, jumping over characters on the ground and ducking under ones floating past. It gets harder level by level, and your best score is saved. | Best of three against BMO. |
| Controls | Red, blue or D-pad up (or tap the screen) to jump. D-pad down (or tap the grass) to duck for 0.6 s; press again to keep ducking, or in the air to drop fast | D-pad left = rock, up = paper, right = scissors, or tap a card, or say it |
| Internet | Not needed | Buttons work offline; saying your pick needs STT |

- **Starting a game:**
  - Tap the game-controller icon (bottom-right of the idle face), or press `G` on a laptop.
  - Say "let's play a game", "play BMO Jump" or "rock paper scissors".
  - Pick "a little game" from the wellness menu. It is offered third to sad users; angry users are not offered it.
- **Buttons during a game:** all buttons become game controls, and **green (B7) quits**. Volume, mute and the face toggle come back when the game ends. Red + green held for 3 s still closes BMO. Check-ins and the wake word pause while a game is running.
- **After a game:** red plays again; green, or no press for 10 s, stops.
- **Physics:** BMO Jump's physics runs on the display thread at 30 FPS. The voice thread only plays the sound effects (`assets/sounds/jump|point|bump|win|lose.wav`, made by `tools/make_sounds.py`).
- **Levels:** every obstacle kind, including the floating ones you duck under, appears from level 1, and the mix never changes. What gets harder is **speed and the number of obstacles**. Level 2 starts at 100 points, then each level is 50 points longer (250, 450, 700 … level 10 at 2700, about 2 minutes in). Each level adds 50 px/s of speed (300 → 750), and BMO speeds up smoothly. Obstacles also come closer together: from 1.7–3.3 s apart at level 1 to 0.9–1.0 s at level 10. Gaps never get shorter than that, and a test bot proves every course is beatable up to level 10.
- **Art:** `assets/game/` holds the Jump background, standing/jumping BMO, the obstacle characters, the rock, paper and scissors pictures and the game-controller icon (`game icon.png`). File names are in `config.GAME_ART` and `config.OBSTACLE_ART`; add more files to an obstacle list for variety. They are trimmed and scaled once at start-up. If a file is missing, a simple drawn stand-in is used. Ducking uses a squashed copy of standing BMO until there is a ducking picture (add it to `GAME_ART` as `bmo_duck`).
- **App icon:** `assets/BMO app icon.png` is the BMO app's own icon, not a game icon. `tools/make_app_icon.py` trims it to `assets/bmo_icon.png` (256×256), which the desktop launcher (`bmo.desktop`) and the window/taskbar use. Re-run the tool if you change the picture, then re-run `install_bmo_app.sh` on the Pi.
- **Cached lines:** after updating, re-run `tools/prerender_phrases.py` so the new game lines are cached for offline use.

## API credits
BMO uses Claude Haiku 5.5 with small replies, so normal use is cheap. What wastes credits is something that calls the API over and over. These safeguards stop that:

| Safeguard | What it does | Setting |
|---|---|---|
| Small calls | `max_tokens=150`, effort `low`, thinking off, a short system prompt, only the last 4 exchanges sent | `config.py` |
| Daily / hourly cap | Each call takes one from the allowance first. When it runs out, BMO says its chat battery needs a rest. Buttons and games keep working. The count is saved in `data/llm_budget.json`, so a restart doesn't reset it. | `BMO_LLM_DAILY_CAP` (200), `BMO_LLM_HOURLY_CAP` (60) |
| Conversation pause | After 8 replies in a row, BMO pauses and asks you to press red to keep going. Otherwise background speech from a TV or video would keep the 8 s follow-up window open and call Claude all night. | `config.MAX_FOLLOWUP_REPLIES` |
| Mock mode | Canned replies and no API calls, for working on everything else | `BMO_MOCK_LLM=1` |
| Usage log | One row per call in `logs/llm_usage.csv`: tokens, estimated US$, calls so far today. A sudden jump means a bug. | always on |

Things that never call Claude: check-ins and other fixed lines (pre-recorded), button presses alone, silence, and anything STT didn't understand.

**Testing conversations without a microphone:** `python tools/chat_test.py` lets you type to BMO. Only the microphone is replaced; it runs BMO's real conversation code: "hey bmo", Claude replies, the follow-up window, check-ins, activities, the safety check, caps and the usage log. Use `/face sad` and `/wait 21` to fake the camera, or `--camera` to use your webcam. Add `--mock` to run without the API, or `--quiet` to print replies without speaking them. Type `/help` inside for the commands.

**Set these outside the code too:**
- **Claude Console:** set a low monthly spend limit, and keep auto-reload off.
- **API keys:** use separate keys for development and the demo.
- **Google Cloud:** set a budget alert, because STT is billed separately.

## Still to do (needs hardware or data)
1. **Emotion model.** Open `training/train_fer_colab.ipynb` in Google Colab (T4 GPU → Run all). It downloads FER2013 with `training/fetch_fer2013.py` and trains with `training/train_fer.py`. Copy the downloaded `emotion_model.tflite` and `emotion_model.json` into `models/`. If you change the training scripts, re-run `training/make_colab_notebook.py` so the notebook matches them. To get `data/fer2013.csv` on the laptop for evaluation, run `python training/fetch_fer2013.py`. Report accuracy with `training/eval_fer.py` (offline) and `tools/live_eval.py --participant P01` (live). The current model scores **67.0 %** on the FER2013 test split (with mirror averaging), below the 80 % target; angry, sad and neutral are its weakest classes, so a better-trained model is the main way to improve it.
2. **Wake word.** Train a "Hey B-MO" openWakeWord model and save it as `models/hey_bmo.onnx`. Until then, B1 is the only way to talk.
3. **Hardware checks:**
   - Done on the Pi (2026-12-21/23): camera (Camera Module 3, `camera_auto_detect=1`), display and touch, all seven buttons (active high) and the petting sensor.
   - The microphone picks up a normal voice only quietly (about 100–300 RMS at 40–80 cm), probably because its sound hole is covered by the case. An opening in the case in front of the mic would help most. `BMO_SAVE_HEARD_AUDIO=1` keeps recent recordings in `logs/heard/` for checking.
   - Test whether the shared I2S card can do full duplex.
4. **Google STT credentials:** put `google_credentials.json` next to `.env` and set `GOOGLE_APPLICATION_CREDENTIALS`. Without them, BMO uses the free recognizer (see above).

## Metrics (`logs/`)
- `voice_latency.csv`: per turn, STT / Claude / TTS / end-to-end seconds. `e2e_s` includes the 1.5 s silence wait; `post_record_s` doesn't. `tts_s` is the wait until the first sentence is ready; the rest is made while it plays (changed 2026-12-20, so earlier rows timed the whole reply).
- `system_metrics.csv`: CPU temperature, RAM, emotion and display FPS, battery.
- `llm_usage.csv`: one row per Claude call: model, mode, input/output tokens, estimated US$, stop reason, calls so far today.
- `checkins.csv`: one row per check-in: auto or button, emotion, outcome (e.g. `no_reply`, `not_now`, `corrected`, `talked`, `feels_better`), activities, emotion after and duration. What the user said is not stored.
- `games.csv`: one row per game session: game, how it was started (voice / screen / wellness), plays, score, best, rounds, duration, and the camera-read emotion before and after.
- `fer_eval.json`, `live_eval.csv`: FER accuracy.
- `bmo.log`: application log.
