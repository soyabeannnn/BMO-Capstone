<p align="center">
  <img src="docs/images/bmo_final.jpg" alt="The finished BMO desk companion, smiling on its screen" width="320">
</p>

# BMO-Capstone

**BMO is a desk companion robot shaped like BMO from *Adventure Time*.** It runs on a Raspberry Pi 5, watches your facial expression, talks with you by voice, and gently checks in when you seem sad or angry.

It was built as a capstone project at Sunway University by Lee Jia Yi, supervised by Dr Mohd Firdaus Roslan. It is meant for university students and desk workers who spend long hours at a desk.

![What BMO senses, what it does on the Pi, and how it responds](docs/images/concept.png)

## The final product

<table>
  <tr>
    <td align="center"><img src="docs/images/bmo_side.jpg" width="220"><br>The 3D-printed case</td>
    <td align="center"><img src="docs/images/bmo_inside.jpg" width="220"><br>Inside: screen, camera, buttons</td>
    <td align="center"><img src="docs/images/bmo_playing.jpg" width="220"><br>Playing BMO Jump</td>
  </tr>
</table>

## What BMO does

- **Reads your mood.** A camera and an on-device emotion model read your expression 5 times a second, with seven emotions: happy, sad, angry, neutral, surprised, fearful and disgusted. The camera images never leave the Pi.
- **Talks with you.** Press the red button and ask anything. Your speech goes to Google Speech-to-Text and the reply comes from Claude (Haiku 5.5). BMO speaks the reply in its own childlike voice, which runs offline. It keeps listening for 8 s afterwards for a follow-up.
- **Checks in when you're down.** If you look sad or angry for more than 20 seconds, BMO asks if you want to talk. If you say yes, it offers an activity:
  - **Sad:** encouragement or a joke, or talking it through.
  - **Angry:** guided breathing with an on-screen animation, or a short break.
- **Keeps you safe.** If you mention self-harm at any point, BMO stops and gives Malaysian helplines: Talian HEAL 15555 and Befrienders KL 03-7627 2929.
- **Plays games.**
  - **BMO Jump:** an offline endless runner where you jump and duck past characters.
  - **Rock, paper, scissors:** best of three, played with the buttons, touch or voice.
- **Has a face and personality.** BMO's animated face on a 4.3" screen shows when it's listening, thinking and talking, and its mouth moves with its voice. It also reacts when you pet it.

<table>
  <tr>
    <td align="center"><img src="bmo_project/assets/faces/idle.png" width="150"><br>Idle</td>
    <td align="center"><img src="bmo_project/assets/faces/listening.png" width="150"><br>Listening</td>
    <td align="center"><img src="bmo_project/assets/faces/thinking.png" width="150"><br>Thinking</td>
    <td align="center"><img src="bmo_project/assets/faces/talk_open.png" width="150"><br>Talking</td>
    <td align="center"><img src="bmo_project/assets/faces/happy.png" width="150"><br>Happy / petted</td>
  </tr>
</table>

### On screen

![BMO's screens: idle, concerned face, check-in, guided breathing, showing the emotion, BMO Jump, rock paper scissors, helplines, and the close countdown](docs/images/screens.png)

## How you control it

| Button | What it does |
|---|---|
| Red | Talk to BMO |
| Blue | Wellness activity |
| Green | Mute (in games: quit) |
| D-pad up / down | Volume |
| D-pad left | Face animation on/off |
| D-pad right | "How do I look?": BMO says the emotion it sees |
| Touch pad in the case | Pet BMO |
| **Red + green held 3 s** | **Close BMO** |

You can also tap the game icon on the screen to play, and say things like "let's play a game" or "BMO, how do I look?".

## Hardware

| Part | Purpose |
|---|---|
| Raspberry Pi 5 (4 GB) | Runs everything |
| Pi Camera Module 3 | Face and emotion reading |
| Waveshare 4.3" DSI touch screen (800×480) | BMO's face, games |
| INMP441 I2S microphone + I2S amplifier and speaker | Voice in and out |
| 7 button modules + TTP223 touch sensor | Controls and petting |
| 3D-printed BMO case | The body |

<details>
<summary>Wiring diagram</summary>

![How the mic, amplifier, buttons, touch sensor, camera and screen connect to the Pi](docs/images/wiring.png)

</details>

## Repository layout

| Folder | Contents |
|---|---|
| [`bmo_project/`](bmo_project/) | The BMO app: source code, tests, models, faces, sounds and setup scripts. **Start with [`bmo_project/README.md`](bmo_project/README.md)** for setup, architecture and details. |
| `BMO Faces/` | The original face artwork. |
| `flow diagram/` | Design diagrams. Start with the [system overview](flow%20diagram/BMO%20-%20System%20Overview.png). |
| `docs/images/` | Photos of the finished BMO and figures from the final report, used in this README. |
| [`CLAUDE.md`](CLAUDE.md) | The full technical specification: hardware, pins, audio rules, user flows and targets. |

## Quick start (Raspberry Pi)

```bash
git clone https://github.com/soyabeannnn/BMO-Capstone.git ~/BMO-Capstone
cd ~/BMO-Capstone/bmo_project
python3 -m venv --system-site-packages venv && . venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # add your Anthropic and Google Cloud keys, set BMO_HW=pi
python tools/get_piper_voice.py    # BMO's offline voice
./install_bmo_app.sh               # adds the BMO icon to the desktop
```

Then tap the **BMO** icon on the desktop. On a laptop, run `BMO_HW=laptop python bmo_main.py` and use the keyboard instead of the buttons. See [`bmo_project/README.md`](bmo_project/README.md) for the full setup.

API keys and credentials go in `.env` and `google_credentials.json`. Both are ignored by git, so never commit them.
