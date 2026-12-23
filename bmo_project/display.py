"""Full-screen BMO face renderer (pygame, main thread, 30 FPS).

- All PNGs are loaded once with ``.convert()``; nothing is decoded per frame.
- Faces the project has no art for yet (sad, angry, fearful, disgusted,
  surprised, concerned, calm, breathing) are drawn procedurally in the same
  style: mint background, thick black strokes, dark/light green mouth. To swap
  in real art later just drop a PNG with the same name in assets/faces/.
- The two mini-games (games.py) are drawn here too, using the art in
  assets/game/ (config.GAME_ART); each image falls back to simple drawn
  shapes if its file is missing. Art is trimmed and scaled once, never per
  frame. BMO
  Jump's physics is stepped on this thread every frame (it must be smooth);
  rock-paper-scissors is driven by the voice thread and only drawn here.
  Touch is mapped to the same input names as the buttons (game_tap_input).
- Everything is drawn on an 800x480 canvas and scaled to the window, so the
  Waveshare 4.3" panel, a fullscreen Wayland surface and a laptop window all
  behave the same. Touch (FINGERDOWN over DSI) and mouse are both handled.
"""
from __future__ import annotations

import logging
import math
import random
import time
from typing import Callable, Dict, Optional, Tuple

import config
from games import BUTTON_MOVES, DRAW, FLYING, LOSE, WIN, RunnerGame
from hw.buttons import KEY_EVENTS
from state_manager import EventType, Snapshot, StateManager

log = logging.getLogger(__name__)

W, H = config.SCREEN_SIZE
EYE_L, EYE_R, MOUTH = (200, 170), (598, 170), (400, 238)
STROKE = 10

# file names in assets/faces/ (see README for the mapping from the original art)
PNG_FACES = ["loading_1", "loading_2", "loading_3", "idle", "idle_blink", "happy",
             "talk_open", "talk_open_blink", "listening", "thinking", "camera", "error"]

# How BMO reacts in idle to the user's (smoothed) emotion - from the main-loop diagram.
REACTION_FACE = {
    "happy": "happy", "neutral": "idle", "sad": "concerned", "angry": "calm",
    "fearful": "concerned", "surprised": "surprised", "disgusted": "idle",
}
# B2 "show my emotion": mirror the user's face.
MIRROR_FACE = {
    "happy": "happy", "neutral": "idle", "sad": "sad", "angry": "angry",
    "fearful": "fearful", "surprised": "surprised", "disgusted": "disgusted",
}


# --------------------------------------------------------------------------
# Close button logic (pure, unit-tested)
# --------------------------------------------------------------------------

class MouthFlap:
    """Turns BMO's speech loudness into a natural open/close mouth.

    The level arrives every ~20 ms and jumps around, so opening on any loud
    block made the mouth flicker. Two thresholds (open when clearly loud,
    close only when clearly quiet) plus a minimum time in each position give
    a steady flap at roughly syllable speed."""

    OPEN_AT, CLOSE_AT = 0.10, 0.04      # hysteresis on the 0-1 level
    MIN_OPEN_S, MIN_CLOSED_S = 0.09, 0.07

    def __init__(self):
        self.open = False
        self.changed = 0.0

    def update(self, level: float, now: float) -> bool:
        held = now - self.changed
        if self.open:
            if level < self.CLOSE_AT and held >= self.MIN_OPEN_S:
                self.open, self.changed = False, now
        elif level > self.OPEN_AT and held >= self.MIN_CLOSED_S:
            self.open, self.changed = True, now
        return self.open

class CloseButton:
    """Tap X -> 'Tap X again to close BMO' -> second tap within 3 s closes."""

    def __init__(self, confirm_s: float = config.CLOSE_CONFIRM_S,
                 clock: Callable[[], float] = time.monotonic):
        self.confirm_s = confirm_s
        self.clock = clock
        self.armed_at: Optional[float] = None
        s = config.CLOSE_BUTTON_SIZE
        self.rect = (W - s, 0, s, s)

    def hit(self, pos: Tuple[float, float]) -> bool:
        x, y, w, h = self.rect
        return x <= pos[0] < x + w and y <= pos[1] < y + h

    def armed(self) -> bool:
        if self.armed_at is not None and self.clock() - self.armed_at > self.confirm_s:
            self.armed_at = None  # timed out -> X resets
        return self.armed_at is not None

    def tap(self) -> bool:
        """Returns True when BMO should close."""
        if self.armed():
            return True
        self.armed_at = self.clock()
        return False


# --------------------------------------------------------------------------
# Procedural faces
# --------------------------------------------------------------------------
def _blank(pg):
    s = pg.Surface((W, H)).convert()
    s.fill(config.BG_COLOR)
    return s


def _dot_eyes(pg, s, rx=17, ry=24, dy=0):
    for cx, cy in (EYE_L, EYE_R):
        pg.draw.ellipse(s, config.INK, (cx - rx, cy + dy - ry, rx * 2, ry * 2))


def _arc(pg, s, center, w, h, up: bool, width=STROKE):
    """Smile (up=False -> U shape) or frown (up=True -> n shape)."""
    cx, cy = center
    rect = pg.Rect(cx - w // 2, cy - h // 2, w, h)
    if up:
        pg.draw.arc(s, config.INK, rect, 0, math.pi, width)
    else:
        pg.draw.arc(s, config.INK, rect, math.pi, 2 * math.pi, width)


def _brows(pg, s, inner_dy: int, outer_dy: int):
    """inner_dy < outer_dy => worried/sad; inner_dy > outer_dy => angry."""
    (lx, ly), (rx, ry) = EYE_L, EYE_R
    base = -62
    pg.draw.line(s, config.INK, (lx - 40, ly + base + outer_dy), (lx + 35, ly + base + inner_dy), STROKE)
    pg.draw.line(s, config.INK, (rx - 35, ry + base + inner_dy), (rx + 40, ry + base + outer_dy), STROKE)


def _o_mouth(pg, s, center, rw, rh):
    cx, cy = center
    rect = pg.Rect(cx - rw, cy - rh, rw * 2, rh * 2)
    pg.draw.ellipse(s, config.MOUTH_DARK, rect)
    pg.draw.ellipse(s, config.INK, rect, STROKE - 2)


def _wavy(pg, s, center, width=120, amp=8, waves=2):
    cx, cy = center
    pts = [(cx - width // 2 + i, cy + amp * math.sin(i / width * waves * 2 * math.pi))
           for i in range(0, width + 1, 4)]
    pg.draw.lines(s, config.INK, False, pts, STROKE - 2)


def draw_procedural(pg, name: str):
    s = _blank(pg)
    if name == "sad":
        _dot_eyes(pg, s, dy=8)
        _brows(pg, s, inner_dy=-8, outer_dy=14)
        _arc(pg, s, (MOUTH[0], MOUTH[1] + 22), 110, 50, up=True)
    elif name == "angry":
        _dot_eyes(pg, s, ry=20, dy=6)
        _brows(pg, s, inner_dy=18, outer_dy=-6)
        _arc(pg, s, (MOUTH[0], MOUTH[1] + 22), 120, 36, up=True)
    elif name == "fearful":
        for cx, cy in (EYE_L, EYE_R):
            pg.draw.circle(s, config.INK, (cx, cy), 30, STROKE - 2)
            pg.draw.circle(s, config.INK, (cx, cy + 4), 10)
        _brows(pg, s, inner_dy=-14, outer_dy=6)
        _wavy(pg, s, (MOUTH[0], MOUTH[1] + 12), width=110, amp=7, waves=3)
    elif name == "disgusted":
        for cx, cy in (EYE_L, EYE_R):
            pg.draw.line(s, config.INK, (cx - 26, cy), (cx + 26, cy), STROKE)
        _brows(pg, s, inner_dy=10, outer_dy=0)
        _wavy(pg, s, (MOUTH[0] + 20, MOUTH[1] + 10), width=120, amp=10, waves=1)
    elif name == "surprised":
        _dot_eyes(pg, s, rx=22, ry=32)
        _o_mouth(pg, s, (MOUTH[0], MOUTH[1] + 18), 34, 42)
    elif name == "concerned":  # BMO's soft reaction when the user is sad
        _dot_eyes(pg, s, dy=4)
        _brows(pg, s, inner_dy=-6, outer_dy=10)
        pg.draw.line(s, config.INK, (MOUTH[0] - 40, MOUTH[1] + 8), (MOUTH[0] + 40, MOUTH[1] + 8), STROKE)
    elif name == "calm":  # BMO's gentle reaction when the user is angry
        for c in (EYE_L, EYE_R):
            _arc(pg, s, c, 60, 34, up=False)  # closed, relaxed eyes
        _arc(pg, s, MOUTH, 80, 34, up=False)
    else:  # generic idle fallback if a PNG is missing
        _dot_eyes(pg, s)
        _arc(pg, s, MOUTH, 110, 60, up=False)
    return s


PROCEDURAL = ["sad", "angry", "fearful", "disgusted", "surprised", "concerned", "calm"]


# --------------------------------------------------------------------------
# Game screens: layout (pure, shared by drawing and touch hit-testing)
# --------------------------------------------------------------------------
Rect = Tuple[int, int, int, int]
GAME_ICON_RECT: Rect = (W - 66, H - 66, 56, 56)      # idle: opens the game picker
PICKER_RECTS: Dict[str, Rect] = {"runner": (80, 140, 300, 190), "rps": (420, 140, 300, 190)}
RPS_CARD_RECTS: Dict[str, Rect] = {                  # D-pad name -> card
    "left": (60, 120, 200, 200), "up": (300, 120, 200, 200), "right": (540, 120, 200, 200)}
OVER_BUTTONS: Dict[str, Rect] = {"a": (170, 360, 220, 72), "quit": (410, 360, 220, 72)}

BODY_TEAL = (88, 180, 160)   # BMO's body colour for the little runner
SCREEN_MINT = config.BG_COLOR
BOOK_COLOURS = [(214, 96, 86), (86, 132, 214), (232, 190, 80), (120, 170, 90)]
PAPER_WHITE = (248, 248, 242)
ROCK_GREY = (140, 146, 138)
BUTTON_RED, BUTTON_GREEN = (226, 92, 84), (96, 186, 110)
GRASS_DARK = (52, 98, 78)   # grass tufts on the Jump background's green ground
RUNNER_SPRITE_H = 92        # BMO-on-skateboard height (hitbox is 56x64; feet on the ground)
BG_SCROLL = 0.2             # background moves at 1/5 of ground speed (parallax)
DUCK_TAP_Y = 360            # BMO Jump touch: tap below this line (the grass) = duck
LEVEL_FLASH_S = 1.5         # how long "Level N!" stays up
SPRITE_MAX_H = 320          # game sprites are shrunk to this height once at load


def hit(rect: Rect, pos: Tuple[float, float]) -> bool:
    x, y, w, h = rect
    return x <= pos[0] < x + w and y <= pos[1] < y + h


def game_tap_input(s: Snapshot, pos: Tuple[float, float]) -> Optional[str]:
    """Touch during a game -> the same input name a button would give."""
    if s.game_phase == "over":
        for name, rect in OVER_BUTTONS.items():
            if hit(rect, pos):
                return name
        return None
    if s.game_kind == "runner":  # tap the grass to duck, anywhere else to jump
        return "down" if pos[1] >= DUCK_TAP_Y else "a"
    if s.game_kind == "rps" and s.game_phase == "choose":
        for name, rect in RPS_CARD_RECTS.items():
            if hit(rect, pos):
                return name
    return None


# --------------------------------------------------------------------------
# Renderer
# --------------------------------------------------------------------------
class Display:
    def __init__(self, state: StateManager):
        import pygame as pg
        self.pg = pg
        self.state = state
        self.mouth = MouthFlap()
        # Only the screen and fonts: pg.init() would also start pygame's mixer,
        # which (through PipeWire on the Pi) takes the voiceHAT's playback side
        # and leaves AudioIO with no speaker. All sound goes through AudioIO.
        pg.display.init()
        pg.font.init()
        pg.display.set_caption("BMO")
        if config.APP_ICON.exists():  # taskbar / window icon (must be set before set_mode)
            try:
                pg.display.set_icon(pg.image.load(str(config.APP_ICON)))
            except pg.error:
                log.warning("could not load app icon %s", config.APP_ICON.name)
        self.window = self._open_window()
        self.canvas = pg.Surface((W, H)).convert()
        self.faces: Dict[str, "pg.Surface"] = self._load_faces()
        self.art: Dict[str, "pg.Surface"] = self._load_game_art()
        self._art_cache: Dict[Tuple[str, int, int], "pg.Surface"] = {}
        self.font_big = pg.font.Font(None, 72)
        self.font = pg.font.Font(None, 36)
        self.font_small = pg.font.Font(None, 26)
        self.close_btn = CloseButton()
        self.clock = pg.time.Clock()
        self._next_blink = time.monotonic() + random.uniform(config.BLINK_MIN_S, config.BLINK_MAX_S)
        self._blink_until = 0.0
        self._fps_frames, self._fps_t0 = 0, time.monotonic()
        self.runner: Optional[RunnerGame] = None  # BMO Jump, stepped every frame
        self._runner_id = -1
        self._runner_t = 0.0
        self._level_flash_until = 0.0  # "Level N!" banner
        self._picker_until = 0.0  # on-screen game picker open until this time

    def _open_window(self):
        pg = self.pg
        if config.IS_PI:
            pg.mouse.set_visible(False)
        if config.FULLSCREEN:
            try:
                return pg.display.set_mode((0, 0), pg.FULLSCREEN)
            except pg.error as exc:  # Wayland/labwc quirks: borderless fallback
                log.warning("fullscreen failed (%s); using borderless window", exc)
                return pg.display.set_mode((W, H), pg.NOFRAME)
        return pg.display.set_mode((W, H))

    def _load_faces(self):
        pg = self.pg
        faces = {}
        for name in PNG_FACES + PROCEDURAL:
            path = config.FACES_DIR / f"{name}.png"
            if path.exists():
                img = pg.image.load(str(path)).convert()
                if img.get_size() != (W, H):
                    img = pg.transform.smoothscale(img, (W, H))
                faces[name] = img
            elif name in PROCEDURAL:
                faces[name] = draw_procedural(pg, name)
            else:
                log.warning("missing face asset %s - using fallback", path.name)
                faces[name] = draw_procedural(pg, "fallback")
        return faces

    def _load_game_art(self):
        """Load the game PNGs once. Sprites are trimmed to their visible pixels
        (the originals are 1920x1080 with wide transparent margins). The
        background is scaled to cover 800x480, then put next to a mirrored
        copy so it can scroll forever with no visible seam."""
        pg = self.pg
        art = {}
        files = dict(config.GAME_ART)
        self.obstacle_skins: Dict[str, list] = {}  # kind -> art keys of its pictures
        for kind, names in config.OBSTACLE_ART.items():
            for i, fname in enumerate(names):
                files[f"ob_{kind}_{i}"] = fname
        for key, fname in files.items():
            path = config.GAME_DIR / fname
            if not path.exists():
                log.warning("missing game art %s - drawing a stand-in", fname)
                continue
            try:
                img = pg.image.load(str(path))
            except pg.error:
                log.exception("could not load game art %s", fname)
                continue
            if key.startswith("ob_"):
                self.obstacle_skins.setdefault(key[3:].rsplit("_", 1)[0], []).append(key)
            if key == "background":
                img = img.convert()
                iw, ih = img.get_size()
                scale = max(W / iw, H / ih)
                sw, sh = max(W, round(iw * scale)), max(H, round(ih * scale))
                img = pg.transform.smoothscale(img, (sw, sh))
                view = img.subsurface(((sw - W) // 2, (sh - H) // 2, W, H))
                strip = pg.Surface((2 * W, H)).convert()
                strip.blit(view, (0, 0))
                strip.blit(pg.transform.flip(view, True, False), (W, 0))
                art[key] = strip
            else:
                img = img.convert_alpha()
                img = img.subsurface(img.get_bounding_rect())
                iw, ih = img.get_size()
                if ih > SPRITE_MAX_H:  # no sprite is drawn bigger: saves RAM on the Pi
                    img = pg.transform.smoothscale(img, (round(iw * SPRITE_MAX_H / ih), SPRITE_MAX_H))
                art[key] = img.copy()
        if "bmo_stand" in art:
            art["bmo_bump"] = pg.transform.rotate(art["bmo_stand"], 18)  # tipped back
            if "bmo_duck" not in art:  # no ducking picture yet: squash the standing one
                sw, sh = art["bmo_stand"].get_size()
                art["bmo_duck"] = pg.transform.smoothscale(art["bmo_stand"],
                                                           (round(sw * 1.2), round(sh * 0.58)))
        return art

    def _fit(self, key: str, box_w: int, box_h: int):
        """Art scaled to fit inside box_w x box_h (aspect kept), cached so each
        size is only scaled once. None if that art is missing."""
        src = self.art.get(key)
        if src is None:
            return None
        cached = self._art_cache.get((key, box_w, box_h))
        if cached is None:
            sw, sh = src.get_size()
            k = min(box_w / sw, box_h / sh)
            cached = self.pg.transform.smoothscale(src, (max(1, round(sw * k)),
                                                         max(1, round(sh * k))))
            self._art_cache[(key, box_w, box_h)] = cached
        return cached

    # ------------------------------------------------------------- input
    def _to_canvas(self, x: float, y: float) -> Tuple[float, float]:
        ww, wh = self.window.get_size()
        scale = min(ww / W, wh / H)
        ox, oy = (ww - W * scale) / 2, (wh - H * scale) / 2
        return (x - ox) / scale, (y - oy) / scale

    def _tap(self, pos) -> bool:
        if self.close_btn.hit(pos):
            return self.close_btn.tap()
        s = self.state.snapshot()
        if s.mode == "game":
            name = game_tap_input(s, pos)
            if name is not None:
                self.state.post_game_input(name)
        elif self._picker_open(s):
            for kind, rect in PICKER_RECTS.items():
                if hit(rect, pos):
                    self.state.post_event(EventType.GAME, kind)
            self._picker_until = 0.0  # a tap anywhere else cancels
        elif s.mode == "idle" and hit(GAME_ICON_RECT, pos):
            self._picker_until = time.monotonic() + config.GAME_MENU_TIMEOUT_S
        return False

    def _picker_open(self, s: Snapshot) -> bool:
        return s.mode == "idle" and time.monotonic() < self._picker_until

    def handle_input(self) -> bool:
        """Returns True if BMO should close."""
        pg = self.pg
        close = False
        for e in pg.event.get():
            if e.type == pg.QUIT:
                close = True
            elif e.type == pg.KEYDOWN:
                if e.key == pg.K_ESCAPE:
                    close = True
                elif e.key == pg.K_g and self.state.mode == "idle":
                    self._picker_until = time.monotonic() + config.GAME_MENU_TIMEOUT_S
                else:
                    etype = KEY_EVENTS.get(pg.key.name(e.key))
                    if etype is not None:
                        self.state.post_event(etype, "key")
            elif e.type == pg.FINGERDOWN:
                ww, wh = self.window.get_size()
                close |= self._tap(self._to_canvas(e.x * ww, e.y * wh))
            elif e.type == pg.MOUSEBUTTONDOWN and e.button == 1:
                if getattr(e, "touch", False):
                    continue  # SDL synthesises mouse events from touch; FINGERDOWN handled it
                close |= self._tap(self._to_canvas(*e.pos))
        return close

    # ----------------------------------------------------------- drawing
    def _blinking(self, now: float) -> bool:
        if now >= self._next_blink:
            self._blink_until = now + config.BLINK_DURATION_S
            self._next_blink = now + random.uniform(config.BLINK_MIN_S, config.BLINK_MAX_S)
        return now < self._blink_until

    def choose_face(self, s: Snapshot, now: float) -> Optional[str]:
        """Return a face name, or None for modes drawn dynamically."""
        if s.mode == "loading":
            idx = int(now / config.LOADING_FRAME_S) % 3
            return f"loading_{idx + 1}"
        if s.mode == "game":
            return None  # drawn by _draw_game (B4 is a game button here)
        if not s.face_enabled:
            return "idle"  # B4: static face, no animation
        if s.mode == "error":
            return "error"
        if s.mode == "breathing":
            return None
        if s.mode == "listening":
            return "listening"
        if s.mode == "thinking":
            return "thinking"
        if s.mode == "showing_emotion":
            if now - s.show_emotion_started < 1.2:
                return "camera"
            return MIRROR_FACE.get(s.emotion, "idle")
        blink = self._blinking(now)
        if s.mode == "talking":
            if self.mouth.update(s.mouth_level, now):
                return "talk_open_blink" if blink else "talk_open"
            return "idle_blink" if blink else "idle"
        if s.mode == "checkin":
            return "concerned"
        if now < s.pet_until:
            return "happy"
        face = REACTION_FACE.get(s.emotion, "idle")
        if face == "idle" and blink:
            return "idle_blink"
        return face

    def _draw_breathing(self, s: Snapshot, now: float) -> None:
        pg = self.pg
        c = self.canvas
        c.fill(config.BG_COLOR)
        total = sum(d for _, d in config.BREATHING_PATTERN)
        t = (now - s.breathing_started) % total
        rmin, rmax = 70, 190
        label, r = "", rmin
        for name, dur in config.BREATHING_PATTERN:
            if t < dur:
                p = t / dur
                ease = 0.5 - 0.5 * math.cos(math.pi * p)
                if name == "Breathe in":
                    r = rmin + (rmax - rmin) * ease
                elif name == "Hold":
                    r = rmax
                else:
                    r = rmax - (rmax - rmin) * ease
                label = name
                break
            t -= dur
        pg.draw.circle(c, config.MOUTH_LIGHT, (W // 2, H // 2 - 10), int(r))
        pg.draw.circle(c, config.INK, (W // 2, H // 2 - 10), int(r), STROKE - 2)
        txt = self.font_big.render(label, True, config.INK)
        c.blit(txt, txt.get_rect(center=(W // 2, H - 40)))

    # ------------------------------------------------------------- games
    def _step_runner(self, s: Snapshot, now: float) -> None:
        """Advance BMO Jump one frame (main thread, so motion stays smooth)."""
        if s.game_kind != "runner":
            self.runner = None
            return
        if self.runner is None or self._runner_id != s.game_id:
            self.runner = RunnerGame()  # new game or "play again"
            self._runner_id, self._runner_t = s.game_id, now
        dt, self._runner_t = now - self._runner_t, now
        if s.game_phase not in ("ready", "playing"):
            return  # "over": frozen; the voice thread handles play-again
        g = self.runner
        for name in self.state.poll_game_inputs():
            if name == "quit":
                self.state.finish_runner(g.score, quit=True)
                return
            if name in ("a", "b", "up") and g.jump():
                self.state.post_game_sound("jump")
            elif name == "down":
                g.duck()
        events = g.update(dt)
        if "levelup" in events:
            self._level_flash_until = now + LEVEL_FLASH_S
            if "milestone" not in events:
                self.state.post_game_sound("point")
        for ev in events:
            if ev == "milestone":
                self.state.post_game_sound("point")
            elif ev == "crash":
                self.state.post_game_sound("bump")
                self.state.finish_runner(g.score)
                return
        if g.phase == "playing" and s.game_phase == "ready":
            self.state.set(game_phase="playing")

    def _draw_game(self, s: Snapshot, now: float) -> None:
        self.canvas.fill(config.BG_COLOR)
        if s.game_kind == "runner" and self.runner is not None:
            self._draw_runner(s, now)
        elif s.game_kind == "rps":
            self._draw_rps(s, now)

    def _draw_runner(self, s: Snapshot, now: float) -> None:
        pg, c, g = self.pg, self.canvas, self.runner
        gy = RunnerGame.GROUND_Y
        bg = self.art.get("background")
        if bg is not None:
            # scenery drifts slowly (parallax); grass tufts move at ground speed
            off = int(g.distance * BG_SCROLL) % (2 * W)
            c.blit(bg, (-off, 0))
            c.blit(bg, (2 * W - off, 0))
            for i in range(10):
                x = int((i * 89 - g.distance) % (W + 40) - 20)
                y = gy + 22 + (i % 3) * 18
                for dx, lean in ((-5, -4), (0, 0), (5, 4)):
                    pg.draw.line(c, GRASS_DARK, (x + dx, y), (x + dx + lean, y - 9), 2)
        else:
            # stand-in: soft clouds (parallax), ground line + scrolling pebbles
            for cx0, cy in ((150, 130), (480, 165), (760, 120)):
                cx = (cx0 - g.distance * 0.15) % (W + 160) - 80
                for dx, r in ((-26, 18), (0, 26), (26, 18)):
                    pg.draw.circle(c, (236, 248, 242), (int(cx + dx), cy), r)
            pg.draw.line(c, config.INK, (0, gy), (W, gy), 4)
            for i in range(12):
                x = (i * 97 - g.distance) % (W + 40) - 20
                pg.draw.line(c, config.INK, (int(x), gy + 14 + (i % 3) * 9),
                             (int(x) + 10 + (i % 2) * 8, gy + 14 + (i % 3) * 9), 3)
        for ob in g.obstacles:
            self._draw_obstacle(ob, now)
        self._draw_mini_bmo(g, now)

        # HUD (kept clear of the X button in the top-right)
        txt = self.font_big.render(f"{g.score:05d}", True, config.INK)
        c.blit(txt, txt.get_rect(center=(W // 2, 40)))
        best = self.font_small.render(f"Level {g.level}      Best {max(s.runner_best, 0)}",
                                      True, config.INK)
        c.blit(best, best.get_rect(center=(W // 2, 78)))
        if s.game_phase == "ready":
            self._banner("Red or tap: jump.   Down or tap the grass: duck.", y=190)
            self._banner("Green button: stop", y=240, small=True)
        elif s.game_phase == "playing" and now < self._level_flash_until:
            self._banner(f"Level {g.level}!", y=170)
        elif (s.game_phase == "playing" and g.ducks == 0
              and any(ob.kind == FLYING and ob.x < W for ob in g.obstacles)):
            self._banner("Duck! Press down or tap the grass", y=170)  # first flyer only
        elif s.game_phase == "over" and not s.game_quit:
            self._panel(f"BMO bumped!   Score {s.game_score}",
                        "New high score!" if s.game_new_best else "")
            self._over_buttons()

    def _draw_obstacle(self, ob, now: float) -> None:
        """The obstacle's picture, a little bigger than its hitbox (the hitbox
        is forgiving) and centred on it. Flyers bob and cast a shadow, so it
        is easy to see they are off the ground."""
        pg, c = self.pg, self.canvas
        x, y, w, h = (int(v) for v in RunnerGame.obstacle_rect(ob))
        skins = self.obstacle_skins.get(ob.kind)
        if skins:
            sprite = self._fit(skins[ob.skin % len(skins)], 3 * w, h + 12)
            bottom = y + h + 3
            if ob.lift:  # float a little above the hitbox so a good duck looks clear
                bottom = y + h - 6
                shadow = pg.Surface((w, 10), pg.SRCALPHA)
                pg.draw.ellipse(shadow, (0, 0, 0, 45), shadow.get_rect())
                c.blit(shadow, shadow.get_rect(center=(x + w // 2, RunnerGame.GROUND_Y + 2)))
                bottom += int(2 * math.sin(now * 5 + ob.skin))
            c.blit(sprite, sprite.get_rect(midbottom=(x + w // 2, bottom)))
            return
        if ob.kind == FLYING:  # stand-in: a purple puff
            for dx, dy, r in ((-14, 6, 18), (14, 6, 18), (0, -6, 22)):
                centre = (x + w // 2 + dx, y + h // 2 + dy)
                pg.draw.circle(c, (196, 150, 220), centre, r)
                pg.draw.circle(c, config.INK, centre, r, 3)
        else:  # stand-in: a stack of books
            n = max(1, h // 16)
            bh = h / n
            for i in range(n):
                off = 3 if i % 2 else -3
                r = (x + off, int(y + h - (i + 1) * bh), w, int(bh) + 1)
                pg.draw.rect(c, BOOK_COLOURS[i % len(BOOK_COLOURS)], r, border_radius=3)
                pg.draw.rect(c, config.INK, r, 3, border_radius=3)

    def _draw_mini_bmo(self, g: RunnerGame, now: float) -> None:
        """BMO on a skateboard: standing art on the ground, jumping art in the
        air, tipped back after a bump. Drawn centred on the hitbox with the
        wheels on the ground line."""
        pg, c = self.pg, self.canvas
        x, y, w, h = (int(v) for v in g.player_rect())
        if g.phase == "over":
            key, sh = "bmo_bump", RUNNER_SPRITE_H
        elif not g.on_ground:
            key, sh = "bmo_jump", RUNNER_SPRITE_H
        elif g.ducking:
            key, sh = "bmo_duck", int(RUNNER_SPRITE_H * 0.5)
        else:
            key, sh = "bmo_stand", RUNNER_SPRITE_H
        sprite = self._fit(key, 2 * RUNNER_SPRITE_H, sh)
        if sprite is None:
            self._draw_mini_bmo_shapes(g, x, y, w, h)
            return
        # shadow on the grass: shrinks as BMO rises
        lift = min(1.0, g.y / 160)
        sw = int(64 * (1 - 0.5 * lift))
        shadow = pg.Surface((sw, 12), pg.SRCALPHA)
        pg.draw.ellipse(shadow, (0, 0, 0, int(70 * (1 - 0.6 * lift))), shadow.get_rect())
        c.blit(shadow, shadow.get_rect(center=(x + w // 2, RunnerGame.GROUND_Y + 2)))
        # a little skateboard rumble while rolling
        bump = 1 if g.on_ground and g.phase == "playing" and int(g.distance / 24) % 2 else 0
        c.blit(sprite, sprite.get_rect(midbottom=(x + w // 2, y + h + 4 - bump)))

    def _draw_mini_bmo_shapes(self, g: RunnerGame, x: int, y: int, w: int, h: int) -> None:
        """Stand-in little BMO (teal body, face screen) if the sprite art is missing."""
        pg, c = self.pg, self.canvas
        # legs: alternate while running, tucked while in the air
        if g.on_ground and g.phase == "playing":
            step = int(g.distance / 18) % 2
            legs = ((x + 14, 8 if step else 2), (x + w - 14, 2 if step else 8))
        else:
            legs = ((x + 14, 4), (x + w - 14, 4))
        for lx, ll in legs:
            pg.draw.line(c, config.INK, (lx, y + h - 2), (lx, y + h + ll), 4)
        body = (x, y, w, h - 4)
        pg.draw.rect(c, BODY_TEAL, body, border_radius=8)
        pg.draw.rect(c, config.INK, body, 3, border_radius=8)
        screen = (x + 7, y + 7, w - 14, 28)
        pg.draw.rect(c, SCREEN_MINT, screen, border_radius=4)
        pg.draw.rect(c, config.INK, screen, 2, border_radius=4)
        if g.phase == "over":  # x_x eyes on a bump
            for ex in (x + 18, x + w - 18):
                pg.draw.line(c, config.INK, (ex - 4, y + 14), (ex + 4, y + 22), 2)
                pg.draw.line(c, config.INK, (ex + 4, y + 14), (ex - 4, y + 22), 2)
        else:
            for ex in (x + 18, x + w - 18):
                pg.draw.circle(c, config.INK, (ex, y + 18), 3)
            pg.draw.arc(c, config.INK, (x + w // 2 - 7, y + 20, 14, 10), math.pi, 2 * math.pi, 2)
        pg.draw.circle(c, BUTTON_RED, (x + w - 14, y + 46), 5)          # BMO's buttons
        pg.draw.line(c, config.INK, (x + 10, y + 46), (x + 22, y + 46), 3)
        pg.draw.line(c, config.INK, (x + 16, y + 40), (x + 16, y + 52), 3)

    def _draw_rps(self, s: Snapshot, now: float) -> None:
        c = self.canvas
        head = self.font_big.render(f"You  {s.rps_user_wins} - {s.rps_bmo_wins}  BMO",
                                    True, config.INK)
        c.blit(head, head.get_rect(center=(W // 2, 52)))
        if s.game_phase == "choose":
            for name, rect in RPS_CARD_RECTS.items():
                lift = int(4 * math.sin(now * 3 + rect[0]))  # gentle bob
                x, y, w, h = rect
                self._card((x, y + lift, w, h))
                self._draw_move(BUTTON_MOVES[name], (x + w // 2, y + lift + 88), 110)
                lbl = self.font.render(BUTTON_MOVES[name].capitalize(), True, config.INK)
                c.blit(lbl, lbl.get_rect(center=(x + w // 2, y + lift + h - 26)))
                self._arrow(name, (x + w // 2, y + h + 40))
            say = " or say it!" if s.online and not s.muted else "!"
            hint = self.font_small.render(f"Pick with the D-pad, tap a card{say}",
                                          True, config.INK)
            c.blit(hint, hint.get_rect(center=(W // 2, H - 34)))
            return
        if s.rps_user and s.rps_bmo:  # reveal (also behind the final result)
            for who, move, cx in (("You", s.rps_user, 230), ("BMO", s.rps_bmo, 570)):
                self._card((cx - 110, 100, 220, 210))
                self._draw_move(move, (cx, 195), 120)
                lbl = self.font.render(who, True, config.INK)
                c.blit(lbl, lbl.get_rect(center=(cx, 290)))
            vs = self.font_big.render("vs", True, config.INK)
            c.blit(vs, vs.get_rect(center=(W // 2, 205)))
        if s.game_phase == "reveal":
            msg = {WIN: "You win!", LOSE: "BMO wins!", DRAW: "Draw!"}.get(s.rps_result, "")
            txt = self.font_big.render(msg, True, config.INK)
            c.blit(txt, txt.get_rect(center=(W // 2, 370)))
        elif s.game_phase == "over":
            if s.rps_user_wins > s.rps_bmo_wins:
                msg = "You win the game!"
            elif s.rps_bmo_wins > s.rps_user_wins:
                msg = "BMO wins the game!"
            else:
                msg = "It's a tie!"
            self._panel(msg, "")
            self._over_buttons()

    def _draw_move(self, move: str, center, size: int) -> None:
        pg, c = self.pg, self.canvas
        cx, cy = center
        img = self._fit(move, size, size)
        if img is not None:
            c.blit(img, img.get_rect(center=(int(cx), int(cy))))
            return
        r = size // 2  # stand-in shapes if the art is missing
        if move == "rock":
            pts = [(cx + r * 0.8 * math.cos(a) * (1 + 0.12 * math.sin(3 * a)),
                    cy + r * 0.62 * math.sin(a) * (1 + 0.1 * math.cos(2 * a)))
                   for a in [i * 2 * math.pi / 12 for i in range(12)]]
            pg.draw.polygon(c, ROCK_GREY, pts)
            pg.draw.polygon(c, config.INK, pts, 5)
            pg.draw.lines(c, config.INK, False, [(cx + r * .2, cy - r * .5), (cx + r * .3, cy - r * .2),
                                                  (cx + r * .5, cy - r * .1)], 3)  # a crack
        elif move == "paper":
            w, h = int(r * 1.3), int(r * 1.6)
            x, y = cx - w // 2, cy - h // 2
            fold = r // 3
            pts = [(x, y), (x + w - fold, y), (x + w, y + fold), (x + w, y + h), (x, y + h)]
            pg.draw.polygon(c, PAPER_WHITE, pts)
            pg.draw.polygon(c, config.INK, pts, 4)
            pg.draw.lines(c, config.INK, False, [(x + w - fold, y), (x + w - fold, y + fold),
                                                  (x + w, y + fold)], 3)
            for i in range(3):
                ly = y + h * (0.4 + 0.18 * i)
                pg.draw.line(c, config.INK, (x + 10, ly), (x + w - 12, ly), 3)
        else:  # scissors: two crossing blades + red handles
            for sgn in (-1, 1):
                tip = (cx + sgn * r * 0.45, cy - r * 0.85)
                base = (cx - sgn * r * 0.25, cy + r * 0.2)
                pg.draw.line(c, (200, 204, 210), base, tip, 10)
                pg.draw.line(c, config.INK, base, tip, 3)
                hc = (int(cx - sgn * r * 0.38), int(cy + r * 0.5))
                pg.draw.circle(c, BUTTON_RED, hc, int(r * 0.24))
                pg.draw.circle(c, config.INK, hc, int(r * 0.24), 4)
                pg.draw.circle(c, PAPER_WHITE, hc, int(r * 0.1))
            pg.draw.circle(c, config.INK, (cx, int(cy - r * 0.05)), 5)

    def _arrow(self, direction: str, center) -> None:
        cx, cy = center
        s = 14
        pts = {"left": [(cx - s, cy), (cx + s, cy - s), (cx + s, cy + s)],
               "right": [(cx + s, cy), (cx - s, cy - s), (cx - s, cy + s)],
               "up": [(cx, cy - s), (cx - s, cy + s), (cx + s, cy + s)]}[direction]
        self.pg.draw.polygon(self.canvas, config.INK, pts)

    def _card(self, rect) -> None:
        self.pg.draw.rect(self.canvas, (236, 248, 242), rect, border_radius=18)
        self.pg.draw.rect(self.canvas, config.INK, rect, 5, border_radius=18)

    def _panel(self, title: str, sub: str) -> None:
        pg, c = self.pg, self.canvas
        band = pg.Surface((W, 150), pg.SRCALPHA)
        band.fill((255, 255, 255, 190))
        c.blit(band, (0, 190))
        t = self.font_big.render(title, True, config.INK)
        c.blit(t, t.get_rect(center=(W // 2, 240)))
        if sub:
            t2 = self.font.render(sub, True, config.INK)
            c.blit(t2, t2.get_rect(center=(W // 2, 295)))

    def _over_buttons(self) -> None:
        pg, c = self.pg, self.canvas
        for name, label, colour in (("a", "Play again", BUTTON_RED), ("quit", "Stop", BUTTON_GREEN)):
            rect = OVER_BUTTONS[name]
            pg.draw.rect(c, colour, rect, border_radius=16)
            pg.draw.rect(c, config.INK, rect, 4, border_radius=16)
            t = self.font.render(label, True, config.INK)
            c.blit(t, t.get_rect(center=(rect[0] + rect[2] // 2, rect[1] + rect[3] // 2)))

    def _draw_game_icon(self) -> None:
        """Small game-pad button in idle (bottom-right): tap to open the picker."""
        pg, c = self.pg, self.canvas
        x, y, w, h = GAME_ICON_RECT
        icon = self._fit("icon", w, h)
        if icon is not None:
            c.blit(icon, icon.get_rect(center=(x + w // 2, y + h // 2)))
            return
        pg.draw.rect(c, (150, 200, 180), (x + 4, y + 4, w - 8, h - 8), border_radius=10)
        pad = (x + 10, y + 18, w - 20, h - 34)
        pg.draw.rect(c, config.INK, pad, 3, border_radius=8)
        pg.draw.line(c, config.INK, (x + 17, y + 28), (x + 25, y + 28), 3)
        pg.draw.line(c, config.INK, (x + 21, y + 24), (x + 21, y + 32), 3)
        pg.draw.circle(c, BUTTON_RED, (x + w - 20, y + 26), 3)
        pg.draw.circle(c, BUTTON_GREEN, (x + w - 15, y + 31), 3)

    def _draw_picker(self) -> None:
        pg, c = self.pg, self.canvas
        shade = pg.Surface((W, H), pg.SRCALPHA)
        shade.fill((255, 255, 255, 170))
        c.blit(shade, (0, 0))
        t = self.font_big.render("Pick a game!", True, config.INK)
        c.blit(t, t.get_rect(center=(W // 2, 80)))
        for kind, label in (("runner", "BMO Jump"), ("rps", "Rock Paper Scissors")):
            x, y, w, h = PICKER_RECTS[kind]
            self._card((x, y, w, h))
            jumper = self._fit("bmo_jump", w - 40, 110) if kind == "runner" else None
            if jumper is not None:
                c.blit(jumper, jumper.get_rect(center=(x + w // 2, y + 70)))
            elif kind == "runner":
                for i in range(3):  # a little stack of books
                    r = (x + w // 2 - 24 + (3 if i % 2 else -3), y + 92 - i * 18, 48, 18)
                    pg.draw.rect(c, BOOK_COLOURS[i], r, border_radius=3)
                    pg.draw.rect(c, config.INK, r, 3, border_radius=3)
            else:
                self._draw_move("rock", (x + w // 2 - 50, y + 72), 70)
                self._draw_move("scissors", (x + w // 2 + 50, y + 72), 70)
            lbl = self.font.render(label, True, config.INK)
            c.blit(lbl, lbl.get_rect(center=(x + w // 2, y + h - 34)))
        hint = self.font_small.render("Tap a game, or anywhere else to cancel", True, config.INK)
        c.blit(hint, hint.get_rect(center=(W // 2, 390)))

    def _draw_overlays(self, s: Snapshot, now: float) -> None:
        pg, c = self.pg, self.canvas
        # X close button (56 px, top-right)
        x, y, w, h = self.close_btn.rect
        armed = self.close_btn.armed()
        pg.draw.rect(c, (220, 80, 80) if armed else (150, 200, 180), (x + 6, y + 6, w - 12, h - 12),
                     border_radius=10)
        pg.draw.line(c, config.INK, (x + 18, y + 18), (x + w - 18, y + h - 18), 5)
        pg.draw.line(c, config.INK, (x + w - 18, y + 18), (x + 18, y + h - 18), 5)
        if armed:
            self._banner("Tap X again to close BMO", y=90)

        # status badges top-left
        badges = []
        if not s.online:
            badges.append("offline")
        if not s.camera_ok:
            badges.append("no camera")
        if s.battery is not None:
            badges.append(f"{s.battery:.0f}%")
        if not s.face_enabled:
            badges.append("face off")
        if badges:
            txt = self.font_small.render("  ".join(badges), True, config.INK)
            c.blit(txt, (12, 12))
        if now < s.followup_until and s.mode == "listening":
            pulse = 6 + 3 * math.sin(now * 6)
            pg.draw.circle(c, (40, 140, 90), (W // 2, 24), int(pulse))

        # mute icon bottom-left
        if s.muted:
            bx, by = 34, H - 50
            pg.draw.rect(c, config.INK, (bx - 9, by - 22, 18, 30), 4, border_radius=9)
            pg.draw.arc(c, config.INK, (bx - 16, by - 10, 32, 28), math.pi, 2 * math.pi, 4)
            pg.draw.line(c, (200, 40, 40), (bx - 22, by - 26), (bx + 22, by + 20), 5)

        # volume bar
        if now < s.volume_shown_until:
            bw, bh = 300, 22
            bx, by = (W - bw) // 2, H - 70
            pg.draw.rect(c, config.INK, (bx, by, bw, bh), 3, border_radius=8)
            pg.draw.rect(c, config.INK, (bx + 4, by + 4, int((bw - 8) * s.volume / 100), bh - 8),
                         border_radius=6)
            txt = self.font_small.render(f"Volume {s.volume}%", True, config.INK)
            c.blit(txt, txt.get_rect(center=(W // 2, by - 16)))

        if s.mode == "showing_emotion" and now - s.show_emotion_started >= 1.2:
            txt = self.font_big.render(s.emotion.upper(), True, config.INK)
            c.blit(txt, txt.get_rect(center=(W // 2, H - 110)))

        if s.overlay_text:
            self._banner(s.overlay_text, y=H - 110)
        if s.exit_hold_left > 0:  # red + green held: show the countdown
            self._banner(f"Keep holding to close BMO...  {math.ceil(s.exit_hold_left)}",
                         y=H // 2)
        if s.caption and now < s.caption_until and s.mode not in ("breathing", "game"):
            self._banner(s.caption, y=H - 34, small=True)
        if s.mode == "idle":
            self._draw_game_icon()
            if self._picker_open(s):
                self._draw_picker()

    def _banner(self, text: str, y: int, small: bool = False) -> None:
        pg, c = self.pg, self.canvas
        font = self.font_small if small else self.font
        # crude wrap so long captions (helplines) fit 800 px
        words, lines, cur = text.split(), [], ""
        for wd in words:
            trial = f"{cur} {wd}".strip()
            if font.size(trial)[0] > W - 60 and cur:
                lines.append(cur)
                cur = wd
            else:
                cur = trial
        lines.append(cur)
        lines = lines[-3:]
        lh = font.get_linesize()
        top = y - lh * (len(lines) - 1)
        band = pg.Surface((W, lh * len(lines) + 12), pg.SRCALPHA)
        band.fill((255, 255, 255, 150))
        c.blit(band, (0, top - lh // 2 - 6))
        for i, line in enumerate(lines):
            txt = font.render(line, True, config.INK)
            c.blit(txt, txt.get_rect(center=(W // 2, top + i * lh)))

    def draw(self) -> None:
        now = time.monotonic()
        s = self.state.snapshot()
        self._step_runner(s, now)
        face = self.choose_face(s, now)
        if face is None and s.mode == "game":
            self._draw_game(s, now)
        elif face is None:
            self._draw_breathing(s, now)
        else:
            self.canvas.blit(self.faces.get(face, self.faces["idle"]), (0, 0))
        self._draw_overlays(s, now)
        if self.window.get_size() == (W, H):
            self.window.blit(self.canvas, (0, 0))
        else:
            ww, wh = self.window.get_size()
            scale = min(ww / W, wh / H)
            scaled = self.pg.transform.smoothscale(self.canvas, (int(W * scale), int(H * scale)))
            self.window.fill((0, 0, 0))
            self.window.blit(scaled, scaled.get_rect(center=(ww // 2, wh // 2)))
        self.pg.display.flip()

    # -------------------------------------------------------------- loop
    def run(self) -> None:
        """Main-thread loop. Returns when the user closes BMO or stop_event is set."""
        stop = self.state.stop_event
        while not stop.is_set():
            if self.handle_input() or self.state.route_events():
                log.info("close requested")
                return
            self.draw()
            self.clock.tick(config.FPS)
            self._fps_frames += 1
            if time.monotonic() - self._fps_t0 >= 5.0:
                fps = self._fps_frames / (time.monotonic() - self._fps_t0)
                self.state.set(display_fps=round(fps, 1))
                self._fps_frames, self._fps_t0 = 0, time.monotonic()

    def close(self) -> None:
        self.pg.quit()
