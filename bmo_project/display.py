"""Full-screen BMO face renderer (pygame, main thread, 30 FPS).

- All PNGs are loaded once with ``.convert()``; nothing is decoded per frame.
- Faces the project has no art for yet (sad, angry, fearful, disgusted,
  surprised, concerned, calm, breathing) are drawn procedurally in the same
  style: mint background, thick black strokes, dark/light green mouth. To swap
  in real art later just drop a PNG with the same name in assets/faces/.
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
from hw.buttons import KEY_EVENTS
from state_manager import Snapshot, StateManager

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
# Renderer
# --------------------------------------------------------------------------
class Display:
    def __init__(self, state: StateManager):
        import pygame as pg
        self.pg = pg
        self.state = state
        pg.init()
        pg.display.set_caption("BMO")
        self.window = self._open_window()
        self.canvas = pg.Surface((W, H)).convert()
        self.faces: Dict[str, "pg.Surface"] = self._load_faces()
        self.font_big = pg.font.Font(None, 72)
        self.font = pg.font.Font(None, 36)
        self.font_small = pg.font.Font(None, 26)
        self.close_btn = CloseButton()
        self.clock = pg.time.Clock()
        self._next_blink = time.monotonic() + random.uniform(config.BLINK_MIN_S, config.BLINK_MAX_S)
        self._blink_until = 0.0
        self._fps_frames, self._fps_t0 = 0, time.monotonic()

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

    # ------------------------------------------------------------- input
    def _to_canvas(self, x: float, y: float) -> Tuple[float, float]:
        ww, wh = self.window.get_size()
        scale = min(ww / W, wh / H)
        ox, oy = (ww - W * scale) / 2, (wh - H * scale) / 2
        return (x - ox) / scale, (y - oy) / scale

    def _tap(self, pos) -> bool:
        if self.close_btn.hit(pos):
            if self.close_btn.tap():
                return True
        return False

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
            if s.mouth_level > 0.08:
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
        if s.caption and now < s.caption_until and s.mode != "breathing":
            self._banner(s.caption, y=H - 34, small=True)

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
        face = self.choose_face(s, now)
        if face is None:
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
