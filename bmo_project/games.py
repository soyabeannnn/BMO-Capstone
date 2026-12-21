"""Game rules for BMO's two mini-games (pure logic, no pygame / audio).

1. **BMO Jump** - an endless runner. BMO skateboards along, jumping over
   characters standing in the way and ducking under ones floating past;
   each new level is faster and busier.
   Fully offline. Physics runs on the main (display) thread at 30 FPS, so it
   lives in ``RunnerGame.update(dt)`` and is driven by whoever calls it.
2. **Rock, paper, scissors** - best of three against BMO. The user picks by
   D-pad / touch (works offline) or by voice when online.

Keeping the rules here, with an injectable ``random.Random``, means they are
unit-tested without a screen, and the tests can prove every course the
runner generates is actually beatable (see tests/test_games.py).
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import config

RUNNER = "runner"
RPS = "rps"
GAME_NAMES = {RUNNER: "BMO Jump", RPS: "rock, paper, scissors"}


# ==========================================================================
# BMO Jump (endless runner)
# ==========================================================================
# Obstacle kinds: hitbox (w, h, lift above the ground) and how often each
# appears. Sizes follow the art's names ("1 block", "2 block", ...). Every kind
# appears from level 1 in the same mix; levels change speed and spacing only.
SMALL, MEDIUM, TALL, FLYING = "small", "medium", "tall", "flying"
OBSTACLE_SIZES = {
    SMALL: (40, 48, 0),     # 1 block, on the ground: jump
    MEDIUM: (40, 68, 0),    # 2 blocks: jump
    TALL: (48, 84, 0),      # 3 blocks: jump early
    FLYING: (60, 72, 44),   # floats at head height: duck under (or jump, if fast)
}
OBSTACLE_ODDS = {SMALL: 1.0, MEDIUM: 0.6, FLYING: 0.6, TALL: 0.3}


@dataclass
class Obstacle:
    x: float      # left edge, canvas px
    w: int
    h: int
    kind: str     # SMALL | MEDIUM | TALL | FLYING
    lift: int = 0  # gap under it (FLYING); 0 = standing on the ground
    skin: int = 0  # which picture to draw (display only)


class RunnerGame:
    """Side-scrolling jump-and-duck game on the 800x480 canvas.

    Coordinates: ``x`` grows to the right; ``y`` is the height of BMO's feet
    above the ground line (0 = standing). Units are pixels and seconds.

    Tuning (why these numbers):
    - A jump lasts 2*JUMP_V/GRAVITY = 0.69 s and peaks at 156 px, well above
      the tallest obstacle (84 px).
    - Ducking shrinks BMO to 34 px tall; flying obstacles float 44 px up, so a
      ducked BMO passes under and a standing BMO bumps into them.
    - Difficulty comes from speed and the number of obstacles only (every
      kind, flyers included, appears from level 1). Levels start at 100,
      250, 450, 700 ... points (each 50 points longer than the last; max 10).
      Each level raises the target speed by 50 px/s (300 -> 750; BMO eases
      into it, no jolt) and packs obstacles closer: the minimum gap shrinks
      from ``speed + 200`` px (~1.7 s, roomy for beginners) to
      ``speed * 0.78 + 80`` px (~0.9 s), and long breaks get rarer. The
      floor keeps every course beatable; tests/test_games.py proves it with
      a bot.
    """

    GROUND_Y = 400            # canvas y of the ground line
    PLAYER_X = 120            # BMO's left edge (BMO stays put, the world scrolls)
    PLAYER_W, PLAYER_H = 56, 64
    DUCK_H = 34               # BMO's height while ducking
    DUCK_S = 0.6              # one press of "down" ducks this long (press again to keep ducking)
    FAST_FALL_V = 1100.0      # "down" in the air: drop quickly, then duck
    GRAVITY = 2600.0          # px/s^2
    JUMP_V = 900.0            # px/s upwards at take-off
    START_SPEED = 300.0       # px/s at level 1
    MAX_SPEED = 750.0         # px/s at level 10 (+50 per level)
    SPEED_EASE = 60.0         # px/s^2: how fast BMO speeds up to a new level's speed
    GAP_EASY = (1.0, 200.0)   # min gap = speed * a + b at level 1 ...
    GAP_HARD = (0.78, 80.0)   # ... shrinking to this at level 10 (the fair floor)
    SPREAD_EASY, SPREAD_HARD = 2.0, 1.15  # gaps are min_gap x 1..spread
    FORGIVE = 8               # hitbox shrink per side, so near-misses feel fair
    PX_PER_POINT = 25.0       # score = distance / 25 (about 13 points/s at start)
    MILESTONE = 100           # "ding" every 100 points
    LEVEL_FIRST, LEVEL_GROW = 100, 50  # level 2 at 100 pts, then each level 50 pts longer
    MAX_LEVEL = 10
    SPAWN_X = 820.0           # obstacles appear just off the right edge
    MAX_DT = 0.05             # clamp frame hiccups so nothing tunnels through

    def __init__(self, rng: Optional[random.Random] = None):
        self.rng = rng or random.Random()
        self.phase = "ready"  # ready -> playing -> over
        self.y = 0.0
        self.vy = 0.0
        self.duck_left = 0.0  # seconds of ducking left
        self.ducks = 0        # times the player ducked (for the first-time hint)
        self.speed = self.START_SPEED
        self.distance = 0.0
        self.elapsed = 0.0
        self.obstacles: List[Obstacle] = []
        self._gap_left = 400.0  # distance until the next obstacle spawns
        self._next_milestone = self.MILESTONE

    # ------------------------------------------------------------- queries
    @property
    def score(self) -> int:
        return int(self.distance / self.PX_PER_POINT)

    @classmethod
    def level_start(cls, level: int) -> int:
        """Points needed to reach ``level`` (1 -> 0, 2 -> 100, 3 -> 250, ...)."""
        n = level - 1
        return n * cls.LEVEL_FIRST + cls.LEVEL_GROW * n * (n - 1) // 2

    @classmethod
    def level_for(cls, score: int) -> int:
        level = 1
        while level < cls.MAX_LEVEL and score >= cls.level_start(level + 1):
            level += 1
        return level

    @property
    def level(self) -> int:
        return self.level_for(self.score)

    @property
    def on_ground(self) -> bool:
        return self.y <= 0.0

    @property
    def ducking(self) -> bool:
        return self.duck_left > 0.0 and self.on_ground

    def player_rect(self):
        """(left, top, w, h) in canvas pixels."""
        h = self.DUCK_H if self.ducking else self.PLAYER_H
        top = self.GROUND_Y - self.y - h
        return (self.PLAYER_X, top, self.PLAYER_W, h)

    @staticmethod
    def obstacle_rect(ob: Obstacle):
        return (ob.x, RunnerGame.GROUND_Y - ob.lift - ob.h, ob.w, ob.h)

    def _tightness(self) -> float:
        """0.0 at level 1 -> 1.0 at MAX_LEVEL."""
        return (self.level - 1) / (self.MAX_LEVEL - 1)

    def level_speed(self) -> float:
        """The speed this level runs at (BMO eases towards it)."""
        return self.START_SPEED + (self.MAX_SPEED - self.START_SPEED) * self._tightness()

    def min_gap(self) -> float:
        """Shortest left-to-left distance between obstacles: shrinks with the
        level from GAP_EASY to GAP_HARD (never less, so it stays fair)."""
        t = self._tightness()
        (a0, b0), (a1, b1) = self.GAP_EASY, self.GAP_HARD
        return self.speed * (a0 + (a1 - a0) * t) + b0 + (b1 - b0) * t

    def gap_spread(self) -> float:
        """Gaps are drawn from min_gap x [1, spread]: fewer long breaks later."""
        return self.SPREAD_EASY + (self.SPREAD_HARD - self.SPREAD_EASY) * self._tightness()

    def kind_weights(self) -> Dict[str, float]:
        """Relative odds of each obstacle kind - the same at every level."""
        return dict(OBSTACLE_ODDS)

    # ------------------------------------------------------------- actions
    def _start(self) -> bool:
        if self.phase == "over":
            return False
        if self.phase == "ready":
            self.phase = "playing"
        return True

    def jump(self) -> bool:
        """Press = jump (ends a duck). The first press also starts the run.
        Returns True if BMO actually left the ground (for the jump sound)."""
        if not self._start():
            return False
        if self.on_ground:
            self.duck_left = 0.0
            self.vy = self.JUMP_V
            self.y = 0.001
            return True
        return False

    def duck(self) -> bool:
        """Press "down" = duck for DUCK_S (press again to keep ducking). In
        the air it drops BMO fast and ducks on landing. Also starts the run.

        A timed duck (not hold-to-duck) because the GPIO buttons, keyboard
        and touch all deliver presses only, never releases."""
        if not self._start():
            return False
        self.ducks += 1
        self.duck_left = self.DUCK_S
        if not self.on_ground:
            self.vy = min(self.vy, -self.FAST_FALL_V)
        return True

    def update(self, dt: float) -> List[str]:
        """Advance one frame. Returns events: "milestone", "levelup", "crash"."""
        if self.phase != "playing":
            return []
        dt = max(0.0, min(dt, self.MAX_DT))
        events: List[str] = []

        # BMO (vertical only)
        if not self.on_ground or self.vy > 0:
            self.vy -= self.GRAVITY * dt
            self.y += self.vy * dt
            if self.y <= 0.0:
                self.y, self.vy = 0.0, 0.0
        elif self.duck_left > 0:
            self.duck_left = max(0.0, self.duck_left - dt)  # duck timer runs on the ground

        # world scroll + difficulty ramp
        self.elapsed += dt
        target = self.level_speed()
        if self.speed < target:
            self.speed = min(target, self.speed + self.SPEED_EASE * dt)
        step = self.speed * dt
        self.distance += step
        for ob in self.obstacles:
            ob.x -= step
        self.obstacles = [ob for ob in self.obstacles if ob.x + ob.w > -10]

        self._gap_left -= step
        if self._gap_left <= 0:
            self.obstacles.append(self._new_obstacle())
            gap = self.min_gap()
            self._gap_left = self.rng.uniform(gap, gap * self.gap_spread())

        level_before = self.level_for(int((self.distance - step) / self.PX_PER_POINT))
        if self.score >= self._next_milestone:
            self._next_milestone += self.MILESTONE
            events.append("milestone")
        if self.level > level_before:
            events.append("levelup")

        if self.collided():
            self.phase = "over"
            events.append("crash")
        return events

    def collided(self) -> bool:
        px, py, pw, ph = self.player_rect()
        f = self.FORGIVE
        for ob in self.obstacles:
            ox, oy, ow, oh = self.obstacle_rect(ob)
            if (px + f < ox + ow - f and px + pw - f > ox + f
                    and py + f < oy + oh and py + ph > oy + f):
                return True
        return False

    def _new_obstacle(self) -> Obstacle:
        weights = self.kind_weights()
        kind = self.rng.choices(list(weights), weights=list(weights.values()))[0]
        w, h, lift = OBSTACLE_SIZES[kind]
        return Obstacle(self.SPAWN_X, w, h, kind, lift, skin=self.rng.randrange(1000))


# ==========================================================================
# Rock, paper, scissors
# ==========================================================================
ROCK, PAPER, SCISSORS = "rock", "paper", "scissors"
MOVES = (ROCK, PAPER, SCISSORS)
BEATS = {ROCK: SCISSORS, PAPER: ROCK, SCISSORS: PAPER}
WHY = {ROCK: "Rock smashes scissors", PAPER: "Paper covers rock",
       SCISSORS: "Scissors cut paper"}

# D-pad -> move (matches the on-screen card order: left, middle, right)
BUTTON_MOVES = {"left": ROCK, "up": PAPER, "right": SCISSORS}

_MOVE_WORDS = {
    ROCK: r"rock|rocks|stone|batu",
    PAPER: r"paper|papers|kertas",
    SCISSORS: r"scissors?|scissor|gunting",
}
_MOVE_RE = re.compile(
    "|".join(rf"(?P<{m}>\b(?:{w})\b)" for m, w in _MOVE_WORDS.items()))

WIN, LOSE, DRAW = "win", "lose", "draw"  # always from the USER's point of view


def parse_move(text: str) -> Optional[str]:
    """Spoken reply -> move. Uses the LAST move mentioned, because people
    often chant along: "rock, paper, scissors... paper!" -> paper."""
    if not text:
        return None
    last = None
    for m in _MOVE_RE.finditer(text.lower()):
        last = m.lastgroup
    return last


def round_result(user: str, bmo: str) -> str:
    if user == bmo:
        return DRAW
    return WIN if BEATS[user] == bmo else LOSE


def result_line(user: str, bmo: str) -> str:
    """What BMO says after a round."""
    res = round_result(user, bmo)
    if res == DRAW:
        return f"We both picked {bmo}! It's a draw."
    if res == WIN:
        return f"BMO picked {bmo}. {WHY[user]}, you win this round!"
    return f"BMO picked {bmo}. {WHY[bmo]}, BMO wins this round!"


@dataclass
class RpsMatch:
    """First to ``first_to`` round wins. Draws don't count, but the match is
    capped at ``max_rounds`` so a long streak of draws can't go on forever."""
    first_to: int = config.RPS_FIRST_TO
    max_rounds: int = config.RPS_MAX_ROUNDS
    user_wins: int = 0
    bmo_wins: int = 0
    rounds: int = 0
    history: List[tuple] = field(default_factory=list)

    def play(self, user: str, bmo: str) -> str:
        res = round_result(user, bmo)
        self.rounds += 1
        if res == WIN:
            self.user_wins += 1
        elif res == LOSE:
            self.bmo_wins += 1
        self.history.append((user, bmo, res))
        return res

    @property
    def over(self) -> bool:
        return (max(self.user_wins, self.bmo_wins) >= self.first_to
                or self.rounds >= self.max_rounds)

    @property
    def winner(self) -> Optional[str]:
        """"user", "bmo" or None (tie when the round cap is hit)."""
        if self.user_wins > self.bmo_wins:
            return "user"
        if self.bmo_wins > self.user_wins:
            return "bmo"
        return None

    def final_line(self) -> str:
        score = f"{self.user_wins} to {self.bmo_wins}"
        if self.winner == "user":
            return f"You win the game, {score}! Great job!"
        if self.winner == "bmo":
            return f"BMO wins the game, {score}! That was fun. Good game!"
        return f"It's a tie, {score}! We make a great team."
