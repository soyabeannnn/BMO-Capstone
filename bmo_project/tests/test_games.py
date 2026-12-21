"""Mini-games: BMO Jump physics, rock-paper-scissors rules, button routing
during a game, best-score persistence, and starting a game by voice / menu."""
import random

import pytest

import games as G
import intents
import wellness as W
from state_manager import EventType, StateManager

DT = 1 / 30  # the display runs at 30 FPS


# --------------------------------------------------------------------------
# BMO Jump
# --------------------------------------------------------------------------
def test_runner_waits_for_first_jump():
    g = G.RunnerGame(random.Random(1))
    assert g.phase == "ready"
    assert g.update(1.0) == [] and g.distance == 0  # nothing moves before the start
    assert g.jump() is True
    assert g.phase == "playing"


def test_jump_only_from_the_ground_and_lands_again():
    g = G.RunnerGame(random.Random(1))
    g._gap_left = 1e9  # no obstacles for this test
    assert g.jump()
    g.update(DT)
    assert not g.on_ground
    assert g.jump() is False  # no double jump
    peak = 0.0
    for _ in range(60):
        g.update(DT)
        peak = max(peak, g.y)
    assert g.on_ground and g.vy == 0
    assert 140 < peak < 170  # ~156 px: well above the tallest obstacle (72 px)


def test_running_into_an_obstacle_ends_the_game():
    g = G.RunnerGame(random.Random(1))
    g._gap_left = 1e9
    g.jump()
    for _ in range(40):
        g.update(DT)  # land first
    g.obstacles = [G.Obstacle(g.PLAYER_X + g.PLAYER_W + 5, 40, 68, G.MEDIUM)]
    events = []
    for _ in range(30):
        events += g.update(DT)
        if g.phase == "over":
            break
    assert "crash" in events and g.phase == "over"
    assert g.jump() is False and g.update(DT) == []  # frozen once over


def test_speed_rises_with_each_level_and_is_capped():
    g = G.RunnerGame(random.Random(1))
    g._gap_left = 1e9
    g.jump()
    speeds = {}
    for _ in range(int(150 / DT)):
        g.y, g.vy = 500.0, 0.0  # hover: never crash
        g.update(DT)
        speeds[g.level] = g.speed  # speed at the end of each level
        assert g.speed <= g.level_speed() + 1e-6  # eases up, never overshoots
    assert speeds[1] == g.START_SPEED  # level 1 never speeds up
    assert [speeds[lv] for lv in range(2, 11)] == sorted(speeds[lv] for lv in range(2, 11))
    assert speeds[2] > speeds[1] and g.speed == g.MAX_SPEED


def test_milestone_every_100_points():
    g = G.RunnerGame(random.Random(1))
    g._gap_left = 1e9
    g.jump()
    events = []
    while g.score < 305:
        events += g.update(DT)
    assert events.count("milestone") == 3


def test_big_frame_hiccup_is_clamped():
    g = G.RunnerGame(random.Random(1))
    g._gap_left = 1e9
    g.jump()
    g.update(5.0)  # e.g. the Pi stalled for 5 s
    assert g.distance <= g.START_SPEED * g.MAX_DT + 1


@pytest.mark.parametrize("seed", range(8))
def test_every_course_is_beatable(seed):
    """A simple bot - jump just before each ground obstacle, duck when a
    flyer is near - survives 150 s, through every level up to the hardest.
    This proves the gaps and the duck clearance are always fair."""
    g = G.RunnerGame(random.Random(seed))
    g.jump()
    player_right = g.PLAYER_X + g.PLAYER_W
    for _ in range(int(150 / DT)):
        ahead = sorted(((ob.x - player_right, ob) for ob in g.obstacles
                        if ob.x + ob.w > g.PLAYER_X), key=lambda a: a[0])
        if ahead:
            dist, ob = ahead[0]
            if ob.kind == G.FLYING:
                if dist < g.speed * 0.25:
                    g.duck()
            elif 0 < dist < g.speed * 0.15:
                g.jump()
        g.update(DT)
        assert g.phase == "playing", f"crashed at score {g.score} (level {g.level})"
    assert g.speed == g.MAX_SPEED and g.level == g.MAX_LEVEL  # reached the hardest part


def test_obstacles_are_spaced_by_at_least_the_min_gap():
    g = G.RunnerGame(random.Random(3))
    g.jump()
    for _ in range(int(60 / DT)):
        g.y, g.vy = 500.0, 0.0  # hover: never crash, just watch the spawns
        g.update(DT)
        xs = sorted(ob.x for ob in g.obstacles)
        for a, b in zip(xs, xs[1:]):
            assert b - a >= g.START_SPEED * g.GAP_HARD[0] + g.GAP_HARD[1] - 1  # tightest ever


def _obstacle(kind, x):
    w, h, lift = G.OBSTACLE_SIZES[kind]
    return G.Obstacle(x, w, h, kind, lift)


def _run_into(g, ob, secs=1.5):
    """Scroll ``ob`` past BMO (nothing else on the course). Returns True on a crash."""
    g._gap_left = 1e9
    g.obstacles = [ob]
    for _ in range(int(secs / DT)):
        if "crash" in g.update(DT):
            return True
    return False


def test_flyer_hits_a_standing_bmo():
    g = G.RunnerGame(random.Random(1))
    g.jump()
    for _ in range(40):
        g.update(DT)  # land
    assert _run_into(g, _obstacle(G.FLYING, g.PLAYER_X + g.PLAYER_W + 20))


def test_ducking_passes_under_a_flyer_but_not_a_ground_obstacle():
    g = G.RunnerGame(random.Random(1))
    g.duck()  # also starts the run
    assert g.phase == "playing" and g.ducking
    assert g.player_rect()[3] == g.DUCK_H
    flyer = _obstacle(G.FLYING, g.PLAYER_X + g.PLAYER_W + 20)
    g._gap_left = 1e9
    g.obstacles = [flyer]
    for _ in range(int(1.0 / DT)):
        g.duck()  # keep pressing down, like a player would
        assert "crash" not in g.update(DT)
    assert flyer.x + flyer.w < g.PLAYER_X  # it went right over BMO
    g.duck()
    assert _run_into(g, _obstacle(G.SMALL, g.PLAYER_X + g.PLAYER_W + 20))


def test_duck_wears_off_and_jump_cancels_it():
    g = G.RunnerGame(random.Random(1))
    g._gap_left = 1e9
    g.duck()
    for _ in range(int((g.DUCK_S + 0.1) / DT)):
        g.update(DT)
    assert not g.ducking and g.player_rect()[3] == g.PLAYER_H
    g.duck()
    assert g.jump() and not g.ducking and g.duck_left == 0


def test_duck_in_the_air_drops_fast_then_ducks():
    g = G.RunnerGame(random.Random(1))
    g._gap_left = 1e9
    g.jump()
    for _ in range(5):
        g.update(DT)
    assert g.y > 50
    g.duck()
    frames = 0
    while not g.on_ground:
        g.update(DT)
        frames += 1
    assert frames < 6  # a normal landing from here takes ~15 frames
    assert g.ducking


def test_levels_get_longer_and_cap_at_ten():
    starts = [G.RunnerGame.level_start(lv) for lv in range(1, 11)]
    assert starts == [0, 100, 250, 450, 700, 1000, 1350, 1750, 2200, 2700]
    assert G.RunnerGame.level_for(99) == 1 and G.RunnerGame.level_for(100) == 2
    assert G.RunnerGame.level_for(10 ** 6) == G.RunnerGame.MAX_LEVEL


def test_every_kind_from_level_one_and_levels_only_add_speed_and_obstacles():
    g = G.RunnerGame(random.Random(1))
    weights, gaps, spreads, targets = [], [], [], []
    for lv in range(1, 11):
        g.distance = G.RunnerGame.level_start(lv) * g.PX_PER_POINT
        assert g.level == lv
        weights.append(g.kind_weights())
        gaps.append(g.min_gap())  # same current speed here, so only the level counts
        spreads.append(g.gap_spread())
        targets.append(g.level_speed())
    assert set(weights[0]) == {G.SMALL, G.MEDIUM, G.TALL, G.FLYING}  # flyers from the start
    assert all(w == weights[0] for w in weights)  # same mix at every level
    assert targets == sorted(targets) and targets[0] == g.START_SPEED and targets[-1] == g.MAX_SPEED
    assert gaps == sorted(gaps, reverse=True) and gaps[0] > gaps[-1]  # more obstacles
    assert spreads == sorted(spreads, reverse=True)  # fewer long breaks
    a, b = g.GAP_HARD
    assert gaps[-1] >= g.speed * a + b - 1e-6  # never tighter than the fair floor


def test_flyers_turn_up_at_the_beginner_level():
    g = G.RunnerGame(random.Random(4))
    kinds = {g._new_obstacle().kind for _ in range(60)}
    assert g.level == 1 and G.FLYING in kinds


def test_levelup_event_fires_once_per_level():
    g = G.RunnerGame(random.Random(1))
    g._gap_left = 1e9
    g.jump()
    events = []
    while g.score < 460:
        g.y, g.vy = 500.0, 0.0  # hover: never crash
        events += g.update(DT)
    assert events.count("levelup") == 3 and g.level == 4  # 100, 250, 450


def test_touch_grass_ducks_and_anywhere_else_jumps():
    from display import DUCK_TAP_Y, game_tap_input
    s = StateManager().snapshot()
    s.game_kind, s.game_phase = G.RUNNER, "playing"
    assert game_tap_input(s, (400, DUCK_TAP_Y + 30)) == "down"
    assert game_tap_input(s, (400, 150)) == "a"


# --------------------------------------------------------------------------
# Rock, paper, scissors
# --------------------------------------------------------------------------
@pytest.mark.parametrize("user,bmo,result", [
    ("rock", "scissors", G.WIN), ("paper", "rock", G.WIN), ("scissors", "paper", G.WIN),
    ("rock", "paper", G.LOSE), ("paper", "scissors", G.LOSE), ("scissors", "rock", G.LOSE),
    ("rock", "rock", G.DRAW),
])
def test_round_result(user, bmo, result):
    assert G.round_result(user, bmo) == result


@pytest.mark.parametrize("text,move", [
    ("rock", "rock"), ("Paper!", "paper"), ("scissor", "scissors"),
    ("I pick stone", "rock"), ("rock, paper, scissors... paper!", "paper"),
    ("batu", "rock"), ("gunting", "scissors"), ("kertas", "paper"),
    ("hmm I don't know", None), ("", None),
])
def test_parse_move(text, move):
    assert G.parse_move(text) == move


def test_result_line_says_who_won():
    assert "you win" in G.result_line("rock", "scissors").lower()
    assert "bmo wins" in G.result_line("rock", "paper").lower()
    assert "draw" in G.result_line("paper", "paper").lower()


def test_match_is_first_to_two_and_draws_dont_count():
    m = G.RpsMatch(first_to=2, max_rounds=7)
    m.play("rock", "rock")
    m.play("rock", "scissors")
    assert not m.over and m.user_wins == 1 and m.rounds == 2
    m.play("rock", "paper")
    m.play("paper", "rock")
    assert m.over and m.winner == "user" and (m.user_wins, m.bmo_wins) == (2, 1)
    assert "you win" in m.final_line().lower()


def test_match_is_capped_on_draws():
    m = G.RpsMatch(first_to=2, max_rounds=3)
    for _ in range(3):
        m.play("rock", "rock")
    assert m.over and m.winner is None and "tie" in m.final_line().lower()


def test_dpad_maps_to_card_order():
    assert G.BUTTON_MOVES == {"left": "rock", "up": "paper", "right": "scissors"}


# --------------------------------------------------------------------------
# State: button routing + best score
# --------------------------------------------------------------------------
def test_buttons_become_game_controls_during_a_game(state):
    state.start_game(G.RUNNER, "ready")
    assert state.mode == "game"
    vol, muted, face = state.volume, state.muted, state.get("face_enabled")
    for et in (EventType.TALK, EventType.VOLUME_UP, EventType.TOGGLE_FACE,
               EventType.SHOW_EMOTION, EventType.MUTE, EventType.PET):
        state.post_event(et, "test")
    assert state.route_events() is False
    assert state.poll_game_inputs() == ["a", "up", "left", "right", "quit"]  # pet ignored
    # nothing leaked into the normal controls or the voice thread
    assert (state.volume, state.muted, state.get("face_enabled")) == (vol, muted, face)
    assert state.voice_events.empty()


def test_normal_buttons_come_back_after_the_game(state):
    state.start_game(G.RPS, "choose")
    state.end_game()
    assert state.mode == "idle" and state.get("game_kind") == ""
    state.post_event(EventType.MUTE, "test")
    state.route_events()
    assert state.muted and state.poll_game_inputs() == []


def test_close_still_works_in_a_game(state):
    state.start_game(G.RUNNER, "playing")
    state.post_event(EventType.CLOSE)
    assert state.route_events() is True


def test_restart_clears_stale_presses_and_bumps_id(state):
    state.start_game(G.RUNNER, "ready")
    first = state.get("game_id")
    state.post_game_input("a")
    state.start_game(G.RUNNER, "ready")
    assert state.get("game_id") == first + 1 and state.poll_game_inputs() == []


def test_no_checkin_during_a_game(state, clock):
    state.update_emotion("sad", True)
    state.start_game(G.RUNNER, "playing")
    clock.advance(60)
    state.update_emotion("sad", True)
    assert not state.should_check_in()


def test_best_score_is_saved_and_reloaded(tmp_path, clock):
    f = tmp_path / "settings.json"
    s = StateManager(clock=clock, settings_file=f)
    s.start_game(G.RUNNER, "playing")
    assert s.finish_runner(120) is True
    assert s.get("runner_best") == 120 and s.get("game_new_best")
    s.start_game(G.RUNNER, "playing")
    assert s.finish_runner(80) is False and s.get("runner_best") == 120
    s.start_game(G.RUNNER, "playing")
    assert s.finish_runner(500, quit=True) is False  # quitting never sets a record
    s.change_volume(-10)  # saving volume must keep the best score
    again = StateManager(clock=clock, settings_file=f)
    assert again.get("runner_best") == 120 and again.volume == s.volume


def test_finish_runner_only_counts_once(state):
    state.start_game(G.RUNNER, "playing")
    state.finish_runner(50)
    state.finish_runner(0, quit=True)  # e.g. voice thread timeout racing the display
    assert state.get("game_score") == 50 and not state.get("game_quit")


# --------------------------------------------------------------------------
# Starting a game: voice + wellness menu
# --------------------------------------------------------------------------
@pytest.mark.parametrize("text,kind", [
    ("let's play rock paper scissors", "rps"),
    ("BMO, rock, paper, scissors!", "rps"),
    ("jom main batu kertas gunting", "rps"),
    ("can we play the dinosaur game", "runner"),
    ("play BMO Jump", "runner"),
    ("I want to play the jumping game", "runner"),
    ("let's play a game", "any"),
    ("wanna play?", "any"),
    ("tell me about dinosaurs", None),
    ("I lost my game yesterday", None),
    ("what's the weather", None),
])
def test_game_request(text, kind):
    assert intents.game_request(text) == kind


@pytest.mark.parametrize("text,stop", [
    ("stop", True), ("I'm done", True), ("bye BMO", True), ("paper", False), ("rock", False),
])
def test_stop_game(text, stop):
    assert intents.is_stop_game(text) is stop


def test_game_is_in_the_sad_wellness_menu_only():
    sad = W.activities_for("sad")
    assert sad[:2] == [W.ENCOURAGE, W.TALK] and sad[2] == W.GAME  # HTA leads unchanged
    assert W.GAME not in W.activities_for("angry")
    assert "game" in W.menu_prompt("sad") and "game" not in W.menu_prompt("angry")
    assert W.parse_activity("can we play a game", sad) == W.GAME
    assert W.parse_activity("rock paper scissors", sad) == W.GAME


def test_game_art_files_are_present():
    """display.py falls back to drawn shapes if a PNG is missing, so a renamed
    file would go unnoticed on screen - catch it here instead."""
    import config
    files = list(config.GAME_ART.values())
    files += [f for names in config.OBSTACLE_ART.values() for f in names]
    missing = [f for f in files if not (config.GAME_DIR / f).exists()]
    assert set(config.OBSTACLE_ART) == set(G.OBSTACLE_SIZES)  # art for every obstacle kind
    assert missing == []


def test_app_icon_is_separate_from_the_game_icon():
    """The BMO app icon is for the launcher/window; the games button has its own."""
    import config
    assert config.APP_ICON.exists() and config.APP_ICON_SOURCE.exists()
    assert config.GAME_ART["icon"] == "game icon.png"
    desktop = (config.BASE_DIR / "bmo.desktop").read_text(encoding="utf-8")
    assert "Icon=__BMO_DIR__/assets/bmo_icon.png" in desktop
