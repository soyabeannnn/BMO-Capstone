import config
from state_manager import EventType, StateManager


T = config.CHECKIN_AFTER_S  # sad/angry must last longer than this (20 s)


def feed(state, clock, label, seconds, face=True, step=0.2):
    """Simulate the 5 FPS emotion thread."""
    t = 0.0
    while t < seconds:
        state.update_emotion(label, face)
        clock.advance(step)
        t += step


# ---------------------------------------------------------------- emotion
def test_no_face_becomes_neutral_after_5s(state, clock):
    feed(state, clock, "happy", 1)
    assert state.emotion == "happy"
    feed(state, clock, None, 4.0, face=False)
    assert state.emotion == "happy"          # still within 5 s
    feed(state, clock, None, 1.5, face=False)
    assert state.emotion == "neutral"


def test_checkin_fires_only_after_the_threshold_of_sad(state, clock):
    assert T == 20.0
    feed(state, clock, "sad", T - 1)
    assert not state.should_check_in()
    feed(state, clock, "sad", 1.5)
    assert state.should_check_in()


def test_angry_also_triggers_but_fearful_does_not(state, clock):
    feed(state, clock, "angry", T + 1)
    assert state.should_check_in()
    s2 = StateManager(clock=clock)
    s2.set_mode("idle")
    feed(s2, clock, "fearful", 60)
    assert not s2.should_check_in()


def test_sad_then_angry_counts_as_continuous(state, clock):
    feed(state, clock, "sad", T / 2)
    feed(state, clock, "angry", T / 2 + 1)
    assert state.should_check_in()


def test_happy_for_a_few_seconds_resets_negative_timer(state, clock):
    feed(state, clock, "sad", T - 5)
    feed(state, clock, "happy", config.NEGATIVE_GRACE_S + 1)
    feed(state, clock, "sad", T - 5)
    assert not state.should_check_in()


def test_split_second_blip_keeps_the_timer_running(state, clock):
    """angry -> happy for a moment -> angry: one continuous stretch."""
    feed(state, clock, "angry", T / 2)
    feed(state, clock, "happy", 0.6)
    feed(state, clock, "angry", T / 2 + 1)
    assert state.should_check_in()


def test_no_checkin_fires_in_the_middle_of_a_blip(state, clock):
    feed(state, clock, "angry", T + 1)
    feed(state, clock, "happy", 0.4)
    assert not state.should_check_in()
    feed(state, clock, "angry", 0.4)
    assert state.should_check_in()


def test_checkin_not_while_busy_or_muted(state, clock):
    feed(state, clock, "sad", T + 1)
    state.set_mode("talking")
    assert not state.should_check_in()
    state.set_mode("idle")
    state.toggle_mute()
    assert not state.should_check_in()


# -------------------------------------------------------------- cooldowns
def test_correction_blocks_for_10_minutes(state, clock):
    state.block_checkins(config.CORRECTION_COOLDOWN_S)
    feed(state, clock, "sad", 9 * 60)
    assert not state.should_check_in()
    feed(state, clock, "sad", 61)
    assert state.should_check_in()


def test_not_now_blocks_for_15_minutes(state, clock):
    state.block_checkins(config.NOT_NOW_COOLDOWN_S)
    feed(state, clock, "sad", 14 * 60, step=1.0)
    assert not state.should_check_in()
    feed(state, clock, "sad", 61, step=1.0)
    assert state.should_check_in()


def test_block_requires_a_fresh_stretch_after_cooldown(state, clock):
    feed(state, clock, "sad", T + 1)
    state.block_checkins(60)
    clock.advance(61)
    state.update_emotion("sad", True)
    assert not state.should_check_in()   # negative timer restarted at block time


# -------------------------------------------------------------- follow-up
def test_followup_window_is_8_seconds(state, clock):
    state.start_followup()
    clock.advance(7.9)
    assert state.in_followup()
    clock.advance(0.2)
    assert not state.in_followup()


# ---------------------------------------------------------- events/controls
def test_route_events_instant_and_voice(state):
    vol = state.volume
    for et in (EventType.VOLUME_UP, EventType.MUTE, EventType.TOGGLE_FACE, EventType.TALK):
        state.post_event(et)
    assert state.route_events() is False
    assert state.volume == min(100, vol + config.VOLUME_STEP)
    assert state.muted and not state.get("face_enabled")
    assert state.voice_events.get_nowait().type == EventType.TALK
    state.post_event(EventType.CLOSE)
    assert state.route_events() is True


def test_pet_is_rate_limited(state, clock):
    state.post_event(EventType.PET)
    state.post_event(EventType.PET)
    state.route_events()
    assert state.voice_events.qsize() == 1
    clock.advance(config.PET_COOLDOWN_S + 0.1)
    state.post_event(EventType.PET)
    state.route_events()
    assert state.voice_events.qsize() == 2


def test_volume_clamped_and_persisted(tmp_path, clock):
    f = tmp_path / "settings.json"
    s = StateManager(clock=clock, settings_file=f)
    for _ in range(20):
        s.change_volume(+10)
    assert s.volume == 100
    for _ in range(3):
        s.change_volume(-10)
    assert StateManager(clock=clock, settings_file=f).volume == 70
    for _ in range(20):
        s.change_volume(-10)
    assert s.volume == 0


def test_conversation_history_trimmed(state):
    for i in range(20):
        state.add_turn("user", f"u{i}")
        state.add_turn("assistant", f"a{i}")
    conv = state.conversation()
    assert len(conv) == config.CONVERSATION_TURNS_KEPT * 2
    assert conv[0]["role"] == "user" and conv[-1]["content"] == "a19"


def test_closing_mode_is_terminal(state):
    state.set_mode("closing")
    state.set_mode("idle")
    assert state.mode == "closing"
