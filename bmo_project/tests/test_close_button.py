from display import CloseButton


def test_double_tap_within_3s_closes(clock):
    btn = CloseButton(confirm_s=3.0, clock=clock)
    assert btn.tap() is False           # first tap arms
    assert btn.armed()
    clock.advance(2.5)
    assert btn.tap() is True            # second tap closes


def test_x_resets_after_3s(clock):
    btn = CloseButton(confirm_s=3.0, clock=clock)
    btn.tap()
    clock.advance(3.1)
    assert not btn.armed()
    assert btn.tap() is False           # starts over


def test_hit_box_is_top_right_56px():
    btn = CloseButton()
    assert btn.hit((799, 0)) and btn.hit((745, 55))
    assert not btn.hit((700, 10)) and not btn.hit((780, 60))
