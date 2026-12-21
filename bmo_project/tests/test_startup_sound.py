from voice_response import find_startup_sound


def test_none_when_no_file(tmp_path):
    assert find_startup_sound("", tmp_path) is None


def test_finds_default_file_wav_first(tmp_path):
    (tmp_path / "startup.mp3").write_bytes(b"x")
    assert find_startup_sound("", tmp_path).name == "startup.mp3"
    (tmp_path / "startup.wav").write_bytes(b"x")
    assert find_startup_sound("", tmp_path).name == "startup.wav"


def test_off_disables(tmp_path):
    (tmp_path / "startup.wav").write_bytes(b"x")
    for off in ("off", "OFF", "0", "none"):
        assert find_startup_sound(off, tmp_path) is None


def test_custom_path(tmp_path):
    clip = tmp_path / "my clip.mp3"
    clip.write_bytes(b"x")
    assert find_startup_sound(str(clip), tmp_path) == clip
    assert find_startup_sound(str(tmp_path / "missing.mp3"), tmp_path) is None
