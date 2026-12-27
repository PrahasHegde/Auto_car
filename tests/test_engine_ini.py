from src.sim.engine_ini import carla_overrides, set_values

EXISTING = "[Core.System]\nPaths=a\nPaths=b\n\n[Other]\nX=1\n"


def test_adds_a_missing_section_and_keeps_repeated_keys() -> None:
    result = set_values(EXISTING, "New", {"K": "v"})
    assert result.startswith(EXISTING)
    assert result.endswith("[New]\nK=v\n")


def test_replaces_only_the_named_key_in_its_own_section() -> None:
    text = "[A]\nX=1\nY=2\n[B]\nX=3\n"
    assert set_values(text, "A", {"X": "9"}) == "[A]\nX=9\nY=2\n[B]\nX=3\n"


def test_works_on_an_empty_file() -> None:
    assert set_values("", "A", {"X": "1"}) == "[A]\nX=1\n"


def test_overrides_can_be_reapplied_and_changed() -> None:
    once = carla_overrides(EXISTING, "Town01", 1000)
    assert carla_overrides(once, "Town01", 1000) == once
    switched = carla_overrides(once, "Town02", 1000)
    assert "Town01" not in switched
    assert "GameDefaultMap=/Game/Carla/Maps/Town02.Town02" in switched


def test_video_settings_disappear_on_a_normal_start():
    normal = carla_overrides("", "Town01", 1000)
    video = carla_overrides(normal, "Town01", 1000, video=True)
    assert "r.ViewDistanceScale=10" in video
    assert carla_overrides(video, "Town01", 1000) == carla_overrides(normal, "Town01", 1000)
