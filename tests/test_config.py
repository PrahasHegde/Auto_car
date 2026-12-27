from pathlib import Path

import pytest
import yaml

from src.sim.config import load_config, town_of

CONFIG = Path(__file__).parents[1] / "configs" / "sim.yaml"


def write_modified(tmp_path: Path, section: str, key: str, value: object) -> Path:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw[section][key] = value
    path = tmp_path / "sim.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_project_config_matches_the_agreed_settings() -> None:
    cfg = load_config(CONFIG)
    assert (cfg.camera.width, cfg.camera.height) == (640, 360)
    assert cfg.world.fixed_delta_s == pytest.approx(1 / 20)
    assert cfg.world.town == "Town01"


def test_layered_map_counts_as_the_same_town() -> None:
    assert town_of("Carla/Maps/Town02_Opt") == town_of("Town02") == "Town02"
    assert load_config(CONFIG).server.map_files["Town02"] == "Town02_Opt"


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown keys"):
        load_config(write_modified(tmp_path, "camera", "widht", 640))


def test_missing_section_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "sim.yaml"
    path.write_text("server: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_config(path)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [("world", "fixed_delta_s", 0.5), ("world", "fixed_delta_s", 0),
     ("camera", "fov_deg", 180), ("camera", "width", 0)],
)
def test_invalid_values_are_rejected(
    tmp_path: Path, section: str, key: str, value: float
) -> None:
    with pytest.raises(ValueError):
        load_config(write_modified(tmp_path, section, key, value))
