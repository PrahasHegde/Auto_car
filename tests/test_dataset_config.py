from pathlib import Path

import pytest
import yaml

from src.sim.dataset_config import load_dataset_config, plan_sessions

CONFIG = Path(__file__).parents[1] / "configs" / "dataset.yaml"


def modified(tmp_path: Path, split: str, **changes: object) -> Path:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["splits"][split].update(changes)
    path = tmp_path / "dataset.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_towns_seeds_and_sizes() -> None:
    plans = plan_sessions(load_dataset_config(CONFIG))
    assert {p.town for p in plans if p.split != "test"} == {"Town01"}
    assert {p.town for p in plans if p.split == "test"} == {"Town02"}
    assert len({p.seed for p in plans}) == len(plans)
    assert sum(p.frames for p in plans if p.split != "test") == 6000
    weathers = {p.weather for p in plans}
    for split in ("train", "val", "test"):
        assert {p.weather for p in plans if p.split == split} == weathers


def test_testing_on_the_training_town_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="test town"):
        load_dataset_config(modified(tmp_path, "test", town="Town01"))


def test_overlapping_seeds_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="seed"):
        load_dataset_config(modified(tmp_path, "val", first_seed=1000))
