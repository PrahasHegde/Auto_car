from pathlib import Path

import pytest
import yaml

from src.evaluation.campaign import (Run, plan_runs, poisson_interval, read_rows, share_interval,
                                     summarise, to_row, write_rows)

CONFIG = yaml.safe_load((Path(__file__).parents[1] / "configs/evaluation.yaml").read_text())


def summary(**changes) -> dict:
    return {"town": "Town02", "outcome": "completed", "route_m": 402.0, "driven_m": 400.0,
            "completion": 1.0, "sim_time_s": 100.0, "collisions": [], "red_lights_met": 2,
            "red_violations": [], "cross_track_mean_m": 0.05, "cross_track_max_m": 0.4,
            "steer_source": {"lane": 0.8, "route": 0.2}, "states": {"CRUISE": 1.0},
            "agent_fps": 20.0, "loop_fps": 10.0, "vehicles": 20, "walkers": 30} | changes


def test_plan_has_fifty_different_seeds_in_the_test_town():
    runs = plan_runs(CONFIG)
    assert CONFIG["town"] == "Town02"
    assert len({r.seed for r in runs}) == 50
    assert [sum(r.group == g for r in runs) for g in ("clear", "rain", "night")] == [17, 17, 16]
    assert all(r.weather in CONFIG["groups"][r.group]["weathers"] for r in runs)


def test_rows_survive_the_csv(tmp_path):
    hit = {"time_s": 5.0, "other": "vehicle.audi.tt", "speed_mps": 1.0}
    row = to_row(Run(1, "rain", "rain_day"), summary(collisions=[hit]), 2, "12345e6")
    write_rows(tmp_path / "a.csv", [row])
    assert read_rows(tmp_path / "a.csv") == [row]
    assert row["collisions_vehicle"] == 1 and row["collisions_other"] == 0


def test_failed_runs_count():
    good = to_row(Run(1, "clear", "clear_day"), summary(), 1, "x")
    bad = to_row(Run(2, "clear", "clear_day"), summary(
        outcome="stuck", completion=0.25, driven_m=100.0,
        collisions=[{"time_s": 5.0, "other": "static.pole", "speed_mps": 1.0}]), 1, "x")
    total = summarise([good, bad])
    assert (total["completed"], total["clean"], total["runs"]) == (1, 1, 2)
    assert total["completion_mean"] == 0.625
    assert total["collisions_per_km"] == 2.0


def test_ranges_match_published_values():
    assert poisson_interval(0) == pytest.approx((0, 3.689), abs=1e-3)
    assert poisson_interval(5) == pytest.approx((1.623, 11.668), abs=1e-3)
    assert share_interval(10, 10)[0] == pytest.approx(0.722, abs=1e-3)
