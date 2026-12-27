"""Plan the final test runs and turn their results into tables. Plain data in and out."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Run:
    seed: int
    group: str
    weather: str


def plan_runs(config: dict) -> list[Run]:
    """All runs, with the groups mixed so that a slow drift of the laptop affects all equally."""
    queues = {name: [g["weathers"][i % len(g["weathers"])] for i in range(g["runs"])]
              for name, g in config["groups"].items()}
    runs: list[Run] = []
    while any(queues.values()):
        for name, queue in queues.items():
            if queue:
                runs.append(Run(config["first_seed"] + len(runs), name, queue.pop(0)))
    return runs


def to_row(run: Run, summary: dict, attempts: int, commit: str) -> dict:
    """One CSV line for one run."""
    hits = summary["collisions"]
    kinds = [h["other"].split(".")[0] for h in hits]
    return {
        "seed": run.seed, "group": run.group, "weather": run.weather, "town": summary["town"],
        "outcome": summary["outcome"], "route_m": summary["route_m"],
        "driven_m": summary["driven_m"], "completion": summary["completion"],
        "sim_time_s": summary["sim_time_s"], "collisions": len(hits),
        "collisions_vehicle": kinds.count("vehicle"), "collisions_walker": kinds.count("walker"),
        "collisions_other": len(hits) - kinds.count("vehicle") - kinds.count("walker"),
        "collision_details": "; ".join(f"{h['other']} at {h['time_s']} s, own speed "
                                       f"{h['speed_mps']} m/s" for h in hits),
        "red_lights_met": summary["red_lights_met"],
        "red_violations": len(summary["red_violations"]),
        "red_violation_details": "; ".join(f"at {v['time_s']} s, saw {v['agent_saw']}"
                                           for v in summary["red_violations"]),
        "cross_track_mean_m": summary["cross_track_mean_m"],
        "cross_track_max_m": summary["cross_track_max_m"],
        "steer_lane": summary["steer_source"].get("lane", 0.0),
        "steer_backup": summary["steer_source"].get("backup", 0.0),
        "emergency_share": summary["states"].get("EMERGENCY_BRAKE", 0.0),
        "agent_fps": summary["agent_fps"], "loop_fps": summary["loop_fps"],
        "vehicles": summary["vehicles"], "walkers": summary["walkers"],
        "attempts": attempts, "commit": commit,
    }


def read_rows(path: Path) -> list[dict]:
    """Read the CSV, turning numbers back into numbers."""
    def value(text: str) -> str | float:
        try:
            return float(text)
        except ValueError:
            return text
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return [{k: v if k == "commit" else value(v) for k, v in row.items()}
                for row in csv.DictReader(handle)]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        table = csv.DictWriter(handle, rows[0].keys())
        table.writeheader()
        table.writerows(rows)


def _solve(function, low: float, high: float) -> float:
    """Where a falling function crosses zero."""
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if function(middle) > 0 else (low, middle)
    return (low + high) / 2


def poisson_interval(count: int) -> tuple[float, float]:
    """Exact 95% range for the expected number of events, given the number seen."""
    def at_most(k: int, mean: float) -> float:
        return sum(math.exp(i * math.log(mean) - mean - math.lgamma(i + 1)) for i in range(k + 1))
    top = 2 * count + 20.0
    low = 0.0 if count == 0 else _solve(lambda m: at_most(count - 1, m) - 0.975, 1e-9, top)
    return low, _solve(lambda m: at_most(count, m) - 0.025, 1e-9, top)


def share_interval(good: int, total: int) -> tuple[float, float]:
    """Wilson 95% range for a share."""
    if total == 0:
        return 0.0, 1.0
    z, p = 1.96, good / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarise(rows: list[dict]) -> dict:
    """Totals over runs. Every run counts, including failed ones."""
    km = sum(r["driven_m"] for r in rows) / 1000
    hits, met = (int(sum(r[k] for r in rows)) for k in ("collisions", "red_lights_met"))
    passed = int(sum(r["red_violations"] for r in rows))
    done = sum(r["outcome"] == "completed" for r in rows)
    clean = sum(r["outcome"] == "completed" and not r["collisions"] and not r["red_violations"]
                for r in rows)
    time_s = sum(r["sim_time_s"] for r in rows)
    low, high = poisson_interval(hits)
    return {
        "runs": len(rows), "km": round(km, 2), "completed": done, "clean": clean,
        "clean_range": [round(v, 3) for v in share_interval(clean, len(rows))],
        "completion_mean": round(sum(r["completion"] for r in rows) / len(rows), 4),
        "collisions": hits,
        "collisions_by_kind": {k: int(sum(r[f"collisions_{k}"] for r in rows))
                               for k in ("vehicle", "walker", "other")},
        "collisions_per_km": round(hits / km, 3) if km else None,
        "collisions_per_km_range": [round(low / km, 3), round(high / km, 3)] if km else None,
        "red_lights_met": met, "red_violations": passed,
        "cross_track_mean_m": round(sum(r["cross_track_mean_m"] * r["sim_time_s"] for r in rows)
                                    / time_s, 3),
        "cross_track_max_m": max(r["cross_track_max_m"] for r in rows),
        "backup_share": round(sum(r["steer_backup"] * r["sim_time_s"] for r in rows) / time_s, 4),
        # Mean time per frame, turned into a rate, so slow runs are not hidden.
        "agent_fps": round(time_s / sum(r["sim_time_s"] / r["agent_fps"] for r in rows), 1),
        "loop_fps": round(time_s / sum(r["sim_time_s"] / r["loop_fps"] for r in rows), 1),
        "simulator_retries": int(sum(r["attempts"] - 1 for r in rows)),
    }
