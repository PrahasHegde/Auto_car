"""The final test: many seeded runs, each in its own process, saved to one CSV.

Stop it at any time and start it again: finished runs are kept and not repeated.
Afterwards run scripts/report_driving.py for the tables and plots.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

from _bootstrap import DEFAULT_CONFIG, ROOT

import psutil
import yaml

from src.evaluation.campaign import plan_runs, read_rows, to_row, write_rows
from src.sim.config import load_config

log = logging.getLogger("evaluate_driving")
# campaign.py only counts results afterwards, so it is not part of the tested code.
FROZEN = ("src", "configs", "scripts/drive.py", "scripts/_bootstrap.py", "scripts/start_carla.py",
          ":!src/evaluation/campaign.py")
KEEP_AWAKE = 0x80000001  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def frozen_commit(rows: list[dict]) -> str:
    """The commit under test. Refuses to mix results of different driving code."""
    if git("status", "--porcelain", "--", *FROZEN):
        raise SystemExit("Commit your changes first: the tested code must be in Git.")
    commit = git("rev-parse", "--short", "HEAD")
    for old in {r["commit"] for r in rows}:
        if git("diff", "--name-only", old, commit, "--", *FROZEN):
            raise SystemExit(f"The driving code changed since the first run ({old}). "
                             "Results of two versions must not be mixed.")
    return commit


def restart_carla(town: str) -> None:
    for process in psutil.process_iter(["name"]):
        if (process.info["name"] or "").startswith("CarlaUE4"):
            process.kill()
    time.sleep(5)
    subprocess.run([sys.executable, "scripts/start_carla.py", "--town", town], cwd=ROOT, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rehearse", type=int, metavar="N",
                        help="try the script with N runs in Town01; nothing goes in the results")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    config = yaml.safe_load((ROOT / "configs" / "evaluation.yaml").read_text(encoding="utf-8"))
    out = Path(load_config(DEFAULT_CONFIG).output.root) / f"evaluation_{config['name']}"
    table = ROOT / "docs" / "results" / config["name"] / "evaluation_runs.csv"
    if args.rehearse:
        config |= {"town": "Town01", "first_seed": 700}
        out = out.with_name("evaluation_rehearsal")
        table = out / "evaluation_runs.csv"
    runs = plan_runs(config)[:args.rehearse]
    rows = read_rows(table)
    commit = "rehearsal" if args.rehearse else frozen_commit(rows)
    done = {int(r["seed"]) for r in rows}
    ctypes.windll.kernel32.SetThreadExecutionState(KEEP_AWAKE)  # until this script ends
    subprocess.run([sys.executable, "scripts/start_carla.py", "--town", config["town"]], cwd=ROOT,
                   check=True)
    for number, run in enumerate(runs, 1):
        if run.seed in done:
            continue
        folder = out / f"seed{run.seed}"
        folder.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "scripts/drive.py", "--town", config["town"], "--seed",
                   str(run.seed), "--weather", run.weather, "--length", str(config["length_m"]),
                   "--vehicles", str(config["vehicles"]), "--walkers", str(config["walkers"]),
                   "--out", str(folder)] + ([] if args.no_video else ["--video"])
        for attempt in range(1, config["max_attempts"] + 1):
            (folder / "summary.json").unlink(missing_ok=True)
            with (folder / f"attempt{attempt}.log").open("w", encoding="utf-8") as handle:
                try:
                    code = subprocess.run(command, cwd=ROOT, stdout=handle,
                                          stderr=subprocess.STDOUT,
                                          timeout=config["timeout_s"]).returncode
                except subprocess.TimeoutExpired:
                    code = "timeout"
            if (folder / "summary.json").exists():
                break
            log.warning("seed %d: the simulator failed (%s), attempt %d", run.seed, code, attempt)
            restart_carla(config["town"])
        else:
            log.error("seed %d gave no result after %d attempts. Stopping; see %s", run.seed,
                      config["max_attempts"], folder)
            return 1
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))[0]
        rows.append(to_row(run, summary, attempt, commit))
        write_rows(table, rows)
        log.info("%d/%d seed %d %-12s %-10s %3.0f%%  collisions %d  red %d met %d passed  %.0f FPS",
                 number, len(runs), run.seed, run.weather, summary["outcome"],
                 100 * summary["completion"], len(summary["collisions"]),
                 summary["red_lights_met"], len(summary["red_violations"]), summary["agent_fps"])
    log.info("All %d runs are in %s", len(runs), table)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Stopped by the user. Finished runs are saved.")
        raise SystemExit(130)
