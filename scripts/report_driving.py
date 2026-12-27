"""Rebuild every table and plot of the final test from its CSV. CARLA is not needed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _bootstrap import ROOT

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.campaign import read_rows, share_interval, summarise

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
README_MARKS = ("<!-- results:start -->", "<!-- results:end -->")


def table(parts: dict[str, dict]) -> str:
    """The results as a Markdown table, one column per condition."""
    lines = ["| | " + " | ".join(n.capitalize() for n in parts) + " |", "|---" * (len(parts) + 1) + "|"]
    def add(name: str, cell) -> None:
        lines.append(f"| {name} | " + " | ".join(str(cell(p)) for p in parts.values()) + " |")
    add("Runs", lambda p: p["runs"])
    add("Distance driven", lambda p: f"{p['km']:.1f} km")
    add("Routes completed", lambda p: f"{p['completed']} of {p['runs']}")
    add("Mean route completion", lambda p: f"{100 * p['completion_mean']:.1f}%")
    add("Completed with no collision or red-light violation",
        lambda p: f"{p['clean']} of {p['runs']}")
    add("Collisions", lambda p: p["collisions"])
    add("Collisions per km (95% range)", lambda p: "{:.2f} ({:.2f} to {:.2f})".format(
        p["collisions_per_km"], *p["collisions_per_km_range"]))
    add("Red-light violations / red lights met",
        lambda p: f"{p['red_violations']} / {p['red_lights_met']}")
    add("Mean / worst sideways error",
        lambda p: f"{p['cross_track_mean_m']:.2f} / {p['cross_track_max_m']:.2f} m")
    add("Agent speed", lambda p: f"{p['agent_fps']:.0f} FPS")
    add("Whole loop with CARLA and video", lambda p: f"{p['loop_fps']:.0f} FPS")
    return "\n".join(lines)


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=10)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def plot_conditions(parts: dict[str, dict], path: Path) -> None:
    names = list(parts)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), facecolor="white", sharey=True)
    charts = (
        ("Runs completed with no collision or violation, %",
         [100 * p["clean"] / p["runs"] for p in parts.values()],
         [[100 * v for v in share_interval(p["clean"], p["runs"])] for p in parts.values()], "{:.0f}%"),
        ("Collisions per km", [p["collisions_per_km"] for p in parts.values()],
         [p["collisions_per_km_range"] for p in parts.values()], "{:.2f}"))
    for ax, (title, values, ranges, text) in zip(axes, charts):
        for y, (value, (low, high)) in enumerate(zip(values, ranges)):
            ax.plot([low, high], [y, y], color=BLUE, lw=2, alpha=0.45, solid_capstyle="round")
            ax.plot(value, y, "o", color=BLUE, ms=9)
            ax.text(value, y - 0.2, text.format(value), ha="center", va="bottom", color=INK, fontsize=9)
        style(ax, title)
        ax.grid(axis="x", color="#ececec")
        ax.set_xlim(left=min(0, ax.get_xlim()[0]))
    axes[0].set_xlim(0, 104)
    axes[0].set_yticks(range(len(names)), [f"{n.capitalize()} ({p['runs']})" for n, p in parts.items()])
    axes[0].set_ylim(len(names) - 0.6, -0.6)
    fig.text(0.01, 0.01, "Dot: measured. Line: 95% range.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_runs(rows: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), facecolor="white", sharex=True)
    seeds = [int(r["seed"]) for r in rows]
    bad = [r["outcome"] != "completed" or r["collisions"] > 0 or r["red_violations"] > 0 for r in rows]
    axes[0].bar(seeds, [100 * r["completion"] for r in rows], width=0.75,
                color=[ORANGE if b else BLUE for b in bad])
    for seed, row in zip(seeds, rows):
        notes = ((["stopped early"] if row["outcome"] != "completed" else [])
                 + (["collision"] if row["collisions"] else [])
                 + (["red light"] if row["red_violations"] else []))
        if notes:
            axes[0].text(seed, 100 * row["completion"] + 2, ", ".join(notes), rotation=90,
                         ha="center", va="bottom", fontsize=7, color=INK)
    style(axes[0], "Route completed, %")
    axes[0].set_ylim(0, 155 if any(bad) else 105)
    axes[0].set_yticks([0, 50, 100])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)]
    axes[0].legend(handles, ["No problem", "Collision, violation or not finished"], ncols=2,
                   frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1))
    axes[1].plot(seeds, [r["agent_fps"] for r in rows], "o", color=BLUE, ms=6)
    axes[1].axhline(20, color=MUTED, lw=1, ls="--")
    axes[1].text(seeds[-1] + 0.5, 20.6, "needed for real time", ha="right", color=MUTED, fontsize=8)
    axes[1].set_ylim(0, max(24, 1.1 * max(r["agent_fps"] for r in rows)))
    style(axes[1], "Agent speed, frames per second")
    axes[1].set_xlabel("Seed", color=MUTED)
    for ax in axes:
        ax.grid(axis="y", color="#ececec")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "docs/results/evaluation_runs.csv")
    parser.add_argument("--out", type=Path, help="default: the folder of the CSV")
    args = parser.parse_args()
    rows = sorted(read_rows(args.csv), key=lambda r: r["seed"])
    if not rows:
        parser.error(f"no runs in {args.csv}")
    out = args.out or args.csv.parent
    groups = sorted({r["group"] for r in rows}, key=["clear", "rain", "night"].index)
    parts = {g: summarise([r for r in rows if r["group"] == g]) for g in groups}
    parts["all"] = summarise(rows)
    (out / "evaluation.json").write_text(json.dumps(parts, indent=2), encoding="utf-8")
    plot_conditions(parts, out / "evaluation_conditions.png")
    plot_runs(rows, out / "evaluation_runs.png")
    text = table(parts)
    print(text)
    readme = ROOT / "README.md"
    if out == ROOT / "docs/results" and readme.exists():
        old = readme.read_text(encoding="utf-8")
        start, end = (old.index(m) for m in README_MARKS)
        readme.write_text(old[:start + len(README_MARKS[0])] + "\n" + text + "\n" + old[end:],
                          encoding="utf-8")
        print("\nUpdated the table in README.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
