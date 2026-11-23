"""Learning curves from a run's episodes.csv. Works on a run that is still going or was interrupted.

    python -m agent.plot_learning runs/path            # writes learning_curves.png, loss_curve.png and q_curve.png
    python -m agent.plot_learning runs/path --window 30 --show

The CSV is flushed after every episode, so you can run this while training. A half-written last
row is ignored. Needs matplotlib (pip install matplotlib) for the picture; the text summary
does not.
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Optional

NUMERIC = ("episode", "env_steps", "length", "return", "success", "died", "stalled", "best_progress",
           "route_length", "epsilon", "mean_loss", "mean_max_q", "mean_chosen_q", "stage", "start_index", "advanced")


def read_episodes(path: str) -> List[Dict[str, Optional[float]]]:
    """Rows as dicts of floats (None for empty cells). Rows that are cut off or unreadable are skipped."""
    rows: List[Dict[str, Optional[float]]] = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return rows
        for raw in reader:
            if len(raw) != len(header):
                continue  # the last row may be half written
            row: Dict[str, Optional[float]] = {}
            try:
                for k, v in zip(header, raw):
                    if k in NUMERIC:
                        row[k] = float(v) if v != "" else None
            except ValueError:
                continue
            rows.append(row)
    return rows


def outcome_of(row) -> str:
    if row.get("success"):
        return "success"
    if row.get("died"):
        return "died"
    if row.get("stalled"):
        return "stalled"
    return "step cap"


def rolling(values: List[float], window: int) -> List[float]:
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def summarize(rows) -> str:
    if not rows:
        return "No finished episodes yet."
    counts: Dict[str, int] = {}
    first: Dict[str, int] = {}
    for r in rows:
        o = outcome_of(r)
        counts[o] = counts.get(o, 0) + 1
        first.setdefault(o, int(r["episode"]))
    parts = [f"{counts[o]} {o}" for o in ("success", "died", "stalled", "step cap") if o in counts]
    firsts = ", ".join(f"first {o} at episode {first[o]}" for o in ("success", "died", "stalled", "step cap") if o in first)
    last = rows[-1]
    return (f"{len(rows)} episodes ({int(last['env_steps'])} env steps): {', '.join(parts)}. {firsts}. "
            f"Best progress so far {max(r['best_progress'] for r in rows):.2f}.")


def draw_loss(ax, rows, window: int) -> bool:
    """Mean loss per episode with a rolling average. Episodes before learning starts have no loss
    and are left out. Returns False (and writes a note on the axes) if there is none yet."""
    pts = [(int(r["episode"]), r["mean_loss"]) for r in rows if r.get("mean_loss") is not None]
    ax.set_ylabel("loss (mean per episode)")
    if not pts:
        ax.text(0.5, 0.5, "no loss yet (learning hasn't started)", ha="center", va="center", transform=ax.transAxes)
        return False
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ax.plot(xs, ys, ".", alpha=0.35, markersize=4, label="episode")
    ax.plot(xs, rolling(ys, window), color="C1", label=f"rolling average ({window})")
    ax.legend(loc="upper right")
    return True


def draw_q(ax, rows, window: int) -> bool:
    """Per episode: the mean over its steps of the largest Q-value (the agent's estimate of the best
    achievable return) and of the Q-value of the action it took, each with a rolling average."""
    ax.set_ylabel("Q-value (mean per episode)")
    got = False
    for key, color, label in (("mean_max_q", "C0", "max Q"), ("mean_chosen_q", "C2", "Q of chosen action")):
        pts = [(int(r["episode"]), r[key]) for r in rows if r.get(key) is not None]
        if not pts:
            continue
        got = True
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        ax.plot(xs, ys, ".", color=color, alpha=0.25, markersize=4)
        ax.plot(xs, rolling(ys, window), color=color, label=f"{label} (rolling {window})")
    if got:
        ax.legend(loc="upper left")
    else:
        ax.text(0.5, 0.5, "no Q-values logged in this run", ha="center", va="center", transform=ax.transAxes)
    return got


def plot_q(rows, out_path: str, window: int = 20) -> Optional[str]:
    """q_curve.png: the Q-values alone. None if this run didn't log any."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not any(r.get("mean_max_q") is not None for r in rows):
        return None
    fig, ax = plt.subplots(figsize=(9, 4))
    draw_q(ax, rows, window)
    ax.set_xlabel("episode")
    ax.set_title("Q-values per episode")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot_loss(rows, out_path: str, window: int = 20) -> Optional[str]:
    """loss_curve.png: the loss alone. None if no episode has a loss yet."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not any(r.get("mean_loss") is not None for r in rows):
        return None
    fig, ax = plt.subplots(figsize=(9, 4))
    draw_loss(ax, rows, window)
    ax.set_xlabel("episode")
    ax.set_title("Training loss per episode")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot(rows, out_path: str, window: int = 20, show: bool = False) -> str:
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [int(r["episode"]) for r in rows]
    has_stage = any(r.get("advanced") for r in rows)
    fig, axes = plt.subplots(5, 1, figsize=(9, 16), sharex=True)

    ax = axes[0]
    ax.plot(ep, rolling([1.0 if r.get("success") else 0.0 for r in rows], window), label="success")
    ax.plot(ep, rolling([1.0 if r.get("died") else 0.0 for r in rows], window), label="died")
    ax.plot(ep, rolling([1.0 if outcome_of(r) == "step cap" else 0.0 for r in rows], window), label="step cap")
    ax.set_ylabel(f"share of last {window} episodes")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="center right")
    ax.set_title(summarize(rows), fontsize=8, wrap=True)

    ax = axes[1]
    ax.plot(ep, [r["best_progress"] for r in rows], ".", alpha=0.35, markersize=4)
    ax.plot(ep, rolling([r["best_progress"] for r in rows], window), color="C1")
    route = [r["route_length"] for r in rows if r.get("route_length")]
    if route:
        ax.axhline(route[-1], color="gray", linestyle=":", label="route length")
        ax.legend(loc="lower right")
    ax.set_ylabel("best progress")

    ax = axes[2]
    ax.plot(ep, [r["return"] for r in rows], ".", alpha=0.35, markersize=4)
    ax.plot(ep, rolling([r["return"] for r in rows], window), color="C1")
    ax.set_ylabel("return")

    draw_loss(axes[3], rows, window)
    draw_q(axes[4], rows, window)
    axes[4].set_xlabel("episode")

    if has_stage:
        for r in rows:
            if r.get("advanced"):
                for a in axes:
                    a.axvline(r["episode"], color="green", alpha=0.25)
        axes[0].text(0.01, 0.97, "green lines: curriculum stage advanced", transform=axes[0].transAxes,
                     fontsize=7, va="top")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    if show:
        plt.show()
    plt.close(fig)
    return out_path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="run folder (with episodes.csv) or the episodes.csv itself")
    ap.add_argument("--window", type=int, default=20, help="rolling window in episodes (default 20)")
    ap.add_argument("--out", help="picture to write (default <run-dir>/learning_curves.png)")
    ap.add_argument("--show", action="store_true", help="also open a window")
    args = ap.parse_args(argv)
    csv_path = args.run_dir if args.run_dir.endswith(".csv") else os.path.join(args.run_dir, "episodes.csv")
    if not os.path.exists(csv_path):
        raise SystemExit(f"No {csv_path}. Run training first, or pass the run folder.")
    rows = read_episodes(csv_path)
    print(f"Read {len(rows)} episodes from {os.path.abspath(csv_path)}")
    print(summarize(rows))
    if not rows:
        return
    out = args.out or os.path.join(os.path.dirname(csv_path), "learning_curves.png")
    try:
        print("Wrote", plot(rows, out, max(1, args.window), args.show))
        loss_out = os.path.join(os.path.dirname(os.path.abspath(out)), "loss_curve.png")
        wrote = plot_loss(rows, loss_out, max(1, args.window))
        print("Wrote", wrote) if wrote else print("No loss recorded yet, so no loss_curve.png.")
        q_out = plot_q(rows, os.path.join(os.path.dirname(os.path.abspath(out)), "q_curve.png"), max(1, args.window))
        print("Wrote", q_out) if q_out else print("No Q-values in this run, so no q_curve.png.")
    except ImportError:
        raise SystemExit("matplotlib is needed for the picture: pip install matplotlib") from None


if __name__ == "__main__":
    main()
