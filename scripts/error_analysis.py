"""Error analysis on validation for the two joint-signal MLPs and the raw video probe: a scores-over-time
figure and two tallies.

Outputs, in runs/<date>_error_analysis/:
    scores_over_time.png   score per frame for chosen episodes, failures shaded, gripper below
    scores_over_time_milestone.pdf   the same for two episodes, sized for the milestone
    failure_intervals.csv  every validation failure interval and how high each model scored it
    false_alarms.csv       the 20 highest-scoring runs of normal frames, and how close each is to a failure

Run from the repo root: python scripts/error_analysis.py
"""
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from robovad import data as rd
from robovad import evaluate as ev

RUNS = {  # label: saved validation scores, in the reference palette's categorical order
    "state + commands": ("runs/2026-11-11_mlp_state_action/val_scores.npz", "#2a78d6"),
    "state only": ("runs/2026-11-11_mlp_state/val_scores.npz", "#eb6834"),
    "video probe (raw)": ("runs/2026-11-11_video_probe/val_scores_raw.npz", "#1baf7a"),
}
# Three episodes with seen failures (many, several, one) and two whose only failure is object_not_dropped.
EPISODES = ["h_pickandplace_ep126", "h_pickandplace_ep186", "h_pickandplace_ep266",
            "h_pickandplace_ep7", "h_pickandplace_ep12"]
GRIPPER = 5  # joint index of the gripper
OUT_DIR = Path("runs") / f"{date.today().isoformat()}_error_analysis"

TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEEN_FILL, NOT_DROPPED_FILL = "#d9d8d3", "#ecebe7"


def load_scores() -> dict[str, dict[str, np.ndarray]]:
    """Per run, per validation episode, each frame's saved raw score (logit). Everything here ranks
    scores, so no squashing is applied: a sigmoid on float32 logits rounds the largest ones to exactly
    1.0, which ties them and caps how rare a score can appear."""
    return {label: dict(np.load(path)) for label, (path, _) in RUNS.items()}


def interval_table(scores, annotations: pd.DataFrame) -> pd.DataFrame:
    """Each validation failure interval, with each model's peak score inside it and that peak's
    percentile among all scored normal frames (low percentile = the model missed it)."""
    normal = _normal_scores(scores)
    val = annotations[annotations["episode_name"].isin(rd.load_split("validation"))].copy()
    for label, per_episode in scores.items():
        peaks = [per_episode[r.episode_name][r.start_frame:r.end_frame].max() for r in val.itertuples()]
        val[f"peak ({label})"] = np.round(peaks, 3)
        val[f"percentile ({label})"] = [round(100 * (normal[label] < p).mean(), 1) for p in peaks]
    val["n_frames"] = val["end_frame"] - val["start_frame"]
    val["in_main_score"] = val["type"].isin(ev.SEEN_TYPES)
    columns = ["episode_name", "type", "in_main_score", "start_frame", "end_frame", "n_frames"]
    sort_by = ["in_main_score", f"percentile ({next(iter(RUNS))})"]
    return val[columns + [c for c in val.columns if c.startswith(("peak", "percentile"))]] \
        .sort_values(sort_by, ascending=[False, True])


def _normal_scores(scores) -> dict[str, np.ndarray]:
    """All label-0 frames of the main validation score, per run."""
    labels = ev.frame_labels(ev.validation_ranges())
    return {
        label: np.concatenate([per_episode[e][l == 0] for e, l in labels.items()])
        for label, per_episode in scores.items()
    }


def as_rarity(scores) -> dict[str, dict[str, np.ndarray]]:
    """Each frame's score as how rare it is among that model's normal validation frames: -log10 of the
    fraction of normal frames scoring at least as high (1 = top 10%, 2 = top 1%, 3 = top 0.1%).

    Models trained with different losses produce scores on different scales; ranks put them on one
    scale, and ranks are what AUC measures. The log stretches the top tail, where detection happens,
    and compresses the bulk of ordinary frames near 0.
    """
    rarity = {}
    for label, normal in _normal_scores(scores).items():
        normal = np.sort(normal)
        n = len(normal)
        rarity[label] = {
            e: -np.log10(np.maximum(n - np.searchsorted(normal, s, side="left"), 1) / n)
            for e, s in scores[label].items()
        }
    return rarity


def false_alarm_table(scores, annotations: pd.DataFrame, top: int = 20) -> pd.DataFrame:
    """The highest-scoring runs of consecutive normal frames for the first model, above the 99th
    percentile of its normal scores, with the distance to the nearest annotated failure."""
    label = next(iter(RUNS))
    threshold = np.percentile(_normal_scores(scores)[label], 99)
    rows = []
    for episode, labels in ev.frame_labels(ev.validation_ranges()).items():
        episode_scores = scores[label][episode]
        alarm = (labels == 0) & (episode_scores > threshold)
        for start, end in _runs(alarm):
            peak = start + int(np.argmax(episode_scores[start:end]))
            rows.append({
                "episode_name": episode, "start_frame": start, "end_frame": end, "peak_frame": peak,
                f"peak ({label})": round(float(episode_scores[peak]), 3),
                "frames_to_nearest_failure": _distance_to_failure(episode, start, end, annotations),
            })
    alarms = pd.DataFrame(rows).astype({"frames_to_nearest_failure": "Int64"})
    return alarms.sort_values(f"peak ({label})", ascending=False).head(top)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [start, end) runs where mask is True."""
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _distance_to_failure(episode: str, start: int, end: int, annotations: pd.DataFrame) -> int | None:
    intervals = annotations[annotations["episode_name"] == episode]
    if intervals.empty:
        return None
    gaps = [max(iv.start_frame - end, start - iv.end_frame, 0) for iv in intervals.itertuples()]
    return int(min(gaps))


def plot_episodes(scores, annotations: pd.DataFrame, path: Path, episodes: list[str] = EPISODES,
                  runs: list[str] | None = None, width: float = 10, height_per_episode: float = 3.0) -> None:
    """Scores as rarity among each model's normal frames, for `runs` (default: all) on `episodes`."""
    rarity = as_rarity(scores)
    # The rarest possible score is "above every normal frame", 1 / n; leave a little headroom above it.
    top = np.log10(max(len(normal) for normal in _normal_scores(scores).values())) + 0.15
    runs = runs or list(RUNS)
    # Per episode: a score panel, a gripper panel sharing its frame axis, and a blank spacer row.
    fig = plt.figure(figsize=(width, height_per_episode * len(episodes)))
    grid = fig.add_gridspec(3 * len(episodes), 1, height_ratios=[3, 1, 1.5] * len(episodes), hspace=0.12)
    axes = []
    for i, episode in enumerate(episodes):
        score_ax = fig.add_subplot(grid[3 * i])
        grip_ax = fig.add_subplot(grid[3 * i + 1], sharex=score_ax)
        axes += [score_ax, grip_ax]
        intervals = annotations[annotations["episode_name"] == episode]
        for ax in (score_ax, grip_ax):
            _shade_failures(ax, intervals)
            _style(ax)

        for label in runs:
            score_ax.plot(rarity[label][episode], color=RUNS[label][1], linewidth=1.5, label=label)
        score_ax.set_ylim(0, top)
        score_ax.set_yticks([1, 2, 3, 4], ["10%", "1%", "0.1%", "0.01%"])
        score_ax.set_ylabel("top % of\nnormal", color=MUTED)
        score_ax.set_title(f"{episode}  (T = {rd.episode_length(episode)})", loc="left", fontsize=10, color=TEXT)
        score_ax.tick_params(labelbottom=False)

        proprio = rd.load_proprio(episode)
        grip_ax.plot(proprio["state"][:, GRIPPER], color=MUTED, linewidth=1.2, label="gripper state")
        grip_ax.plot(proprio["action"][:, GRIPPER], color=MUTED, linewidth=1.2, linestyle=":", label="gripper command")
        grip_ax.set_ylabel("gripper", color=MUTED)
        grip_ax.set_xlim(0, rd.episode_length(episode))
    axes[-1].set_xlabel("frame (30 fps)", color=MUTED)

    handles = [
        *axes[0].get_legend_handles_labels()[0],
        *axes[1].get_legend_handles_labels()[0],
        Patch(facecolor=SEEN_FILL, label="seen failure (scored as 1)"),
        Patch(facecolor=NOT_DROPPED_FILL, hatch="///", edgecolor=MUTED, label="object not dropped (not in main score)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, axes[0].get_position().y1 + 0.3 / fig.get_figheight()))  # clear the title
    fig.savefig(path, dpi=150, bbox_inches="tight")


def _shade_failures(ax, intervals: pd.DataFrame) -> None:
    for iv in intervals.itertuples():
        if iv.type == "object_not_dropped":
            ax.axvspan(iv.start_frame, iv.end_frame, facecolor=NOT_DROPPED_FILL, hatch="///",
                       edgecolor=MUTED, linewidth=0, zorder=0)
        else:
            ax.axvspan(iv.start_frame, iv.end_frame, facecolor=SEEN_FILL, linewidth=0, zorder=0)


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    annotations = rd.load_annotations()

    intervals = interval_table(scores, annotations)
    intervals.to_csv(OUT_DIR / "failure_intervals.csv", index=False)
    alarms = false_alarm_table(scores, annotations)
    alarms.to_csv(OUT_DIR / "false_alarms.csv", index=False)
    plot_episodes(scores, annotations, OUT_DIR / "scores_over_time.png")
    # Compact vector version for the milestone: one episode with caught failures, one with only object_not_dropped,
    # comparing the two inputs (joint signals vs. video).
    plot_episodes(scores, annotations, OUT_DIR / "scores_over_time_milestone.pdf",
                  episodes=["h_pickandplace_ep186", "h_pickandplace_ep7"], runs=["state only", "video probe (raw)"],
                  width=7.5, height_per_episode=1.85)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("Failure intervals, lowest percentile first:\n", intervals.to_string(index=False))
        print("\nTop false alarms:\n", alarms.to_string(index=False))
    print(f"\nsaved {OUT_DIR}")


if __name__ == "__main__":
    main()
