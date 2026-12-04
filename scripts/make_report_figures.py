"""Generate vector PDF figures for final_report/figures/ from saved metrics and test scores.

Outputs:
    final_report/figures/test_overview.pdf     Figure 1: sealed test micro AUC + cross-task reversal
    final_report/figures/scores_over_time.pdf  Figure 2: qualitative rarity traces on 3 test episodes

Run from the repo root: python scripts/make_report_figures.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from robovad import data as rd
from robovad import evaluate as ev
from test_breakdown import population_models

OUT_DIR = Path("final_report/figures")
TEST_DIR = Path("runs/2026-11-29_test_run")
BREAKDOWN_DIR = Path("runs/2026-11-29_test_breakdown")

# Palette matching milestone/figures/scores_over_time.pdf
ORANGE = "#eb6834"
BLUE = "#2a78d6"
GREEN = "#1baf7a"
PURPLE = "#7a5195"
ROSE = "#d45087"
GOLD = "#d99b26"
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
SEEN_FILL = "#d9d8d3"
UNSEEN_FILL = "#ecebe7"

PUBLISHED_BEST = {
    "in_domain": 94.6,
    "cross_anomaly": 79.6,
    "cross_task": 72.0,
    "cross_task+anomaly": 67.4,
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def style_ax(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def make_figure1() -> None:
    """Figure 1: (a) 4-population sealed test overview; (b) cross-task reversal by target task."""
    pops = ("in_domain", "cross_anomaly", "cross_task", "cross_task+anomaly")
    pop_labels = ["In-domain", "Cross-\nanomaly", "Cross-\ntask", "Cross-task\n+anomaly"]
    test_data = {p: load_json(TEST_DIR / f"metrics_{p}.json") for p in pops}

    ct_rings = load_json(BREAKDOWN_DIR / "metrics_cross_task_h_rings_on_peg.json")
    ct_pour = load_json(BREAKDOWN_DIR / "metrics_cross_task_h_pour_rice.json")
    ct_all = test_data["cross_task"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.20}
    )

    # --- Panel (a): Main 4 test populations ---
    series_a = [
        ("joint transformer state", "Joint Tr. (state)", ORANGE, "o", -0.24),
        ("joint transformer state_action", "Joint Tr. (s+c)", BLUE, "s", -0.12),
        ("video transformer raw", "Video Tr. (raw)", GREEN, "^", 0.00),
        ("forecast state_action h30", "Joint Forec. (s+c, h=30)", PURPLE, "D", 0.12),
        ("forecast video_raw h10", "Video Forec. (h=10)", ROSE, "v", 0.24),
    ]
    xs = np.arange(len(pops))
    ax1.axhline(50, color="#b8b6b0", linestyle=":", linewidth=0.9, zorder=1)

    for i, p in enumerate(pops):
        fl = 100.0 * test_data[p][f"{p}: floor"]["micro"]["auc"]
        ax1.hlines(fl, i - 0.34, i + 0.34, colors=MUTED, linestyles="--", linewidth=1.3, zorder=2)
        pub = PUBLISHED_BEST[p]
        ax1.hlines(pub, i - 0.34, i + 0.34, colors=TEXT, linestyles="-", linewidth=1.1, zorder=2)

    for key, label, color, marker, dx in series_a:
        vals, lo_err, hi_err = [], [], []
        for p in pops:
            est = test_data[p][f"{p}: {key}"]["micro"]
            v, lo, hi = 100.0 * est["auc"], 100.0 * est["low"], 100.0 * est["high"]
            vals.append(v)
            lo_err.append(v - lo)
            hi_err.append(hi - v)
        ax1.errorbar(
            xs + dx, vals, yerr=[lo_err, hi_err], fmt=marker, color=color,
            markersize=4.5, elinewidth=1.1, capsize=2.0, capthick=0.9, label=label, zorder=4
        )

    style_ax(ax1)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(pop_labels, fontsize=8, color=TEXT)
    ax1.set_ylim(34, 102)
    ax1.set_yticks([40, 50, 60, 70, 80, 90, 100])
    ax1.set_ylabel("Frame-level micro AUC (×100)", fontsize=8.5, color=MUTED)
    ax1.set_title("(a) Sealed test set (4 official populations)", loc="left", fontsize=9, fontweight="bold", color=TEXT)

    # --- Panel (b): Cross-task reversal ---
    ct_sources = [
        ("Rings\non peg", ct_rings, ""),
        ("Pour\nrice", ct_pour, ""),
        ("Aggregated\ncross-task", ct_all, "cross_task: "),
    ]
    series_b = [
        ("joint transformer state", "Joint Tr. (state)", ORANGE, "o", -0.18),
        ("joint transformer state_action", "Joint Tr. (s+c)", BLUE, "s", -0.06),
        ("video transformer raw", "Video Tr. (raw)", GREEN, "^", 0.06),
        ("fusion F2 (joint transformer state + video transformer raw)", "Fusion F2 (Joint+Video)", GOLD, "P", 0.18),
    ]
    xb = np.arange(len(ct_sources))
    ax2.axhline(50, color="#b8b6b0", linestyle=":", linewidth=0.9, zorder=1)
    ax2.axvline(1.5, color=GRID, linestyle="-", linewidth=1.0, zorder=1)

    for i, (_, d, pref) in enumerate(ct_sources):
        fl = 100.0 * d[f"{pref}floor"]["micro"]["auc"]
        ax2.hlines(fl, i - 0.30, i + 0.30, colors=MUTED, linestyles="--", linewidth=1.3, zorder=2)
    ax2.hlines(PUBLISHED_BEST["cross_task"], 2 - 0.30, 2 + 0.30, colors=TEXT, linestyles="-", linewidth=1.1, zorder=2)

    for key, label, color, marker, dx in series_b:
        vals, lo_err, hi_err = [], [], []
        for _, d, pref in ct_sources:
            est = d[f"{pref}{key}"]["micro"]
            v, lo, hi = 100.0 * est["auc"], 100.0 * est["low"], 100.0 * est["high"]
            vals.append(v)
            lo_err.append(v - lo)
            hi_err.append(hi - v)
        # Faint slope line connecting Rings on peg -> Pour rice to highlight reversal
        ax2.plot([xb[0] + dx, xb[1] + dx], [vals[0], vals[1]], color=color, alpha=0.35, linewidth=1.0, zorder=3)
        ax2.errorbar(
            xb + dx, vals, yerr=[lo_err, hi_err], fmt=marker, color=color,
            markersize=4.5, elinewidth=1.1, capsize=2.0, capthick=0.9, label=label, zorder=4
        )

    style_ax(ax2)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[0] for s in ct_sources], fontsize=8, color=TEXT)
    ax2.set_ylim(34, 102)
    ax2.set_yticks([40, 50, 60, 70, 80, 90, 100])
    ax2.tick_params(labelleft=False)
    ax2.set_title("(b) Cross-task reversal by target task", loc="left", fontsize=9, fontweight="bold", color=TEXT)

    # Shared legend above both panels
    handles = [
        Line2D([0], [0], color=ORANGE, marker="o", linestyle="none", markersize=5, label="Joint Tr. (state)"),
        Line2D([0], [0], color=BLUE, marker="s", linestyle="none", markersize=5, label="Joint Tr. (s+c)"),
        Line2D([0], [0], color=GREEN, marker="^", linestyle="none", markersize=5, label="Video Tr. (raw)"),
        Line2D([0], [0], color=PURPLE, marker="D", linestyle="none", markersize=4.8, label="Joint Forec. (s+c, h=30)"),
        Line2D([0], [0], color=ROSE, marker="v", linestyle="none", markersize=5, label="Video Forec. (h=10)"),
        Line2D([0], [0], color=GOLD, marker="P", linestyle="none", markersize=5.5, label="Fusion F2 (Joint+Video)"),
        Line2D([0], [0], color=MUTED, linestyle="--", linewidth=1.3, label="Time floor (t)"),
        Line2D([0], [0], color=TEXT, linestyle="-", linewidth=1.2, label="Published best (FlowJigsaw)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.6,
        bbox_to_anchor=(0.5, 0.99), columnspacing=1.1, handletextpad=0.45
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "test_overview.pdf"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def _rarity_for_population(population: str, models: dict, model_keys: list[str]) -> dict[str, dict[str, np.ndarray]]:
    ranges = ev.official_ranges(population)
    labels = ev.frame_labels(ranges)
    rarity = {}
    for mk in model_keys:
        scores = models[mk]
        normal = np.sort(np.concatenate([scores[e][lbl == 0] for e, lbl in labels.items()]))
        n = len(normal)
        rarity[mk] = {
            e: -np.log10(np.maximum(n - np.searchsorted(normal, s, side="left"), 1) / n)
            for e, s in scores.items()
        }
    return rarity


def make_figure2() -> None:
    """Figure 2: Qualitative rarity traces + gripper signals on 3 revealing test episodes."""
    panels = [
        ("cross_task", "h_rings_on_peg_ep103", "cross_task: Joint Tr. catches both failed grasps"),
        ("cross_task", "h_pour_rice_ep55", "cross_task: Joint Tr. catches grasp, misses late drop (spill)"),
        ("cross_anomaly", "h_pickandplace_ep247", "cross_anomaly: Joint Tr. fires on removed drop, misses not-dropped"),
    ]
    model_specs = [
        ("joint transformer state", "Joint Tr. (state)", ORANGE, 1.35),
        ("video transformer raw", "Video Tr. (raw)", GREEN, 1.25),
        ("forecast state_action h30", "Joint Forec. (s+c, h=30)", PURPLE, 1.25),
    ]
    model_keys = [m[0] for m in model_specs]

    pops_needed = sorted({p[0] for p in panels})
    rarities = {}
    for pop in pops_needed:
        models = population_models(pop, TEST_DIR)
        rarities[pop] = _rarity_for_population(pop, models, model_keys)

    annotations = rd.load_annotations()
    annotations = annotations[annotations["end_frame"] > annotations["start_frame"]]

    fig = plt.figure(figsize=(7.6, 3.38))
    n_p = len(panels)
    ratios = []
    for i in range(n_p):
        ratios += [2.35, 0.9]
        if i < n_p - 1:
            ratios.append(1.55)
    grid = fig.add_gridspec(len(ratios), 1, height_ratios=ratios, hspace=0.15)

    top_y = 4.4
    gripper_idx = 5

    for i, (pop, ep, subtitle) in enumerate(panels):
        row0 = 3 * i
        score_ax = fig.add_subplot(grid[row0])
        grip_ax = fig.add_subplot(grid[row0 + 1], sharex=score_ax)

        ep_len = rd.episode_length(ep)
        ivs = annotations[annotations["episode_name"] == ep].sort_values("start_frame")
        pos_types = set(ev.SEEN_TYPES) if pop == "cross_task" else set(ev.UNSEEN_TYPES)

        for ax in (score_ax, grip_ax):
            for iv in ivs.itertuples():
                if iv.type in pos_types:
                    ax.axvspan(iv.start_frame, iv.end_frame, facecolor=SEEN_FILL, linewidth=0, zorder=0)
                else:
                    ax.axvspan(
                        iv.start_frame, iv.end_frame, facecolor=UNSEEN_FILL, hatch="///",
                        edgecolor="#787672", linewidth=0, zorder=0
                    )
            style_ax(ax)

        for iv in ivs.itertuples():
            mid = 0.5 * (iv.start_frame + iv.end_frame)
            short_lbl = {
                "failed_grasp": "failed grasp",
                "object_drop": "drop (spill)" if ep.startswith("h_pour_rice") else "drop",
                "collision": "collision",
                "object_not_dropped": "not dropped",
                "placement_failure": "placement",
            }.get(iv.type, iv.type)
            if iv.type not in pos_types:
                short_lbl += " (removed)"
            score_ax.text(
                mid, top_y - 0.12, short_lbl, ha="center", va="top", fontsize=7.4,
                color=MUTED, style="italic" if iv.type not in pos_types else "normal",
                bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "pad": 0.8},
            )

        for mk, _, color, lw in model_specs:
            score_ax.plot(rarities[pop][mk][ep], color=color, linewidth=lw, alpha=0.92)

        score_ax.set_ylim(0, top_y)
        score_ax.set_yticks([1, 2, 3, 4], ["10%", "1%", "0.1%", "0.01%"])
        score_ax.tick_params(axis="y", labelsize=6.8)
        score_ax.set_ylabel("top % of\nnormal", fontsize=7.6, color=MUTED)
        score_ax.set_title(f"{ep} (T = {ep_len}) — {subtitle}", loc="left", fontsize=8.0, fontweight="bold", color=TEXT, pad=3)
        score_ax.tick_params(labelbottom=False)

        proprio = rd.load_proprio(ep)
        grip_ax.plot(proprio["state"][:, gripper_idx], color=MUTED, linewidth=1.15)
        grip_ax.plot(proprio["action"][:, gripper_idx], color=MUTED, linewidth=1.05, linestyle=":")
        grip_ax.tick_params(labelsize=7.0)
        grip_ax.set_ylabel("gripper", fontsize=7.6, color=MUTED)
        grip_ax.set_xlim(0, ep_len)
        grip_ax.set_ylim(-5, 68)
        grip_ax.set_yticks([0, 50])
        if i == n_p - 1:
            grip_ax.set_xlabel("frame (30 fps)", fontsize=8.6, color=MUTED)

    handles = [
        Line2D([0], [0], color=ORANGE, linewidth=1.5, label="Joint Tr. (state)"),
        Line2D([0], [0], color=GREEN, linewidth=1.4, label="Video Tr. (raw)"),
        Line2D([0], [0], color=PURPLE, linewidth=1.4, label="Joint Forec. (s+c, h=30)"),
        Line2D([0], [0], color=MUTED, linewidth=1.15, label="gripper state"),
        Line2D([0], [0], color=MUTED, linewidth=1.1, linestyle=":", label="gripper cmd"),
        Patch(facecolor=SEEN_FILL, label="evaluated failure (label 1)"),
        Patch(facecolor=UNSEEN_FILL, hatch="///", edgecolor="#787672", label="removed failure (unscored)"),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.0,
        bbox_to_anchor=(0.5, 0.92), columnspacing=1.0, handletextpad=0.45
    )

    path = OUT_DIR / "scores_over_time.pdf"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    make_figure1()
    make_figure2()


if __name__ == "__main__":
    main()
