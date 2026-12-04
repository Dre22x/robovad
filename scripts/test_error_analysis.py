"""Post-test error analysis (Rule 6) on the saved test-run scores: worst misses and worst false alarms
for each finalist family across the four official test populations.

Outputs, in runs/<date>_test_error_analysis/:
    misses_<population>_<model>.csv        20 lowest-percentile failure intervals (by peak score)
    false_alarms_<population>_<model>.csv  20 highest-scoring runs of normal frames above the 99th percentile
    summary.json                           compact tallies of miss/false-alarm causes and Figure 2 candidates

Run from the repo root: python scripts/test_error_analysis.py
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from robovad import data as rd
from robovad import evaluate as ev
from test_breakdown import population_models
from test_run import POPULATIONS

TEST_RUN = Path("runs/2026-11-29_test_run")

MODELS = {
    "joint_state": "joint transformer state",
    "joint_sc": "joint transformer state_action",
    "video_raw": "video transformer raw",
    "video_raw_diff": "video transformer raw_diff",
    "forecast_sc_h30": "forecast state_action h30",
    "forecast_video_h10": "forecast video_raw h10",
}

POPULATION_TYPES = {
    "in_domain": (set(ev.SEEN_TYPES), set(ev.UNSEEN_TYPES)),
    "cross_anomaly": (set(ev.UNSEEN_TYPES), set(ev.SEEN_TYPES)),
    "cross_task": (set(ev.SEEN_TYPES), set(ev.UNSEEN_TYPES)),
    "cross_task+anomaly": (set(ev.UNSEEN_TYPES), set(ev.SEEN_TYPES)),
}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _normal_scores(ranges: pd.DataFrame, scores: dict[str, np.ndarray]) -> np.ndarray:
    labels = ev.frame_labels(ranges)
    return np.concatenate([scores[e][lbl == 0] for e, lbl in labels.items()])


def _nearest_interval(intervals: pd.DataFrame, start: int, end: int) -> tuple[int | None, str | None, int | None]:
    """(gap in frames, interval type, signed offset after interval end if alarm follows it)."""
    if intervals.empty:
        return None, None, None
    best_gap, best_type, best_after = None, None, None
    for iv in intervals.itertuples():
        gap = int(max(iv.start_frame - end, start - iv.end_frame, 0))
        after = int(start - iv.end_frame) if start >= iv.end_frame else None
        if best_gap is None or gap < best_gap:
            best_gap, best_type, best_after = gap, iv.type, after
    return best_gap, best_type, best_after


def miss_table(population: str, ranges: pd.DataFrame, scores: dict[str, np.ndarray],
               annotations: pd.DataFrame) -> pd.DataFrame:
    """Every positive failure interval in `population`, sorted by lowest peak percentile among normal frames."""
    pos_types, _ = POPULATION_TYPES[population]
    episodes = set(ranges["episode_name"].unique())
    normal = np.sort(_normal_scores(ranges, scores))
    n_normal = len(normal)

    iv_df = annotations[
        annotations["episode_name"].isin(episodes)
        & annotations["type"].isin(pos_types)
        & (annotations["end_frame"] > annotations["start_frame"])
    ].copy()

    rows = []
    for r in iv_df.itertuples():
        ep = r.episode_name
        ep_len = rd.episode_length(ep)
        seg = scores[ep][r.start_frame:r.end_frame]
        peak = float(seg.max())
        mean = float(seg.mean())
        peak_pct = 100.0 * float(np.searchsorted(normal, peak, side="left")) / n_normal
        mean_pct = 100.0 * float(np.searchsorted(normal, mean, side="left")) / n_normal
        rows.append({
            "episode_name": ep,
            "task": rd.task_of(ep),
            "type": r.type,
            "severity": getattr(r, "severity", None),
            "visibility": getattr(r, "visibility", None),
            "start_frame": int(r.start_frame),
            "end_frame": int(r.end_frame),
            "n_frames": int(r.end_frame - r.start_frame),
            "episode_length": ep_len,
            "rel_end": round(float(r.end_frame) / ep_len, 3),
            "peak_score": round(peak, 4),
            "peak_pct": round(peak_pct, 2),
            "mean_pct": round(mean_pct, 2),
        })
    return pd.DataFrame(rows).sort_values(["peak_pct", "mean_pct"], ascending=[True, True]).reset_index(drop=True)


def false_alarm_table(population: str, ranges: pd.DataFrame, scores: dict[str, np.ndarray],
                      annotations: pd.DataFrame, top: int = 20) -> pd.DataFrame:
    """Top runs of scored normal frames above the 99th percentile, annotated with distance to failures."""
    pos_types, rem_types = POPULATION_TYPES[population]
    normal = _normal_scores(ranges, scores)
    threshold = float(np.percentile(normal, 99))
    labels = ev.frame_labels(ranges)
    ann_by_ep = {ep: df for ep, df in annotations[annotations["end_frame"] > annotations["start_frame"]].groupby("episode_name")}

    rows = []
    for ep, lbl in labels.items():
        ep_scores = scores[ep]
        alarm = (lbl == 0) & (ep_scores > threshold)
        if not alarm.any():
            continue
        ep_ann = ann_by_ep.get(ep, annotations.iloc[0:0])
        pos_ann = ep_ann[ep_ann["type"].isin(pos_types)]
        rem_ann = ep_ann[ep_ann["type"].isin(rem_types)]
        task = rd.task_of(ep)
        for start, end in _runs(alarm):
            peak_idx = start + int(np.argmax(ep_scores[start:end]))
            pos_gap, pos_type, _ = _nearest_interval(pos_ann, start, end)
            rem_gap, rem_type, rem_after = _nearest_interval(rem_ann, start, end)
            # Categorize likely cause
            if rem_gap is not None and rem_gap <= 60:
                cause = f"near_removed_{rem_type}"
            elif pos_gap is not None and pos_gap <= 30:
                cause = f"boundary_{pos_type}"
            elif not ep_ann.empty:
                cause = "failure_ep_distant"
            else:
                cause = "clean_normal_ep"
            rows.append({
                "episode_name": ep,
                "task": task,
                "start_frame": int(start),
                "end_frame": int(end),
                "n_frames": int(end - start),
                "peak_frame": int(peak_idx),
                "peak_score": round(float(ep_scores[peak_idx]), 4),
                "gap_to_pos": pos_gap,
                "nearest_pos_type": pos_type,
                "gap_to_removed": rem_gap,
                "nearest_removed_type": rem_type,
                "after_removed_frames": rem_after,
                "cause": cause,
            })
    df = pd.DataFrame(rows).sort_values("peak_score", ascending=False).head(top).reset_index(drop=True)
    return df


def summarize_misses(df: pd.DataFrame, top: int = 20) -> dict:
    worst = df.head(top)
    return {
        "total_intervals": int(len(df)),
        "median_peak_pct": round(float(df["peak_pct"].median()), 1),
        "pct_below_90th": round(100.0 * float((df["peak_pct"] < 90).mean()), 1),
        "pct_below_50th": round(100.0 * float((df["peak_pct"] < 50).mean()), 1),
        "worst20_max_peak_pct": round(float(worst["peak_pct"].max()), 1),
        "worst20_by_type": worst["type"].value_counts().to_dict(),
        "worst20_by_task": worst["task"].value_counts().to_dict(),
        "worst20_by_severity": worst["severity"].value_counts().to_dict(),
        "worst20_by_visibility": worst["visibility"].value_counts().to_dict(),
        "worst20_median_len": round(float(worst["n_frames"].median()), 1),
    }


def summarize_alarms(df: pd.DataFrame) -> dict:
    return {
        "n_top": int(len(df)),
        "by_cause": df["cause"].value_counts().to_dict(),
        "by_task": df["task"].value_counts().to_dict(),
        "within_30_of_pos": int((df["gap_to_pos"].dropna() <= 30).sum()),
        "within_60_of_removed": int((df["gap_to_removed"].dropna() <= 60).sum()),
        "in_clean_normal_ep": int((df["cause"] == "clean_normal_ep").sum()),
    }


def find_figure_candidates(all_models: dict, annotations: pd.DataFrame) -> dict:
    """Find illustrative test episodes for qualitative plots across three distinct regimes."""
    ann = annotations[annotations["end_frame"] > annotations["start_frame"]]

    def ep_stats(population: str, episodes: list[str], model_keys: list[str]) -> list[dict]:
        ranges = ev.official_ranges(population)
        pos_types, _ = POPULATION_TYPES[population]
        normals = {k: np.sort(_normal_scores(ranges, all_models[population][MODELS[k]])) for k in model_keys}
        out = []
        for ep in episodes:
            ep_ann = ann[ann["episode_name"] == ep]
            pos_iv = ep_ann[ep_ann["type"].isin(pos_types)]
            if pos_iv.empty:
                continue
            row = {
                "episode": ep,
                "length": rd.episode_length(ep),
                "types": ep_ann["type"].value_counts().to_dict(),
                "n_pos": int(len(pos_iv)),
            }
            for k in model_keys:
                s = all_models[population][MODELS[k]][ep]
                peaks = [100.0 * np.searchsorted(normals[k], s[r.start_frame:r.end_frame].max(), side="left") / len(normals[k])
                         for r in pos_iv.itertuples()]
                means = [100.0 * np.searchsorted(normals[k], s[r.start_frame:r.end_frame].mean(), side="left") / len(normals[k])
                         for r in pos_iv.itertuples()]
                row[f"{k}_peak_pct_mean"] = round(float(np.mean(peaks)), 1)
                row[f"{k}_mean_pct_mean"] = round(float(np.mean(means)), 1)
            out.append(row)
        return out

    candidates = {}

    # 1. Rings on peg (cross_task): joint high, video low
    ct_ranges = ev.official_ranges("cross_task")
    rings_eps = [e for e in ct_ranges.loc[ct_ranges["label"] == 1, "episode_name"].unique() if rd.task_of(e) == "h_rings_on_peg"]
    rings_stats = ep_stats("cross_task", rings_eps, ["joint_state", "video_raw", "forecast_sc_h30"])
    rings_stats = [r for r in rings_stats if 200 <= r["length"] <= 600 and r["n_pos"] >= 2]
    rings_stats.sort(key=lambda r: (r["joint_state_mean_pct_mean"] - r["video_raw_mean_pct_mean"]), reverse=True)
    candidates["rings_joint_beats_video"] = rings_stats[:8]

    # 2. Pour rice (cross_task): object_drop (spilled rice) where video beats joint
    pour_eps = [e for e in ct_ranges.loc[ct_ranges["label"] == 1, "episode_name"].unique() if rd.task_of(e) == "h_pour_rice"]
    pour_stats = ep_stats("cross_task", pour_eps, ["joint_state", "video_raw", "forecast_sc_h30"])
    pour_stats = [r for r in pour_stats if 200 <= r["length"] <= 600 and "object_drop" in r["types"]]
    pour_stats.sort(key=lambda r: (r["video_raw_mean_pct_mean"] - r["joint_state_mean_pct_mean"]), reverse=True)
    candidates["pour_video_beats_joint"] = pour_stats[:8]

    # 3. Cross anomaly: object_not_dropped or collision where forecaster beats supervised joint
    ca_ranges = ev.official_ranges("cross_anomaly")
    ca_eps = list(ca_ranges.loc[ca_ranges["label"] == 1, "episode_name"].unique())
    ca_stats = ep_stats("cross_anomaly", ca_eps, ["joint_state", "video_raw", "forecast_sc_h30"])
    ca_nd = [r for r in ca_stats if "object_not_dropped" in r["types"] and 200 <= r["length"] <= 600]
    ca_nd.sort(key=lambda r: (r["forecast_sc_h30_mean_pct_mean"] - r["joint_state_mean_pct_mean"]), reverse=True)
    candidates["cross_anomaly_not_dropped"] = ca_nd[:8]

    ca_col = [r for r in ca_stats if "collision" in r["types"] and "object_not_dropped" not in r["types"]
              and len(r["types"]) <= 2 and 200 <= r["length"] <= 550]
    ca_col.sort(key=lambda r: (r["forecast_sc_h30_mean_pct_mean"] - r["joint_state_mean_pct_mean"]), reverse=True)
    candidates["cross_anomaly_collision"] = ca_col[:8]

    return candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=TEST_RUN)
    parser.add_argument("--out-dir", type=Path, default=Path("runs") / f"{date.today().isoformat()}_test_error_analysis")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    annotations = rd.load_annotations()
    all_models = {pop: population_models(pop, args.run_dir) for pop in POPULATIONS}

    summary = {"misses": {}, "false_alarms": {}}
    for pop in POPULATIONS:
        ranges = ev.official_ranges(pop)
        summary["misses"][pop] = {}
        summary["false_alarms"][pop] = {}
        for short, full in MODELS.items():
            scores = all_models[pop][full]
            misses = miss_table(pop, ranges, scores, annotations)
            alarms = false_alarm_table(pop, ranges, scores, annotations, top=20)
            misses.head(20).to_csv(args.out_dir / f"misses_{pop}_{short}.csv", index=False)
            alarms.to_csv(args.out_dir / f"false_alarms_{pop}_{short}.csv", index=False)
            summary["misses"][pop][short] = summarize_misses(misses, top=20)
            summary["false_alarms"][pop][short] = summarize_alarms(alarms)

    summary["figure_candidates"] = find_figure_candidates(all_models, annotations)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved post-test error analysis to {args.out_dir}")


if __name__ == "__main__":
    main()
