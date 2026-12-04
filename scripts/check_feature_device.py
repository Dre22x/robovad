"""Do DINOv2 features depend on the device they were extracted on? Train and validation features were extracted on
the Mac (MPS); test features on an AWS T4 (CUDA). This re-extracts a few test episodes on the Mac and compares them
with the T4 files, at two levels:
    features   relative L2 error and cosine similarity per sampled frame, and max absolute difference
    scores     every video finalist (all seeds) scored on both versions: max absolute score difference, relative to
               the score spread, and the rank correlation of frame scores
    AUC        micro AUC of each of those models on each official population's rows for these episodes (where both
               labels occur), with T4 and with MPS features
For scale, a few training episodes are re-extracted on the same Mac and compared with their saved features (the
same-device repeat difference).

Run from the repo root (after the test run; it reads test features):
    python scripts/check_feature_device.py
"""
import json
from datetime import date
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from transformers import Dinov2Model

from extract_dinov2 import MODEL_NAME, TEST_OUT, extract_episode
from robovad import data as rd
from robovad import video
from robovad import evaluate as ev
from test_run import FINALISTS, POPULATIONS, score

EPISODES_PER_TASK = 2
TRAIN_EPISODES = 3
OUT_DIR = Path("runs") / f"{date.today().isoformat()}_feature_device_check"


def pick(episodes: list[str], per_task: int, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    chosen = []
    for task in rd.TASKS:
        in_task = sorted(e for e in episodes if rd.task_of(e) == task)
        chosen += list(rng.choice(in_task, size=min(per_task, len(in_task)), replace=False))
    return sorted(chosen)


def compare_features(new: dict, saved_path: Path) -> dict:
    saved = dict(np.load(saved_path))
    assert np.array_equal(new["frame_index"], saved["frame_index"]), f"{saved_path}: sampled frames differ"
    result = {}
    for camera in rd.CAMERAS:
        a, b = new[camera].astype(np.float64), saved[camera].astype(np.float64)
        relative = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
        cosine = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        result[camera] = {"max relative L2": float(relative.max()), "median relative L2": float(np.median(relative)),
                          "min cosine": float(cosine.min()), "max abs": float(np.abs(a - b).max())}
    return result


def main() -> None:
    test_episodes = pick(rd.load_split("test"), EPISODES_PER_TASK)
    train_episodes = pick(rd.load_split("train"), 1)[:TRAIN_EPISODES]
    mps_folder = OUT_DIR / "mps_test_features"
    mps_folder.mkdir(parents=True, exist_ok=True)
    model = Dinov2Model.from_pretrained(MODEL_NAME).to("mps").eval()
    results = {"test episodes": test_episodes, "train episodes": train_episodes, "features": {}, "scores": {}, "auc": {}}
    populations = {p: r[r["episode_name"].isin(test_episodes)] for p in POPULATIONS
                   for r in [ev.official_ranges(p)]}
    populations = {p: r for p, r in populations.items() if r["label"].nunique() == 2}

    for group, episodes, saved_folder in (("T4 vs MPS (test)", test_episodes, TEST_OUT),
                                          ("MPS repeat (train)", train_episodes, video.FEATURES)):
        for episode in episodes:
            new = extract_episode(model, episode, stride=3, device="mps", batch_size=64)
            if saved_folder == TEST_OUT:
                np.savez(mps_folder / f"{episode}.npz", **new)
            results["features"][f"{group}: {episode}"] = compare_features(new, saved_folder / f"{episode}.npz")
            worst = results["features"][f"{group}: {episode}"]
            print(f"{group} {episode}: " + "; ".join(
                f"{c} max rel {worst[c]['max relative L2']:.2e}, min cos {worst[c]['min cosine']:.6f}" for c in rd.CAMERAS),
                flush=True)

    for name, (kind, runs) in FINALISTS.items():
        if "video" not in name:
            continue
        for seed, run in enumerate(runs):
            t4 = score(kind, run, test_episodes, TEST_OUT)
            mps = score(kind, run, test_episodes, mps_folder)
            a, b = np.concatenate([t4[e] for e in test_episodes]), np.concatenate([mps[e] for e in test_episodes])
            row = {"max abs": float(np.abs(a - b).max()), "max abs / score std": float(np.abs(a - b).max() / a.std()),
                   "spearman": float(spearmanr(a, b).statistic)}
            results["scores"][f"{name}, seed {seed}"] = row
            print(f"scores {name}, seed {seed}: max |T4 - MPS| {row['max abs']:.2e} "
                  f"({row['max abs / score std']:.2e} of the score std), spearman {row['spearman']:.6f}", flush=True)
            for population, ranges in populations.items():
                auc = {"T4": ev.micro_auc(ranges, t4), "MPS": ev.micro_auc(ranges, mps)}
                auc["difference (points)"] = 100 * (auc["T4"] - auc["MPS"])
                results["auc"][f"{name}, seed {seed}, {population}"] = auc
    worst = max(abs(a["difference (points)"]) for a in results["auc"].values())
    results["largest AUC difference (points)"] = worst
    print(f"largest |AUC(T4) - AUC(MPS)| over {len(results['auc'])} model-population pairs: {worst:.4f} points")

    (OUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"saved {OUT_DIR}")


if __name__ == "__main__":
    main()
