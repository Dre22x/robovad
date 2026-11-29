"""Tuning study for the video transformer (raw+diff): train every setting in configs/tuning/ with three seeds on
the unseen-task proxy, then pick the setting whose seed ensemble scores highest on that proxy.

Selection: each setting's three seeds are combined as in the test run (each seed standardized over the evaluated
frames, then averaged per frame). The winner has the highest ensemble micro AUC on the task proxy; between settings
within 0.5 points of each other, the higher within-failure-episode AUC wins. The winner's task-proxy AUC is
optimistic (it was chosen on that proxy); the type proxy, validation and test stay clean.

Run from the repo root:
    python scripts/tune_video_transformer.py train
    python scripts/tune_video_transformer.py select
"""
import argparse
import json
import subprocess
import sys
from datetime import date
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from robovad import evaluate as ev
from robovad.proxies import unseen_task
from robovad.report import as_json
from test_run import both_levels, seed_average

CONFIGS = sorted(Path("configs/tuning").glob("tune_video_raw_diff_*.yaml"))
SEEDS = (0, 1, 2)
TIE = 0.005  # micro AUCs closer than this count as tied; within-episode AUC decides


def run_folder(config: Path, seed: int) -> Path:
    """The latest run folder of one setting and seed on the task proxy."""
    matches = sorted(Path("runs").glob(f"*_{config.stem}_seed{seed}_proxy_task"))
    if not matches:
        raise SystemExit(f"no task-proxy run for {config.stem}, seed {seed}; run `train` first")
    return matches[-1]


def train() -> None:
    for config in CONFIGS:
        for seed in SEEDS:
            print(f"== {config.stem}, seed {seed}", flush=True)
            subprocess.run([sys.executable, "scripts/train_mlp.py", str(config), "--proxy", "task", "--seed", str(seed)],
                           check=True)


def evaluate_setting(config: Path) -> tuple[str, dict]:
    task = unseen_task()
    episodes = list(task.eval_ranges["episode_name"].unique())
    per_seed = [dict(np.load(run_folder(config, seed) / "eval_scores.npz")) for seed in SEEDS]
    ensemble = seed_average(per_seed, episodes)
    estimates = both_levels(ev.auc_interval, task.eval_ranges, ensemble)
    seeds = [100 * ev.micro_auc(task.eval_ranges, scores) for scores in per_seed]
    return config.stem, {"ensemble": as_json(estimates), "seed micro AUCs": seeds,
                         "runs": [str(run_folder(config, seed)) for seed in SEEDS]}


def select() -> None:
    with Pool(len(CONFIGS)) as pool:
        results = dict(pool.map(evaluate_setting, CONFIGS))
    point = {name: (r["ensemble"]["micro"]["auc"], r["ensemble"]["failure episodes"]["auc"]) for name, r in results.items()}
    best_micro = max(micro for micro, _ in point.values())
    tied = [name for name, (micro, _) in point.items() if best_micro - micro < TIE]
    winner = max(tied, key=lambda name: point[name][1])

    print(f"{'setting':42s} {'micro [95%]':>22s} {'within [95%]':>22s}  seeds (micro)")
    for name, r in sorted(results.items(), key=lambda item: -point[item[0]][0]):
        m, w = r["ensemble"]["micro"], r["ensemble"]["failure episodes"]
        mark = " <- winner" if name == winner else (" (tied)" if name in tied else "")
        print(f"{name:42s} {100 * m['auc']:6.1f} [{100 * m['low']:.1f}, {100 * m['high']:.1f}]"
              f"   {100 * w['auc']:6.1f} [{100 * w['low']:.1f}, {100 * w['high']:.1f}]"
              f"  {', '.join(f'{s:.1f}' for s in r['seed micro AUCs'])}{mark}")

    run_dir = Path("runs") / f"{date.today().isoformat()}_video_tuning"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps({"winner": winner, "tied": tied, "settings": results}, indent=2))
    print(f"winner: {winner}\nsaved {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("train", "select"))
    args = parser.parse_args()
    train() if args.step == "train" else select()


if __name__ == "__main__":
    main()
