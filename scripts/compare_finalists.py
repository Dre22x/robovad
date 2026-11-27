"""The finalists on validation and both proxies, combined exactly as the test run combines them: three seeds
averaged per frame, the two rank-average fusions, and the test run's paired comparisons, pooled and within
failure episodes. Each seed's AUC is also reported, to show how much one trained model varies.

Run from the repo root after every finalist's seed runs; each population can run as its own process:
    python scripts/compare_finalists.py
    python scripts/compare_finalists.py --population "task proxy"
"""
import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from robovad import data as rd
from robovad import evaluate as ev
from robovad import video
from robovad.baselines import time_floor_scores, zero_change_scores
from robovad.proxies import unseen_task, unseen_type, unseen_type_breakdown
from robovad.report import as_json
from test_run import COMPARISONS, FINALISTS, FUSIONS, both_levels, rank_average, seed_average, video_zero_change

SOURCES = {"validation": ("", "val_scores"), "task": ("_proxy_task", "eval_scores"), "type": ("_proxy_type", "eval_scores")}


def load_source(source: str, train_ranges, episodes: list[str]) -> tuple[dict, dict]:
    """Seed-averaged scores of every finalist and the references, for one score source."""
    suffix, scores_file = SOURCES[source]
    per_seed = {name: [dict(np.load(Path(run + suffix) / f"{scores_file}.npz")) for run in runs]
                for name, (_, runs) in FINALISTS.items()}
    normal = ev.normal_episodes(train_ranges)
    references = {"floor": time_floor_scores(episodes),
                  **{f"zero-change h{h}": zero_change_scores(episodes, normal, h) for h in (10, 30)},
                  **{f"video zero-change h{h}": video_zero_change(episodes, h, video.FEATURES, train_ranges)
                     for h in (3, 10)}}
    models = {name: seed_average(scores) for name, scores in per_seed.items()} | references
    return models, per_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", help="only this population (default: all)")
    args = parser.parse_args()
    full_train = ev.scoring_ranges(rd.load_split("train"), ev.SEEN_TYPES, ev.UNSEEN_TYPES)
    task, kind = unseen_task(), unseen_type()
    breakdown = unseen_type_breakdown()
    sources = {"validation": (full_train, rd.load_split("validation")),
               "task": (task.train_ranges, task.eval_episodes),
               "type": (kind.train_ranges, kind.eval_episodes)}
    populations = {
        "validation": ("validation", ev.validation_ranges()),
        "not-dropped check": ("validation", ev.validation_not_dropped_ranges()),
        "task proxy": ("task", task.eval_ranges),
        "type proxy": ("type", kind.eval_ranges),
        "type proxy, grasp-only": ("type", breakdown["grasp-only"]),
        "type proxy, mixed": ("type", breakdown["mixed"]),
    }
    if args.population:
        populations = {args.population: populations[args.population]}
    needed = {source for source, _ in populations.values()}
    loaded = {source: load_source(source, *sources[source]) for source in needed}
    results = {}

    def record(key: str, estimates: dict[str, ev.Estimate]) -> None:
        results[key] = as_json(estimates)
        print(f"{key}: micro {estimates['micro']} | failure episodes {estimates['failure episodes']}", flush=True)

    for population, (source, ranges) in populations.items():
        models, per_seed = loaded[source]
        models = dict(models)
        for fusion, parts in FUSIONS.items():
            models[fusion] = rank_average([models[part] for part in parts], list(ranges["episode_name"].unique()))
        for name, scores in models.items():
            record(f"{population}: {name}", both_levels(ev.auc_interval, ranges, scores))
            for seed, seed_scores in enumerate(per_seed.get(name, [])):
                record(f"{population}: {name}, seed run {seed}", both_levels(ev.auc_interval, ranges, seed_scores))
        for a, b in COMPARISONS:
            record(f"{population}: {a} minus {b}", both_levels(ev.paired_difference, ranges, models[a], models[b]))

    run_dir = Path("runs") / f"{date.today().isoformat()}_finalist_comparisons"
    run_dir.mkdir(parents=True, exist_ok=True)
    name = f"metrics_{args.population.replace(' ', '_').replace(',', '')}.json" if args.population else "metrics.json"
    (run_dir / name).write_text(json.dumps(results, indent=2))
    print(f"saved {run_dir}")


if __name__ == "__main__":
    main()
