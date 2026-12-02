"""Breakdown of three test populations (cross_anomaly, cross_task, cross_task+anomaly) into sub-populations, from
the scores saved by the test run. Post-test analysis: it changes nothing about the test run.

By failure type (cross_anomaly, cross_task+anomaly), each sub-population with every normal episode of the population:
    collision, placement_failure, object_not_dropped
        that type's intervals are positive; every other failure type is removed (unscored), and episodes with
        none of that type are left out, the same rule as the official files and the validation not-dropped check
    unseen only     failure episodes whose failures are all of unseen types
    with seen       failure episodes that also contain drops or failed grasps; those intervals are unscored, so
                    the normal-labeled frames right after them are scored while a model's window still covers them
In the last two, all unseen types are positive, as in the official file.

By task (cross_task, cross_task+anomaly): h_rings_on_peg, h_pour_rice, each the official rows of that task's
episodes, normal and failure.

Models are combined exactly as for the parent population in the test run: seeds standardized over the parent
population's episodes and averaged, fusions ranked within it. Every sub-population therefore scores the same
per-frame scores as the reported number; only the scored frames change.

Run from the repo root, one process per sub-population (or none for all of them):
    python scripts/test_breakdown.py --population cross_anomaly --group collision
"""
import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd

from robovad import data as rd
from robovad import evaluate as ev
from robovad.report import as_json
from test_run import COMPARISONS, FUSIONS, both_levels, load_scores, rank_average, seed_average

TYPE_GROUPS = ev.UNSEEN_TYPES + ("unseen only", "with seen")
GROUPS = {"cross_anomaly": TYPE_GROUPS, "cross_task": ev.TARGET_TASKS,
          "cross_task+anomaly": TYPE_GROUPS + ev.TARGET_TASKS}
TEST_RUN = Path("runs/2026-11-29_test_run")
MIN_FAILURE_EPISODES = 5  # fewer leaves the bootstrap almost nothing to resample


def failure_types(episodes: list[str]) -> pd.Series:
    """The set of failure types in each episode that has any."""
    annotations = rd.load_annotations()
    annotations = annotations[(annotations["end_frame"] > annotations["start_frame"])
                              & annotations["episode_name"].isin(episodes)]
    return annotations.groupby("episode_name")["type"].apply(set)


def group_ranges(population: str, group: str) -> pd.DataFrame:
    official = ev.official_ranges(population)
    if group in ev.TARGET_TASKS:
        return official[official["episode_name"].map(rd.task_of) == group]
    episodes = list(official["episode_name"].unique())
    types = failure_types(episodes)
    normal = [e for e in episodes if e not in types.index]
    every_type = ev.SEEN_TYPES + ev.UNSEEN_TYPES
    if group in ev.UNSEEN_TYPES:
        return ev.scoring_ranges(episodes, (group,), tuple(t for t in every_type if t != group))
    has_seen = {e for e in types.index if types[e] & set(ev.SEEN_TYPES)}
    chosen = [e for e in types.index if (e in has_seen) == (group == "with seen")]
    return ev.scoring_ranges(normal + chosen, ev.UNSEEN_TYPES, ev.SEEN_TYPES)


def check_groups(population: str) -> None:
    """Each partition of the episodes (unseen only + with seen; one group per task) must rebuild the official file."""
    official = ev.official_ranges(population).sort_values(ev.RANGE_COLUMNS).reset_index(drop=True)
    partitions = [ev.TARGET_TASKS] if population == "cross_task" else [("unseen only", "with seen")]
    if population == "cross_task+anomaly":
        partitions.append(ev.TARGET_TASKS)
    for partition in partitions:
        together = pd.concat([group_ranges(population, group) for group in partition])
        together = together.drop_duplicates().sort_values(ev.RANGE_COLUMNS).reset_index(drop=True)
        assert together.equals(official), f"{population}: {' + '.join(partition)} do not rebuild the official file"


def population_models(population: str, run_dir: Path) -> dict:
    per_seed, references = load_scores(run_dir)
    episodes = list(ev.official_ranges(population)["episode_name"].unique())
    models = {name: seed_average(scores, episodes) for name, scores in per_seed.items()} | references
    for fusion, parts in FUSIONS.items():
        models[fusion] = rank_average([models[part] for part in parts], episodes)
    return models


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population", choices=tuple(GROUPS), required=True)
    parser.add_argument("--group", help="one sub-population of that population (default: all)")
    parser.add_argument("--resamples", type=int, default=ev.N_RESAMPLES)
    parser.add_argument("--run-dir", type=Path, default=TEST_RUN, help="test run folder with the saved scores")
    parser.add_argument("--out-dir", type=Path, help="where results go (default: runs/<today>_test_breakdown)")
    args = parser.parse_args()
    groups = GROUPS[args.population]
    if args.group and args.group not in groups:
        parser.error(f"--group for {args.population} must be one of {groups}")

    check_groups(args.population)
    models = population_models(args.population, args.run_dir)
    out_dir = args.out_dir or Path("runs") / f"{date.today().isoformat()}_test_breakdown"
    for group in [args.group] if args.group else groups:
        ranges = group_ranges(args.population, group)
        n_failure = ranges.loc[ranges["label"] == 1, "episode_name"].nunique()
        n_episodes = ranges["episode_name"].nunique()
        tag = f"{args.population}, {group}"
        if n_failure < MIN_FAILURE_EPISODES:
            print(f"== {tag}: skipped, only {n_failure} failure episodes", flush=True)
            continue
        print(f"== {tag}: {n_failure} failure episodes, {n_episodes - n_failure} normal, "
              f"{(ranges['end_frame_exclusive'] - ranges['start_frame'])[ranges['label'] == 1].sum()} positive frames",
              flush=True)
        results = {"failure episodes": int(n_failure), "normal episodes": int(n_episodes - n_failure),
                   "resamples": args.resamples}

        def record(key: str, estimates: dict[str, ev.Estimate]) -> None:
            results[key] = as_json(estimates)
            print(f"{tag}: {key}: micro {estimates['micro']} | failure episodes {estimates['failure episodes']}",
                  flush=True)

        evaluate = lambda fn, *scores: both_levels(fn, ranges, *scores, n_resamples=args.resamples)
        for name, scores in models.items():
            record(name, evaluate(ev.auc_interval, scores))
        for a, b in COMPARISONS:
            record(f"{a} minus {b}", evaluate(ev.paired_difference, models[a], models[b]))

        out_dir.mkdir(parents=True, exist_ok=True)
        name = f"metrics_{args.population}_{group.replace(' ', '_')}.json"
        (out_dir / name).write_text(json.dumps(results, indent=2))
        print(f"saved {out_dir / name}", flush=True)


if __name__ == "__main__":
    main()
