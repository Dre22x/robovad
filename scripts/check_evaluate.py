"""Check the evaluation code before trusting any number it produces.

1. scoring_ranges rebuilds the four official test files exactly from the annotations.
2. Scoring the labels themselves gives AUC 100; random scores give about 50.
3. A paired difference of labels minus random excludes 0; random minus random doesn't.
4. Bad score arrays (wrong length, NaN, missing episode) are rejected.

Scoring labels or random numbers on test is allowed by the research rules: it checks the code and
says nothing about any model. Run from the repo root: python scripts/check_evaluate.py
"""
import numpy as np
import pandas as pd

from robovad import data as rd
from robovad import evaluate as ev

# The official populations as (tasks, positive types, removed types), from the paper's protocol.
OFFICIAL_SETTINGS = {
    "in_domain": (ev.SOURCE_TASKS, ev.SEEN_TYPES, ev.UNSEEN_TYPES),
    "cross_anomaly": (ev.SOURCE_TASKS, ev.UNSEEN_TYPES, ev.SEEN_TYPES),
    "cross_task": (ev.TARGET_TASKS, ev.SEEN_TYPES, ev.UNSEEN_TYPES),
    "cross_task+anomaly": (ev.TARGET_TASKS, ev.UNSEEN_TYPES, ev.SEEN_TYPES),
}
TEST_RESAMPLES = 200  # test files are large; fewer resamples keep the check quick


def label_scores(ranges: pd.DataFrame) -> dict[str, np.ndarray]:
    """A perfect "model": each frame's score is its label (unscored frames get 0)."""
    scores = {}
    for episode, episode_ranges in ranges.groupby("episode_name"):
        episode_scores = np.zeros(rd.episode_length(episode))
        for row in episode_ranges.itertuples():
            episode_scores[row.start_frame:row.end_frame_exclusive] = row.label
        scores[episode] = episode_scores
    return scores


def random_scores(ranges: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {e: rng.random(rd.episode_length(e)) for e in ranges["episode_name"].unique()}


def check_rebuilds_official_files(annotations: pd.DataFrame) -> None:
    test_episodes = rd.load_split("test")
    for population, (tasks, positive, removed) in OFFICIAL_SETTINGS.items():
        episodes = [e for e in test_episodes if rd.task_of(e) in tasks]
        rebuilt = ev.scoring_ranges(episodes, positive, removed, annotations)
        official = ev.official_ranges(population)
        sort = lambda df: df.sort_values(ev.RANGE_COLUMNS[:2]).reset_index(drop=True)
        pd.testing.assert_frame_equal(sort(rebuilt), sort(official), check_dtype=False)
        print(f"  {population}: {len(official)} ranges rebuilt exactly")


def check_scores(name: str, ranges: pd.DataFrame, n_resamples: int) -> None:
    draws = ev.resample_episodes(ranges, n_resamples)
    perfect = ev.auc_interval(ranges, label_scores(ranges), draws)
    random = ev.auc_interval(ranges, random_scores(ranges, seed=1), draws)
    assert perfect.value == 1.0 and perfect.low == 1.0, perfect
    assert 0.45 < random.value < 0.55, random

    beats = ev.paired_difference(ranges, label_scores(ranges), random_scores(ranges, seed=1), draws)
    tie = ev.paired_difference(ranges, random_scores(ranges, seed=1), random_scores(ranges, seed=2), draws)
    assert beats.excludes_zero and not tie.excludes_zero, (beats, tie)

    episodes = ranges["episode_name"].nunique()
    positive = ranges.groupby("episode_name")["label"].max().sum()
    print(f"  {name}: {episodes} episodes ({positive} with positives) | labels {perfect} | "
          f"random {random} | labels-random {beats} | random-random {tie}")


def check_rejects_bad_scores(ranges: pd.DataFrame) -> None:
    episode = ranges["episode_name"].iloc[0]
    good = label_scores(ranges)
    bad_cases = {
        "one frame short": {**good, episode: good[episode][:-1]},
        "contains NaN": {**good, episode: np.where(good[episode] == 0, np.nan, 1.0)},
        "missing episode": {e: s for e, s in good.items() if e != episode},
    }
    for case, scores in bad_cases.items():
        try:
            ev.micro_auc(ranges, scores)
        except (KeyError, ValueError):
            print(f"  rejected: {case}")
        else:
            raise AssertionError(f"accepted bad scores: {case}")


def main() -> None:
    annotations = rd.load_annotations()

    print("1. Rebuilding the official test files from annotations")
    check_rebuilds_official_files(annotations)

    print("2-3. Labels, random scores, and paired differences (AUC x 100, 95% interval)")
    check_scores("validation", ev.validation_ranges(), ev.N_RESAMPLES)
    check_scores("validation, not-dropped check", ev.validation_not_dropped_ranges(), ev.N_RESAMPLES)
    for population in rd.EVAL_POPULATIONS:
        check_scores(f"test {population}", ev.official_ranges(population), TEST_RESAMPLES)

    print("4. Rejecting bad score arrays")
    check_rejects_bad_scores(ev.validation_ranges())

    print("All checks passed.")


if __name__ == "__main__":
    main()
