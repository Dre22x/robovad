"""Frame-level evaluation: which frames are scored, their labels, micro AUC, and resampled intervals.

The scoring rule (decision log, Nov 10) matches the official evaluation files:
    - an episode is included if it is normal or has at least one interval of a positive type;
      an episode whose only failures are of removed types is left out entirely
    - in an included episode, intervals of the positive types are labeled 1, intervals of the
      removed types are not scored at all (rather than labeled 0), and every other frame is labeled 0
`scoring_ranges` builds ranges this way from the annotations; scripts/check_evaluate.py confirms it
reproduces the four official test files exactly. Validation and proxy splits use the same function.

Ranges use the official file format: episode_name, start_frame, end_frame_exclusive, label.

Models hand over scores as {episode_name: array of one score per frame}, covering every frame of the
episode (decision log, Nov 10). Mapping windows to frames is the model's job, not the evaluator's.

AUC is reported as a fraction in [0, 1]. Intervals resample whole episodes, stratified so every draw
keeps the same number of episodes with positive frames (decision log, Nov 11).
"""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from robovad import data as rd

SEEN_TYPES = ("object_drop", "failed_grasp")
UNSEEN_TYPES = ("collision", "placement_failure", "object_not_dropped")
SOURCE_TASKS = ("h_pickandplace", "h_pickandplace_multi", "h_stackcubes")
TARGET_TASKS = ("h_pour_rice", "h_rings_on_peg")

N_RESAMPLES = 2000
SEED = 0

RANGE_COLUMNS = ["episode_name", "start_frame", "end_frame_exclusive", "label"]

Scores = Mapping[str, np.ndarray]


# --- Which frames are scored, and their labels ---------------------------------------------------

def scoring_ranges(
    episodes: Iterable[str],
    positive_types: Iterable[str],
    removed_types: Iterable[str],
    annotations: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Scored frame ranges and labels for `episodes`, following the rule in the module docstring.

    Every failure type that occurs in these episodes must be listed as either positive or removed,
    so a type can't be silently scored as normal.
    """
    positive, removed = set(positive_types), set(removed_types)
    if positive & removed:
        raise ValueError(f"types listed as both positive and removed: {sorted(positive & removed)}")
    if annotations is None:
        annotations = rd.load_annotations()
    # Zero-length intervals cover no frames; the official files treat them as absent.
    annotations = annotations[annotations["end_frame"] > annotations["start_frame"]]

    intervals_by_episode = dict(tuple(annotations.groupby("episode_name")))
    rows = []
    for episode in episodes:
        intervals = intervals_by_episode.get(episode)
        if intervals is None:
            intervals = annotations.iloc[0:0]

        unknown = set(intervals["type"]) - positive - removed
        if unknown:
            raise ValueError(f"{episode}: failure types neither positive nor removed: {sorted(unknown)}")

        is_positive = intervals["type"].isin(positive)
        if intervals["type"].isin(removed).any() and not is_positive.any():
            continue  # only removed failures: the episode is left out

        rows += _episode_ranges(episode, intervals.sort_values("start_frame"), positive)

    return pd.DataFrame(rows, columns=RANGE_COLUMNS)


def _episode_ranges(episode: str, intervals: pd.DataFrame, positive: set[str]) -> list[tuple]:
    """Walk one episode's sorted intervals: normal gaps get 0, positive intervals 1, removed ones nothing."""
    ranges = []
    cursor = 0
    for interval in intervals.itertuples():
        if interval.start_frame > cursor:
            ranges.append((episode, cursor, interval.start_frame, 0))
        if interval.type in positive:
            ranges.append((episode, interval.start_frame, interval.end_frame, 1))
        cursor = max(cursor, interval.end_frame)

    length = rd.episode_length(episode)
    if cursor < length:
        ranges.append((episode, cursor, length, 0))
    return ranges


def frame_labels(ranges: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per included episode, every frame's label: 1 or 0 where scored, -1 where the rule leaves it out.

    Training uses these so that models learn from exactly the labels they are evaluated on.
    """
    labels = {}
    for episode, episode_ranges in ranges.groupby("episode_name", sort=False):
        episode_labels = np.full(rd.episode_length(episode), -1, dtype=np.int8)
        for row in episode_ranges.itertuples():
            episode_labels[row.start_frame:row.end_frame_exclusive] = row.label
        labels[episode] = episode_labels
    return labels


def failure_episode_ranges(ranges: pd.DataFrame) -> pd.DataFrame:
    """Only the episodes of `ranges` that contain a positive frame.

    Micro AUC over these is failure-episodes micro AUC: all scored frames across failure episodes are
    pooled together, removing clean normal episodes (score shifts and episode-length differences across
    failure episodes still enter; this is not a mean of per-episode AUCs).
    """
    has_failure = ranges.groupby("episode_name")["label"].transform("max") == 1
    return ranges[has_failure]


def normal_episodes(ranges: pd.DataFrame) -> list[str]:
    """Episodes of `ranges` with no positive frame: what a normal-only model may train on."""
    has_failure = ranges.groupby("episode_name", sort=False)["label"].max().astype(bool)
    return list(has_failure.index[~has_failure])


def official_ranges(population: str) -> pd.DataFrame:
    """The official test ranges for one population, read from data/RoboVAD/evaluation/."""
    return rd.load_eval(population)[RANGE_COLUMNS]


def validation_ranges() -> pd.DataFrame:
    """The main validation score: seen failure types on validation episodes, as in the in_domain file."""
    return scoring_ranges(rd.load_split("validation"), SEEN_TYPES, UNSEEN_TYPES)


def validation_not_dropped_ranges() -> pd.DataFrame:
    """The small unseen-type check: validation's object_not_dropped intervals, with seen types removed."""
    positive = ("object_not_dropped",)
    removed = SEEN_TYPES + ("collision", "placement_failure")
    return scoring_ranges(rd.load_split("validation"), positive, removed)


# --- Gathering a model's scores against the ranges -----------------------------------------------

def _labels_and_scores(ranges: pd.DataFrame, scores: Scores) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per included episode, the labels and scores of its scored frames.

    Raises if an episode is missing from `scores`, or if its score array doesn't have exactly one
    finite score per frame.
    """
    per_episode = {}
    for episode, episode_ranges in ranges.groupby("episode_name", sort=False):
        episode_scores = _checked_scores(episode, scores)
        frames = np.concatenate([
            np.arange(start, end)
            for start, end in zip(episode_ranges["start_frame"], episode_ranges["end_frame_exclusive"])
        ])
        labels = np.repeat(
            episode_ranges["label"].to_numpy(),
            episode_ranges["end_frame_exclusive"] - episode_ranges["start_frame"],
        )
        per_episode[episode] = (labels, episode_scores[frames])
    return per_episode


def _checked_scores(episode: str, scores: Scores) -> np.ndarray:
    if episode not in scores:
        raise KeyError(f"no scores for {episode}")
    episode_scores = np.asarray(scores[episode], dtype=float)
    expected = (rd.episode_length(episode),)
    if episode_scores.shape != expected:
        raise ValueError(f"{episode}: scores have shape {episode_scores.shape}, expected {expected}")
    if not np.isfinite(episode_scores).all():
        raise ValueError(f"{episode}: scores contain NaN or infinity")
    return episode_scores


def _pooled_auc(per_episode: dict[str, tuple[np.ndarray, np.ndarray]], episodes: Iterable[str]) -> float:
    """Micro AUC: pool the scored frames of `episodes` (repeats allowed) and compute one AUC."""
    episodes = list(episodes)
    labels = np.concatenate([per_episode[e][0] for e in episodes])
    scores = np.concatenate([per_episode[e][1] for e in episodes])
    return roc_auc_score(labels, scores)


def micro_auc(ranges: pd.DataFrame, scores: Scores) -> float:
    """Frame-level micro AUC over all scored frames in `ranges`."""
    per_episode = _labels_and_scores(ranges, scores)
    return _pooled_auc(per_episode, per_episode)


# --- Intervals from resampling episodes ----------------------------------------------------------

@dataclass(frozen=True)
class Estimate:
    """A point estimate with a percentile interval from resampling episodes."""

    value: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        """For a paired difference: True if the interval lies entirely above or below 0."""
        return self.low > 0 or self.high < 0

    def __str__(self) -> str:
        return f"{100 * self.value:.1f} [{100 * self.low:.1f}, {100 * self.high:.1f}]"


def resample_episodes(ranges: pd.DataFrame, n_resamples: int = N_RESAMPLES, seed: int = SEED) -> list[np.ndarray]:
    """Stratified bootstrap draws of episode names.

    Episodes with at least one positive frame and all other episodes are resampled separately, each
    with replacement and at its own size, so every draw has the same number of positive episodes.
    Pass the same draws to several calls to compare models on identical resamples.
    Episodes are sorted by name before drawing, so the draws depend only on which episodes are in
    `ranges`, never on their row order.
    """
    has_positive = ranges.groupby("episode_name", sort=False)["label"].max().astype(bool)
    positive = np.sort(has_positive.index[has_positive].to_numpy())
    other = np.sort(has_positive.index[~has_positive].to_numpy())
    if len(positive) == 0:
        raise ValueError("no episode has a positive frame, so AUC is undefined")

    rng = np.random.default_rng(seed)
    return [
        np.concatenate([
            rng.choice(positive, size=len(positive), replace=True),
            rng.choice(other, size=len(other), replace=True) if len(other) else other,
        ])
        for _ in range(n_resamples)
    ]


def auc_interval(
    ranges: pd.DataFrame,
    scores: Scores,
    draws: list[np.ndarray] | None = None,
    level: float = 0.95,
) -> Estimate:
    """Micro AUC with a percentile interval over resampled episodes."""
    per_episode = _labels_and_scores(ranges, scores)
    if draws is None:
        draws = resample_episodes(ranges)
    resampled = [_pooled_auc(per_episode, draw) for draw in draws]
    return _estimate(_pooled_auc(per_episode, per_episode), resampled, level)


def paired_difference(
    ranges: pd.DataFrame,
    scores_a: Scores,
    scores_b: Scores,
    draws: list[np.ndarray] | None = None,
    level: float = 0.95,
) -> Estimate:
    """AUC of model A minus model B, both scored on the same resampled episodes in every draw.

    A beats B only if the interval excludes 0 (decision log, Nov 11).
    """
    per_episode_a = _labels_and_scores(ranges, scores_a)
    per_episode_b = _labels_and_scores(ranges, scores_b)
    if draws is None:
        draws = resample_episodes(ranges)
    resampled = [_pooled_auc(per_episode_a, draw) - _pooled_auc(per_episode_b, draw) for draw in draws]
    observed = _pooled_auc(per_episode_a, per_episode_a) - _pooled_auc(per_episode_b, per_episode_b)
    return _estimate(observed, resampled, level)


def _estimate(value: float, resampled: list[float], level: float) -> Estimate:
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(resampled, [tail, 100 - tail])
    return Estimate(value, low, high)
