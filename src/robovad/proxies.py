"""Proxy transfer splits, built from training episodes only (decision log, Nov 18).

Validation is saturated and holds failures from one task, so transfer is measured inside the training
split, where the test set's held-out conditions can be imitated:
    task:  train on single- and multi-cube pick-and-place, evaluate on cube stacking
    type:  train on normal and drop-only episodes, evaluate on failed grasps (drops removed)
Each split gives training and evaluation ranges in the official format, so labels come from
frame_labels(train_ranges) and the evaluator scores eval_ranges like any other population.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from robovad import data as rd
from robovad import evaluate as ev

HELD_OUT_NORMAL_FRACTION = 1 / 3  # unseen-type proxy: normal episodes kept out of training
SEED = 0


@dataclass(frozen=True)
class ProxySplit:
    name: str
    train_ranges: pd.DataFrame  # scored training frames and labels
    eval_ranges: pd.DataFrame

    @property
    def train_episodes(self) -> list[str]:
        return list(self.train_ranges["episode_name"].unique())

    @property
    def eval_episodes(self) -> list[str]:
        return list(self.eval_ranges["episode_name"].unique())


def unseen_task() -> ProxySplit:
    """Cube stacking held out; drops and failed grasps are positive in both halves."""
    train = rd.load_split("train")
    stacking = [e for e in train if rd.task_of(e) == "h_stackcubes"]
    others = [e for e in train if rd.task_of(e) != "h_stackcubes"]
    return ProxySplit(
        name="proxy: unseen task",
        train_ranges=ev.scoring_ranges(others, ev.SEEN_TYPES, ev.UNSEEN_TYPES),
        eval_ranges=ev.scoring_ranges(stacking, ev.SEEN_TYPES, ev.UNSEEN_TYPES),
    )


REMOVED_WITH_DROPS_POSITIVE = ("failed_grasp",) + ev.UNSEEN_TYPES
REMOVED_WITH_GRASPS_POSITIVE = ("object_drop",) + ev.UNSEEN_TYPES


def unseen_type() -> ProxySplit:
    """Failed grasps held out. Training sees drops only; evaluation scores failed grasps, removes the
    drops that share their episodes (as the official rule does), and adds held-out normal episodes."""
    groups = _type_proxy_groups()
    return ProxySplit(
        name="proxy: unseen type",
        train_ranges=ev.scoring_ranges(groups["normal_train"] + groups["drop_only"], ("object_drop",),
                                       REMOVED_WITH_DROPS_POSITIVE),
        eval_ranges=ev.scoring_ranges(groups["normal_eval"] + groups["grasp_only"] + groups["mixed"],
                                      ("failed_grasp",), REMOVED_WITH_GRASPS_POSITIVE),
    )


def unseen_type_breakdown() -> dict[str, pd.DataFrame]:
    """Sub-populations of the unseen-type proxy, each with the held-out normal episodes:
        grasp-only:  the 12 failed-grasp episodes without drops
        mixed:       the 19 that also contain drops; frames just after a removed drop are scored normal
                     while their causal window still contains the drop, which can distort scores
        drop-only:   drops in the 29 drop-only training episodes. Only for normal-only models, which
                     never train on them; it tests whether a model detects drops at all.
    """
    groups = _type_proxy_groups()
    grasps = lambda episodes: ev.scoring_ranges(groups["normal_eval"] + episodes, ("failed_grasp",),
                                                REMOVED_WITH_GRASPS_POSITIVE)
    return {
        "grasp-only": grasps(groups["grasp_only"]),
        "mixed": grasps(groups["mixed"]),
        "drop-only": ev.scoring_ranges(groups["normal_eval"] + groups["drop_only"], ("object_drop",),
                                       REMOVED_WITH_DROPS_POSITIVE),
    }


def _type_proxy_groups() -> dict[str, list[str]]:
    """Training episodes grouped by the failure types they contain, with normal episodes split."""
    annotations = rd.load_annotations()
    annotations = annotations[annotations["end_frame"] > annotations["start_frame"]]
    types = annotations.groupby("episode_name")["type"].apply(set)

    train = rd.load_split("train")
    normal = [e for e in train if e not in types.index]
    normal_train, normal_eval = _split_normal_episodes(normal)
    return {
        "normal_train": normal_train,
        "normal_eval": normal_eval,
        "drop_only": [e for e in train if e in types.index and types[e] == {"object_drop"}],
        "grasp_only": [e for e in train if e in types.index and types[e] == {"failed_grasp"}],
        "mixed": [e for e in train if e in types.index and types[e] == {"object_drop", "failed_grasp"}],
    }


def _split_normal_episodes(normal: list[str]) -> tuple[list[str], list[str]]:
    """Per task, a fixed random HELD_OUT_NORMAL_FRACTION of normal episodes goes to evaluation."""
    rng = np.random.default_rng(SEED)
    train, held_out = [], []
    for task in rd.TASKS:
        episodes = sorted(e for e in normal if rd.task_of(e) == task)
        shuffled = list(rng.permutation(episodes))
        n_held_out = round(len(episodes) * HELD_OUT_NORMAL_FRACTION)
        held_out += shuffled[:n_held_out]
        train += shuffled[n_held_out:]
    return train, held_out


PROXIES = {"task": unseen_task, "type": unseen_type}
