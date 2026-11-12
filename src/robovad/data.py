"""Read the raw RoboVAD files. Thin loaders only: no labels, windows, or features are built here.

Layout of data/RoboVAD/ (see its README.md):
    splits/{train,validation,test}.csv     one episode_name per row
    annotations.json                       {episode_name: [failure intervals]}; normal episodes omitted
    evaluation/<population>.csv            episode_name,start_frame,end_frame_exclusive,label
    proprioception/<episode>.parquet       one row per frame: frame_index, timestamp, observation.state, action
    videos/<episode>_{left,right}.mp4

All frame intervals are half-open [start, end).
"""
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "RoboVAD"

SPLITS = ("train", "validation", "test")
EVAL_POPULATIONS = ("in_domain", "cross_anomaly", "cross_task", "cross_task+anomaly")
CAMERAS = ("left", "right")
TASKS = ("h_pickandplace_multi", "h_pickandplace", "h_stackcubes", "h_pour_rice", "h_rings_on_peg")


def task_of(episode_name: str) -> str:
    """Task prefix of an episode name. Longest prefix first, since h_pickandplace is a prefix of _multi."""
    for task in TASKS:
        if episode_name.startswith(task + "_ep"):
            return task
    raise ValueError(f"unknown task for episode {episode_name!r}")


def load_split(split: str, root: Path = DATA_ROOT) -> list[str]:
    """Episode names in one split."""
    return pd.read_csv(root / "splits" / f"{split}.csv")["episode_name"].tolist()


def load_annotations(root: Path = DATA_ROOT) -> pd.DataFrame:
    """One row per failure interval: episode_name, start_frame, end_frame, type, severity, visibility."""
    raw = pd.read_json(root / "annotations.json", typ="series")
    rows = [
        {
            "episode_name": ep,
            "start_frame": iv["start_frame"],
            "end_frame": iv["end_frame"],
            "type": iv["type"],
            **iv.get("categories", {}),
        }
        for ep, intervals in raw.items()
        for iv in intervals
    ]
    return pd.DataFrame(rows)


def load_eval(population: str, root: Path = DATA_ROOT) -> pd.DataFrame:
    """Scored frame ranges for one evaluation population."""
    return pd.read_csv(root / "evaluation" / f"{population}.csv")


def episode_length(episode_name: str, root: Path = DATA_ROOT) -> int:
    """Number of frames in an episode, read from the parquet footer without loading the data."""
    return pq.read_metadata(root / "proprioception" / f"{episode_name}.parquet").num_rows


def load_proprio(episode_name: str, root: Path = DATA_ROOT) -> dict[str, np.ndarray]:
    """Frame-aligned joint signals for one episode.

    Returns frame_index (T,), timestamp (T,), state (T, D) measured joint positions,
    action (T, D) commanded joint positions.
    """
    df = pd.read_parquet(root / "proprioception" / f"{episode_name}.parquet")
    return {
        "frame_index": df["frame_index"].to_numpy(),
        "timestamp": df["timestamp"].to_numpy(),
        "state": np.stack(df["observation.state"].to_numpy()).astype(np.float32),
        "action": np.stack(df["action"].to_numpy()).astype(np.float32),
    }


def video_path(episode_name: str, camera: str, root: Path = DATA_ROOT) -> Path:
    return root / "videos" / f"{episode_name}_{camera}.mp4"


def video_info(episode_name: str, camera: str, root: Path = DATA_ROOT) -> dict:
    """Container metadata, without decoding. `frames` is what the file header claims."""
    with av.open(str(video_path(episode_name, camera, root))) as container:
        stream = container.streams.video[0]
        return {
            "frames": stream.frames,
            "fps": float(stream.average_rate),
            "width": stream.width,
            "height": stream.height,
            "codec": stream.codec_context.name,
        }


def read_frames(episode_name: str, camera: str, frame_ids=None, root: Path = DATA_ROOT) -> np.ndarray:
    """Decode RGB frames as a uint8 array (N, H, W, 3).

    frame_ids=None decodes every frame. Decoding is sequential, so asking for a few late frames
    still decodes everything before them. At 1920x1080 each frame is ~6 MB, so a full 7 s episode is ~1.3 GB.
    """
    wanted = None if frame_ids is None else set(frame_ids)
    frames = []
    with av.open(str(video_path(episode_name, camera, root))) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if wanted is None or i in wanted:
                frames.append(frame.to_ndarray(format="rgb24"))
            if wanted is not None and len(frames) == len(wanted):
                break
    return np.stack(frames)
