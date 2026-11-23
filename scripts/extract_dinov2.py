"""Extract frozen DINOv2 ViT-S/14 features from both cameras (train and validation by default; test with --splits test).

The model is Meta's facebook/dinov2-small on Hugging Face (the torch.hub weights host failed TLS
verification on Nov 11, so it isn't used).

For every `stride`-th frame (default 3, so 10 fps), each camera's image is resized to 224x392 (16:9 kept,
no crop, so failures near the edges stay in view) and passed through DINOv2. Two vectors are kept per
image and concatenated: the image-level [CLS] token and the mean of the patch tokens (384 + 384 = 768).

Output: one file per episode, features/dinov2_vits14/<episode>.npz, holding
    frame_index  (n,)       which frames were sampled
    left, right  (n, 768)   float16 features per camera
Episodes already extracted are skipped, so an interrupted run can simply be restarted.

Test features are extracted only into their own folder (see the runbook in scripts/aws/README.md), so no
training or probe script can load them by accident. Extracting is not scoring: the test set stays sealed
until the Nov 29 freeze.

Run from the repo root:
    python scripts/extract_dinov2.py --device mps --episodes h_pickandplace_ep7    # smoke test
    python scripts/extract_dinov2.py --device cuda                                 # full run (AWS)
    python scripts/extract_dinov2.py --device cuda --splits test --out features/dinov2_vits14_test
"""
import argparse
import time
from pathlib import Path

import av
import numpy as np
import torch
from transformers import Dinov2Model

from robovad import data as rd

MODEL_NAME = "facebook/dinov2-small"
DEFAULT_OUT = Path("features/dinov2_vits14")
HEIGHT, WIDTH = 224, 392  # multiples of the 14-pixel patch size
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def sampled_frames(episode: str, camera: str, stride: int) -> np.ndarray:
    """Every `stride`-th frame of one video, resized, as uint8 (n, HEIGHT, WIDTH, 3).

    Every frame must be decoded (video compression makes frames depend on earlier ones), but only the
    kept ones are converted, and resizing happens in the decoder's scaler rather than on full 1080p images.
    """
    frames = []
    with av.open(str(rd.video_path(episode, camera))) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"  # multithreaded decoding
        for i, frame in enumerate(container.decode(stream)):
            if i % stride == 0:
                frames.append(frame.reformat(width=WIDTH, height=HEIGHT, format="rgb24").to_ndarray())
    return np.stack(frames)


@torch.no_grad()
def embed(model: torch.nn.Module, images: np.ndarray, device: str, batch_size: int) -> np.ndarray:
    """DINOv2 features for uint8 images (n, H, W, 3): [CLS] and mean patch token, as float16 (n, 768)."""
    outputs = []
    for start in range(0, len(images), batch_size):
        batch = torch.from_numpy(images[start:start + batch_size]).permute(0, 3, 1, 2).float() / 255
        batch = ((batch - IMAGENET_MEAN) / IMAGENET_STD).to(device)
        tokens = model(pixel_values=batch).last_hidden_state  # (B, 1 + patches, 384), final layer norm applied
        cls = tokens[:, 0]
        patch_mean = tokens[:, 1:].mean(dim=1)
        outputs.append(torch.cat([cls, patch_mean], dim=1).half().cpu().numpy())
    return np.concatenate(outputs)


def extract_episode(model, episode: str, stride: int, device: str, batch_size: int) -> dict[str, np.ndarray]:
    length = rd.episode_length(episode)
    features = {"frame_index": np.arange(0, length, stride)}
    for camera in rd.CAMERAS:
        images = sampled_frames(episode, camera, stride)
        if len(images) != len(features["frame_index"]):
            raise ValueError(f"{episode} {camera}: decoded {len(images)} sampled frames, "
                             f"expected {len(features['frame_index'])} from {length} joint-signal frames")
        features[camera] = embed(model, images, device, batch_size)
    return features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--episodes", nargs="*", help="only these episodes (default: every episode of --splits)")
    parser.add_argument("--splits", nargs="+", default=["train", "validation"], choices=["train", "validation", "test"])
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    if "test" in args.splits and args.out == DEFAULT_OUT:
        parser.error("test features go to their own folder: pass --out features/dinov2_vits14_test")
    episodes = args.episodes or [e for split in args.splits for e in rd.load_split(split)]
    args.out.mkdir(parents=True, exist_ok=True)

    model = Dinov2Model.from_pretrained(MODEL_NAME).to(args.device).eval()

    start = time.perf_counter()
    for n, episode in enumerate(episodes, 1):
        path = args.out / f"{episode}.npz"
        if path.exists():
            continue
        episode_start = time.perf_counter()
        features = extract_episode(model, episode, args.stride, args.device, args.batch_size)
        np.savez(path, **features)
        frames = rd.episode_length(episode)
        print(f"[{n}/{len(episodes)}] {episode}: {frames} frames in {time.perf_counter() - episode_start:.1f} s "
              f"| total {(time.perf_counter() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
