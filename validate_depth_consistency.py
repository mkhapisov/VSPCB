"""Measure relative depth drift on pose-aligned held-out video pairs."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from moge.utils.io import read_depth
from prepare_viewer_clips import ddad_clip, read_json
from validate_datasets import DEPTH_MODELS, DEPTH_RANGES, Clip, depth_clips, load_depth_model, predict_depth, settings, write_atomic


SCENES = ("IRS/Home/ArchvizKitchen_T1", "DDAD/000178", "KITTI/2011_09_26_drive_0013_sync/image_02")


def posed_clip(root: Path, prepared: Path, scene: str, limit: int):
    dataset, _, name = scene.partition("/")
    if dataset not in DEPTH_RANGES or not name:
        raise ValueError(f"Expected a held-out scene in IRS, DDAD, or KITTI. Got {scene!r}.")
    original = next((entry for entry in depth_clips(root, dataset) if entry.name == name), None)
    if original is None:
        raise ValueError(f"No held-out clip named {scene}.")
    if dataset == "DDAD":
        frames = original.frames[:limit]
        sample = ddad_clip(root / dataset, limit, name)
        if tuple(path.parent for path in sample["images"]) != frames:
            raise ValueError(f"Saved poses do not describe the held-out frames for {scene}.")
        poses, source = sample["poses"], "DDAD camera poses"
    else:
        folder = prepared / dataset / (name.rsplit("/", 1)[-1] if dataset == "IRS" else name.removesuffix("/image_02"))
        manifest = read_json(folder / "source_frames.json")
        pose_by_frame = dict(zip((Path(path).parent.resolve() for path in manifest["original_frames"]),
                                 np.load(folder / "camera_to_world.npy", allow_pickle=False), strict=True))
        frames = tuple(path for path in original.frames if path.resolve() in pose_by_frame)[:limit]
        if not frames:
            raise ValueError(f"The prepared poses do not cover held-out frames for {scene}.")
        poses = np.stack([pose_by_frame[path.resolve()] for path in frames])
        source = "IRS RGB-D registration" if dataset == "IRS" else "Synchronized KITTI OXTS camera poses"
    if len(frames) < 2:
        raise ValueError(f"At least two frames are required for {scene}.")
    print(f"Loaded {len(frames)} posed frames for {scene}.", flush=True)
    return Clip(dataset, name, frames), poses, source


def frame_data(directory, pose, predictions, maximum):
    depth = read_depth(directory / "depth.png")
    intrinsics = np.asarray(read_json(directory / "meta.json")["intrinsics_px"], dtype=np.float64)
    predictions = np.stack([cv2.resize(prediction, depth.shape[::-1], interpolation=cv2.INTER_LINEAR)
                            for prediction in predictions])
    valid = np.isfinite(depth) & (depth > 0) & (depth <= maximum)
    return depth, predictions, valid, intrinsics, pose


def score_pair(previous, current):
    before, first_predictions, first_valid, first_k, first_pose = previous
    after, second_predictions, second_valid, second_k, second_pose = current
    y, x = np.nonzero(first_valid)
    z = before[y, x].astype(np.float64)
    pixels = np.column_stack((x, y, np.ones_like(x)))
    rays = pixels @ np.linalg.inv(first_k).T
    transform = np.linalg.solve(second_pose, first_pose)
    projected = (rays * z[:, None]) @ transform[:3, :3].T + transform[:3, 3]
    forward = projected[:, 2] > 0
    projected, z, y, x = projected[forward], z[forward], y[forward], x[forward]
    camera_z = projected[:, 2]
    coords = np.rint((projected @ second_k.T)[:, :2] / camera_z[:, None])
    width, height = after.shape[::-1]
    inside = ((coords >= 0) & (coords < [width, height])).all(axis=1)
    x2, y2 = coords[inside].astype(np.intp).T
    target_z = after[y2, x2].astype(np.float64)
    visible = second_valid[y2, x2] & (np.abs(target_z - camera_z[inside]) <= np.maximum(0.05, 0.02 * camera_z[inside]))
    p = first_predictions[:, y[inside][visible], x[inside][visible]]
    q = second_predictions[:, y2[visible], x2[visible]]
    common = (np.isfinite(p) & np.isfinite(q) & (p > 0) & (q > 0)).all(axis=0)
    drift = np.abs(p[:, common] / z[inside][visible][common] - q[:, common] / target_z[visible][common])
    return drift.sum(axis=1), int(common.sum()), int(visible.sum())


def score_clip(clip, poses, scratch):
    predictions = [np.load(scratch / method / f"{clip.key}.npy", mmap_mode="r") for method in DEPTH_MODELS]
    totals = np.zeros(len(predictions), dtype=np.float64)
    sampled = matched = pairs = 0
    previous = None
    for index, (directory, pose) in enumerate(zip(clip.frames, poses, strict=True)):
        current = frame_data(directory, pose, [depth[index] for depth in predictions], DEPTH_RANGES[clip.dataset])
        if previous is not None:
            drift, common, visible = score_pair(previous, current)
            totals += drift
            sampled += common
            matched += visible
            pairs += bool(common)
        previous = current
    if not sampled:
        raise ValueError(f"No shared reference matches in {clip.dataset}/{clip.name}.")
    return {"dataset": clip.dataset, "sequence": clip.name, "frames": len(clip.frames), "scored_pairs": pairs,
            "reference_matches": matched, "scored_matches": sampled,
            "relative_depth_drift": dict(zip(DEPTH_MODELS, (totals / sampled).tolist(), strict=True))}


def run(args):
    import torch

    clips = [posed_clip(args.datasets, args.prepared, scene, args.max_frames) for scene in args.scene or SCENES]
    with TemporaryDirectory(prefix="depth-consistency-") as temporary:
        scratch = Path(temporary)
        for method in DEPTH_MODELS:
            folder = scratch / method
            folder.mkdir()
            model, transform = load_depth_model(method)
            with torch.inference_mode():
                for clip, _, _ in clips:
                    config = settings(method)
                    prediction = np.stack(list(predict_depth(clip, method, model, transform, config)))
                    np.save(folder / f"{clip.key}.npy", prediction)
                    print(f"Predicted {len(prediction)} frames for {clip.dataset}/{clip.name} with {method}.", flush=True)
            del model, transform
            torch.cuda.empty_cache()
        rows = [{**score_clip(clip, poses, scratch), "pose_source": source} for clip, poses, source in clips]
    report = {"metric": "relative_depth_drift", "reference": "Held-out clips with available calibrated poses",
              "definition": "Mean absolute difference between prediction/reference ratios for adjacent indexed frames, "
                            "over their common valid reference correspondences.",
              "visibility": "Unproject source reference depth using calibration, transform into the target frame, and "
                            "accept the nearest target pixel if its reference depth agrees within max(0.05 m, 2%).",
              "validity": "Both depth models must have finite positive predictions at both matched pixels.",
              "settings": {method: settings(method) for method in DEPTH_MODELS}, "scenes": rows}
    write_atomic(args.output, report)
    print(f"Saved relative depth drift to {args.output}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("F:/Datasets"))
    parser.add_argument("--prepared", type=Path, default=Path("outputs/expanded_scene_inputs"), help="Prepared IRS and KITTI camera poses.")
    parser.add_argument("--scene", action="append", metavar="DATASET/SEQUENCE", help="Held-out sequence to evaluate. Repeat for several.")
    parser.add_argument("--max-frames", type=int, default=40)
    parser.add_argument("--output", type=Path, default=Path("docs/depth_consistency.json"))
    args = parser.parse_args()
    if args.max_frames < 2:
        parser.error("--max-frames must be at least 2")
    run(args)


if __name__ == "__main__":
    main()
