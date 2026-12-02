"""Run buffered Depth Pro 2 and video segmentation on prepared clips."""

from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from depth_to_point_cloud import load_poses, rgb_frames
from prepare_viewer_clips import read_json, write_json
from segment_point_cloud import (
    CHECKPOINTS, DEFAULT_SAM3_PROMPT_LIMIT, SAM3_SMOLVLM_BACKEND,
    WORLD_BACKEND, WORLD_CHECKPOINT, export,
)
from view_point_clouds import SEGMENTATION_MODELS
from video_depth import local_checkpoint


def depth_model():
    from depth_pro_2.model import DEFAULT_MODEL, PRESETS, create_model_and_transforms

    config = PRESETS[DEFAULT_MODEL]
    config = replace(config, checkpoint_uri=local_checkpoint(config.checkpoint_uri),
                     fov_checkpoint_uri=local_checkpoint(config.fov_checkpoint_uri))
    return create_model_and_transforms(config, "cuda")


def predict_depth(clip, prepared, result, model, transform):
    name = Path(clip["dataset"]) / clip["scene"]
    source = prepared / name
    frames = read_json(source / "source_frames.json")
    image_paths = [Path(frames["root"]) / frame / "image.jpg" for frame in frames["frames"]]
    width, height = clip["image_size"]
    intrinsics_path = source / "intrinsics.json"
    intrinsics = read_json(intrinsics_path) if intrinsics_path.is_file() else None
    focal = intrinsics["intrinsics_px"][0][0] if intrinsics is not None else None
    load_poses(source / "camera_to_world.npy", len(image_paths))
    print(f"Predicting buffered Depth Pro 2 for {name.as_posix()}, {len(image_paths)} frames.", flush=True)
    result.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".depth-", dir=result.parent) as temp:
        staging = Path(temp) / "geometry"
        (staging / "depth").mkdir(parents=True)
        (staging / "rgb").mkdir()
        frames_rgb = (transform(next(rgb_frames(path))) for path in image_paths)
        predictions = model.infer_video(frames_rgb, window=12, overlap=3, f_px=focal, mode="buffered")
        for index, (path, prediction) in enumerate(zip(image_paths, predictions, strict=True)):
            values = prediction["depth"].detach().float().cpu().numpy()
            if values.shape != (height, width):
                raise ValueError(f"Depth size does not match RGB frame {index} in {name}.")
            np.save(staging / "depth" / f"{index:06d}.npy", values)
            dst = staging / "rgb" / f"{index:06d}.jpg"
            try:
                os.link(path, dst)
            except OSError:
                copyfile(path, dst)
            if intrinsics is None:
                estimated_focal = float(prediction["focallength_px"])
                intrinsics = {"intrinsics_px": [[estimated_focal, 0, (width - 1) / 2],
                                                [0, estimated_focal, (height - 1) / 2], [0, 0, 1]],
                              "image_size": [width, height]}
            if (index + 1) % 16 == 0 or index + 1 == len(image_paths):
                print(f"Depth {index + 1}/{len(image_paths)}.", flush=True)
        write_json(staging / "intrinsics.json", intrinsics)
        staging.rename(result)


def export_clip(clip, prepared, report_dir, backend, stride, max_prompts=DEFAULT_SAM3_PROMPT_LIMIT):
    name = Path(clip["dataset"]) / clip["scene"]
    source = prepared / name
    geometry = report_dir / "geometry" / name
    output = report_dir / backend / name
    if not output.exists():
        saved_report = report_dir / WORLD_BACKEND / name / "prompt_discovery.json"
        reuse_prompts = saved_report if backend == SAM3_SMOLVLM_BACKEND and saved_report.is_file() else None
        args = argparse.Namespace(
            rgb=geometry / "rgb", depth=geometry / "depth", intrinsics=geometry / "intrinsics.json",
            poses=source / "camera_to_world.npy", output=output, backend=backend,
            sam3_checkpoint=CHECKPOINTS / "sam3" / "sam3.1_multiplex.pt", sam3_max_objects=16, sam3_batch_size=4,
            yolo=WORLD_CHECKPOINT,
            reuse_prompts=reuse_prompts, vlm_samples=5, sam3_max_prompts=max_prompts,
            sam_checkpoint=CHECKPOINTS / "sam2.1_hiera_large.pt",
            sam_config="configs/sam2.1/sam2.1_hiera_l.yaml", device="cuda:0", confidence=.25,
            clip_length=16, colors="instance", stride=stride, min_depth=0, max_depth=math.inf,
        )
        print(f"Segmenting {name.as_posix()} using {backend}.", flush=True)
        export(args)
    for filename in ("source_frames.json", "camera_to_world.npy"):
        copyfile(source / filename, output / filename)
    copyfile(geometry / "intrinsics.json", output / "intrinsics.json")
    offsets = read_json(output / "frame_offsets.json")
    if len(offsets) != clip["frames"] + 1:
        raise ValueError(f"Frame offsets do not match {name.as_posix()}.")
    sources = {key: clip[key] for key in ("pose_source", "pose_sources") if key in clip}
    if clip.get("geometry_note"):
        sources["geometry_note"] = clip["geometry_note"]
    elif clip["dataset"] == "DAVIS":
        sources["geometry_note"] = "Approximate geometry · fixed camera and estimated focal length"
    sources["vocabulary"] = read_json(output / "prompt_discovery.json")["selected_concepts"]
    return {
        "dataset": clip["dataset"], "scene": clip["scene"], "backend": backend,
        "cloud": (output / "scene.ply").relative_to(report_dir).as_posix(),
        "frames": clip["frames"], "vertices": offsets[-1], "fps": clip["fps"], "cloud_frame_vertex_offsets": offsets,
        "intrinsics_source": clip.get("intrinsics_source", "Depth Pro 2 focal estimate and centered principal point"
                                      if clip["dataset"] == "DAVIS" else "Dataset calibration"),
        **sources,
    }


def main():
    import gc
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--backend", action="append", choices=SEGMENTATION_MODELS,
                        help="Segmentation backend to export. Repeat to select several. Defaults to both.")
    parser.add_argument("--scene", metavar="DATASET/SCENE", help="Limit the export to one scene in clips.json.")
    parser.add_argument("--sam3-max-prompts", type=int, default=DEFAULT_SAM3_PROMPT_LIMIT,
                        help="Maximum object names for sam3-smolvlm. Defaults to 6.")
    args = parser.parse_args()
    if min(args.stride, args.sam3_max_prompts) < 1:
        parser.error("--stride and --sam3-max-prompts must be positive")
    report_path = args.output / "validation.json"
    previous = read_json(report_path) if report_path.is_file() else {}
    if previous and previous.get("point_stride_px") != args.stride:
        parser.error("Use the original stride to resume an export, or choose a new output directory.")
    clips = read_json(args.prepared / "clips.json")
    if args.scene:
        clips = [clip for clip in clips if f"{clip['dataset']}/{clip['scene']}" == args.scene]
        if not clips:
            parser.error(f"Scene {args.scene} is missing from clips.json")
    backends = dict.fromkeys(args.backend or SEGMENTATION_MODELS)
    missing = []
    for clip in clips:
        path = args.output / "geometry" / clip["dataset"] / clip["scene"]
        if not path.exists():
            missing.append((clip, path))
    if missing:
        model, transform = depth_model()
        with torch.inference_mode():
            for clip, path in missing:
                predict_depth(clip, args.prepared, path, model, transform)
        del model, transform

    rows = {(row["dataset"], row["scene"], row["backend"]): row for row in previous.get("scenes", [])
            if row.get("backend") in SEGMENTATION_MODELS}
    for clip in clips:
        for backend in backends:
            rows[clip["dataset"], clip["scene"], backend] = export_clip(
                clip, args.prepared, args.output, backend, args.stride, args.sam3_max_prompts
            )
            gc.collect()
            torch.cuda.empty_cache()
            report = {"depth_model": "depth-pro-2", "depth_mode": "buffered", "window": 12, "overlap": 3,
                      "point_stride_px": args.stride, "scenes": list(rows.values())}
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output, delete=False) as temporary:
                json.dump(report, temporary, indent=2)
                temporary.write("\n")
            Path(temporary.name).replace(report_path)


if __name__ == "__main__":
    main()
