"""Run held-out depth and instance-mask validation with resumable clip results."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from itertools import batched
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from evaluate_saved_runs import davis_scores, depth_metrics, depth_totals
from moge.utils.io import read_depth
from prepare_viewer_clips import read_json
from segment_point_cloud import BACKGROUND_CONCEPTS, WORLD_BACKEND, select_sam3_concepts


DEPTH_RANGES = {"IRS": 10.0, "DDAD": 200.0, "KITTI": 80.0}
DEPTH_SPLITS = {"IRS": "test", "DDAD": "val, CAMERA_01", "KITTI": "val, image_02"}
DAVIS_FOLDER = "DAVIS-2017-trainval-Full-Resolution/DAVIS"
MAX_WIDTH = 960
DEPTH_MODELS = ("depth-pro-2", "moge-3")
SEGMENTERS = (WORLD_BACKEND, "sam3-prompts")


@dataclass(frozen=True)
class Clip:
    dataset: str
    name: str
    frames: tuple[Path, ...]

    @property
    def key(self) -> str:
        return hashlib.sha256(f"{self.dataset}/{self.name}".encode()).hexdigest()[:20]


def lines(path: Path) -> list[str]:
    return [value for line in path.read_text(encoding="utf-8-sig").splitlines() if (value := line.strip())]


def depth_clips(root: Path, dataset: str) -> list[Clip]:
    source = root / dataset
    if dataset == "DDAD":
        clips = [
            Clip(dataset, row["scene"], tuple(source / frame for frame in row["frames"]))
            for line in lines(source / "clips.jsonl")
            if (row := json.loads(line)).get("source_split") == "val" and row.get("camera") == "CAMERA_01"
        ]
    else:
        grouped = defaultdict(list)
        index = ".test.txt" if dataset == "IRS" else ".index.txt"
        for relative in lines(source / index):
            frame = Path(relative)
            name = Path(*frame.parts[2:-1]).as_posix()
            grouped[name].append(source / frame)
        clips = [Clip(dataset, key, tuple(sorted(frames))) for key, frames in grouped.items()]
    if not clips or len({clip.key for clip in clips}) != len(clips) or any(not clip.frames for clip in clips):
        raise ValueError(f"{dataset} has missing or duplicate validation sequences.")
    if len({path for clip in clips for path in clip.frames}) != sum(len(clip.frames) for clip in clips):
        raise ValueError(f"{dataset} has duplicate indexed frames.")
    return sorted(clips, key=lambda clip: clip.name)


def davis_clips(root: Path) -> list[Clip]:
    dataset = root / DAVIS_FOLDER
    images = dataset / "JPEGImages" / "Full-Resolution"
    annotations = dataset / "Annotations" / "Full-Resolution"
    clips = []
    for name in lines(dataset / "ImageSets" / "2017" / "val.txt"):
        frames = tuple(sorted((images / name).glob("*.jpg")))
        if not frames or {p.stem for p in frames} != {p.stem for p in (annotations / name).glob("*.png")}:
            raise ValueError(f"DAVIS RGB and annotations differ in {name}.")
        clips.append(Clip("DAVIS", name, frames))
    return clips


def rgb(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.width > MAX_WIDTH:
        height = round(image.height * MAX_WIDTH / image.width)
        image = image.resize((MAX_WIDTH, height), Image.Resampling.LANCZOS)
    return np.array(image)


def settings(method: str, moge_batch_size: int = 2) -> dict:
    if method == "depth-pro-2":
        return {"max_width": MAX_WIDTH, "preset": "depthpro2-h", "mode": "buffered", "window": 12, "overlap": 3}
    if method == "moge-3":
        return {"max_width": MAX_WIDTH, "resolution_level": 9, "refine_steps": 3,
                "batch_size": moge_batch_size, "mixed_precision": "fp16", "force_projection": False}
    discovery = {"max_width": MAX_WIDTH, "vlm": "SmolVLM-256M-Instruct", "samples": 5, "max_prompts": 6,
                 "excluded_concepts": sorted(BACKGROUND_CONCEPTS)}
    if method == WORLD_BACKEND:
        return {**discovery, "detector": "yolov8s-worldv2", "confidence": 0.25,
                "clip_length": 16, "sam_auto_masks": 0, "vocabulary": "SmolVLM concepts only"}
    return {**discovery, "max_tracks_per_prompt": 16, "grounding_batch": 4}


def write_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")
        temporary = Path(file.name)
    temporary.replace(path)


def checkpoint_path(work: Path, method: str, clip: Clip) -> Path:
    return work / method / clip.dataset / f"{clip.key}.json"


def identity(method: str, clip: Clip, config: dict) -> dict:
    digest = hashlib.sha256("\n".join(str(path) for path in clip.frames).encode()).hexdigest()
    return {"dataset": clip.dataset, "sequence": clip.name, "frames": len(clip.frames),
            "method": method, "settings": config, "frame_list_sha256": digest}


def cached(work: Path, method: str, clip: Clip, config: dict) -> dict | None:
    path = checkpoint_path(work, method, clip)
    if not path.is_file():
        return None
    data = read_json(path)
    if any(data.get(key) != value for key, value in identity(method, clip, config).items()):
        raise ValueError(f"Run settings or frame list changed for {path}. Use a fresh --work directory.")
    return data


def load_depth_model(method: str):
    if method == "depth-pro-2":
        from build_viewer_clips import depth_model
        return depth_model()
    from moge.model import import_model_class_by_version
    from segment_point_cloud import CHECKPOINTS
    model = import_model_class_by_version("v3").from_pretrained(CHECKPOINTS / "moge3_vitg.pt").eval().cuda()
    return model, None


def predict_depth(clip: Clip, method: str, model, transform, config: dict) -> Iterator[np.ndarray]:
    import torch

    first = read_json(clip.frames[0] / "meta.json")
    with Image.open(clip.frames[0] / "image.jpg") as image:
        original_width = image.width
    width = min(original_width, MAX_WIDTH)
    fx = first["intrinsics_px"][0][0]
    scaled_focal = fx * width / original_width
    frames = (rgb(path / "image.jpg") for path in clip.frames)
    if method == "depth-pro-2":
        tensors = (transform(frame) for frame in frames)
        for prediction in model.infer_video(
            tensors, window=config["window"], overlap=config["overlap"], f_px=scaled_focal, mode=config["mode"]
        ):
            yield prediction["depth"].detach().float().cpu().numpy()
    else:
        fov_x = math.degrees(2 * math.atan(original_width / (2 * fx)))

        def infer_batch(batch):
            tensor = torch.from_numpy(np.stack(batch)).cuda().permute(0, 3, 1, 2).float().div_(255)
            estimate = model.infer(tensor, force_projection=False, fov_x=fov_x,
                                   resolution_level=config["resolution_level"], refine_steps=config["refine_steps"],
                                   use_fp16=True)["points"][..., 2]
            return estimate.detach().cpu().numpy()

        for batch in batched(frames, config["batch_size"]):
            try:
                depth = infer_batch(batch)
            except torch.cuda.OutOfMemoryError:
                if len(batch) == 1:
                    raise
            else:
                yield from depth
                continue
            torch.cuda.empty_cache()
            for frame in batch:
                yield from infer_batch((frame,))


def score_depth(directory: Path, prediction: np.ndarray, maximum: float) -> tuple[np.ndarray, int, int]:
    target = read_depth(directory / "depth.png")
    valid_gt = np.isfinite(target) & (target > 0) & (target <= maximum)
    valid_prediction = np.isfinite(prediction) & (prediction > 0)
    prediction = np.where(valid_prediction, prediction, maximum).astype(np.float32, copy=False)
    if prediction.shape != target.shape:
        size = target.shape[::-1]
        prediction = cv2.resize(prediction, size, interpolation=cv2.INTER_LINEAR)
        valid_prediction = cv2.resize(valid_prediction.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) != 0
    score = np.minimum(prediction[valid_gt], maximum)
    reference = target[valid_gt].astype(np.float64)
    totals = depth_totals(reference, score)
    return totals, int(reference.size), int(np.count_nonzero(valid_prediction & valid_gt))


def validate_depth(args: argparse.Namespace) -> None:
    import torch

    cv2.setNumThreads(1)
    method = args.job
    config = settings(method, args.moge_batch_size)
    datasets = [args.dataset] if args.dataset else list(DEPTH_RANGES)
    pending = []
    for dataset in datasets:
        clips = depth_clips(args.datasets, dataset)
        if args.limit_clips:
            clips = clips[:args.limit_clips]
        remaining = [clip for clip in clips if cached(args.work, method, clip, config) is None]
        pending.extend(remaining)
        print(f"{method} {dataset}: {len(remaining)}/{len(clips)} clips pending.", flush=True)
    if not pending:
        return
    model, transform = load_depth_model(method)
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=2) as workers:
        for i, clip in enumerate(pending, 1):
            started = perf_counter()
            totals = np.zeros(3, dtype=np.float64)
            pixels = valid = 0
            maximum = DEPTH_RANGES[clip.dataset]
            previous = None
            for index, (path, prediction) in enumerate(
                zip(clip.frames, predict_depth(clip, method, model, transform, config), strict=True), 1
            ):
                if previous is not None:
                    result, count, count_valid = previous.result()
                    totals += result
                    pixels += count
                    valid += count_valid
                previous = workers.submit(score_depth, path, prediction, maximum)
                if index % 50 == 0:
                    print(f"{method} {clip.dataset}/{clip.name}: {index}/{len(clip.frames)} frames.", flush=True)
            result, count, count_valid = previous.result()
            totals += result
            pixels += count
            valid += count_valid
            if not pixels:
                raise ValueError(f"No valid ground truth for {clip.dataset}/{clip.name}.")
            record = {
                **identity(method, clip, config), "range_max_m": maximum, "pixels": pixels,
                "num_valid_predictions": valid, "totals": totals.tolist(),
                "metrics": depth_metrics(totals, pixels), "elapsed_seconds": perf_counter() - started,
            }
            write_atomic(checkpoint_path(args.work, method, clip), record)
            print(f"{method} [{i}/{len(pending)}] {clip.dataset}/{clip.name}: "
                  f"{len(clip.frames)} frames in {record['elapsed_seconds']:.1f} s.", flush=True)


def prompt_path(work: Path, clip: Clip) -> Path:
    return work / "discovery" / f"{clip.key}.json"


def prompt_config() -> dict:
    config = settings("sam3-prompts")
    return {"vlm": config["vlm"], "samples": config["samples"], "device": "cpu", "precision": "fp32"}


def discover_davis(args: argparse.Namespace) -> None:
    import torch

    from sam3_auto_prompts import DEFAULT_MODEL, LOCAL_MODEL, discover_concepts, load_discovery_model

    config = prompt_config()
    clips = davis_clips(args.datasets)
    if args.limit_clips:
        clips = clips[:args.limit_clips]
    pending = [clip for clip in clips if not prompt_path(args.work, clip).is_file()]
    if not pending:
        return
    torch.set_num_threads(4)
    model_id = str(LOCAL_MODEL) if (LOCAL_MODEL / "model.safetensors").is_file() else DEFAULT_MODEL
    request = argparse.Namespace(model=model_id, device="cpu", samples=config["samples"])
    model = load_discovery_model(request.model, torch.device(request.device))
    for clip in pending:
        started = perf_counter()
        discovered = discover_concepts(list(clip.frames), request, loaded=model, allow_empty=True)
        record = {**identity("prompt-discovery", clip, config), "discoveries": discovered["sampled_frames"],
                  "concept_frequencies": discovered["concept_frequencies"], "elapsed_seconds": perf_counter() - started}
        write_atomic(prompt_path(args.work, clip), record)
        print(f"Discovered DAVIS/{clip.name} prompts in {record['elapsed_seconds']:.1f} s.", flush=True)


def mask_histogram(clip: Clip, labels: Iterator, dataset: Path) -> np.ndarray:
    histogram = np.zeros((255, 1), dtype=np.int64)
    annotation_dir = dataset / "Annotations" / "Full-Resolution" / clip.name
    for frame_index, (image_path, ((index, _, _), predicted)) in enumerate(zip(clip.frames, labels, strict=True)):
        if index != frame_index or predicted.ndim != 2 or not np.issubdtype(predicted.dtype, np.integer):
            raise ValueError(f"Unaligned DAVIS/{clip.name} mask at frame {frame_index}.")
        max_id = int(predicted.max())
        if predicted.min() < 0:
            raise ValueError(f"Negative DAVIS/{clip.name} track ID at frame {frame_index}.")
        missing_channels = max_id + 1 - histogram.shape[1]
        if missing_channels > 0:
            histogram = np.pad(histogram, ((0, 0), (0, missing_channels)))
        with Image.open(annotation_dir / (image_path.stem + ".png")) as image:
            if image.mode not in {"P", "L"}:
                raise ValueError(f"Expected indexed DAVIS/{clip.name} mask at frame {frame_index}.")
            annotation = np.asarray(image.resize(predicted.shape[::-1], Image.Resampling.NEAREST))
        valid = annotation != 255
        pairs = annotation[valid].astype(np.int64) * histogram.shape[1] + predicted[valid]
        histogram += np.bincount(pairs, minlength=histogram.size).reshape(histogram.shape)
    return histogram


def image_records(clip: Clip) -> Iterator:
    for index, path in enumerate(clip.frames):
        yield index, rgb(path), path


def start_segmenter(method: str, config: dict):
    from segment_point_cloud import CHECKPOINTS, WORLD_CHECKPOINT, Sam3VideoSegmenter, VideoSegmenter

    args = argparse.Namespace(
        device="cuda:0", sam3_checkpoint=CHECKPOINTS / "sam3" / "sam3.1_multiplex.pt",
        sam3_max_objects=config.get("max_tracks_per_prompt"),
        sam3_batch_size=config.get("grounding_batch"), yolo=WORLD_CHECKPOINT,
        sam_checkpoint=CHECKPOINTS / "sam2.1_hiera_large.pt", sam_config="configs/sam2.1/sam2.1_hiera_l.yaml",
        confidence=config.get("confidence"), clip_length=config.get("clip_length"),
    )
    return (VideoSegmenter if method == WORLD_BACKEND else Sam3VideoSegmenter)(args)


def validate_masks(args: argparse.Namespace) -> None:
    import torch

    from segment_point_cloud import InstanceRegistry

    method = args.job
    config = settings(method)
    clips = davis_clips(args.datasets)
    if args.limit_clips:
        clips = clips[:args.limit_clips]
    pending = [clip for clip in clips if "ap_tracks" not in (cached(args.work, method, clip, config) or {})]
    if not pending:
        return
    segmenter = start_segmenter(method, config)
    root = args.datasets / DAVIS_FOLDER
    for i, clip in enumerate(pending, 1):
        prompt_report = read_json(prompt_path(args.work, clip))
        if any(prompt_report.get(key) != value for key, value in identity("prompt-discovery", clip, prompt_config()).items()):
            raise ValueError(f"Prompt discovery does not match DAVIS/{clip.name}.")
        concepts = select_sam3_concepts(list(prompt_report["concept_frequencies"]), config["max_prompts"],
                                       set(config["excluded_concepts"]))
        if method == "sam3-prompts":
            segmenter.prompts = concepts
        else:
            segmenter.set_world_classes(concepts)
            predictor = segmenter.detector.predictor
            for tracker in getattr(predictor, "trackers", ()):
                tracker.reset()

        segmenter.objects = InstanceRegistry().objects
        segmenter.track_confidences.clear()
        segmenter.track_ids.clear()
        started = perf_counter()
        records = image_records(clip)
        labels = segmenter.label_video(records)
        print(f"{method} [{i}/{len(pending)}] DAVIS/{clip.name}: {len(clip.frames)} frames"
              + f", concepts: {', '.join(concepts) or '(none)'}.", flush=True)
        with torch.inference_mode():
            histogram = mask_histogram(clip, labels, root)
            measures = davis_scores(histogram, segmenter.track_confidences)
        record = {**identity(method, clip, config), **measures, "elapsed_seconds": perf_counter() - started,
                  "prompts": concepts, "prompt_discovery_seconds": prompt_report["elapsed_seconds"]}
        if method == "sam3-prompts" and concepts and segmenter.prompt_failures:
            record["prompt_failures"] = segmenter.prompt_failures
        write_atomic(checkpoint_path(args.work, method, clip), record)
        print(f"{method} DAVIS/{clip.name}: track IoU {record['matched_track_iou']:.4f} "
              f"in {record['elapsed_seconds']:.1f} s.", flush=True)


def video_mask_map(records: list[dict]) -> float:
    """Pool confidence-ranked video tracks and average 101-point AP at ten IoU thresholds."""
    truth_counts = [row["annotated_tracks"] for row in records]
    total_truth = sum(truth_counts)
    if not total_truth:
        raise ValueError("Video mask AP requires at least one annotated track.")
    tracks = [
        (track["confidence"], clip_index, np.asarray(track["ious"]))
        for clip_index, row in enumerate(records)
        for track in row["ap_tracks"]
    ]
    tracks.sort(key=lambda track: track[0], reverse=True)
    if not tracks:
        return 0.0
    thresholds = np.linspace(0.50, 0.95, 10)
    recall_grid = np.linspace(0.0, 1.0, 101)
    ranks = np.arange(1, len(tracks) + 1)
    aps = []
    for threshold in thresholds:
        taken = [np.zeros(count, dtype=bool) for count in truth_counts]
        hits = np.zeros(len(tracks), dtype=bool)
        for index, (_, clip_index, ious) in enumerate(tracks):
            eligible = (ious >= threshold) & ~taken[clip_index]
            if eligible.any():
                match = np.argmax(np.where(eligible, ious, -1.0))
                taken[clip_index][match] = True
                hits[index] = True
        cumulative = np.cumsum(hits)
        recall = cumulative / total_truth
        precision = cumulative / ranks
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        lookup = np.searchsorted(recall, recall_grid, side="left")
        # Recall levels above the maximum achieved recall contribute zero.
        aps.append(np.sum(envelope[lookup[lookup < len(tracks)]]) / recall_grid.size)
    return float(np.mean(aps))


def result_row(method: str, clips: list[Clip], args: argparse.Namespace) -> dict:
    config = settings(method, args.moge_batch_size)
    records = [row for clip in clips if (row := cached(args.work, method, clip, config)) is not None]
    frames = sum(record["frames"] for record in records)
    target = sum(len(clip.frames) for clip in clips)
    result = {"method": method, "settings": config, "expected_sequences": len(clips),
              "expected_frames": target, "evaluated_sequences": len(records), "evaluated_frames": frames,
              "complete": len(records) == len(clips), "sequences": records}
    if not records:
        return result
    result["elapsed_seconds"] = sum(row["elapsed_seconds"] for row in records)
    if method in DEPTH_MODELS:
        pixels = sum(row["pixels"] for row in records)
        totals = np.sum([row["totals"] for row in records], axis=0)
        result["pixels"] = pixels
        result["metrics"] = {
            **depth_metrics(totals, pixels),
            "valid_prediction_fraction": sum(row["num_valid_predictions"] for row in records) / pixels,
        }
    else:
        result["metrics"] = {
            key: float(np.mean([row[key] for row in records])) for key in ("foreground_iou", "matched_track_iou")
        }
        result["annotated_tracks"] = sum(row["annotated_tracks"] for row in records)
        result["predicted_tracks"] = sum(row["predicted_tracks"] for row in records)
        ap_records = [row for row in records if "ap_tracks" in row]
        result["map_evaluated_sequences"] = len(ap_records)
        if len(ap_records) == len(clips):
            result["metrics"]["video_mask_map"] = video_mask_map(ap_records)
        result["prompt_discovery_seconds"] = sum(row["prompt_discovery_seconds"] for row in records)
    return result


def write_report(args: argparse.Namespace) -> None:
    depth = {}
    for dataset, maximum in DEPTH_RANGES.items():
        clips = depth_clips(args.datasets, dataset)
        depth[dataset] = {"split": DEPTH_SPLITS[dataset], "range_max_m": maximum,
                          "runs": [result_row(method, clips, args) for method in DEPTH_MODELS]}
    clips = davis_clips(args.datasets)
    masks = {"DAVIS": {"split": "2017 val, local full-resolution annotations",
                       "runs": [result_row(method, clips, args) for method in SEGMENTERS]}}
    complete = all(run["complete"] for dataset in depth.values() for run in dataset["runs"])
    complete &= all("video_mask_map" in run.get("metrics", {}) for run in masks["DAVIS"]["runs"])
    report = {
        "schema_version": 1, "complete": complete,
        "depth_protocol": {
            "reference_mask": "All positive finite reference pixels at or below each dataset's range limit.",
            "predictions": "Camera z in metres at model scale. Fill invalid estimates at the range limit, resize "
                           "bilinearly to the native reference grid, and cap at the range limit.",
            "aggregation": "Pool reference pixels across completed sequences for AbsRel, RMSE and delta<1.25.",
            "delta_1": "Fraction of scored pixels with max(prediction/reference, reference/prediction) < 1.25.",
        },
        "segmentation_protocol": {
            "reference": "Indexed DAVIS 2017 validation annotations, resized by nearest neighbor to the RGB inference grid. "
                         "Ignore void ID 255. Annotations are used only for scoring.",
            "aggregation": "Pool mask intersections and unions over each clip. Pair tracks one-to-one, score unmatched "
                           "reference tracks as zero, and macro-average clip metrics.",
            "tracker_failure": "If a SAM3 prompt loses all tracker conditioning, retain its completed masks and "
                               "score the remaining frames without masks from that prompt.",
            "video_mask_map": "Class-agnostic 101-point interpolated AP averaged over video-mask IoU thresholds "
                              "0.50 to 0.95 in steps of 0.05. Rank tracks globally by their highest observed model "
                              "confidence and match within each clip on spatiotemporal mask IoU.",
        },
        "depth": depth, "instance_segmentation": masks,
        "excluded": {
            "depth": {"DAVIS": "Local annotations are instance masks.",
                      "IndoorActionDataset-video": "Local copy has RGB video only."},
            "instance_segmentation": {
                **{dataset: "Local prepared copy has depth labels." for dataset in DEPTH_RANGES},
                "IndoorActionDataset-video": "Local copy has RGB video only.",
            },
        },
    }
    write_atomic(args.output, report)
    if args.readme is not None:
        update_readme(args.readme, report)
    print(f"Saved {'complete' if complete else 'in-progress'} validation report to {args.output}.", flush=True)


def update_readme(path: Path, report: dict) -> None:
    start = "<!-- full-validation:begin -->"
    end = "<!-- full-validation:end -->"
    raw = path.read_bytes()
    content = raw.decode("utf-8").replace("\r\n", "\n")
    before, _, remaining = content.partition(start)
    _, marker, after = remaining.partition(end)
    if not marker:
        raise ValueError(f"Missing full-validation README markers in {path}.")
    labels = {"depth-pro-2": "Depth Pro 2", "moge-3": "MoGe-3", "sam3-prompts": "SAM 3.1 + SmolVLM",
              WORLD_BACKEND: "SAM2 + YOLO-World"}
    lines = []
    if not report["complete"]:
        lines += ["Validation is in progress. Each score is published after its full split finishes.", ""]
    lines += [
        "| Depth dataset and split | Model | Evaluated frames | AbsRel ↓ | RMSE (m) ↓ | δ₁ (delta1) ↑ | Valid depth predictions ↑ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset, block in report["depth"].items():
        for run in block["runs"]:
            if run["complete"]:
                m = run["metrics"]
                metrics = f"{m['abs_rel']:.2%} | {m['rmse_m']:.3f} | {m['delta_1']:.2%} | {m['valid_prediction_fraction']:.2%}"
            else:
                metrics = "— | — | — | —"
            lines.append(f"| {dataset} ({block['split']}) | {labels[run['method']]} | "
                         f"{run['evaluated_frames']:,} / {run['expected_frames']:,} | {metrics} |")
    lines += [
        "", "| Instance-mask dataset | Pipeline | Evaluated clips | Evaluated frames | Foreground IoU ↑ | Matched-track IoU ↑ | Video-mask mAP ↑ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset, block in report["instance_segmentation"].items():
        for run in block["runs"]:
            m = run.get("metrics", {})
            if run["complete"]:
                metrics = f"{m['foreground_iou']:.2%} | {m['matched_track_iou']:.2%}"
            else:
                metrics = "— | —"
            score = m.get("video_mask_map")
            average_precision = f"{score:.2%}" if score is not None else "—"
            lines.append(f"| {dataset} 2017 val | {labels[run['method']]} | "
                         f"{run['evaluated_sequences']} / {run['expected_sequences']} | "
                         f"{run['evaluated_frames']:,} / {run['expected_frames']:,} | {metrics} | {average_precision} |")
    updated = before + start + "\n" + "\n".join(lines) + "\n" + end + after
    if raw != updated.encode("utf-8"):
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as file:
            file.write(updated)
            temporary = Path(file.name)
        temporary.replace(path)


def run_suite(args: argparse.Namespace) -> None:
    """Run each GPU stage in its own process and refresh the report from completed clips."""
    write_report(args)
    extra_deps = {"moge-3": "moge3-deps", "discover-prompts": "vlm-deps"}
    jobs = ("depth-pro-2", "discover-prompts", *SEGMENTERS, "moge-3")
    for job in jobs:
        command = [
            sys.executable, "-B", str(Path(__file__).resolve()), job, "--datasets", str(args.datasets),
            "--work", str(args.work), "--moge-batch-size", str(args.moge_batch_size),
        ]
        env = os.environ.copy()
        if job in extra_deps:
            overlay = Path(sys.prefix) / extra_deps[job]
            if overlay.is_dir():
                existing = env.get("PYTHONPATH")
                env["PYTHONPATH"] = str(overlay) + (os.pathsep + existing if existing else "")
        print(f"Running validation stage {job}.", flush=True)
        with subprocess.Popen(command, env=env) as worker:
            while True:
                try:
                    exit_code = worker.wait(timeout=55)
                except subprocess.TimeoutExpired:
                    write_report(args)
                else:
                    break
        write_report(args)
        if exit_code:
            raise SystemExit(exit_code)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=(*DEPTH_MODELS, *SEGMENTERS, "discover-prompts", "report", "suite"))
    parser.add_argument("--datasets", type=Path, default=Path("F:/Datasets"))
    parser.add_argument("--work", type=Path, default=Path("outputs/full_validation"))
    parser.add_argument("--output", type=Path, default=Path("docs/validation_results.json"))
    parser.add_argument("--readme", type=Path, help="Update the README validation tables in the report or suite job.")
    parser.add_argument("--dataset", choices=DEPTH_RANGES, help="Limit a depth job to one dataset.")
    parser.add_argument("--limit-clips", type=int, help="Run at most this many clips per dataset for a smoke test.")
    parser.add_argument("--moge-batch-size", type=int, default=2)
    args = parser.parse_args()
    args.datasets = args.datasets.resolve()
    if args.moge_batch_size < 1 or (args.limit_clips is not None and args.limit_clips < 1):
        parser.error("Batch size and clip limit must be positive.")
    if args.dataset and args.job not in DEPTH_MODELS:
        parser.error("--dataset applies to depth jobs only.")
    if args.limit_clips and args.job in {"report", "suite"}:
        parser.error("--limit-clips applies only to individual inference jobs.")
    if args.job in DEPTH_MODELS:
        validate_depth(args)
    elif args.job == "discover-prompts":
        discover_davis(args)
    elif args.job in SEGMENTERS:
        validate_masks(args)
    elif args.job == "suite":
        run_suite(args)
    else:
        write_report(args)


if __name__ == "__main__":
    main()
