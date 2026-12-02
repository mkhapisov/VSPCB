"""Track video instances with SAM3 or YOLO and SAM2, then label RGB-D point clouds."""

from __future__ import annotations

import argparse
import gc
import json
import math
from collections.abc import Iterator, Sequence
from contextlib import closing, nullcontext
from colorsys import hsv_to_rgb
from itertools import islice, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from depth_to_point_cloud import (
    DEPTH_SUFFIXES,
    back_project,
    load_depth,
    load_intrinsics,
    load_poses,
    ordered_files,
    rgb_frames,
    write_ply,
)


CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"
WORLD_CHECKPOINT = CHECKPOINTS / "yolov8s-worldv2.pt"
WORLD_BACKEND = "sam2-yolo-world"
SAM3_SMOLVLM_BACKEND = "sam3-smolvlm"
SEGMENTATION_BACKENDS = (WORLD_BACKEND, SAM3_SMOLVLM_BACKEND)
DEFAULT_SAM3_PROMPT_LIMIT = 6
BACKGROUND_CONCEPTS = frozenset(("background", "ceiling", "floor", "grass", "road", "sky", "wall"))
POINT_LABEL_FIELDS = ("instance_id", "class_id")
RGBDFrame = tuple[int, np.ndarray, Path]
LabeledFrame = tuple[RGBDFrame, np.ndarray]


class InstanceRegistry:
    def __init__(self):
        self.track_confidences: dict[int, float] = {}
        self.objects = [
            {
                "instance_id": 0,
                "class_id": -1,
                "class_name": None,
                "source": "background",
                "color_rgb": [116, 116, 116],
            }
        ]

    def add_instance(self, source: str, class_id: int = -1, name: str | None = None) -> int:
        instance_id = len(self.objects)
        hue = (instance_id * 0.61803398875) % 1
        self.objects.append(
            {
                "instance_id": instance_id,
                "class_id": class_id,
                "class_name": name,
                "source": source,
                "color_rgb": [round(value * 255) for value in hsv_to_rgb(hue, 0.74, 0.95)],
            }
        )
        return instance_id

    def observe_track_confidence(self, instance_id: int, score: float) -> None:
        if math.isfinite(score) and score > self.track_confidences.get(instance_id, -math.inf):
            self.track_confidences[instance_id] = float(score)


class VideoSegmenter(InstanceRegistry):
    def __init__(self, args: argparse.Namespace):
        import torch
        from ultralytics import YOLOWorld

        super().__init__()
        self.torch = torch
        self.device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.detector = YOLOWorld(str(args.yolo))
        self.world_vocabulary: tuple[str, ...] = ()
        self.predictor = self.build_predictor(args)
        self.detection_confidence = args.confidence
        self.clip_length = args.clip_length
        self.track_ids: dict[int, int] = {}

    def build_predictor(self, args):
        from sam2.build_sam import build_sam2_video_predictor

        return build_sam2_video_predictor(
            args.sam_config,
            str(args.sam_checkpoint),
            device=self.device,
            # The optional SAM2 CUDA extension is unnecessary for mask propagation.
            apply_postprocessing=False,
        )

    def set_world_classes(self, names: Sequence[str]) -> None:
        vocabulary = tuple(names)
        if vocabulary and vocabulary != self.world_vocabulary:
            self.detector.set_classes(list(vocabulary))
            # set_classes discards the predictor, so track() will register fresh callbacks.
            self.detector.reset_callbacks()
        self.world_vocabulary = vocabulary

    def label_video(self, records: Iterator[RGBDFrame]) -> Iterator[LabeledFrame]:
        if not self.world_vocabulary:
            for record in records:
                yield record, np.zeros(record[1].shape[:2], dtype=np.int32)
            return
        previous_rgb = previous_labels = None
        while clip := list(islice(records, self.clip_length)):
            frames = [rgb for _, rgb, _ in clip]
            if previous_rgb is not None:
                frames.insert(0, previous_rgb)
            labels = self.segment(frames, previous_labels)
            for record, instance_mask in zip(clip, labels, strict=True):
                previous_rgb, previous_labels = record[1], instance_mask
                yield record, instance_mask

    def detect_prompts(
        self, frames: Sequence[np.ndarray], start: int
    ) -> dict[int, tuple[int, np.ndarray]]:
        """Get the first tracked box for each object in this clip."""
        prompts = {}
        for index in range(start, len(frames)):
            # Ultralytics expects BGR for NumPy inputs. SAM2 and the PLY use RGB.
            bgr = np.ascontiguousarray(frames[index][..., ::-1])
            result = self.detector.track(
                bgr,
                persist=True,
                tracker="bytetrack.yaml",
                conf=self.detection_confidence,
                device=self.device,
                verbose=False,
            )[0]
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                continue
            boxes = boxes.cpu().numpy()
            for track_id, class_id, box, confidence in zip(boxes.id, boxes.cls, boxes.xyxy, boxes.conf, strict=True):
                track_id, class_id = int(track_id), int(class_id)
                if track_id not in self.track_ids:
                    self.track_ids[track_id] = self.add_instance(
                        "yolo-world", class_id, result.names[class_id]
                    )
                instance_id = self.track_ids[track_id]
                self.observe_track_confidence(instance_id, confidence)
                prompts.setdefault(instance_id, (index, box))
        return prompts

    def resolve_masks(self, index, object_ids, logits, first_frame: dict[int, int]) -> np.ndarray:
        """Resolve overlapping masks using the strongest active SAM2 logit."""
        torch = self.torch
        active = torch.tensor(
            [first_frame[object_id] <= index for object_id in object_ids], device=logits.device
        )
        scores = logits[:, 0].masked_fill(~active[:, None, None], -torch.inf)
        ids = torch.as_tensor(object_ids, device=logits.device, dtype=torch.int32)
        best, indices = scores.max(dim=0)
        return torch.where(best > 0, ids[indices], 0).cpu().numpy()

    def segment(
        self, frames: Sequence[np.ndarray], carried_labels: np.ndarray | None
    ) -> Iterator[np.ndarray]:
        """Segment one clip, reusing visible masks on the one-frame overlap."""
        start = 0 if carried_labels is None else 1
        prompts = self.detect_prompts(frames, start)
        if not prompts and (carried_labels is None or not carried_labels.any()):
            for frame in frames[start:]:
                yield np.zeros(frame.shape[:2], dtype=np.int32)
            return

        torch = self.torch
        use_bf16 = str(self.device).startswith("cuda") and torch.cuda.is_bf16_supported()
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
        with TemporaryDirectory(prefix="vspcb-sam2-") as batch, torch.inference_mode(), autocast:
            # Stage the same upright frame grid used for detection and back-projection.
            for index, frame in enumerate(frames):
                Image.fromarray(frame).save(Path(batch) / f"{index:06d}.jpg", quality=95, subsampling=0)
            state = self.predictor.init_state(
                video_path=batch, offload_video_to_cpu=True, offload_state_to_cpu=True
            )
            first_frame = {}
            if carried_labels is not None:
                for object_id in np.unique(carried_labels[carried_labels > 0]).tolist():
                    self.predictor.add_new_mask(state, 0, object_id, carried_labels == object_id)
                    first_frame[object_id] = 0
            for object_id, (index, box) in prompts.items():
                self.predictor.add_new_points_or_box(state, index, object_id, box=box)
                first_frame.setdefault(object_id, index)

            for index, object_ids, logits in self.predictor.propagate_in_video(
                state, start_frame_idx=start
            ):
                yield self.resolve_masks(index, object_ids, logits, first_frame)


def build_sam3_tracker(args, device):
    import torch
    from sam3.model_builder import build_sam3_predictor

    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("The bundled SAM 3.1 video predictor requires a CUDA device.")
    with torch.cuda.device(device):
        return build_sam3_predictor(
            checkpoint_path=str(args.sam3_checkpoint),
            version="sam3.1",
            use_fa3=False,
            use_rope_real=False,
            async_loading_frames=False,
            max_num_objects=args.sam3_max_objects,
            grounding_batch_size=args.sam3_batch_size,
        )


class Sam3VideoSegmenter(InstanceRegistry):
    def __init__(self, args: argparse.Namespace):
        import torch

        super().__init__()
        self.torch = torch
        self.device = torch.device(args.device or "cuda:0")
        self.prompt = ""
        self.prompts: Sequence[str] = ()
        self.prompt_failures: list[dict] = []
        self.track_ids: dict[int, int] = {}
        self.predictor = build_sam3_tracker(args, self.device)

    def labels(self, outputs: dict, shape: tuple[int, int]) -> np.ndarray:
        ids = outputs["out_obj_ids"]
        masks = outputs["out_binary_masks"]
        scores = outputs["out_probs"]
        if masks.shape != (len(ids), *shape) or scores.shape != ids.shape:
            raise ValueError("SAM3 returned masks that do not match the RGB frame or track IDs.")
        labels = np.zeros(shape, dtype=np.int32)
        # Higher confidence masks take precedence at an overlapping pixel.
        for index in np.argsort(scores, kind="stable"):
            mask = masks[index]
            if not mask.any():
                continue
            model_id = int(ids[index])
            if model_id not in self.track_ids:
                instance_id = self.add_instance("sam3", 0, self.prompt)
                self.track_ids[model_id] = instance_id
                self.objects[instance_id]["model_instance_id"] = model_id
            instance_id = self.track_ids[model_id]
            self.observe_track_confidence(instance_id, scores[index])
            labels[mask] = instance_id
        return labels

    def predict_clip(self, directory: Path) -> Iterator[dict]:
        predict = self.predictor.handle_request
        self.track_ids.clear()
        with self.torch.cuda.device(self.device):
            session = predict({
                "type": "start_session",
                "resource_path": str(directory),
                "offload_video_to_cpu": True,
            })["session_id"]
            try:
                predict({"type": "add_prompt", "session_id": session, "frame_index": 0, "text": self.prompt})
                yield from self.predictor.handle_stream_request({
                    "type": "propagate_in_video",
                    "session_id": session,
                    "propagation_direction": "forward",
                    "start_frame_index": 0,
                    "evict_cached_frame_outputs": True,
                })
            finally:
                predict({"type": "close_session", "session_id": session})

    def clip_masks(self, directory: Path, frame_count: int, shape: tuple[int, int]) -> Iterator[np.ndarray]:
        completed = 0
        try:
            for index, response in zip(range(frame_count), self.predict_clip(directory), strict=True):
                if response["frame_index"] != index:
                    raise ValueError(f"SAM3 returned frame {response['frame_index']} at position {index}.")
                mask = self.labels(response["outputs"], shape)
                completed = index + 1
                yield mask
        except RuntimeError as error:
            if str(error) != "No points are provided; please add points first":
                raise
            self.prompt_failures.append({"prompt": self.prompt, "frames_completed": completed, "reason": str(error)})
            print(f"SAM3 lost tracker conditioning for {self.prompt!r} after {completed}/{frame_count} frames. "
                  f"Using empty masks for the rest of this prompt.", flush=True)
            for _ in range(completed, frame_count):
                yield np.zeros(shape, dtype=np.int32)

    def combine_prompts(self, directory: Path, frame_count: int, shape: tuple[int, int]) -> Iterator[np.ndarray]:
        scratch = directory.parent
        merged = [scratch / f"merged-{index:06d}.npy" for index in range(frame_count)]
        pending = [scratch / f"pending-{index:06d}.npy" for index in range(frame_count)]
        for prompt_index, self.prompt in enumerate(self.prompts):
            print(f"SAM3 concept {prompt_index + 1}/{len(self.prompts)}: {self.prompt}", flush=True)
            first_id = len(self.objects)
            destination = merged if prompt_index == 0 else pending
            for path, mask in zip(destination, self.clip_masks(directory, frame_count, shape), strict=True):
                np.save(path, mask)
            if prompt_index == 0 or first_id == len(self.objects):
                continue
            aliases = match_prompt_tracks(merged, pending, first_id, len(self.objects))
            for new_id, old_id in aliases.items():
                if new_id in self.track_confidences:
                    self.observe_track_confidence(old_id, self.track_confidences[new_id])
                concepts = self.objects[old_id].setdefault("matched_prompts", [])
                if self.prompt not in concepts:
                    concepts.append(self.prompt)
            lookup = np.arange(len(self.objects), dtype=np.int32)
            for new_id, old_id in aliases.items():
                lookup[new_id] = old_id
            for before, after in zip(merged, pending, strict=True):
                existing = np.load(before)
                current = lookup[np.load(after)]
                np.save(before, np.where(existing > 0, existing, current))

        used = {0}
        for path in merged:
            used.update(map(int, np.unique(np.load(path))))
        lookup = np.zeros(len(self.objects), dtype=np.int32)
        objects = []
        for old_id in sorted(used):
            lookup[old_id] = len(objects)
            objects.append({**self.objects[old_id], "instance_id": len(objects)})
        self.objects = objects
        self.track_confidences = {
            int(lookup[old_id]): score for old_id, score in self.track_confidences.items() if old_id in used
        }
        for path in merged:
            yield lookup[np.load(path)]

    def label_video(self, records: Iterator[RGBDFrame]) -> Iterator[LabeledFrame]:
        self.prompt_failures.clear()
        if not self.prompts:
            for record in records:
                yield record, np.zeros(record[1].shape[:2], dtype=np.int32)
            return
        with TemporaryDirectory(prefix="vspcb-sam3-") as temporary:
            directory = Path(temporary) / "rgb"
            directory.mkdir()
            frames = []
            for index, rgb, depth_path in records:
                path = directory / f"{index:06d}.png"
                Image.fromarray(rgb).save(path, compress_level=1)
                frames.append((path, depth_path))
            if not frames:
                raise ValueError("SAM3 requires at least one RGB frame.")
            shape = rgb.shape[:2]
            self.prompt = self.prompts[0]
            masks = (
                self.clip_masks(directory, len(frames), shape)
                if len(self.prompts) == 1
                else self.combine_prompts(directory, len(frames), shape)
            )
            for index, ((path, depth_path), mask) in enumerate(zip(frames, masks, strict=True)):
                with Image.open(path) as image:
                    rgb = np.array(image.convert("RGB"))
                yield (index, rgb, depth_path), mask


def match_prompt_tracks(
    merged: Sequence[Path], pending: Sequence[Path], first_id: int, stop_id: int
) -> dict[int, int]:
    """Match tracks from different concepts by their IoU when both are visible."""
    new_count = stop_id - first_id
    intersections = np.zeros((first_id, new_count), dtype=np.int64)
    unions = np.zeros_like(intersections)
    matching_frames = np.zeros_like(intersections)
    for before, after in zip(merged, pending, strict=True):
        existing = np.load(before).ravel()
        current = np.load(after).ravel()
        old_area = np.bincount(existing, minlength=first_id)[:, None]
        new_area = np.bincount(current, minlength=stop_id)[first_id:][None, :]
        overlap = (existing > 0) & (current > 0)
        pairs = existing[overlap].astype(np.int64) * new_count + current[overlap] - first_id
        intersection = np.bincount(pairs, minlength=intersections.size).reshape(intersections.shape)
        union = old_area + new_area - intersection
        intersections += intersection
        unions += np.where((old_area > 0) & (new_area > 0), union, 0)
        matching_frames += (intersection > 0) & (intersection >= 0.6 * union)

    iou = intersections / np.maximum(unions, 1)
    candidates = np.argwhere((iou >= 0.6) & (matching_frames >= min(2, len(merged))))
    aliases = {}
    claimed = set()
    for old_id, new_index in sorted(candidates.tolist(), key=lambda pair: iou[tuple(pair)], reverse=True):
        new_id = first_id + new_index
        if new_id not in aliases and old_id not in claimed:
            aliases[new_id] = old_id
            claimed.add(old_id)
    return aliases


def paired_frames(
    rgb_path: Path, depth_files: Sequence[Path], calibrated_size: tuple[int, int] | None
) -> Iterator[RGBDFrame]:
    shape = None
    for index, (rgb, depth_file) in enumerate(zip_longest(rgb_frames(rgb_path), depth_files)):
        if rgb is None or depth_file is None:
            raise ValueError(f"RGB and depth frame counts differ at frame {index}.")
        if shape is None:
            shape = rgb.shape[:2]
        if rgb.shape[:2] != shape:
            raise ValueError("Video frames must share one upright resolution.")
        if calibrated_size is not None and shape[::-1] != calibrated_size:
            raise ValueError(f"RGB size {shape[::-1]} differs from calibration {calibrated_size}.")
        yield index, rgb, depth_file


def clip_prompt_discovery(args: argparse.Namespace, frame_count: int) -> dict:
    if args.reuse_prompts is not None:
        report = json.loads(args.reuse_prompts.read_text(encoding="utf-8-sig"))
    else:
        import torch

        from sam3_auto_prompts import DEFAULT_MODEL, LOCAL_MODEL, discover_frame_concepts, sample_frame_indices

        device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        model = str(LOCAL_MODEL) if (LOCAL_MODEL / "model.safetensors").is_file() else DEFAULT_MODEL
        indices = sample_frame_indices(frame_count, args.vlm_samples)
        selected = set(indices)
        with closing(rgb_frames(args.rgb)) as frames:
            samples = ((index, Image.fromarray(rgb)) for index, rgb in enumerate(islice(frames, indices[-1] + 1))
                       if index in selected)
            report = discover_frame_concepts(samples, argparse.Namespace(model=model, device=device), allow_empty=True)
        gc.collect()
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()

    frequencies = report.get("concept_frequencies") if isinstance(report, dict) else None
    if not isinstance(frequencies, dict) or any(
        not name.strip() or type(count) is not int or count < 1 for name, count in frequencies.items()
    ):
        raise ValueError("The SmolVLM report must contain positive concept frequencies.")
    concepts = report.get("selected_concepts", sorted(frequencies, key=frequencies.__getitem__, reverse=True))
    if not isinstance(concepts, list) or any(not isinstance(name, str) or name not in frequencies for name in concepts):
        raise ValueError("Every selected concept must come from the SmolVLM report.")
    return {**report, "selected_concepts": list(dict.fromkeys(concepts))}


def select_sam3_concepts(names: Sequence[str], limit: int, excluded=BACKGROUND_CONCEPTS) -> list[str]:
    return [name for name in names if name.casefold() not in excluded
            and name.casefold().removesuffix("s") not in excluded][:limit]


def export(args: argparse.Namespace, *, discovery: dict | None = None) -> tuple[int, int]:
    if args.backend not in SEGMENTATION_BACKENDS:
        raise ValueError(f"Unknown segmentation backend {args.backend!r}.")
    if not args.rgb.exists():
        raise ValueError(f"RGB input does not exist at {args.rgb}.")
    use_world = args.backend == WORLD_BACKEND
    checkpoint = args.sam_checkpoint if use_world else args.sam3_checkpoint
    if not checkpoint.is_file():
        raise ValueError(f"Segmentation checkpoint does not exist at {checkpoint}.")
    if args.output.exists():
        raise ValueError(f"Output already exists at {args.output}. Choose a new directory.")
    depth_files = ordered_files(args.depth, DEPTH_SUFFIXES)
    inverse_intrinsics, calibrated_size = load_intrinsics(args.intrinsics, len(depth_files))
    poses = load_poses(args.poses, len(depth_files)) if args.poses is not None else None
    prepared_prompts = discovery is not None
    if discovery is None:
        discovery = clip_prompt_discovery(args, len(depth_files))
    print("Loading YOLO-World and SAM2." if use_world else "Loading SAM 3.1.", flush=True)
    segmenter_type = VideoSegmenter if use_world else Sam3VideoSegmenter
    segmenter = segmenter_type(args)
    concepts = discovery["selected_concepts"]
    if use_world:
        print(f"YOLO-World vocabulary: {', '.join(concepts) or '(empty)'}.", flush=True)
        segmenter.set_world_classes(concepts)
    else:
        if not prepared_prompts:
            concepts = select_sam3_concepts(concepts, args.sam3_max_prompts)
        print(f"SAM 3.1 text prompts: {', '.join(concepts) or '(empty)'}.", flush=True)
        segmenter.prompts = concepts
    discovery = {**discovery, "selected_concepts": concepts}
    frame_offsets = [0]

    def labeled_clouds(output: Path):
        records = paired_frames(args.rgb, depth_files, calibrated_size)
        for (index, rgb, depth_file), instance_mask in segmenter.label_video(records):
            depth = load_depth(depth_file)
            if depth.shape != rgb.shape[:2] or instance_mask.shape != depth.shape:
                raise ValueError(f"RGB, depth, and mask sizes differ at frame {index}.")
            np.savez_compressed(output / "masks" / f"{index:06d}.npz", instance_id=instance_mask)
            class_ids = np.array([item["class_id"] for item in segmenter.objects], dtype=np.int32)
            vertices = back_project(
                rgb,
                depth,
                inverse_intrinsics[index],
                args.stride,
                args.min_depth,
                args.max_depth,
                poses[index] if poses is not None else None,
                attributes={"instance_id": instance_mask, "class_id": class_ids[instance_mask]},
            )
            if args.colors == "instance":
                palette = np.array([item["color_rgb"] for item in segmenter.objects], dtype=np.uint8)
                vertices["rgb"] = palette[vertices["instance_id"]]
            frame_offsets.append(frame_offsets[-1] + len(vertices))
            yield vertices
            if (index + 1) % 16 == 0 or index + 1 == len(depth_files):
                print(f"Processed {index + 1}/{len(depth_files)} frames.", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".segmented-cloud-", dir=args.output.parent) as temporary:
        staging = Path(temporary) / args.output.name
        (staging / "masks").mkdir(parents=True)
        clouds = labeled_clouds(staging)
        if poses is None:
            points = staging / "clouds"
            points.mkdir()
            count = sum(
                write_ply(points / f"{index:06d}.ply", (vertices,), int_properties=POINT_LABEL_FIELDS)
                for index, vertices in enumerate(clouds)
            )
        else:
            count = write_ply(staging / "scene.ply", clouds, int_properties=POINT_LABEL_FIELDS)
            (staging / "frame_offsets.json").write_text(json.dumps(frame_offsets), encoding="utf-8")
        if not count:
            raise ValueError("No 3D points remain after filtering depth.")
        (staging / "objects.json").write_text(json.dumps(segmenter.objects, indent=2), encoding="utf-8")
        if not use_world and segmenter.prompt_failures:
            discovery["prompt_failures"] = segmenter.prompt_failures
        (staging / "prompt_discovery.json").write_text(json.dumps(discovery, indent=2), encoding="utf-8")
        staging.rename(args.output)
    return count, len(segmenter.objects) - 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use original upright RGB and aligned metric depth from video_depth.py. "
        "Supply camera-to-world poses to combine the points into one scene.",
    )
    parser.add_argument("--rgb", type=Path, required=True, help="RGB video or directory of frames.")
    parser.add_argument("--depth", type=Path, required=True, help="Directory of metric .npz or .npy maps.")
    parser.add_argument("--intrinsics", type=Path, required=True, help="Pixel intrinsics JSON or IRS meta.json.")
    parser.add_argument("--output", "-o", type=Path, required=True, help="New output directory.")
    parser.add_argument("--poses", type=Path, help="One 4x4 camera-to-world matrix per frame in .npy or JSON.")
    parser.add_argument(
        "--backend", choices=SEGMENTATION_BACKENDS, default=WORLD_BACKEND,
        help="Video segmentation backend. Use sam3-smolvlm to discover SAM3 text prompts automatically.",
    )
    parser.add_argument(
        "--sam3-checkpoint", type=Path, default=CHECKPOINTS / "sam3" / "sam3.1_multiplex.pt",
    )
    parser.add_argument("--sam3-max-objects", type=int, default=16, help="SAM3 track capacity.")
    parser.add_argument(
        "--sam3-batch-size", type=int, default=4, help="SAM3 image encoder batch size. Defaults to 4.",
    )
    parser.add_argument("--yolo", type=Path, default=WORLD_CHECKPOINT, help="YOLO-World detector weights.")
    parser.add_argument("--vlm-samples", "--world-samples", type=int, default=5, help="Number of RGB frames to show SmolVLM.")
    parser.add_argument("--reuse-prompts", "--world-prompt-report", type=Path, help="Reuse an existing SmolVLM prompt_discovery.json.")
    parser.add_argument("--sam3-max-prompts", type=int, default=DEFAULT_SAM3_PROMPT_LIMIT,
                        help="Maximum object names for sam3-smolvlm. Defaults to 6.")
    parser.add_argument("--sam-checkpoint", type=Path, default=CHECKPOINTS / "sam2.1_hiera_large.pt")
    parser.add_argument("--sam-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--device", help="Model device, such as cuda:0 or cpu.")
    parser.add_argument("--confidence", type=float, default=0.25, help="YOLO detection confidence threshold.")
    parser.add_argument("--clip-length", type=int, default=16, help="Number of new frames per SAM2 clip.")
    parser.add_argument("--colors", choices=("instance", "rgb"), default="instance", help="PLY vertex colors.")
    parser.add_argument("--stride", type=int, default=1, help="Keep every Nth pixel on each axis.")
    parser.add_argument("--min-depth", type=float, default=0, help="Minimum accepted depth in meters.")
    parser.add_argument("--max-depth", type=float, default=math.inf, help="Maximum accepted depth in meters.")
    args = parser.parse_args()
    use_world = args.backend == WORLD_BACKEND
    if args.vlm_samples < 1:
        parser.error("SmolVLM requires a positive --vlm-samples value")
    if args.clip_length < 1 or args.stride < 1:
        parser.error("--clip-length and --stride must be positive")
    if not 0 < args.confidence <= 1 or not 0 <= args.min_depth < args.max_depth:
        parser.error("require 0 < --confidence <= 1 and 0 <= --min-depth < --max-depth")
    if not use_world and min(args.sam3_max_objects, args.sam3_batch_size, args.sam3_max_prompts) < 1:
        parser.error("SAM3 requires positive object, batch, and prompt limits")
    try:
        count, objects = export(args)
    except ImportError as error:
        setup = "YOLO-World" if use_world else "SAM 3.1 and SmolVLM"
        parser.exit(1, f"{error}\nSee the {setup} setup in README.md.\n")
    except (OSError, ValueError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Wrote {count:,} points and {objects} instance records to {args.output}.")


if __name__ == "__main__":
    main()
