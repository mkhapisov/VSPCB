"""Track video instances with SAM3 or YOLO26 and SAM2, then label RGB-D point clouds."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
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
POINT_LABEL_FIELDS = ("instance_id", "class_id")
RGBDFrame = tuple[int, np.ndarray, Path]
LabeledFrame = tuple[RGBDFrame, np.ndarray]


class InstanceRegistry:
    def __init__(self):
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


class VideoSegmenter(InstanceRegistry):
    def __init__(self, args: argparse.Namespace):
        import torch
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2_video_predictor
        from ultralytics import YOLO

        super().__init__()
        self.torch = torch
        self.device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.detector = YOLO(str(args.yolo))
        self.predictor = build_sam2_video_predictor(
            args.sam_config,
            str(args.sam_checkpoint),
            device=self.device,
            # The optional SAM2 CUDA extension is unnecessary for mask propagation.
            apply_postprocessing=False,
        )
        self.discover = (
            SAM2AutomaticMaskGenerator(self.predictor, points_per_side=24, points_per_batch=32)
            if args.auto_masks
            else None
        )
        self.detection_confidence = args.confidence
        self.auto_limit = args.auto_masks
        self.clip_length = args.clip_length
        self.track_ids: dict[int, int] = {}

    def label_video(self, records: Iterator[RGBDFrame]) -> Iterator[LabeledFrame]:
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
            for track_id, class_id, box in zip(boxes.id, boxes.cls, boxes.xyxy, strict=True):
                track_id, class_id = int(track_id), int(class_id)
                if track_id not in self.track_ids:
                    self.track_ids[track_id] = self.add_instance(
                        "yolo26", class_id, result.names[class_id]
                    )
                prompts.setdefault(self.track_ids[track_id], (index, box))
        return prompts

    def resolve_masks(self, index, object_ids, logits, first_frame: dict[int, int]) -> np.ndarray:
        """Resolve overlapping masks, giving detector-backed tracks priority."""
        torch = self.torch
        active = torch.tensor(
            [first_frame[object_id] <= index for object_id in object_ids], device=logits.device
        )
        scores = logits[:, 0].masked_fill(~active[:, None, None], -torch.inf)
        ids = torch.as_tensor(object_ids, device=logits.device, dtype=torch.int32)
        best, indices = scores.max(dim=0)
        labels = torch.where(best > 0, ids[indices], 0)
        known_slots = [
            slot for slot, object_id in enumerate(object_ids)
            if self.objects[object_id]["source"] == "yolo26"
        ]
        if 0 < len(known_slots) < len(object_ids):
            known_indices = torch.tensor(known_slots, device=logits.device)
            best, indices = scores.index_select(0, known_indices).max(dim=0)
            labels = torch.where(best > 0, ids[known_indices[indices]], labels)
        return labels.cpu().numpy()

    def discover_masks(self, image: np.ndarray, occupied: np.ndarray) -> Iterator[np.ndarray]:
        """Propose class-agnostic regions in pixels not already covered by tracks."""
        if self.discover is None:
            return
        proposals = sorted(
            self.discover.generate(image), key=lambda item: item["predicted_iou"], reverse=True
        )
        count = 0
        for proposal in proposals:
            mask = proposal["segmentation"]
            area = proposal["area"]
            if area < 64 or area > 0.9 * mask.size or np.count_nonzero(mask & occupied) > 0.5 * area:
                continue
            yield mask
            occupied |= mask
            count += 1
            if count == self.auto_limit:
                return

    def segment(
        self, frames: Sequence[np.ndarray], carried_labels: np.ndarray | None
    ) -> Iterator[np.ndarray]:
        """Segment one clip, reusing visible masks on the one-frame overlap."""
        start = 0 if carried_labels is None else 1
        prompts = self.detect_prompts(frames, start)
        if not prompts and carried_labels is None and self.discover is None:
            for frame in frames:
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

            if self.discover is not None:
                occupied = np.zeros(frames[start].shape[:2], dtype=bool)
                if first_frame:
                    probe = self.predictor.propagate_in_video(
                        state, start_frame_idx=start, max_frame_num_to_track=0
                    )
                    try:
                        occupied = self.resolve_masks(*next(probe), first_frame) > 0
                    finally:
                        probe.close()
                for mask in self.discover_masks(frames[start], occupied):
                    object_id = self.add_instance("sam2_auto")
                    self.predictor.add_new_mask(state, start, object_id, mask)
                    first_frame[object_id] = start

            if not first_frame:
                for frame in frames[start:]:
                    yield np.zeros(frame.shape[:2], dtype=np.int32)
                return
            for index, object_ids, logits in self.predictor.propagate_in_video(
                state, start_frame_idx=start
            ):
                yield self.resolve_masks(index, object_ids, logits, first_frame)


class Sam3VideoSegmenter(InstanceRegistry):
    def __init__(self, args: argparse.Namespace):
        import torch
        from sam3.model_builder import build_sam3_predictor

        super().__init__()
        self.torch = torch
        self.device = torch.device(args.device or "cuda:0")
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("The bundled SAM 3.1 video predictor requires a CUDA device.")
        self.prompt = args.prompt
        self.prompts = getattr(args, "sam3_prompts", None) or (args.prompt,)
        self.track_ids: dict[int, int] = {}
        with torch.cuda.device(self.device):
            self.predictor = build_sam3_predictor(
                checkpoint_path=str(args.sam3_checkpoint),
                version="sam3.1",
                use_fa3=False,
                use_rope_real=False,
                async_loading_frames=False,
                max_num_objects=args.sam3_max_objects,
                grounding_batch_size=args.sam3_batch_size,
            )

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
            labels[mask] = self.track_ids[model_id]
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
        for index, response in zip(range(frame_count), self.predict_clip(directory), strict=True):
            if response["frame_index"] != index:
                raise ValueError(f"SAM3 returned frame {response['frame_index']} at position {index}.")
            yield self.labels(response["outputs"], shape)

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
        for path in merged:
            yield lookup[np.load(path)]

    def label_video(self, records: Iterator[RGBDFrame]) -> Iterator[LabeledFrame]:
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


def export(args: argparse.Namespace) -> tuple[int, int]:
    if not args.rgb.exists():
        raise ValueError(f"RGB input does not exist at {args.rgb}.")
    use_sam3 = args.backend == "sam3"
    checkpoint = args.sam3_checkpoint if use_sam3 else args.sam_checkpoint
    if not checkpoint.is_file():
        raise ValueError(f"Segmentation checkpoint does not exist at {checkpoint}.")
    if args.output.exists():
        raise ValueError(f"Output already exists at {args.output}. Choose a new directory.")
    depth_files = ordered_files(args.depth, DEPTH_SUFFIXES)
    inverse_intrinsics, calibrated_size = load_intrinsics(args.intrinsics, len(depth_files))
    poses = load_poses(args.poses, len(depth_files)) if args.poses is not None else None
    print("Loading SAM 3.1." if use_sam3 else "Loading YOLO26 and SAM2.", flush=True)
    segmenter = Sam3VideoSegmenter(args) if use_sam3 else VideoSegmenter(args)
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
        "--backend", choices=("sam2-yolo26", "sam3"), default="sam2-yolo26",
        help="Video segmentation backend. The sam3 option uses SAM 3.1 on CUDA.",
    )
    parser.add_argument("--prompt", default="object", help="SAM3 text concept. Defaults to 'object'.")
    parser.add_argument(
        "--sam3-checkpoint", type=Path, default=CHECKPOINTS / "sam3" / "sam3.1_multiplex.pt",
    )
    parser.add_argument("--sam3-max-objects", type=int, default=16, help="SAM3 track capacity.")
    parser.add_argument(
        "--sam3-batch-size", type=int, default=4, help="SAM3 image encoder batch size. Defaults to 4.",
    )
    parser.add_argument("--yolo", type=Path, default=CHECKPOINTS / "yolo26n.pt", help="YOLO26 Detect weights.")
    parser.add_argument("--sam-checkpoint", type=Path, default=CHECKPOINTS / "sam2.1_hiera_large.pt")
    parser.add_argument("--sam-config", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--device", help="Model device, such as cuda:0 or cpu.")
    parser.add_argument("--confidence", type=float, default=0.25, help="YOLO detection confidence threshold.")
    parser.add_argument("--clip-length", type=int, default=16, help="Number of new frames per SAM2 clip.")
    parser.add_argument("--auto-masks", type=int, default=12, help="Extra mask proposals per clip. 0 disables.")
    parser.add_argument("--colors", choices=("instance", "rgb"), default="instance", help="PLY vertex colors.")
    parser.add_argument("--stride", type=int, default=1, help="Keep every Nth pixel on each axis.")
    parser.add_argument("--min-depth", type=float, default=0, help="Minimum accepted depth in meters.")
    parser.add_argument("--max-depth", type=float, default=math.inf, help="Maximum accepted depth in meters.")
    args = parser.parse_args()
    if args.clip_length < 1 or args.stride < 1 or args.auto_masks < 0:
        parser.error("--clip-length and --stride must be positive, and --auto-masks must be nonnegative")
    if not 0 < args.confidence <= 1 or not 0 <= args.min_depth < args.max_depth:
        parser.error("require 0 < --confidence <= 1 and 0 <= --min-depth < --max-depth")
    args.prompt = args.prompt.strip()
    if args.backend == "sam3" and (
        not args.prompt or min(args.sam3_max_objects, args.sam3_batch_size) < 1
    ):
        parser.error("SAM3 requires a nonempty --prompt and positive object and batch limits")
    try:
        count, objects = export(args)
    except ImportError as error:
        dependencies = "einops ftfy regex scipy iopath pycocotools" if args.backend == "sam3" else (
            "hydra-core iopath ultralytics lap"
        )
        if args.backend == "sam3":
            import sys

            dependencies += " triton-windows" if sys.platform == "win32" else " triton"
        parser.exit(1, f"{error}\nInstall the backend dependencies with python -m pip install {dependencies}\n")
    except (OSError, ValueError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Wrote {count:,} points and {objects} instance records to {args.output}.")


if __name__ == "__main__":
    main()
