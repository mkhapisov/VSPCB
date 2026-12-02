"""Evaluate the project's saved IRS depth and DAVIS instance-mask exports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from depth_to_point_cloud import VERTEX_DTYPE, load_poses
from moge.utils.io import read_depth
from prepare_viewer_clips import read_json
from segment_point_cloud import POINT_LABEL_FIELDS
from view_point_clouds import SEGMENTATION_MODELS


INDOOR_LIMIT_M = 10.0


def binary_cloud(path: Path, count: int) -> np.memmap:
    """Read the fixed binary vertex layout written by the segmentation exporters."""
    with path.open("rb") as stream:
        expected = [
            b"ply", b"format binary_little_endian 1.0", b"comment coordinates are in meters",
            f"element vertex {count}".encode(),
            b"property float x", b"property float y", b"property float z",
            b"property uchar red", b"property uchar green", b"property uchar blue",
            *(f"property int {name}".encode() for name in POINT_LABEL_FIELDS), b"end_header",
        ]
        for line in expected:
            if stream.readline().strip() != line:
                raise ValueError(f"Unexpected PLY layout in {path}.")
        offset = stream.tell()
    dtype = np.dtype(VERTEX_DTYPE.descr + [(name, "<i4") for name in POINT_LABEL_FIELDS])
    if path.stat().st_size != offset + dtype.itemsize * count:
        raise ValueError(f"PLY file size does not match the reported vertex count in {path}.")
    return np.memmap(path, mode="r", dtype=dtype, offset=offset, shape=(count,))


def source_frames(report: Path, row: dict) -> tuple[Path, list[Path]]:
    folder = (report.parent / row["cloud"]).parent
    original = read_json(folder / "source_frames.json")["original_frames"]
    if len(original) != row["frames"] or not original:
        raise ValueError(f"Source frame list does not match the export at {folder}.")
    return folder, [Path(path) for path in original]


def depth_totals(target: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    error = predicted - target
    return np.array([
        np.sum(np.abs(error) / target), np.sum(error ** 2),
        np.count_nonzero(np.maximum(predicted / target, target / predicted) < 1.25)
    ])


def depth_metrics(totals: np.ndarray, pixels: int) -> dict[str, float]:
    relative_error, squared_error, delta_count = totals / pixels
    return {"abs_rel": float(relative_error), "rmse_m": float(np.sqrt(squared_error)), "delta_1": float(delta_count)}


def evaluate_irs(depth_report: Path, moge_report: Path) -> dict:
    pro = read_json(depth_report)
    moge = read_json(moge_report)
    if pro["depth_model"] != "depth-pro-2" or moge["depth_model"] != "moge-3":
        raise ValueError("IRS evaluation requires a Depth Pro 2 report and a MoGe-3 report.")
    stride = moge["point_stride_px"]
    # Each backend uses the same geometry. The order prefers the last supported backend for each scene.
    depth_rows, moge_rows = (
        {row["scene"]: row for backend in SEGMENTATION_MODELS for row in report["scenes"]
         if row["dataset"] == "IRS" and row.get("backend") == backend}
        for report in (pro, moge)
    )
    scenes = []
    aggregate = np.zeros((2, 3), dtype=np.float64)
    indoor_aggregate = np.zeros_like(aggregate)
    maximums = np.zeros(2, dtype=np.float64)
    all_pixels = all_indoor_pixels = all_frames = 0
    for scene, depth_row in depth_rows.items():
        cloud_row = moge_rows.get(scene)
        if cloud_row is None:
            continue
        depth_dir, frames = source_frames(depth_report, depth_row)
        cloud_dir, cloud_paths = source_frames(moge_report, cloud_row)
        if frames != cloud_paths:
            raise ValueError(f"Depth and point cloud source frames differ in IRS/{scene}.")
        length = len(frames)
        poses = load_poses(cloud_dir / "camera_to_world.npy", length)
        if not np.array_equal(poses, load_poses(depth_dir / "camera_to_world.npy", length)):
            raise ValueError(f"Depth and point cloud poses differ in IRS/{scene}.")
        shape = tuple(read_json(depth_dir / "intrinsics.json")["image_size"][::-1])
        grid_shape = tuple((size + stride - 1) // stride for size in shape)
        grid_count = int(np.prod(grid_shape))
        offsets = np.asarray(cloud_row["cloud_frame_vertex_offsets"])
        if not np.array_equal(offsets, np.arange(length + 1) * grid_count):
            raise ValueError(f"MoGe-3 has missing samples in IRS/{scene}. A PLY alone cannot recover their pixel indices.")
        points = binary_cloud(cloud_dir / "scene.ply", int(offsets[-1]))["xyz"]
        depth_maps = depth_report.parent / "geometry" / "IRS" / scene / "depth"
        totals = np.zeros_like(aggregate)
        indoor_totals = np.zeros_like(aggregate)
        pixels = indoor_pixels = 0
        for index, rgb in enumerate(frames):
            reference = read_depth(rgb.with_name("depth.png"))
            depth = np.load(depth_maps / f"{index:06d}.npy", allow_pickle=False)
            if reference.shape != shape or depth.shape != shape:
                raise ValueError(f"Expected matching reference and prediction sizes in IRS/{scene} frame {index}.")
            pose = poses[index]
            world = points[offsets[index]:offsets[index + 1]]
            camera_z = ((world - pose[:3, 3]) @ pose[:3, 2]).reshape(grid_shape)
            sample = reference[::stride, ::stride]
            depth_sample = depth[::stride, ::stride]
            valid = np.isfinite(sample) & (sample > 0) & np.isfinite(depth_sample) & (depth_sample > 0)
            valid &= np.isfinite(camera_z) & (camera_z > 0)
            target = sample[valid].astype(np.float64)
            if not target.size:
                continue
            indoor = target <= INDOOR_LIMIT_M
            for model, prediction in enumerate((depth_sample[valid], camera_z[valid])):
                totals[model] += depth_totals(target, prediction)
                capped = np.minimum(prediction[indoor], INDOOR_LIMIT_M)
                indoor_totals[model] += depth_totals(target[indoor], capped)
                maximums[model] = max(maximums[model], prediction.max())
            pixels += target.size
            indoor_pixels += int(np.count_nonzero(indoor))
        if not indoor_pixels:
            raise ValueError(f"No common valid indoor depth values in IRS/{scene}.")
        scenes.append({
            "scene": scene, "frames": length, "pixels": pixels,
            "depth_pro_2": depth_metrics(totals[0], pixels), "moge_3": depth_metrics(totals[1], pixels),
            "indoor": {
                "pixels": indoor_pixels, "depth_pro_2": depth_metrics(indoor_totals[0], indoor_pixels),
                "moge_3": depth_metrics(indoor_totals[1], indoor_pixels),
            },
        })
        aggregate += totals
        indoor_aggregate += indoor_totals
        all_frames += length
        all_pixels += pixels
        all_indoor_pixels += indoor_pixels
    if not all_pixels:
        raise ValueError("No matching IRS scenes in the depth reports.")
    return {
        "sample_stride": stride, "scenes": scenes, "frames": all_frames, "pixels": all_pixels,
        "depth_pro_2": depth_metrics(aggregate[0], all_pixels), "moge_3": depth_metrics(aggregate[1], all_pixels),
        "max_prediction_m": {"depth_pro_2": float(maximums[0]), "moge_3": float(maximums[1])},
        "indoor": {
            "max_depth_m": INDOOR_LIMIT_M, "pixels": all_indoor_pixels,
            "depth_pro_2": depth_metrics(indoor_aggregate[0], all_indoor_pixels),
            "moge_3": depth_metrics(indoor_aggregate[1], all_indoor_pixels),
        },
    }


def davis_scores(histogram: np.ndarray, track_confidences: dict[int, float] | None = None) -> dict:
    reference_area = histogram.sum(axis=1)
    predicted_area = histogram.sum(axis=0)
    reference_ids = np.flatnonzero(reference_area[1:]) + 1
    predicted_ids = np.flatnonzero(predicted_area[1:]) + 1
    if not reference_ids.size:
        raise ValueError("The clip has no annotated foreground.")
    intersections = histogram[np.ix_(reference_ids, predicted_ids)]
    unions = reference_area[reference_ids, None] + predicted_area[predicted_ids] - intersections
    scores = intersections / unions
    references, predictions = linear_sum_assignment(scores, maximize=True)
    foreground_intersection = np.sum(intersections)
    foreground_union = reference_area[1:].sum() + predicted_area[1:].sum() - foreground_intersection
    result = {
        "annotated_tracks": int(reference_ids.size),
        "predicted_tracks": int(predicted_ids.size),
        "foreground_iou": float(foreground_intersection / foreground_union),
        "matched_track_iou": float(scores[references, predictions].sum() / reference_ids.size),
    }
    if track_confidences is not None:
        if missing := set(predicted_ids) - track_confidences.keys():
            raise ValueError(f"Missing detection scores for tracks {sorted(missing)}.")
        result["ap_tracks"] = [
            {"instance_id": int(track_id), "confidence": track_confidences[track_id], "ious": overlaps.tolist()}
            for track_id, overlaps in zip(predicted_ids, scores.T, strict=True)
        ]
    return result


def evaluate_davis(reports: list[Path]) -> list[dict]:
    results = []
    for path in reports:
        report = read_json(path)
        for row in report["scenes"]:
            if row["dataset"] != "DAVIS" or row.get("backend") not in SEGMENTATION_MODELS:
                continue
            folder, frames = source_frames(path, row)
            channels = len(read_json(folder / "objects.json"))
            histogram = np.zeros((255, channels), dtype=np.int64)
            for index, rgb in enumerate(frames):
                with np.load(folder / "masks" / f"{index:06d}.npz", allow_pickle=False) as stored:
                    predicted = stored["instance_id"]
                if predicted.ndim != 2 or predicted.min() < 0 or predicted.max() >= channels:
                    raise ValueError(f"Unknown track IDs in DAVIS/{row['scene']} frame {index}.")
                dataset = rgb.parents[3]
                label = dataset / "Annotations" / rgb.parents[1].name / rgb.parent.name / f"{rgb.stem}.png"
                with Image.open(label) as annotation:
                    if annotation.mode not in {"P", "L"}:
                        raise ValueError(f"Expected indexed DAVIS annotation in {label}.")
                    annotation = np.asarray(annotation.resize(predicted.shape[::-1], Image.Resampling.NEAREST))
                valid = annotation != 255
                pairs = annotation[valid].astype(np.int64) * channels + predicted[valid]
                histogram += np.bincount(pairs, minlength=histogram.size).reshape(histogram.shape)
            results.append({
                "scene": row["scene"], "backend": row["backend"], "frames": len(frames),
                **davis_scores(histogram),
            })
    if not results:
        raise ValueError("No DAVIS scenes in the segmentation reports.")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--irs-depth-report", type=Path, default=Path("outputs/expanded_scene_depthpro2/validation.json"))
    moge_comparison = Path("outputs/threeway_smolvlm_moge_dense/validation.json")
    parser.add_argument("--irs-moge-report", type=Path, default=moge_comparison if moge_comparison.is_file() else
                        Path("outputs/expanded_scene_moge3/validation.json"))
    comparison = Path("outputs/threeway_smolvlm_depthpro2/validation.json")
    parser.add_argument("--davis-reports", type=Path, nargs="+", default=[comparison] if comparison.is_file() else [
        Path("outputs/road_and_davis_depthpro2/validation.json"), Path("outputs/expanded_scene_depthpro2/validation.json"),
    ])
    args = parser.parse_args()
    try:
        results = {
            "irs_depth": evaluate_irs(args.irs_depth_report, args.irs_moge_report),
            "davis_masks": evaluate_davis(args.davis_reports),
        }
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
