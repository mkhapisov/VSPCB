"""Export native MoGe-3 scene clouds using saved camera poses and video masks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from depth_to_point_cloud import VERTEX_DTYPE, load_intrinsics, load_poses, rgb_frames, write_ply
from segment_point_cloud import POINT_LABEL_FIELDS
from view_point_clouds import SEGMENTATION_MODELS, clip_frame_rate, segmentation_backend


DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "moge3_vitg.pt"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def scene_runs(reports: list[Path], selected: set[str]):
    scenes = {}
    for report in reports:
        validation = read_json(report)
        default_backend = segmentation_backend(validation)
        for row in validation["scenes"]:
            dataset, name = row["dataset"], row["scene"]
            scene = f"{dataset}/{name}"
            if selected and scene not in selected:
                continue
            if any(Path(part).name != part or part in ("", ".", "..") for part in (dataset, name)):
                raise ValueError(f"Invalid dataset or scene name in {report}: {scene}")
            backend = row.get("backend", default_backend)
            if backend not in SEGMENTATION_MODELS:
                raise ValueError(f"Unknown segmentation backend for {scene} in {report}.")
            variants = scenes.setdefault((dataset, name), {})
            if backend in variants:
                raise ValueError(f"Duplicate {backend} result for {scene}.")
            variants[backend] = (
                (report.parent / row["cloud"]).parent, row,
                clip_frame_rate(validation, row, report.parent),
            )
    missing = selected.difference(f"{dataset}/{name}" for dataset, name in scenes)
    if missing or not scenes:
        raise ValueError(f"No matching saved scenes: {', '.join(sorted(missing)) or 'empty reports'}.")
    return scenes


def infer_point_maps(model, image_paths, size, focal_lengths, scratch, args):
    import torch

    for index, (image_path, focal_length) in enumerate(zip(image_paths, focal_lengths, strict=True)):
        rgb = next(rgb_frames(image_path))
        if rgb.shape[:2] != size[::-1]:
            raise ValueError(f"Expected RGB dimensions {size} in {image_path}.")
        image = torch.from_numpy(rgb).to(model.device).permute(2, 0, 1).float().div_(255)
        result = model.infer(
            image,
            force_projection=False,
            fov_x=float(np.degrees(2 * np.arctan(size[0] / (2 * focal_length)))),
            resolution_level=args.resolution_level,
            refine_steps=args.refine_steps,
            use_fp16=True,
        )
        native_points = result["points"]
        if native_points.shape != rgb.shape:
            raise ValueError(f"MoGe-3 returned a point map that differs from {image_path}.")
        np.save(scratch / f"{index:06d}.npy", native_points[::args.stride, ::args.stride].cpu().numpy())
        if index == 0 or (index + 1) % 16 == 0 or index + 1 == len(image_paths):
            print(f"Predicted native points for {index + 1}/{len(image_paths)} frames.", flush=True)


def vertices_by_frame(scratch, masks_dir, poses, size, stride, objects, offsets):
    dtype = np.dtype(VERTEX_DTYPE.descr + [(name, "<i4") for name in POINT_LABEL_FIELDS])
    by_id = {item["instance_id"]: item for item in objects}
    if set(by_id) != set(range(len(objects))):
        raise ValueError(f"Expected contiguous instance IDs in {masks_dir.parent / 'objects.json'}.")
    palette = np.array([by_id[index]["color_rgb"] for index in range(len(objects))], dtype=np.uint8)
    classes = np.array([by_id[index]["class_id"] for index in range(len(objects))], dtype=np.int32)
    for index, pose in enumerate(poses):
        points = np.load(scratch / f"{index:06d}.npy", allow_pickle=False)
        with np.load(masks_dir / f"{index:06d}.npz", allow_pickle=False) as saved:
            mask = saved["instance_id"]
        if mask.shape != size[::-1] or not np.issubdtype(mask.dtype, np.integer):
            raise ValueError(f"Invalid segmentation mask for frame {index} in {masks_dir}.")
        valid = np.isfinite(points).all(axis=-1)
        instance_ids = mask[::stride, ::stride][valid]
        if np.any(instance_ids < 0) or np.any(instance_ids >= len(objects)):
            raise ValueError(f"Unknown instance ID on frame {index} in {masks_dir}.")
        vertices = np.empty(len(instance_ids), dtype=dtype)
        vertices["xyz"] = points[valid] @ pose[:3, :3].T + pose[:3, 3]
        vertices["instance_id"] = instance_ids
        vertices["class_id"] = classes[instance_ids]
        vertices["rgb"] = palette[instance_ids]
        offsets.append(offsets[-1] + len(vertices))
        yield vertices


def export_scene(model, dataset, name, variants, staging, roots, args):
    source_dir, _, _ = next(iter(variants.values()))
    source = read_json(source_dir / "source_frames.json")
    frame_paths = source["frames"]
    root = roots.get(dataset, Path(source["root"]))
    image_paths = [root / relative / "image.jpg" for relative in frame_paths]
    missing = next((path for path in image_paths if not path.is_file()), None)
    if not image_paths or missing is not None:
        raise ValueError(f"Missing RGB frames for {dataset}/{name}: {missing or 'empty frame list'}.")

    poses = load_poses(source_dir / "camera_to_world.npy", len(frame_paths))
    inverse_intrinsics, size = load_intrinsics(source_dir / "intrinsics.json", len(frame_paths))
    if size is None:
        with Image.open(image_paths[0]) as image:
            size = image.size
    for variant_dir, _, _ in variants.values():
        other_source = read_json(variant_dir / "source_frames.json")
        other_poses = load_poses(variant_dir / "camera_to_world.npy", len(frame_paths))
        other_intrinsics, other_size = load_intrinsics(variant_dir / "intrinsics.json", len(frame_paths))
        if (other_source["frames"] != frame_paths or roots.get(dataset, Path(other_source["root"])) != root
                or (other_size is not None and other_size != size)
                or not np.array_equal(other_poses, poses) or not np.array_equal(other_intrinsics, inverse_intrinsics)):
            raise ValueError(f"RGB frames, poses, or intrinsics differ in {variant_dir}.")
        for index in range(len(frame_paths)):
            if not (variant_dir / "masks" / f"{index:06d}.npz").is_file():
                raise ValueError(f"Missing saved mask {index:06d} in {variant_dir}.")

    print(f"Generating MoGe-3 points for {dataset}/{name}.", flush=True)
    rows = []
    with TemporaryDirectory(prefix=".points-", dir=staging) as temporary:
        scratch = Path(temporary)
        infer_point_maps(model, image_paths, size, 1 / inverse_intrinsics[:, 0, 0], scratch, args)
        for backend, (variant_dir, original, fps) in variants.items():
            folder = staging / backend / dataset / name
            folder.mkdir(parents=True)
            cloud = folder / "scene.ply"
            objects = read_json(variant_dir / "objects.json")
            offsets = [0]
            count = write_ply(
                cloud,
                vertices_by_frame(scratch, variant_dir / "masks", poses, size, args.stride, objects, offsets),
                int_properties=POINT_LABEL_FIELDS,
            )
            if count == 0:
                raise ValueError(f"MoGe-3 produced no valid points for {dataset}/{name}.")
            for filename in ("camera_to_world.npy", "intrinsics.json", "objects.json"):
                copyfile(variant_dir / filename, folder / filename)
            (folder / "source_frames.json").write_text(
                json.dumps({**source, "root": str(root)}, indent=2) + "\n", encoding="utf-8"
            )
            rows.append({
                "dataset": dataset, "scene": name, "backend": backend, "sam3_concept": original.get("sam3_concept"),
                "cloud": cloud.relative_to(staging).as_posix(), "frames": len(frame_paths), "vertices": count,
                "fps": fps, "cloud_frame_vertex_offsets": offsets,
                **{key: original[key] for key in ("pose_source", "pose_sources", "intrinsics_source", "geometry_note") if key in original},
            })
            print(f"Exported {backend} cloud with {count:,} points.", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="Saved segmentation validation.json files.")
    parser.add_argument("--output", "-o", type=Path, required=True, help="New output folder under outputs/ for the viewer.")
    parser.add_argument("--scene", action="append", default=[], metavar="DATASET/SCENE", help="Repeat to select specific scenes.")
    parser.add_argument("--dataset-root", action="append", default=[], metavar="DATASET=PATH", help="Override a manifest's RGB root.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Local MoGe-3 checkpoint.")
    parser.add_argument("--stride", type=int, default=4, help="Export every Nth pixel on each axis.")
    parser.add_argument("--resolution-level", type=int, default=9, choices=range(10), help="MoGe-3 inference resolution.")
    parser.add_argument("--refine-steps", type=int, default=3, help="Number of native MoGe-3 sparse refinement steps.")
    args = parser.parse_args()
    if args.output.exists() or not args.checkpoint.is_file() or args.stride < 1 or args.refine_steps < 0:
        parser.error("Use a new output folder, an existing checkpoint, positive stride, and nonnegative refinement steps.")
    roots = {}
    for override in args.dataset_root:
        dataset, _, path = override.partition("=")
        if not dataset or not path or not Path(path).is_dir():
            parser.error(f"Expected --dataset-root DATASET=PATH to an existing folder: {override}")
        roots[dataset] = Path(path).resolve()

    try:
        import torch
        from moge.model import import_model_class_by_version

        scenes = scene_runs(args.reports, set(args.scene))
        if not torch.cuda.is_available():
            raise RuntimeError("MoGe-3 needs CUDA in this exporter.")
        print(f"Loading {args.checkpoint.name}.", flush=True)
        model_class = import_model_class_by_version("v3")
        model = model_class.from_pretrained(args.checkpoint).eval().to("cuda")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".moge3-", dir=args.output.parent) as temporary:
            staging = Path(temporary) / "result"
            staging.mkdir()
            rows = []
            for (dataset, name), variants in scenes.items():
                rows.extend(export_scene(model, dataset, name, variants, staging, roots, args))
            report = {
                "depth_model": "moge-3",
                "point_source": "MoGe-3 native camera-space points transformed with the saved camera poses",
                "checkpoint": str(args.checkpoint), "resolution_level": args.resolution_level,
                "refine_steps": args.refine_steps, "point_stride_px": args.stride, "scenes": rows,
            }
            (staging / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            staging.rename(args.output)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Output directory: {args.output}")


if __name__ == "__main__":
    main()
