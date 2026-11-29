"""Back-project RGB and metric depth into colored PLY point clouds."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping
from itertools import zip_longest
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np
from PIL import Image, ImageOps


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
DEPTH_SUFFIXES = {".npy", ".npz"}
VERTEX_DTYPE = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])


def ordered_files(path: Path, suffixes: set[str]) -> list[Path]:
    def frame_order(file: Path) -> tuple[tuple[str | int, ...], str]:
        parts = re.split(r"([0-9]+)", file.name.casefold())
        tokens = tuple(int(part) if index % 2 else part for index, part in enumerate(parts))
        return tokens, file.name

    files = sorted(
        (file for file in path.iterdir() if file.is_file() and file.suffix.lower() in suffixes),
        key=frame_order,
    )
    if not files:
        raise ValueError(f"No supported frames found in {path}.")
    return files


def rgb_frames(path: Path) -> Iterator[np.ndarray]:
    if path.is_dir() or path.suffix.lower() in IMAGE_SUFFIXES:
        files = ordered_files(path, IMAGE_SUFFIXES) if path.is_dir() else [path]
        for file in files:
            with Image.open(file) as image:
                yield np.array(ImageOps.exif_transpose(image).convert("RGB"))
        return

    try:
        import av
    except ImportError as error:
        raise ValueError("Install PyAV to read RGB video files (python -m pip install av).") from error

    try:
        with av.open(str(path)) as video:
            if not video.streams.video:
                raise ValueError(f"No video stream found in {path}.")
            for frame in video.decode(video=0):
                rgb = frame.to_ndarray(format="rgb24")
                # Match the orientation used by Depth Pro 2's video decoder.
                yield np.rot90(rgb, frame.rotation // 90) if frame.rotation else rgb
    except av.FFmpegError as error:
        raise ValueError(f"Cannot decode RGB video {path}. {error}") from error


def load_depth(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "depth" not in archive:
                raise ValueError(f"Missing 'depth' array in {path}.")
            depth = archive["depth"]
    else:
        depth = np.load(path, allow_pickle=False)
    if depth.ndim != 2 or depth.dtype.kind not in "fui":
        raise ValueError(f"Expected a two-dimensional numeric depth array in {path}.")
    return depth


def load_intrinsics(path: Path, frame_count: int) -> tuple[np.ndarray, tuple[int, int] | None]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    image_size = None
    if isinstance(data, dict):
        image_size = data.get("image_size")
        if "intrinsics_px" not in data:
            raise ValueError(f"Missing 'intrinsics_px' in {path}.")
        data = data["intrinsics_px"]

    matrices = np.asarray(data, dtype=np.float64)
    if matrices.shape == (3, 3):
        matrices = np.broadcast_to(matrices, (frame_count, 3, 3))
    elif matrices.shape != (frame_count, 3, 3):
        raise ValueError("Expected one 3×3 intrinsic matrix or one per depth frame.")
    if (
        not np.isfinite(matrices).all()
        or not np.allclose(matrices[:, 2, :], [0, 0, 1])
        or not np.allclose(matrices[:, 1, 0], 0)
        or (matrices[:, 0, 0] <= 0).any()
        or (matrices[:, 1, 1] <= 0).any()
    ):
        raise ValueError("Expected pinhole intrinsics in pixels with positive focal lengths.")
    if image_size is not None:
        if (
            not isinstance(image_size, list)
            or len(image_size) != 2
            or any(type(side) is not int or side <= 0 for side in image_size)
        ):
            raise ValueError("Expected 'image_size' as [width, height] in pixels.")
        image_size = tuple(image_size)
    return np.linalg.inv(matrices), image_size


def load_poses(path: Path, frame_count: int) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        data = np.load(path, allow_pickle=False)
    else:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            if "camera_to_world" not in data:
                raise ValueError(f"Missing 'camera_to_world' in {path}.")
            data = data["camera_to_world"]
    poses = np.asarray(data, dtype=np.float64)
    if poses.shape == (4, 4):
        poses = poses[None, ...]
    if poses.shape != (frame_count, 4, 4):
        raise ValueError(f"Expected {frame_count} camera-to-world matrices of shape 4×4.")
    rotation = poses[:, :3, :3]
    if (
        not np.isfinite(poses).all()
        or not np.allclose(poses[:, 3, :], [0, 0, 0, 1], atol=1e-4)
        or not np.allclose(rotation @ rotation.transpose(0, 2, 1), np.eye(3), atol=1e-4)
        or not np.allclose(np.linalg.det(rotation), 1, atol=1e-4)
    ):
        raise ValueError("Camera-to-world poses must be rigid transforms with a proper rotation.")
    return poses


def back_project(
    rgb: np.ndarray,
    depth: np.ndarray,
    inverse_intrinsics: np.ndarray,
    stride: int,
    min_depth: float,
    max_depth: float,
    pose: np.ndarray | None = None,
    *,
    attributes: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Back-project camera-axis Z and sample any integer attributes at the same pixels."""
    sampled = depth[::stride, ::stride]
    valid = np.isfinite(sampled) & (sampled > 0) & (sampled >= min_depth) & (sampled <= max_depth)
    rows, columns = np.nonzero(valid)
    pixels = np.column_stack((columns * stride, rows * stride, np.ones(len(rows))))
    xyz = (pixels @ inverse_intrinsics.T) * sampled[valid, None]
    if pose is not None:
        xyz = xyz @ pose[:3, :3].T + pose[:3, 3]

    dtype = VERTEX_DTYPE
    if attributes:
        dtype = np.dtype(VERTEX_DTYPE.descr + [(name, "<i4") for name in attributes])
    vertices = np.empty(len(xyz), dtype=dtype)
    vertices["xyz"] = xyz
    vertices["rgb"] = rgb[rows * stride, columns * stride]
    for name, values in (attributes or {}).items():
        if values.shape != depth.shape:
            raise ValueError(f"Pixel attribute {name!r} has shape {values.shape}, expected {depth.shape}.")
        vertices[name] = values[rows * stride, columns * stride]
    return vertices


def write_ply(
    path: Path, clouds: Iterable[np.ndarray], *, int_properties: tuple[str, ...] = ()
) -> int:
    """Write binary PLY while keeping only one frame's vertices in memory."""
    count = 0
    dtype = np.dtype(VERTEX_DTYPE.descr + [(name, "<i4") for name in int_properties])
    with TemporaryFile(dir=path.parent) as payload:
        for vertices in clouds:
            if vertices.dtype != dtype:
                raise ValueError("Vertex fields do not match the requested PLY properties.")
            vertices.tofile(payload)
            count += len(vertices)
        payload.seek(0)
        with path.open("wb") as ply:
            extra_header = "".join(f"property int {name}\n" for name in int_properties)
            ply.write(
                (
                    "ply\nformat binary_little_endian 1.0\n"
                    "comment coordinates are in meters\n"
                    f"element vertex {count}\n"
                    "property float x\nproperty float y\nproperty float z\n"
                    "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                    f"{extra_header}end_header\n"
                ).encode("ascii")
            )
            copyfileobj(payload, ply)
    return count


def export(args: argparse.Namespace) -> tuple[int, int]:
    depth_dir = args.depth.is_dir()
    if depth_dir:
        depth_files = ordered_files(args.depth, DEPTH_SUFFIXES)
    elif args.depth.is_file() and args.depth.suffix.lower() in DEPTH_SUFFIXES:
        depth_files = [args.depth]
    else:
        raise ValueError(f"Expected a .npy or .npz depth file or a directory of them. Got {args.depth}.")
    if not args.rgb.exists():
        raise ValueError(f"RGB input does not exist. Got {args.rgb}.")

    separate = depth_dir and args.poses is None
    if not separate and args.output.suffix.lower() != ".ply":
        raise ValueError("Use a .ply output path for a single frame or a posed sequence.")
    if args.output.exists():
        raise ValueError(f"Output already exists. Choose a new path instead of {args.output}.")

    inverse_intrinsics, image_size = load_intrinsics(args.intrinsics, len(depth_files))
    poses = load_poses(args.poses, len(depth_files)) if args.poses is not None else None

    def clouds() -> Iterator[np.ndarray]:
        for index, (rgb, path) in enumerate(zip_longest(rgb_frames(args.rgb), depth_files)):
            if rgb is None or path is None:
                raise ValueError(f"RGB and depth frame counts differ at zero-based frame {index}.")
            depth = load_depth(path)
            if depth.shape != rgb.shape[:2]:
                raise ValueError(f"RGB size {rgb.shape[:2]} differs from depth {depth.shape} in {path}.")
            if image_size is not None and (rgb.shape[1], rgb.shape[0]) != image_size:
                raise ValueError(f"RGB and depth size in {path} differ from the calibrated {image_size}.")
            yield back_project(
                rgb,
                depth,
                inverse_intrinsics[index],
                args.stride,
                args.min_depth,
                args.max_depth,
                poses[index] if poses is not None else None,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".point-cloud-", dir=args.output.parent) as stage:
        target = Path(stage) / args.output.name
        if separate:
            target.mkdir()
            count = sum(
                write_ply(target / f"{index:06d}.ply", (vertices,))
                for index, vertices in enumerate(clouds())
            )
        else:
            count = write_ply(target, clouds())
        if count == 0:
            raise ValueError("No points remain after filtering depth.")
        target.rename(args.output)
    return len(depth_files) if separate else 1, count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Frame folders are paired in natural filename order. Use undistorted RGB and matching "
            "depth and intrinsics at the same upright resolution. Camera coordinates use x right, "
            "y down, and z forward. Depth and pose translations are in meters."
        ),
    )
    parser.add_argument("--rgb", required=True, type=Path, help="RGB image, image directory, or video.")
    parser.add_argument(
        "--depth", required=True, type=Path, help="Metric .npy/.npz depth file or directory."
    )
    parser.add_argument(
        "--intrinsics",
        required=True,
        type=Path,
        help="JSON with a 3×3 pixel matrix, per-frame matrices, or IRS meta.json.",
    )
    parser.add_argument(
        "--output", "-o", required=True, type=Path, help="New .ply file or output directory."
    )
    parser.add_argument(
        "--poses",
        type=Path,
        help="Combine frames using 4×4 camera-to-world matrices in a .npy or JSON file, in RGB order.",
    )
    parser.add_argument("--stride", type=int, default=1, help="Keep every Nth pixel on each axis.")
    parser.add_argument("--min-depth", type=float, default=0, help="Minimum accepted depth in meters.")
    parser.add_argument(
        "--max-depth", type=float, default=math.inf, help="Maximum accepted depth in meters."
    )
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be at least 1")
    if not 0 <= args.min_depth < args.max_depth:
        parser.error("require 0 <= --min-depth < --max-depth")
    try:
        files, points = export(args)
    except (OSError, ValueError, TypeError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Wrote {points:,} points across {files} PLY file(s) to {args.output}.")


if __name__ == "__main__":
    main()
