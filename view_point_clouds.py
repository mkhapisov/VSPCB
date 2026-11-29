"""Serve the local point cloud viewer, validated clouds, and their RGB frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


ROOT = Path(__file__).resolve().parent
VIEWER = ROOT / "point_cloud_viewer.html"
SEGMENTATION_MODELS = ("sam2-yolo26", "sam3")
DEPTH_MODELS = ("depth-pro-2", "moge-3")


def camera_hint(path: Path) -> list[list[float]] | None:
    if not path.is_file():
        return None
    try:
        import numpy as np

        poses = np.load(path, allow_pickle=False, mmap_mode="r")
        if poses.ndim == 3 and poses.shape[1:] == (4, 4) and len(poses):
            pose = poses[len(poses) // 2]
            if np.isfinite(pose).all():
                return pose.tolist()
    except (ImportError, OSError, ValueError):
        pass
    return None


def segmentation_backend(validation: dict) -> str | None:
    if str(validation.get("model", "")).casefold().startswith(("sam 3", "sam3")):
        return "sam3"
    models = validation.get("models")
    if (
        isinstance(models, dict)
        and str(models.get("detector", "")).casefold().startswith("yolo26")
        and str(models.get("video_segmenter", "")).casefold().startswith(("sam 2", "sam2"))
    ):
        return "sam2-yolo26"
    return None


def clip_frame_rate(validation: dict, row: dict, folder: Path) -> float | None:
    rate = row.get("fps", validation.get("fps"))
    if type(rate) in (int, float) and math.isfinite(rate) and rate > 0:
        return float(rate)
    preview = row.get("preview")
    if not isinstance(preview, str):
        return None
    path = (folder / preview).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        return None
    try:
        import av
    except ImportError:
        return None

    try:
        with av.open(str(path)) as video:
            streams = video.streams.video
            if streams and streams[0].average_rate and streams[0].average_rate > 0:
                return float(streams[0].average_rate)
    except (av.FFmpegError, OSError, ValueError):
        pass
    return None


def frame_offsets(row: dict) -> list[int] | None:
    offsets = row.get("cloud_frame_vertex_offsets")
    if (
        isinstance(offsets, list) and len(offsets) > 2
        and len(offsets) - 1 == row.get("frames", len(offsets) - 1)
        and offsets[0] == 0 and offsets[-1] == row.get("vertices")
        and all(type(value) is int and value >= 0 for value in offsets)
        and all(start <= end for start, end in zip(offsets, offsets[1:]))
    ):
        return offsets
    return None


def rgb_sequences(scenes: dict) -> dict[str, tuple[Path, ...]]:
    sequences = {}
    for info, cloud in scenes.values():
        timeline = info.get("timeline")
        if not timeline:
            continue
        try:
            source = json.loads(cloud.with_name("source_frames.json").read_text(encoding="utf-8-sig"))
            root = Path(source["root"])
            frames = source["frames"]
            if not root.is_absolute() or not isinstance(frames, list) or len(frames) + 1 != len(timeline["offsets"]):
                continue
            root = root.resolve()
            if any(not isinstance(frame, str) or Path(frame).is_absolute() for frame in frames):
                continue
            paths = tuple((root / frame / "image.jpg").resolve() for frame in frames)
            if any(not path.is_relative_to(root) or not path.is_file() for path in paths):
                continue
        except (KeyError, OSError, TypeError, ValueError):
            continue
        identifier = hashlib.sha256("\0".join(str(path) for path in paths).encode()).hexdigest()
        sequences[identifier] = paths
        info["rgb_sequence"] = identifier
    return sequences


def catalog() -> dict[tuple[str, str, str], tuple[dict, Path]]:
    reports = sorted(
        (ROOT / "outputs").glob("*/validation.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    scenes = {}
    for report in reports:
        try:
            validation = json.loads(report.read_text(encoding="utf-8"))
            rows = validation["scenes"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        default_backend = segmentation_backend(validation)
        depth_model = validation.get("depth_model", "depth-pro-2")
        if depth_model not in DEPTH_MODELS or not isinstance(rows, list):
            continue
        folder = report.parent.resolve()
        for row in rows:
            if not isinstance(row, dict) or not all(
                isinstance(row.get(key), str) for key in ("dataset", "scene", "cloud")
            ):
                continue
            dataset, name = row["dataset"], row["scene"]
            if dataset == "DynamicReplica":
                continue
            identifier = f"{dataset}/{name}"
            backend = row.get("backend", default_backend)
            if backend not in SEGMENTATION_MODELS or (depth_model, backend, identifier) in scenes:
                continue
            cloud = (folder / row["cloud"]).resolve()
            if not cloud.is_relative_to(folder) or cloud.suffix.lower() != ".ply" or not cloud.is_file():
                continue
            try:
                objects = json.loads(cloud.with_name("objects.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                objects = []
            offsets = frame_offsets(row)
            scenes[depth_model, backend, identifier] = (
                {
                    "id": identifier,
                    "backend": backend,
                    "depth_model": depth_model,
                    "dataset": dataset,
                    "name": name,
                    "prompt": row.get("sam3_concept"),
                    "geometry_note": row.get("geometry_note"),
                    "objects": objects,
                    "camera": camera_hint(cloud.with_name("camera_to_world.npy")),
                    "timeline": {"offsets": offsets, "fps": clip_frame_rate(validation, row, folder)} if offsets else None,
                },
                cloud,
            )
    return scenes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    scenes = catalog()
    images = rgb_sequences(scenes)

    class Handler(BaseHTTPRequestHandler):
        def send_content(self, content_type: str, count: int, cache: str = "no-store") -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(count))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()

        def serve(self, body: bool) -> None:
            url = urlsplit(self.path)
            cache = "no-store"
            try:
                if url.path == "/api/scenes":
                    payload = json.dumps([info for info, _ in scenes.values()]).encode("utf-8")
                    self.send_content("application/json; charset=utf-8", len(payload))
                    if body:
                        self.wfile.write(payload)
                    return
                if url.path in ("/", "/point_cloud_viewer.html"):
                    file, content_type = VIEWER, "text/html; charset=utf-8"
                elif url.path == "/api/rgb":
                    query = parse_qs(url.query)
                    sequence = images.get(query.get("sequence", [""])[0], ())
                    try:
                        index = int(query.get("frame", [""])[0])
                    except ValueError:
                        index = -1
                    if not 0 <= index < len(sequence):
                        self.send_error(404)
                        return
                    file, content_type, cache = sequence[index], "image/jpeg", "private, max-age=300"
                elif url.path == "/api/cloud":
                    query = parse_qs(url.query)
                    identifier = query.get("scene", [None])[0]
                    depth_models = query.get("depth_model", DEPTH_MODELS)
                    backends = query.get("backend", SEGMENTATION_MODELS)
                    entry = next(
                        (scenes[depth, backend, identifier]
                         for depth in depth_models for backend in backends
                         if (depth, backend, identifier) in scenes),
                        None,
                    )
                    if entry is None:
                        self.send_error(404)
                        return
                    file, content_type = entry[1], "application/octet-stream"
                else:
                    self.send_error(404)
                    return
                if not file.is_file():
                    self.send_error(404)
                    return
                with file.open("rb") as stream:
                    self.send_content(content_type, file.stat().st_size, cache)
                    if body:
                        shutil.copyfileobj(stream, self.wfile, length=1024 * 1024)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # Switching scenes cancels the browser's request for the previous one.
                return

        def do_GET(self) -> None:
            self.serve(body=True)

        def do_HEAD(self) -> None:
            self.serve(body=False)

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Point cloud viewer at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
