"""Prepare dataset clips for the point cloud viewer."""

from __future__ import annotations

import argparse
import io
import json
from itertools import groupby, islice
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from depth_to_point_cloud import rgb_frames


KITTI_BUCKET = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"


class RemoteZipFile(io.RawIOBase):
    """Give zipfile seek access through small HTTP range requests."""

    def __init__(self, url: str):
        self.url = url
        self.position = 0
        self.cached_start = 0
        self.cache = b""
        with urlopen(Request(url, headers={"Range": "bytes=0-0"}), timeout=30) as response:
            if response.status != 206:
                raise ValueError("The KITTI server did not honor HTTP byte ranges.")
            self.length = int(response.headers["Content-Range"].split("/")[-1])

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.length}[whence]
        self.position = base + offset
        if self.position < 0:
            raise OSError("Cannot seek before the archive start.")
        return self.position

    def read(self, size=-1):
        start = self.position
        end = self.length if size < 0 else min(self.length, start + size)
        if start >= end:
            return b""
        if start < self.cached_start or end > self.cached_start + len(self.cache):
            cache_start = start // 262144 * 262144
            cache_end = min(self.length, max(end, cache_start + 262144))
            request = Request(self.url, headers={"Range": f"bytes={cache_start}-{cache_end - 1}"})
            with urlopen(request, timeout=30) as response:
                expected_range = f"bytes {cache_start}-{cache_end - 1}/{self.length}"
                if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                    raise ValueError("The KITTI server returned a different byte range.")
                self.cache = response.read()
                self.cached_start = cache_start
        self.position = end
        return self.cache[start - self.cached_start:end - self.cached_start]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def transform(rotation, translation):
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = translation
    return pose


def relative(poses):
    return np.linalg.inv(poses[0]) @ np.stack(poses)


def ddad_clip(root, limit, scene="000020"):
    with (root / "clips.jsonl").open(encoding="utf-8-sig") as index:
        clip = next(clip for clip in map(json.loads, index) if clip["scene"] == scene)
    rows = [root / frame for frame in clip["frames"][:limit]]
    metadata = [read_json(folder / "meta.json") for folder in rows]
    poses = []
    for frame in metadata:
        world = frame["image_pose_sensor_to_world"]
        rotation = Rotation.from_quat([world["rotation"][f"q{axis}"] for axis in "xyzw"]).as_matrix()
        poses.append(transform(rotation, [world["translation"][axis] for axis in "xyz"]))
    return {
        "dataset": "DDAD", "scene": clip["scene"], "fps": 10,
        "images": [folder / "image.jpg" for folder in rows], "intrinsics": metadata[0]["intrinsics_px"],
        "poses": relative(poses), "pose_source": "DDAD camera datum world poses, relative to the first camera",
    }


def calibration(archive, name):
    fields = {}
    for line in archive.read(name).decode().splitlines():
        key, _, values = line.partition(":")
        if key.startswith(("R", "T", "P_rect")):
            fields[key] = np.array([float(value) for value in values.split()])
    return fields


def kitti_poses(date, drive, ids, evidence):
    raw_url = f"{KITTI_BUCKET}/{drive.removesuffix('_sync')}/{drive}.zip"
    calibration_url = f"{KITTI_BUCKET}/{date}_calib.zip"
    with urlopen(calibration_url, timeout=30) as response:
        calib_zip = response.read()
    (evidence / "calibration.zip").write_bytes(calib_zip)
    with ZipFile(io.BytesIO(calib_zip)) as archive:
        imu = calibration(archive, f"{date}/calib_imu_to_velo.txt")
        lidar = calibration(archive, f"{date}/calib_velo_to_cam.txt")
        cameras = calibration(archive, f"{date}/calib_cam_to_cam.txt")
    cam2_projection = cameras["P_rect_02"].reshape(3, 4)
    cam2_offset = np.linalg.solve(cam2_projection[:, :3], cam2_projection[:, 3])
    imu_to_camera = (
        transform(np.eye(3), cam2_offset)
        @ transform(cameras["R_rect_00"].reshape(3, 3), np.zeros(3))
        @ transform(lidar["R"].reshape(3, 3), lidar["T"])
        @ transform(imu["R"].reshape(3, 3), imu["T"])
    )
    oxts = evidence / "oxts"
    oxts.mkdir()
    packets = []
    with RemoteZipFile(raw_url) as stream, ZipFile(stream) as archive:
        for frame in ids:
            payload = archive.read(f"{date}/{drive}/oxts/data/{frame}.txt")
            (oxts / f"{frame}.txt").write_bytes(payload)
            packets.append([float(value) for value in payload.split()[:6]])
    latitude, longitude, altitude, roll, pitch, yaw = np.array(packets).T
    scale = np.cos(np.deg2rad(latitude[0])) * 6378137.0
    positions = np.column_stack((scale * np.deg2rad(longitude), scale * np.arcsinh(np.tan(np.deg2rad(latitude))), altitude))
    rotations = Rotation.from_euler("xyz", np.column_stack((roll, pitch, yaw))).as_matrix()
    camera_to_imu = np.linalg.inv(imu_to_camera)
    poses = relative([transform(r, p) @ camera_to_imu for r, p in zip(rotations, positions, strict=True)])
    return poses, cam2_projection[:, :3], [raw_url, calibration_url]


def kitti_clip(root, limit, evidence, drive="2011_09_26_drive_0005_sync"):
    rows = sorted(root / line for line in (root / ".index.txt").read_text(encoding="utf-8-sig").splitlines() if f"/{drive}/image_02/" in line)
    intervals = [list(group) for _, group in groupby(enumerate(rows), lambda item: int(item[1].name) - item[0])]
    rows = [path for _, path in max(intervals, key=len)[:limit]]
    evidence.mkdir()
    date = drive.split("_drive_")[0]
    poses, intrinsics, sources = kitti_poses(date, drive, [path.name for path in rows], evidence)
    np.testing.assert_allclose(intrinsics, read_json(rows[0] / "meta.json")["intrinsics_px"], atol=1e-5)
    return {
        "dataset": "KITTI", "scene": drive, "fps": 10,
        "images": [folder / "image.jpg" for folder in rows], "intrinsics": intrinsics,
        "poses": poses, "pose_source": "Synchronized KITTI OXTS and rectified image_02 calibration",
        "pose_sources": sources,
    }


def davis_clip(root, limit, scene="breakdance"):
    images = sorted((root / "JPEGImages" / "Full-Resolution" / scene).glob("*.jpg"))[:limit]
    return {
        "dataset": "DAVIS", "scene": scene, "fps": 24, "images": images,
        "intrinsics": None, "poses": np.broadcast_to(np.eye(4), (len(images), 4, 4)),
        "pose_source": "Fixed camera approximation from stable background features; DAVIS has no camera poses",
        "geometry_note": "Approximate geometry · fixed camera and estimated focal length",
    }


def indoor_action_clips(root, limit):
    import av

    if not (root / "validation").is_dir():
        root = root / "IndoorActionDataset-video"
    selection = (
        ("Living room walking", "validation", "walking",
         "20210114_143144-144728[143322.120000,143331.072000] (LivingRoom 1 - S0).mp4"),
        ("Dining room cleaning", "test", "cleaning",
         "20210116_120843-121326[121005.070000,121014.200000] (DinningRoom 2 - S2).mp4"),
    )
    for scene, split, action, filename in selection:
        video = (root / split / action / filename).resolve()
        with av.open(str(video)) as container:
            streams = container.streams.video
            if not streams or not streams[0].average_rate:
                raise ValueError(f"Cannot determine the frame rate of {video}.")
            native_fps = float(streams[0].average_rate)
        frame_step = 2
        yield {
            "dataset": "IndoorActionDataset", "scene": scene, "fps": native_fps / frame_step,
            "video": video, "max_frames": limit, "frame_step": frame_step,
            "source_split": split, "action": action, "source_fps": native_fps, "intrinsics": None,
            "intrinsics_source": "Depth Pro 2 focal estimate and centered principal point",
            "pose_source": "Fixed camera approximation from stable background features in the RGB video",
            "geometry_note": "Approximate geometry · fixed camera and estimated focal length",
        }


def register_irs(rows, intrinsics):
    """Recover camera poses from feature matches and IRS metric geometry."""
    import cv2
    from moge.utils.io import read_depth

    detector = cv2.SIFT_create(nfeatures=2600)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    inverse = np.linalg.inv(intrinsics)
    history = []
    poses = []
    quality = []
    for index, frame in enumerate(rows):
        with Image.open(frame / "image.jpg") as image:
            gray = np.array(image.convert("L"))
        depth = read_depth(frame / "depth.png")
        features, descriptors = detector.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) < 30:
            raise ValueError(f"Too few RGB features in {frame}.")
        pixels = np.array([point.pt for point in features], dtype=np.float64)
        x, y = np.rint(pixels).astype(int).T
        depths = depth[np.clip(y, 0, depth.shape[0] - 1), np.clip(x, 0, depth.shape[1] - 1)]
        valid = np.isfinite(depths) & (depths > 0)
        pose = np.eye(4)
        if history:
            matches = {}
            for reference_descriptors, world in reversed(history):
                pairs = matcher.knnMatch(reference_descriptors, descriptors, k=2)
                for best, next_best in pairs:
                    if best.distance < 0.76 * next_best.distance and best.trainIdx not in matches:
                        matches[best.trainIdx] = world[best.queryIdx]
            if len(matches) < 40:
                raise ValueError(f"Too few RGB-D matches in {frame}: {len(matches)}.")
            keys = np.array(sorted(matches))
            world = np.array([matches[key] for key in keys])
            targets = pixels[keys]
            held_out = np.arange(len(keys)) % 5 == 0
            fitted, rotation, translation, inliers = cv2.solvePnPRansac(
                world[~held_out], targets[~held_out], intrinsics, None,
                iterationsCount=300, reprojectionError=2.5, confidence=0.999,
            )
            if not fitted or inliers is None or len(inliers) < 32:
                raise ValueError(f"Could not register IRS frame {frame}.")
            inlier_rows = np.flatnonzero(~held_out)[inliers.ravel()]
            rotation, translation = cv2.solvePnPRefineLM(
                world[inlier_rows], targets[inlier_rows], intrinsics, None, rotation, translation,
            )
            camera_rotation = cv2.Rodrigues(rotation)[0]
            pose = np.linalg.inv(transform(camera_rotation, translation.ravel()))
            projected = cv2.projectPoints(world[held_out], rotation, translation, intrinsics, None)[0][:, 0]
            error = float(np.median(np.linalg.norm(projected - targets[held_out], axis=1)))
            measured = depths[keys[held_out]]
            predicted = (world[held_out] @ camera_rotation[2] + translation[2, 0])
            check = np.isfinite(measured) & (measured > 0)
            relative_error = float(np.median(np.abs(predicted[check] - measured[check]) / measured[check])) if check.any() else math.inf
            if not error < 3.0 or not relative_error < 0.12:
                raise ValueError(f"Unreliable IRS pose for {frame}: {error:.2f}px, {relative_error:.1%} depth error.")
            quality.append({"frame": index, "inliers": len(inliers), "median_error_px": error, "relative_depth_error": relative_error})
        rays = np.column_stack((pixels[valid], np.ones(valid.sum()))) @ inverse.T
        camera = rays * depths[valid, None]
        history.append((descriptors[valid], camera @ pose[:3, :3].T + pose[:3, 3]))
        history = history[-3:]
        poses.append(pose)
    return np.stack(poses), quality


def irs_clip(root, limit, scene):
    frames = {}
    for name in (".train.txt", ".test.txt", ".val.txt", ".train_extra.txt"):
        for line in (root / name).read_text(encoding="utf-8-sig").splitlines():
            path = Path(line)
            if "/".join(path.parts[2:-1]) == scene and path.name.isdecimal():
                frames[int(path.name)] = root / path
    intervals = [list(group) for _, group in groupby(enumerate(sorted(frames)), lambda item: item[1] - item[0])]
    if not intervals:
        raise ValueError(f"IRS has no source frames for {scene}.")
    intervals.sort(key=len, reverse=True)
    size = min(limit, len(intervals[0]))
    candidates = [span[:size] for span in intervals[:4] if len(span) >= size]
    candidates.extend(intervals[0][start:start + size] for start in (size, 2 * size, 3 * size)
                      if len(intervals[0]) >= start + size)
    for candidate in candidates:
        rows = [frames[number] for _, number in candidate]
        intrinsics = np.asarray(read_json(rows[0] / "meta.json")["intrinsics_px"], dtype=np.float64)
        print(f"Registering IRS/{scene}, frames {rows[0].name} to {rows[-1].name}.", flush=True)
        try:
            poses, quality = register_irs(rows, intrinsics)
            break
        except ValueError as error:
            print(error, flush=True)
    else:
        raise ValueError(f"No reliably registered interval for IRS/{scene}.")
    return {
        "dataset": "IRS", "scene": Path(scene).name, "fps": 16,
        "images": [folder / "image.jpg" for folder in rows], "intrinsics": intrinsics, "poses": poses,
        "pose_source": "SIFT and metric RGB-D registration using prepared IRS depth. Poses are relative to the first camera.",
        "geometry_note": "Camera poses estimated from source RGB-D", "pose_validation": quality,
    }


def clip_images(clip):
    if "video" in clip:
        step = clip["frame_step"]
        for frame in islice(rgb_frames(clip["video"]), 0, clip["max_frames"] * step, step):
            yield Image.fromarray(frame), None
    else:
        for path in clip["images"]:
            with Image.open(path) as image:
                yield image, path


def prepare(clip, output, staging, width):
    dataset, scene = clip["dataset"], clip["scene"]
    root = staging / dataset / scene
    root.mkdir(parents=True)
    frames = []
    for index, (image, path) in enumerate(clip_images(clip)):
        if index == 0:
            raw_width, raw_height = image.size
            target_width = min(width, raw_width)
            size = (target_width, max(1, round(raw_height * target_width / raw_width)))
        elif image.size != (raw_width, raw_height):
            raise ValueError(f"Resolution changed at frame {index} of {dataset}/{scene}.")
        folder = root / "frames" / f"{index:06d}"
        folder.mkdir(parents=True)
        if path is not None and image.size == size:
            copyfile(path, folder / "image.jpg")
        else:
            image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(folder / "image.jpg", quality=95)
        frames.append(folder.relative_to(staging).as_posix())
    if len(frames) < 2:
        raise ValueError(f"Too few frames for {dataset}/{scene}.")
    poses = clip.get("poses")
    if poses is None:
        poses = np.broadcast_to(np.eye(4), (len(frames), 4, 4))
    np.save(root / "camera_to_world.npy", poses)
    intrinsics = clip["intrinsics"]
    if intrinsics is not None:
        intrinsics = np.diag((size[0] / raw_width, size[1] / raw_height, 1)) @ np.asarray(intrinsics)
        write_json(root / "intrinsics.json", {"intrinsics_px": intrinsics.tolist(), "image_size": size})
    provenance = {"root": str(output), "frames": frames}
    if "video" in clip:
        provenance["original_video"] = str(clip["video"])
        provenance["original_frame_indices"] = [index * clip["frame_step"] for index in range(len(frames))]
    else:
        provenance["original_frames"] = [str(path) for path in clip["images"]]
    write_json(root / "source_frames.json", provenance)
    fields = {key: value for key, value in clip.items() if key not in ("images", "intrinsics", "poses", "video", "max_frames")}
    return {**fields, "frames": len(frames), "image_size": size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=Path("F:/Datasets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=128)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--collection", choices=("original", "expanded", "irs-extended", "indoor-action"), default="original",
                        help="Choose the clips to prepare for the viewer.")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or args.max_frames < 2 or args.width < 1:
        parser.error("Use a new output directory, at least two frames, and a positive width.")
    root = args.datasets
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-viewer-", dir=output.parent) as temporary:
        staging = Path(temporary) / "prepared"
        staging.mkdir()
        manifest = []
        davis = root / "DAVIS-2017-trainval-Full-Resolution" / "DAVIS"
        if args.collection == "indoor-action":
            clips = indoor_action_clips(root / "IndoorActionDataset-video", args.max_frames)
        elif args.collection == "irs-extended":
            clips = (
                irs_clip(root / "IRS", args.max_frames, "Store/Supermarket"),
                irs_clip(root / "IRS", args.max_frames, "Home/ModernHotelRoom"),
            )
        elif args.collection == "expanded":
            clips = (
                *(irs_clip(root / "IRS", args.max_frames, scene) for scene in (
                    "Home/ArchVizInterior03Data", "Home/ArchvizKitchen_T1",
                    "Home/RoyalRoom", "Store/ConvenienceStore_Day",
                )),
                ddad_clip(root / "DDAD", args.max_frames, "000049"),
                kitti_clip(root / "KITTI", args.max_frames, staging / "kitti_pose_source", "2011_09_26_drive_0013_sync"),
                davis_clip(davis, args.max_frames, "crossing"),
            )
        else:
            clips = (
                ddad_clip(root / "DDAD", args.max_frames),
                kitti_clip(root / "KITTI", args.max_frames, staging / "kitti_pose_source"),
                davis_clip(davis, args.max_frames),
            )
        for clip in clips:
            row = prepare(clip, output, staging, args.width)
            manifest.append(row)
            print(f"Prepared {row['dataset']}/{row['scene']}, {row['frames']} frames.", flush=True)
        write_json(staging / "clips.json", manifest)
        staging.rename(output)


if __name__ == "__main__":
    main()
