"""Export per-frame metric depth from a video using Apple Depth Pro 2."""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory


CHECKPOINTS = Path(__file__).resolve().parent / "checkpoints"


def local_checkpoint(uri: str | None) -> str | None:
    """Prefer the workspace checkpoints even when run from another directory."""
    if uri is not None:
        path = CHECKPOINTS / uri.rsplit("/", 1)[-1]
        if path.is_file():
            return str(path)
    return uri


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Input video file.")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="New output directory. Defaults to <video stem>-depth-output in the working directory.",
    )
    parser.add_argument(
        "-m",
        "--model",
        help="Choose depthpro2-s, depthpro2-b, depthpro2-l, or the default depthpro2-h.",
    )
    parser.add_argument("--mode", choices=("buffered", "unbuffered"), default="buffered")
    parser.add_argument("--window", type=int, help="Temporal window size. Defaults to 16 frames.")
    parser.add_argument(
        "--overlap", type=int, help="Buffered overlap. Defaults to 4 frames, capped at window - 1."
    )
    parser.add_argument(
        "--precision", choices=("bf16", "fp16", "fp32"), help="Override automatic precision."
    )
    parser.add_argument("--png16", action="store_true", help="Also export 16-bit inverse-depth PNGs.")
    args = parser.parse_args()

    video = args.video.expanduser()
    if not video.is_file():
        parser.error(f"video file does not exist: {video}")
    output_dir = (args.output_dir or Path(f"{video.stem}-depth-output")).expanduser().absolute()
    if output_dir.exists():
        parser.error(f"output directory already exists: {output_dir}")

    import av
    import click

    from depth_pro_2.cli import PRECISIONS, predict_video
    from depth_pro_2.model import (
        DEFAULT_MODEL,
        DEFAULT_OVERLAP,
        DEFAULT_WINDOW,
        PRESETS,
        create_model_and_transforms,
    )
    from depth_pro_2.utils import default_device

    model_name = args.model if args.model is not None else DEFAULT_MODEL
    if model_name not in PRESETS:
        parser.error(f"unknown model {model_name!r}. Choose from {', '.join(PRESETS)}.")
    window = args.window if args.window is not None else DEFAULT_WINDOW
    if window < 1:
        parser.error("--window must be at least 1")
    overlap = args.overlap if args.overlap is not None else min(DEFAULT_OVERLAP, window - 1)
    if args.mode == "buffered" and not 0 <= overlap < window:
        parser.error("--overlap must be at least 0 and smaller than --window")

    config = PRESETS[model_name]
    config = replace(
        config,
        checkpoint_uri=local_checkpoint(config.checkpoint_uri),
        fov_checkpoint_uri=local_checkpoint(config.fov_checkpoint_uri),
    )
    logging.basicConfig(format="%(message)s")
    logging.getLogger("depth_pro_2").setLevel(logging.INFO)
    device = default_device()
    try:
        with av.open(str(video)) as container:
            if not container.streams.video:
                raise click.ClickException(f"No video stream found in {video}.")
        print(f"Loading {model_name} on {device}.", flush=True)
        model, transform = create_model_and_transforms(config, device, PRECISIONS.get(args.precision))
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        # Publish a complete directory so interrupted runs cannot leave stale frame files.
        with TemporaryDirectory(prefix=".video-depth-", dir=output_dir.parent) as temporary:
            staging = Path(temporary) / output_dir.name
            staging.mkdir()
            predict_video(
                model,
                transform,
                video,
                staging,
                args.mode,
                window,
                overlap,
                save_npz=True,
                save_png16=args.png16,
            )
            staging.rename(output_dir)
    except (av.FFmpegError, click.ClickException, OSError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
